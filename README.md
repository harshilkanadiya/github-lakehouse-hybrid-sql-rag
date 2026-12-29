# GitHub Lakehouse + Hybrid SQL/RAG Assistant

An end-to-end data lakehouse and AI assistant built on public GitHub activity
([GH Archive](https://www.gharchive.org/)) for 8 open-source repos: PyTorch, FastAPI, DuckDB,
Kubernetes, vLLM, Airflow, dbt-core and LangGraph.

The assistant will answer **number questions** with safe Text-to-SQL, **"why" questions** with
hybrid RAG over issue threads and release notes, and **questions that need both**.
The full design is in [`oss_engineering_intelligence_platform_blueprint.md`](oss_engineering_intelligence_platform_blueprint.md).

## Progress

- [x] **Phase 0** Project skeleton: Docker Compose, Makefile, pyproject, repo seed
- [x] **Phase 1** Ingestion: GH Archive downloader, release-notes fetcher, Redpanda stream with dead-letter queue, Bronze Parquet
- [x] **Phase 2** PySpark Bronze to Silver: validation, de-duplication, broadcast join, partitioned Parquet, benchmarks
- [x] **Phase 3** dbt + DuckDB: staging models, SCD2 issue snapshot, 4 Gold marts, 57 data tests, sqlfluff
- [ ] Phase 4 Airflow + incremental vector sync
- [ ] Phase 5 Hybrid retrieval + reranker
- [ ] Phase 6 LangGraph agent + SQL guardrail + FastAPI
- [ ] Phase 7 Evaluation harness
- [ ] Phase 8 CI/CD + polish

## Phase 1: how data gets in

```text
data.gharchive.org ──download──► data/raw/gharchive/*.json.gz
                                        │
                          kafka_producer (≈1% corrupted on purpose)
                                        ▼
                          Redpanda topic gh.events.raw (3 partitions, key = repo)
                                        │
                     kafka_consumer_bronze (Pydantic RawGitHubEvent check)
                       │                                   │
                  valid ▼                           invalid ▼
   data/bronze/events/dt=YYYY-MM-DD/*.parquet     topic gh.events.dlq
                                                  + data/bronze/dlq_audit/
GitHub REST API ──fetch──► data/raw/release_notes/<owner>__<repo>.jsonl
```

| File | What it does |
| --- | --- |
| `ingestion/download_gh_archive.py` | Downloads hourly GH Archive files in parallel; skips files it already has, retries failures, never leaves half-written files |
| `ingestion/fetch_release_docs.py` | Pulls Markdown release notes for the 8 repos from the GitHub API, waiting out rate limits |
| `ingestion/kafka_producer.py` | Replays one day of events into Redpanda at a set rate and corrupts ~1% (missing id, bad timestamp, truncated JSON) |
| `ingestion/kafka_consumer_bronze.py` | Checks every event; good ones go to Bronze Parquet (every 10k rows or 5 s), bad ones to the dead-letter queue with the reason |
| `ingestion/schemas.py` | The `RawGitHubEvent` data contract |
| `ingestion/bronze.py` | Validation, row shaping and the Parquet batch writer (no Kafka, so it is unit-tested) |

**Verified results**

- 1 real hour of GH Archive (2025-01-06 15:00 UTC): 138 MB, **252,349 events, 0 rejected** by the schema
- End-to-end stream of 60,000 events: **617 corrupted (1.03%), 617 caught** in the dead-letter queue, 59,383 rows in Bronze, no duplicates

## Phase 2: Bronze to Silver with PySpark

```text
data/raw/gharchive/*.json.gz ──► data/bronze/gharchive_batch/dt=…   (raw JSON landed once as Parquet)
                                        │  + data/bronze/events/dt=…   (streamed Bronze from Phase 1)
                                        ▼
                         de-duplicate on event_id (newest copy wins)
                          │                                     │
         all repos, 7 narrow columns                 broadcast join with the 8 target repos
                          ▼                                     ▼
data/silver/github_daily_summary/event_date=…   data/silver/events/event_date=…/event_type=…
```

| File | What it does |
| --- | --- |
| `spark_jobs/session.py` | One SparkSession setup: AQE, dynamic partition overwrite, zstd, UTC |
| `spark_jobs/bronze_to_silver.py` | Lands raw JSON as Bronze Parquet (skips days already landed), then builds Silver: de-duplication, all-repos daily summary, broadcast join to the 8 repos, payload fields |
| `spark_jobs/benchmark_plans.py` | Times sort-merge vs broadcast join, JSON vs Parquet scans, and storage size; saves plans to `docs/spark_plans/` |

Design choices worth knowing:

- **Nothing is cached.** The summary de-duplicates using only 7 small columns, and the
  target events are filtered by the broadcast join before de-duplicating, so the big shuffle
  never carries the JSON payloads. (A first version that cached the full rows ran out of
  memory on a real day.)
- **Idempotent re-runs.** Dynamic partition overwrite means re-running a day replaces only
  that day's partitions; a test checks the other days' files are untouched.
- **Same contract as the stream.** Raw rows failing the event contract keep a
  `reject_reason` in batch Bronze instead of reaching Silver.

**Verified on a real day (2025-01-06, 5,213,641 events, 4-core machine)**

- Raw JSON to Bronze Parquet: 44 s (~118k rows/s); Bronze to Silver: 18 s (~290k rows/s)
- 3,433 duplicates removed: exactly the events that arrived through both batch and stream
- Join **3.9x faster** with broadcast + AQE (2 shuffles to 0), scans **17x faster** on
  Parquet, storage **10x smaller** than JSON. Details: [`docs/spark_plans/`](docs/spark_plans/README.md)

## Phase 3: SQL marts with dbt + DuckDB

dbt reads the Silver Parquet directly and builds a DuckDB warehouse at `data/warehouse.duckdb`.

```text
silver/events ─► stg_events ─┬─► stg_issues ──────┬─► snap_issue_states (SCD Type 2)
                             ├─► stg_comments ────┤
                             ├─► stg_prs          ├─► mart_repo_daily_health   (incremental)
                             ├─► stg_pr_reviews   ├─► mart_pr_velocity
raw/release_notes ─► stg_release_notes ───────────┼─► mart_contributor_retention
seeds/dim_target_repos ───────────────────────────┴─► mart_rag_documents (enforced contract)
```

| Model | One row per | What it answers |
| --- | --- | --- |
| `mart_repo_daily_health` | repo, day | Issues and bugs opened/closed, PRs merged, comments, active contributors, 7-day averages, bug-spike z-score |
| `mart_pr_velocity` | repo, week | Median (p50) and p90 hours to merge and to first human review |
| `mart_contributor_retention` | repo, cohort, period | How many contributors first seen in a week (or month) are still active later |
| `mart_rag_documents` | document | Issue threads (body + first 10 human comments) and release notes, with `content_hash` for the vector sync |
| `snap_issue_states` | issue version | Each real change of an issue's state, assignee or labels, with `dbt_valid_from/to` |

Design choices worth knowing:

- **SCD2 records when a change really happened.** The snapshot uses the timestamp strategy on
  the moment the state changed, and `make snapshot-backfill` replays it one day at a time. The
  check strategy would stamp every change with the run time instead, which is wrong for a
  backfill.
- **GitHub sends some events twice** under two event IDs (64 duplicate reviews and 3 duplicate
  issue actions in 3 days). Staging de-duplicates by the natural key (review ID, or issue +
  action + second); the `unique` tests caught this.
- **Incremental, but exact.** `mart_repo_daily_health` re-builds only the last 8 days on each
  run (their 7-day windows can change). An incremental run matches a full refresh row for row.
- **Data contracts.** 57 dbt checks: `unique`/`not_null` keys, `accepted_values`,
  `relationships` to the repo seed, an enforced column contract on `mart_rag_documents`, and
  custom tests (`assert_pr_merged_after_created`, one current snapshot row per issue, mart vs
  staging reconciliation). SQL style is checked with `sqlfluff` (DuckDB dialect).

**Verified on 3 real days (2025-01-06 to 08, 16.0M events, 11,028 for the 8 repos):**
`dbt build` passes all 57 checks. 612 issues tracked, 38 of them changed state during the window
(e.g. `kubernetes/kubernetes#129060` open on Jan 6 21:47, closed Jan 7 15:13). Median time to
merge ranges from 17 h (vLLM) to 449 h (Kubernetes).

## Quickstart

Needs Docker, Python 3.11+, Java 17 or 21 (for Spark), `make` (Mac/Linux/WSL) and ~15 GB free
disk for 3 days of data.

```bash
cp .env.example .env          # then paste a GitHub token into GITHUB_TOKEN
make install                  # create .venv and install dependencies
make test                     # run the unit tests
make up                       # start Redpanda, Redpanda Console, Postgres
make download START=2025-01-06 DAYS=3   # ~10 GB of raw GH Archive files
make releases                 # release notes for the 8 repos
make stream STREAM_DATE=2025-01-06      # producer + consumer -> Bronze + DLQ
make silver START=2025-01-06 DAYS=3     # Spark: Bronze -> Silver
make benchmark START=2025-01-06 DAYS=1  # Spark: before/after numbers -> docs/spark_plans/
make snapshot-backfill START=2025-01-06 DAYS=3   # dbt: SCD2 history, one day at a time
make dbt                      # dbt: build all models and run all data tests
make lint                     # ruff + sqlfluff
```

`make dbt` needs the release notes from `make releases` (it reads `data/raw/release_notes/`).
Open the warehouse with `.venv/bin/python -c "import duckdb; duckdb.connect('data/warehouse.duckdb')"`
or any DuckDB client, while no dbt run is writing to it.

Browse topics (including the dead-letter queue) in Redpanda Console at <http://localhost:8080>.
Run `make help` for every command, and `make down` to stop the containers.

A quick smoke test that streams only the 8 target repos:

```bash
.venv/bin/python -m ingestion.kafka_producer --date 2025-01-06 --target-only --rate 0
```
