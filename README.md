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
- [ ] Phase 2 PySpark Bronze to Silver
- [ ] Phase 3 dbt + DuckDB marts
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

## Quickstart

Needs Docker, Python 3.11+, `make` (Mac/Linux/WSL) and ~10 GB free disk for 3 days of data.

```bash
cp .env.example .env          # then paste a GitHub token into GITHUB_TOKEN
make install                  # create .venv and install dependencies
make test                     # run the unit tests
make up                       # start Redpanda, Redpanda Console, Postgres
make download START=2025-01-06 DAYS=3   # ~10 GB of raw GH Archive files
make releases                 # release notes for the 8 repos
make stream STREAM_DATE=2025-01-06      # producer + consumer -> Bronze + DLQ
```

Browse topics (including the dead-letter queue) in Redpanda Console at <http://localhost:8080>.
Run `make help` for every command, and `make down` to stop the containers.

A quick smoke test that streams only the 8 target repos:

```bash
.venv/bin/python -m ingestion.kafka_producer --date 2025-01-06 --target-only --rate 0
```
