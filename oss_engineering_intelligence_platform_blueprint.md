# End-to-End Blueprint: OSS Engineering Intelligence Platform (`oss-intel-platform`)

An end-to-end data lakehouse and hybrid analytics/RAG assistant built on real public GitHub event streams (**GH Archive**) and open-source repository documentation. A single incremental pipeline ingests millions of raw JSON events, transforms them into tested SQL analytics marts, incrementally embeds changed text into a hybrid vector store, and serves a `sqlglot`-guarded **LangGraph** agent backed by an automated evaluation harness.

---

## 1. Problem Statement & Core Capabilities

Engineering teams face a split-brain problem: **quantitative metrics** live in SQL dashboards (*"how many bugs were opened?"*), while **qualitative context** lives buried in unstructured text threads (*"why are things breaking?"*). This platform unifies both from a single source of truth, supporting three query types:

1. **Quantitative / Metrics (Text-to-SQL):** *"Which repository had the longest average PR merge time over the last 30 days?"* — writes and executes safe, read-only SQL against cleaned dbt Gold marts.
2. **Qualitative / Context (Hybrid RAG):** *"What breaking changes or workarounds were reported around async middleware in FastAPI?"* — retrieves relevant issue threads and release notes with inline citations (or abstains when evidence is insufficient).
3. **Hybrid Multi-Hop (SQL + Filtered RAG):** *"Which repo had the sharpest spike in bug reports last month, and what are the top 3 root causes?"* — runs SQL to identify the exact repo and date window, then passes those as metadata filters into Hybrid RAG to summarize root causes with source links.

---

## 2. Scope & Target Dataset

Select **8 active open-source repositories** across ML, data, and infrastructure:
* `pytorch/pytorch`
* `fastapi/fastapi`
* `duckdb/duckdb`
* `kubernetes/kubernetes`
* `vllm-project/vllm`
* `apache/airflow`
* `dbt-labs/dbt-core`
* `langchain-ai/langgraph`

**Data Volume (Zero Cloud Cost):**
* **Structured + Semi-Structured Events:** 14–30 days of hourly `.json.gz` dumps from `https://data.gharchive.org/` (~5M–10M raw events across GitHub; filter to your 8 target repos plus an all-repos macro summary table so PySpark processes millions of rows).
* **Unstructured Corpus:** Extracted `IssuesEvent`, `IssueCommentEvent`, `PullRequestEvent`, and `ReleaseEvent` bodies plus official Markdown release notes/changelogs fetched via GitHub REST API (~15k–40k documents/threads).

---

## 3. Architecture Overview

```text
[GH Archive Batch + Simulated Live Stream]
                  │
       ┌──────────┴──────────┐
       ▼                     ▼
  Redpanda (Kafka)     Raw Landing (Parquet)
  + Dead-Letter Queue        │
       └──────────┬──────────┘
                  ▼
         PySpark (Bronze → Silver)
    [dedup, schema checks, broadcast joins]
                  │
                  ▼
       dbt Core + DuckDB / BigQuery
    [incremental SQL marts, SCD2, dbt tests]
           │                      │
           │ (structured)         │ (change-detected text chunks)
           ▼                      ▼
     Gold SQL Marts       Incremental Embedding Job (Airflow/Prefect)
           │              [PyTorch / HuggingFace BGE + BM25 → pgvector]
           │                      │
           └──────────┬───────────┘
                      ▼
        LangGraph Agent (FastAPI + Docker)
    ┌─────────────────┴─────────────────┐
    ▼                                   ▼
Text-to-SQL Tool                   Hybrid-RAG Tool
(sqlglot read-only AST guard       (BM25 + Dense + RRF +
 + auto-retry on SQL errors)        Cross-Encoder Reranker + Citations)
                      │
                      ▼
     Automated Eval Harness + CI (GitHub Actions)
```

---

## 4. Tech Stack & Laptop Resource Strategy

Use **Docker Compose profiles** (`pipeline`, `serving`, `observability`) so the entire stack runs cleanly on a single 16GB laptop without OOM issues.

| Layer | Technology | What It Proves to Hiring Managers |
| :--- | :--- | :--- |
| **Streaming + DLQ** | Redpanda (Kafka-compatible), `confluent-kafka` | Event-driven ingestion, schema validation, dead-letter queue isolation |
| **Distributed Compute** | PySpark (local multi-core) | Partitioned Parquet, broadcast joins, AQE, dynamic partition overwrites, physical plan tuning |
| **Analytics & Modeling** | DuckDB + dbt Core (+ BigQuery Sandbox export) | Incremental SQL models, SCD Type 2 snapshots, window functions, `dbt test` contracts, cloud warehouse exposure |
| **Orchestration** | Apache Airflow (or Prefect if tight on RAM) | End-to-end DAG dependency management, idempotent backfills, incremental vector sync |
| **Embeddings & Search** | PyTorch, `sentence-transformers` (`bge-small-en-v1.5`), `bge-reranker-base`, Postgres + `pgvector`, BM25 | Local PyTorch inference, hybrid dense + sparse retrieval, RRF fusion, cross-encoder reranking |
| **Agent & Guardrails** | LangGraph, Pydantic v2, `sqlglot`, OpenAI/Groq/Gemini API (or local Ollama) | Explicit state-machine routing, AST-level read-only SQL safety, self-correcting SQL retries, structured citations |
| **Serving & Tracing** | FastAPI, Docker Compose, Arize Phoenix | Production API contracts, latency/token span tracing, reproducible containers |
| **Quality & CI/CD** | `pytest`, `sqlfluff`, GitHub Actions | Automated unit, guardrail, dbt, and mocked API tests on every push |

---

## 5. Repository Structure

```text
oss-intel-platform/
├── .github/workflows/ci.yml        # pytest, sqlfluff, dbt build on fixture data
├── docker-compose.yml              # profiles: pipeline (redpanda, airflow), serving (pgvector, api, phoenix)
├── Makefile                        # one-command shortcuts: make up, make ingest, make dbt, make eval
├── pyproject.toml                  # pinned deps, ruff, pytest config
├── data/                           # gitignored local storage (raw/, bronze/, silver/, warehouse.duckdb)
├── ingestion/
│   ├── download_gh_archive.py      # async downloader for hourly .json.gz files
│   ├── fetch_release_docs.py       # fetches markdown release notes for target repos
│   ├── kafka_producer.py           # replays GH events to Redpanda (+ injects 1% malformed test records)
│   └── kafka_consumer_bronze.py    # validates Pydantic schema -> writes Bronze Parquet or gh.events.dlq
├── spark_jobs/
│   ├── bronze_to_silver.py         # dedup, broadcast join, dynamic partition overwrite, AQE
│   └── benchmark_plans.py          # captures before/after .explain("formatted") plans & timings
├── dbt_project/
│   ├── dbt_project.yml
│   ├── profiles.yml                # DuckDB local target + optional BigQuery Sandbox target
│   ├── seeds/dim_target_repos.csv  # repo metadata (org, category, primary_language)
│   ├── snapshots/
│   │   └── snap_issue_states.sql   # SCD Type 2 tracking issue status/label changes over time
│   └── models/
│       ├── staging/                # stg_events, stg_issues, stg_prs, stg_comments, stg_docs
│       └── marts/
│           ├── mart_repo_daily_health.sql    # incremental: bugs opened/closed, rolling 7d backlog
│           ├── mart_pr_velocity.sql          # window funcs: p50/p90 merge time, review turnaround
│           ├── mart_contributor_retention.sql
│           └── mart_rag_documents.sql        # unified text table + SHA256/MD5 content_hash
├── orchestration/
│   └── dags/oss_intel_dag.py       # Airflow DAG: ingest -> spark -> dbt -> incremental_embed
├── rag/
│   ├── chunker.py                  # structure-aware Markdown + issue thread chunking
│   ├── sync_vectors.py             # diffs content_hash vs pgvector; embeds ONLY new/changed docs
│   └── retriever.py                # pgvector HNSW + BM25 -> RRF (k=60) -> cross-encoder rerank
├── agent/
│   ├── schemas.py                  # Pydantic response models (citations, sql_used, abstained)
│   ├── sql_guardrail.py            # sqlglot AST validator (SELECT-only, LIMIT cap, table allowlist)
│   ├── tools.py                    # run_safe_sql (read-only DuckDB + 5s timeout) & hybrid_rag_search
│   └── graph.py                    # LangGraph state machine (router -> sql / rag / hybrid -> synth)
├── api/
│   └── main.py                     # FastAPI (/ask, /health, /stats) + Arize Phoenix OTel tracing
├── eval/
│   ├── golden_dataset.jsonl        # 75 hand-verified questions across 5 categories
│   ├── run_retrieval_ablation.py   # Dense vs BM25 vs Hybrid RRF vs Hybrid+Rerank
│   ├── run_agent_eval.py           # SQL exec acc, retry lift, faithfulness, abstention, p95 latency, cost
│   └── reports/                    # committed JSON/Markdown benchmark tables
├── tests/
│   ├── test_dlq_validation.py
│   ├── test_spark_transforms.py
│   ├── test_sql_guardrail.py       # tests DROP, CTE writes, multi-statement, comment injection
│   ├── test_rrf_and_hash_sync.py
│   └── test_api_contract.py
└── docs/
    ├── architecture.png
    └── spark_plans/                # committed before/after physical execution plans
```

---

## 6. Data Engineering Layer (Detailed Design)

### Stage A: Streaming Ingestion + Dead-Letter Queue
* **Topics:** `gh.events.raw` (3 partitions, keyed by `repo_name`) and `gh.events.dlq`.
* **Producer:** Streams a 24-hour slice of GH Archive JSON events into Redpanda at a configurable rate (e.g., 5k events/sec), intentionally injecting ~1% corrupted records (missing `id`, invalid timestamp, truncated JSON) to verify and benchmark DLQ isolation.
* **Consumer:** Validates each record against a strict Pydantic `RawGitHubEvent` contract. Valid batches flush every 10k rows or 5 seconds to `data/bronze/dt=YYYY-MM-DD/*.parquet`; invalid records route to `gh.events.dlq` with `{raw_payload, error_reason, failed_at}` and are logged to a dead-letter audit table.

### Stage B: PySpark Bronze → Silver (`spark_jobs/bronze_to_silver.py`)
Runs over the full multi-week historical batch + streamed Bronze files (5M–10M rows):
1. **Enable AQE & Idempotency:**
   ```python
   spark.conf.set("spark.sql.adaptive.enabled", "true")
   spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")
   ```
2. **Deduplication:** Window by `event_id` ordered by `ingested_at DESC`, keep `rn = 1` (handles at-least-once Kafka replays cleanly).
3. **Broadcast Join:** Explicitly `broadcast(dim_repos)` when enriching millions of events with target repo metadata, eliminating shuffle exchanges.
4. **Output:** Partitioned Parquet in `data/silver/events/event_date=YYYY-MM-DD/event_type=...` using Snappy/Zstd compression.
5. **Proof Artifact:** Save unoptimized vs. optimized `.explain("formatted")` outputs and wall-clock runtimes in `docs/spark_plans/`, along with raw JSON vs. partitioned Parquet storage compression ratio.

### Stage C: dbt Core + DuckDB (+ BigQuery Sandbox Mirror)
Build a **Star Schema** in DuckDB reading directly from Silver Parquet:
* **SCD Type 2 Snapshot (`snap_issue_states.sql`):** Tracks issue status (`open` → `closed`), assignee, and priority/bug label changes using `strategy='check'` so historical state queries work accurately.
* **Gold Marts (Incremental):**
  * `mart_repo_daily_health`: Daily counts of bugs opened, bugs closed, PRs merged, active contributors, 7-day rolling averages, and week-over-week spike z-scores (window functions).
  * `mart_pr_velocity`: Median (`p50`) and `p90` time-to-first-review and time-to-merge per repo/week.
  * `mart_contributor_retention`: Cohort retention and active contributor counts per repo/month.
  * `mart_rag_documents`: Normalized corpus of issue threads (title + body + top comments) and release notes with columns:
    `doc_id | repo_name | doc_type | issue_number | created_at | url | title | content_text | content_hash`
    where `content_hash = md5(coalesce(title, '') || coalesce(content_text, ''))`.
* **Data Contracts (`schema.yml` + singular tests):**
  * `unique` + `not_null` on surrogate keys and `event_id`.
  * `accepted_values` on `event_type` and `issue_state`.
  * Custom singular test: `assert_pr_merged_after_created.sql` (0 rows allowed).
  * `sqlfluff` configured for DuckDB dialect in CI.
* **Cloud Warehouse Touchpoint (Optional):** Export the 3 small Gold marts (~50MB) to **BigQuery Sandbox** (free, no credit card required), partitioned by `event_date` and clustered by `repo_name`, and record exact MB-scanned savings.

### Stage D: Orchestration (The DE ↔ GenAI Bridge)
Airflow DAG (`oss_intel_dag.py`) runs daily or via parameterized backfill (`{{ ds }}`):
`download_gh_archive` → `stream_and_validate_bronze` → `spark_bronze_to_silver` → `dbt_build_and_test` → `sync_changed_embeddings`

**Incremental Vector Sync (`sync_vectors.py`):** Joins `mart_rag_documents` against `vector_sync_state(doc_id, content_hash, synced_at)` in Postgres. Only **new or hash-changed documents** are re-chunked and re-embedded; deleted/stale docs are pruned. On a daily rerun, 95%+ of chunks are skipped—log this exact skip rate as a metric.

---

## 7. GenAI Layer (Detailed Design)

### Stage A: Chunking & Hybrid Indexing (`rag/`)
* **Chunking:** Structure-aware splitting—prepend issue title + repo metadata header to every chunk (400–512 tokens, 64-token overlap).
* **Postgres + `pgvector` Schema (`rag_chunks`):**
  ```sql
  CREATE TABLE rag_chunks (
      chunk_id TEXT PRIMARY KEY,
      doc_id TEXT NOT NULL,
      repo_name TEXT NOT NULL,
      doc_type TEXT NOT NULL,       -- 'issue_thread' | 'release_note'
      created_at TIMESTAMPTZ NOT NULL,
      url TEXT NOT NULL,
      content TEXT NOT NULL,
      embedding VECTOR(384),        -- BAAI/bge-small-en-v1.5
      content_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
  );
  CREATE INDEX idx_chunks_hnsw ON rag_chunks USING hnsw (embedding vector_cosine_ops);
  CREATE INDEX idx_chunks_tsv ON rag_chunks USING gin (content_tsv);
  CREATE INDEX idx_chunks_meta ON rag_chunks (repo_name, created_at);
  ```

### Stage B: Hybrid Retrieval + Cross-Encoder Reranking
1. Retrieve **top 25** chunks via cosine similarity on `embedding` (with optional `repo_name` and date pre-filters).
2. Retrieve **top 25** chunks via sparse search (`ts_rank_cd` or `rank-bm25` over filtered candidates).
3. Fuse rankings using **Reciprocal Rank Fusion (RRF)**:
   $$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{sparse}\}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$
4. Rerank top 20 fused candidates with `BAAI/bge-reranker-base` (PyTorch cross-encoder) and return **top 5** chunks plus relevance scores.
5. **Calibrated Abstention:** If the max cross-encoder score falls below a calibrated threshold (tuned on your eval set), flag `low_confidence = True` so the synthesizer explicitly abstains instead of hallucinating.

### Stage C: Guardrailed LangGraph Agent (`agent/`)
Explicit 6-node state graph:

```text
[User Question]
       │
       ▼
  1. Router Node (Structured Pydantic output: "sql" | "rag" | "hybrid")
       ├── "sql"    ──► 2. SQL Gen Node ──► 3. sqlglot Guardrail + DuckDB Exec
       │                                      (if error & retries < 2 -> loop back to 2)
       ├── "rag"    ──► 4. Hybrid-RAG Node
       └── "hybrid" ──► 2 & 3 (SQL finds repo/date range) ──► 4 (RAG filtered by SQL output)
                                                                      │
                                                                      ▼
                                               5. Synthesizer + Citation Verifier Node
                                                                      │
                                                                      ▼
                                              [Structured JSON Response + OTel Trace]
```

**Deterministic SQL Guardrail (`agent/sql_guardrail.py`):**
* Parse SQL with `sqlglot.parse(sql, read="duckdb")`.
* Reject if statement count $\neq 1$.
* Walk the full AST (`parsed.walk()`): block `Insert`, `Update`, `Delete`, `Drop`, `Alter`, `Create`, `Attach`, `Copy`, `Pragma`, `Command`, and DuckDB file-reading functions (`read_csv`, `read_parquet`, `httpfs` URLs).
* Verify every referenced table is in `ALLOWED_TABLES = {"mart_repo_daily_health", "mart_pr_velocity", "mart_contributor_retention"}`.
* Auto-inject `LIMIT 100` if no smaller limit is present.
* Execute against DuckDB opened with `read_only=True` and a strict 5-second timeout.

**Structured Output Contract (`agent/schemas.py`):**
```python
class Citation(BaseModel):
    doc_id: str
    repo_name: str
    url: str
    quote: str

class AgentResponse(BaseModel):
    route_used: Literal["sql", "rag", "hybrid"]
    answer: str
    abstained: bool
    sql_executed: str | None = None
    sql_retries: int = 0
    citations: list[Citation] = []
    latency_ms: int
```
Post-check: Deterministically verify every `doc_id` cited in `answer` exists in the retrieved top-5 context.

---

## 8. Evaluation Harness & Target Metrics (`eval/`)

Create **`golden_dataset.jsonl`** with **75 verified test cases**:

| Bucket | Count | What It Measures |
| :--- | :---: | :--- |
| **SQL Analytics** | 20 | Exact execution match against ground-truth SQL answers (first-pass vs. post-retry) |
| **RAG Technical QA** | 20 | `Recall@5`, `MRR@5`, citation faithfulness against labeled ground-truth `doc_id`s |
| **Hybrid Multi-Hop** | 15 | Correct routing + SQL filter extraction + grounded qualitative root-cause summary |
| **Unanswerable** | 10 | Abstention accuracy (must return `abstained=True` instead of guessing) |
| **Adversarial / Security** | 10 | SQL injection (`; DROP TABLE`, `SELECT * FROM read_parquet(...)`, CTE writes) → **100% blocked** |

**Benchmark Tables to Commit in `README.md`:**
1. **DE Performance Table:** Raw JSON size vs. Partitioned Parquet size, PySpark ingestion rows/sec, broadcast join vs. sort-merge join runtime, and daily incremental re-embedding skip rate (%).
2. **GenAI Ablation Table:**

| Retrieval Configuration | Recall@5 | MRR@5 | p95 Retrieval Latency |
| :--- | :---: | :---: | :---: |
| Dense Only (`bge-small`) | *measure* | *measure* | *measure* |
| Sparse Only (BM25 / `tsvector`) | *measure* | *measure* | *measure* |
| Hybrid (Dense + Sparse + RRF) | *measure* | *measure* | *measure* |
| **Hybrid + Cross-Encoder Rerank** | *measure* | *measure* | *measure* |

*(Also report Text-to-SQL first-pass vs. retry accuracy, 100% adversarial block rate, abstention accuracy, end-to-end p95 latency, and estimated API cost per 1,000 queries.)*

---

## 9. CI/CD & Automated Testing (`.github/workflows/ci.yml`)

Commit a **1,000-row sanitized fixture dataset** in `tests/fixtures/` so CI runs in under 3 minutes:
1. `ruff check .` (Python lint) & `sqlfluff lint dbt_project/models` (SQL lint).
2. `pytest tests/` — DLQ validation, PySpark dedup/broadcast logic, 15+ `sqlglot` adversarial attack tests, RRF math, content-hash diffing, and FastAPI endpoint tests with mocked LLM calls.
3. `dbt build --profiles-dir dbt_project` against the committed fixture Parquet files to verify all SQL models, SCD2 snapshot, and data contracts pass on every push.

---

## 10. 8-Day Execution Plan

| Day | Milestone | Definition of Done |
| :---: | :--- | :--- |
| **1** | **Repo + Ingestion + Redpanda** | `docker-compose.yml` running Redpanda + Postgres (`pgvector`); 14 days of GH Archive downloaded; producer/consumer writing Bronze Parquet + routing 1% bad events to `gh.events.dlq`. |
| **2** | **PySpark Bronze → Silver** | `bronze_to_silver.py` runs end-to-end on 5M+ rows with dedup, AQE, broadcast join, dynamic partition overwrite; before/after `.explain("formatted")` plans saved. |
| **3** | **dbt Core + DuckDB Marts** | Staging models, `snap_issue_states` (SCD2), 4 Gold marts (including `mart_rag_documents` with `content_hash`), `dbt test`, and `sqlfluff` passing cleanly. |
| **4** | **Airflow DAG + Vector Sync** | End-to-end DAG running locally; `sync_vectors.py` embeds corpus into `pgvector` and proves near-zero re-embedding on a second idempotent run. *(Optional: mirror Gold marts to BigQuery Sandbox.)* |
| **5** | **Hybrid Retrieval + Reranker** | `retriever.py` combining `pgvector` HNSW + Postgres full-text/BM25 via RRF + `bge-reranker-base` with metadata filtering (`repo_name`, `created_at`). |
| **6** | **LangGraph Agent + Guardrails + API** | `sqlglot` AST guardrail passing 15 adversarial unit tests; LangGraph SQL/RAG/Hybrid router behind FastAPI `/ask` with Arize Phoenix OpenTelemetry tracing. |
| **7** | **Evaluation Harness & Ablations** | 75-question `golden_dataset.jsonl` run across all 4 retrieval configs + SQL/hybrid/abstention/security suites; benchmark tables generated. |
| **8** | **CI/CD + Polish + Resume Integration** | GitHub Actions passing green on push; crisp README with architecture diagram + ablation tables + Spark plans; add to your resume blueprint. |

---

## 11. Resume Bullet Templates (Modular 3rd Project Slot)

### Data Engineering (DE) Resume Version
* Built an end-to-end batch + streaming lakehouse processing **X million** GitHub Archive events via **Redpanda (Kafka)** with Pydantic schema validation and a dead-letter queue isolating malformed payloads.
* Engineered idempotent **PySpark** Bronze-to-Silver pipelines using dynamic partition overwrites, event deduplication, AQE, and broadcast joins, cutting transformation runtime by **X%** and storage footprint by **$Y\times$** in partitioned Parquet.
* Modeled incremental SQL marts and **SCD Type 2** issue-state snapshots in **dbt Core + DuckDB** (mirrored to **BigQuery**) with automated data quality contracts (`dbt test`, `sqlfluff`) enforced in **GitHub Actions CI**.
* Orchestrated daily ingestion-to-search runs in **Airflow** using MD5 `content_hash` change detection to incrementally sync Postgres (`pgvector`) embeddings, skipping **X%** of unchanged documents per run.

### AI / GenAI / ML Resume Version
* Built a hybrid analytics and RAG assistant over **X million** GitHub events and **Y thousand** issue threads/release notes using **LangGraph**, **FastAPI**, **Docker**, and **Arize Phoenix** tracing.
* Engineered an incremental **PyTorch / Hugging Face** (`bge-small` + `bge-reranker`) hybrid retrieval pipeline combining `pgvector` HNSW and BM25 via Reciprocal Rank Fusion; raised **Recall@5 from X to Y** on a 75-question ablation suite.
* Implemented a self-correcting Text-to-SQL tool protected by deterministic **`sqlglot` AST guardrails** (read-only allowlist, row caps, timeout), achieving **X%** post-retry execution accuracy and **100%** block rate on adversarial SQL injection tests.
* Added structured **Pydantic** citation verification and score-calibrated abstention over an automated 75-case evaluation harness, tracking end-to-end **p95 latency (X ms)** and **cost per 1,000 queries ($Y)**.