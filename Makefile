# One-command shortcuts. Run `make help` to list them.
# Override any variable on the command line, e.g. `make download START=2025-03-01 DAYS=3`.

PY          ?= .venv/bin/python
START       ?= 2025-01-06
# GH Archive is ~140 MB per hour: 3 days ~ 10 GB on disk, 14 days ~ 45 GB
DAYS        ?= 3
STREAM_DATE ?= $(START)
RATE        ?= 5000
MODE        ?= hybrid_rerank
COMPOSE     := docker compose
RPK         := $(COMPOSE) exec -T redpanda rpk
DBT         := .venv/bin/dbt
DBT_ARGS    := --project-dir dbt_project --profiles-dir dbt_project
AIRFLOW_VERSION ?= 3.4.1
AIRFLOW_PY  := $(shell python3 -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')")
# Airflow lives in its own venv so its pinned packages never clash with the pipeline's.
AIRFLOW_ENV := AIRFLOW_HOME=$(CURDIR)/.airflow AIRFLOW__CORE__DAGS_FOLDER=$(CURDIR)/orchestration/dags \
	AIRFLOW__CORE__LOAD_EXAMPLES=False AIRFLOW__API__PORT=8081
# Backfill end: midnight after the last day (runs are stamped 03:00 of the day they cover).
BACKFILL_TO  = $(shell $(PY) -c "import datetime as t; print(t.date.fromisoformat('$(START)') + t.timedelta($(DAYS)))")
DAY_LIST    := $(PY) -c "import datetime as t; s = t.date.fromisoformat('$(START)'); print(*(s + t.timedelta(i) for i in range($(DAYS))))"

.DEFAULT_GOAL := help
.PHONY: help install up down topics download releases ingest produce consume stream silver benchmark dbt snapshot-backfill vectors vectors-dry-run search ask api up-serving eval eval-retrieval eval-agent fixtures ci-dbt docker-api airflow-install airflow airflow-backfill airflow-check sqlfluff test lint fmt

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv and install everything (pipeline + agent/API + dev tools)
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[all,dev]"

up: ## Start Redpanda, Redpanda Console and Postgres
	$(COMPOSE) --profile pipeline up -d --wait

up-serving: ## Start Postgres + Arize Phoenix (UI http://localhost:6006) for the agent/API
	$(COMPOSE) --profile serving up -d --wait

down: ## Stop all containers (data volumes are kept)
	$(COMPOSE) --profile pipeline --profile serving down

topics: ## Create the raw-events and dead-letter topics (safe to re-run)
	$(RPK) topic describe gh.events.raw >/dev/null 2>&1 || $(RPK) topic create gh.events.raw -p 3 -r 1
	$(RPK) topic describe gh.events.dlq >/dev/null 2>&1 || $(RPK) topic create gh.events.dlq -p 1 -r 1

download: ## Download DAYS of hourly GH Archive files starting at START
	$(PY) -m ingestion.download_gh_archive --start $(START) --days $(DAYS)

releases: ## Fetch release notes for the 8 target repos from the GitHub API
	$(PY) -m ingestion.fetch_release_docs

ingest: download releases ## Download GH Archive files + release notes

produce: ## Replay one day (STREAM_DATE) of events into Redpanda, ~1% corrupted
	$(PY) -m ingestion.kafka_producer --date $(STREAM_DATE) --rate $(RATE)

consume: ## Validate events from Redpanda -> Bronze Parquet / dead-letter queue
	$(PY) -m ingestion.kafka_consumer_bronze --idle-timeout 30

stream: topics ## Run producer and consumer together
	$(PY) -m ingestion.kafka_consumer_bronze --idle-timeout 30 & \
	$(PY) -m ingestion.kafka_producer --date $(STREAM_DATE) --rate $(RATE); \
	wait

silver: ## Spark: raw + streamed Bronze -> Silver for DAYS days from START
	$(PY) -m spark_jobs.bronze_to_silver --start $(START) --days $(DAYS)

benchmark: ## Spark: before/after join plans, scan and storage numbers -> docs/spark_plans/
	$(PY) -m spark_jobs.benchmark_plans --start $(START) --days $(DAYS)

dbt: ## dbt: seeds, staging, marts, snapshot and all data tests -> data/warehouse.duckdb
	$(DBT) build $(DBT_ARGS)

snapshot-backfill: ## dbt: replay the SCD2 issue snapshot one day at a time (START, DAYS)
	@for d in $$($(DAY_LIST)); do \
		echo "== snapshot as of $$d"; \
		$(DBT) snapshot $(DBT_ARGS) --vars "{as_of_date: '$$d'}" || exit 1; \
	done

vectors: ## Embed new/changed documents into pgvector (needs `make up` and `make dbt`)
	$(PY) -m rag.sync_vectors

vectors-dry-run: ## Show which documents the vector sync would embed, change nothing
	$(PY) -m rag.sync_vectors --dry-run

search: ## Search the index: make search Q="your question" [MODE=all] [ARGS="--repo vllm-project/vllm"]
	$(PY) -m rag.retriever "$(Q)" --mode $(MODE) $(ARGS)

ask: ## Ask the agent: make ask Q="which repo merges PRs fastest?" [ARGS=--json]
	$(PY) -m agent "$(Q)" $(ARGS)

api: ## Run the API on http://localhost:8000 (docs at /docs); needs `make up-serving`
	$(PY) -m uvicorn api.main:app --port 8000

eval-retrieval: ## Phase 7: retrieval ablation (4 modes x 20 labelled questions) -> eval/reports/
	$(PY) -m eval.run_retrieval_ablation

eval-agent: ## Phase 7: all 75 golden questions through the agent (needs LLM_API_KEY) -> eval/reports/
	$(PY) -m eval.run_agent_eval $(ARGS)

eval: eval-retrieval eval-agent ## Phase 7: run both evaluations

fixtures: ## Rebuild the sanitized CI fixture lake from your Silver data (tests/fixtures/data)
	$(PY) tests/fixtures/make_fixtures.py --source $${DATA_DIR:-data}

ci-dbt: ## What CI's dbt job runs: dbt build on a copy of the fixtures + warehouse contract tests
	@tmp=$$(mktemp -d) && cp -r tests/fixtures/data/. $$tmp/ && \
	(cd dbt_project && DATA_DIR=$$tmp ../$(DBT) build --profiles-dir .) && \
	WAREHOUSE_FOR_TESTS=$$tmp/warehouse.duckdb $(PY) -m pytest -q tests/test_warehouse_contract.py

docker-api: ## Build and start the API in Docker (+ Postgres, Phoenix) on http://localhost:8000
	$(COMPOSE) --profile serving --profile api up -d --build --wait

airflow-install: ## Install Airflow into its own venv (.venv-airflow)
	python3 -m venv .venv-airflow
	.venv-airflow/bin/pip install --upgrade pip
	.venv-airflow/bin/pip install "apache-airflow==$(AIRFLOW_VERSION)" \
		--constraint https://raw.githubusercontent.com/apache/airflow/constraints-$(AIRFLOW_VERSION)/constraints-$(AIRFLOW_PY).txt

airflow: ## Start Airflow (UI on http://localhost:8081, login printed on start)
	$(AIRFLOW_ENV) .venv-airflow/bin/airflow standalone

airflow-backfill: ## Airflow: one run per day for DAYS days from START, in date order
	$(AIRFLOW_ENV) .venv-airflow/bin/airflow backfill create --dag-id oss_intel_daily \
		--from-date $(START) --to-date $(BACKFILL_TO) --reprocess-behavior failed $(BACKFILL_ARGS)

airflow-check: ## Check that the DAG imports cleanly in Airflow
	$(AIRFLOW_ENV) .venv-airflow/bin/airflow db migrate >/dev/null
	$(AIRFLOW_ENV) .venv-airflow/bin/airflow dags list-import-errors
	$(AIRFLOW_ENV) .venv-airflow/bin/airflow dags list | grep oss_intel_daily

sqlfluff: ## Lint the dbt SQL
	.venv/bin/sqlfluff lint dbt_project

test: ## Run the test suite
	$(PY) -m pytest -q

lint: ## Lint Python (ruff) and SQL (sqlfluff)
	$(PY) -m ruff check .
	.venv/bin/sqlfluff lint dbt_project

fmt: ## Auto-format with ruff
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .
