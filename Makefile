# One-command shortcuts. Run `make help` to list them.
# Override any variable on the command line, e.g. `make download START=2025-03-01 DAYS=3`.

PY          ?= .venv/bin/python
START       ?= 2025-01-06
# GH Archive is ~140 MB per hour: 3 days ~ 10 GB on disk, 14 days ~ 45 GB
DAYS        ?= 3
STREAM_DATE ?= $(START)
RATE        ?= 5000
COMPOSE     := docker compose
RPK         := $(COMPOSE) exec -T redpanda rpk
DBT         := .venv/bin/dbt
DBT_ARGS    := --project-dir dbt_project --profiles-dir dbt_project
DAY_LIST    := $(PY) -c "import datetime as t; s = t.date.fromisoformat('$(START)'); print(*(s + t.timedelta(i) for i in range($(DAYS))))"

.DEFAULT_GOAL := help
.PHONY: help install up down topics download releases ingest produce consume stream silver benchmark dbt snapshot-backfill sqlfluff test lint fmt

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv and install the project with dev tools
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -e ".[dev]"

up: ## Start Redpanda, Redpanda Console and Postgres
	$(COMPOSE) --profile pipeline up -d --wait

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
