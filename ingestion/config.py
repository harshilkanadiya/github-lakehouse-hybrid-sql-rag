"""Shared paths, topic names and settings for the ingestion scripts."""

from __future__ import annotations

import csv
import logging
import os
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Load KEY=VALUE lines from .env without overriding real environment variables."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv()

# --- Local data lake layout (gitignored) ---
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
RAW_GHARCHIVE_DIR = DATA_DIR / "raw" / "gharchive"
RAW_RELEASES_DIR = DATA_DIR / "raw" / "release_notes"
BRONZE_EVENTS_DIR = DATA_DIR / "bronze" / "events"  # landed by the Kafka consumer
BRONZE_BATCH_DIR = DATA_DIR / "bronze" / "gharchive_batch"  # landed by Spark from raw files
DLQ_AUDIT_DIR = DATA_DIR / "bronze" / "dlq_audit"
SILVER_EVENTS_DIR = DATA_DIR / "silver" / "events"
SILVER_SUMMARY_DIR = DATA_DIR / "silver" / "github_daily_summary"
SILVER_METRICS_DIR = DATA_DIR / "silver" / "_metrics"  # "_" prefix: Spark/DuckDB readers skip it
SPARK_PLANS_DIR = PROJECT_ROOT / "docs" / "spark_plans"

# --- Kafka / Redpanda ---
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:19092")
RAW_TOPIC = "gh.events.raw"
DLQ_TOPIC = "gh.events.dlq"

# --- GitHub API ---
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN") or None

SEED_REPOS_CSV = PROJECT_ROOT / "dbt_project" / "seeds" / "dim_target_repos.csv"


@lru_cache(maxsize=1)
def target_repos() -> tuple[str, ...]:
    """The 8 target repos, read from the dbt seed so there is one source of truth."""
    with SEED_REPOS_CSV.open(newline="", encoding="utf-8") as f:
        return tuple(row["repo_name"] for row in csv.DictReader(f))


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request is too noisy
