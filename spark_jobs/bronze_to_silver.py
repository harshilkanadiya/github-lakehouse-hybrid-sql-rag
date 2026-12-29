"""PySpark Bronze -> Silver: validate, de-duplicate, enrich and partition GitHub events.

Two stages, both idempotent (re-running a day replaces only that day's partitions):

1. Land raw batch  data/raw/gharchive/<day>/*.json.gz
                   -> data/bronze/gharchive_batch/dt=<day>/  (Parquet, one pass over the JSON;
                      rows failing the event contract keep a `reject_reason`, like the stream DLQ)
2. Build Silver    batch Bronze + streamed Bronze (data/bronze/events)
                   -> de-duplicate on event_id (latest ingested_at wins)
                   -> data/silver/github_daily_summary/event_date=<day>/   (ALL repos, macro table)
                   -> broadcast join with the 8 target repos
                   -> data/silver/events/event_date=<day>/event_type=<type>/

Example:
    python -m spark_jobs.bronze_to_silver --start 2025-01-06 --days 3
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from ingestion.config import (
    BRONZE_BATCH_DIR,
    BRONZE_EVENTS_DIR,
    RAW_GHARCHIVE_DIR,
    SEED_REPOS_CSV,
    SILVER_EVENTS_DIR,
    SILVER_METRICS_DIR,
    SILVER_SUMMARY_DIR,
    setup_logging,
)

log = logging.getLogger("bronze_to_silver")

# Only the fields we need. `payload` is declared as a string, so Spark keeps the raw JSON
# text of that object instead of inferring a huge, ever-changing nested schema.
RAW_JSON_SCHEMA = T.StructType(
    [
        T.StructField("id", T.StringType()),
        T.StructField("type", T.StringType()),
        T.StructField(
            "actor",
            T.StructType(
                [T.StructField("id", T.LongType()), T.StructField("login", T.StringType())]
            ),
        ),
        T.StructField(
            "repo",
            T.StructType(
                [T.StructField("id", T.LongType()), T.StructField("name", T.StringType())]
            ),
        ),
        T.StructField(
            "org",
            T.StructType(
                [T.StructField("id", T.LongType()), T.StructField("login", T.StringType())]
            ),
        ),
        T.StructField("payload", T.StringType()),
        T.StructField("public", T.BooleanType()),
        T.StructField("created_at", T.StringType()),
        T.StructField("_corrupt_record", T.StringType()),
    ]
)

# Columns shared by both Bronze sources (stream and batch).
BRONZE_COLUMNS = [
    "event_id",
    "event_type",
    "actor_id",
    "actor_login",
    "repo_id",
    "repo_name",
    "org_login",
    "is_public",
    "created_at",
    "payload_json",
    "ingested_at",
]

SILVER_COLUMNS = [
    "event_id",
    "event_type",
    "event_date",
    "created_at",
    "repo_id",
    "repo_name",
    "repo_org",
    "repo_category",
    "primary_language",
    "actor_id",
    "actor_login",
    "org_login",
    "is_public",
    "payload_action",
    "item_number",
    "payload_json",
    "source",
    "ingested_at",
]


# ---------------------------------------------------------------- reading


def day_strings(start: date, days: int) -> list[str]:
    return [(start + timedelta(days=i)).isoformat() for i in range(days)]


def reject_reason() -> Column:
    """Same contract as ingestion.schemas.RawGitHubEvent, expressed as Spark columns."""
    return (
        F.when(F.col("_corrupt_record").isNotNull(), F.lit("invalid_json"))
        .when(~F.coalesce(F.col("event_id").rlike(r"^\d+$"), F.lit(False)), "schema_violation: id")
        .when(
            ~F.coalesce(F.col("event_type").rlike(r"^[A-Za-z]+Event$"), F.lit(False)),
            "schema_violation: type",
        )
        .when(F.col("created_at").isNull(), "schema_violation: created_at")
        .when(
            ~F.coalesce(F.col("repo_name").rlike(r"^[^/\s]+/[^/\s]+$"), F.lit(False)),
            "schema_violation: repo.name",
        )
        .when(F.col("actor_id").isNull(), "schema_violation: actor")
        .when(F.col("payload_json").isNull(), "schema_violation: payload")
    )


def read_raw_events(spark: SparkSession, paths: list[str]) -> DataFrame:
    """Parse raw GH Archive JSON lines into Bronze columns plus `dt` and `reject_reason`."""
    raw = (
        spark.read.schema(RAW_JSON_SCHEMA)
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", "_corrupt_record")
        .json(paths)
    )
    created = F.col("created_at")
    parsed = raw.select(
        F.col("id").alias("event_id"),
        F.col("type").alias("event_type"),
        F.col("actor.id").alias("actor_id"),
        F.col("actor.login").alias("actor_login"),
        F.col("repo.id").alias("repo_id"),
        F.col("repo.name").alias("repo_name"),
        F.col("org.login").alias("org_login"),
        F.coalesce(F.col("public"), F.lit(True)).alias("is_public"),
        # Require an explicit UTC offset ("Z" or "+00:00"), as the Pydantic contract does.
        F.when(created.rlike(r"(Z|[+-]\d{2}:?\d{2})$"), F.try_to_timestamp(created)).alias(
            "created_at"
        ),
        F.col("payload").alias("payload_json"),
        F.col("_metadata.file_modification_time").alias("ingested_at"),
        # Partition by the file's date, so even rejected rows land in a day partition.
        F.regexp_extract(
            F.col("_metadata.file_path"), r"(\d{4}-\d{2}-\d{2})-\d{1,2}\.json\.gz$", 1
        ).alias("dt"),
        F.col("_corrupt_record"),
    )
    return parsed.withColumn("reject_reason", reject_reason()).drop("_corrupt_record")


def load_dim_repos(spark: SparkSession, path: Path = SEED_REPOS_CSV) -> DataFrame:
    return (
        spark.read.option("header", True)
        .csv(str(path))
        .select(
            "repo_name",
            F.col("org").alias("repo_org"),
            F.col("category").alias("repo_category"),
            "primary_language",
        )
    )


# ---------------------------------------------------------------- transforms


def dedupe_latest(events: DataFrame) -> DataFrame:
    """Keep one row per event_id: the most recently ingested copy.

    Kafka is at-least-once and the same day can arrive via batch AND stream, so duplicates
    are expected. Ties on ingested_at prefer the stream copy, then a stable order.
    """
    window = Window.partitionBy("event_id").orderBy(
        F.col("ingested_at").desc(), F.col("source").desc()
    )
    return events.withColumn("_rn", F.row_number().over(window)).where("_rn = 1").drop("_rn")


def daily_summary(events: DataFrame) -> DataFrame:
    """All-of-GitHub macro table: activity per day and event type."""
    return events.groupBy("event_date", "event_type").agg(
        F.count("*").alias("event_count"),
        F.approx_count_distinct("actor_id").alias("approx_active_actors"),
        F.approx_count_distinct("repo_id").alias("approx_active_repos"),
    )


def enrich_target_repos(
    events: DataFrame, dim_repos: DataFrame, use_broadcast: bool = True
) -> DataFrame:
    """Inner join = keep only the 8 target repos AND attach their metadata in one step.

    The dimension has 8 rows, so broadcasting it sends a copy to every executor and the
    millions of event rows never need to be shuffled across the network.
    """
    dim = F.broadcast(dim_repos) if use_broadcast else dim_repos
    return events.join(dim, on="repo_name", how="inner")


def add_payload_columns(events: DataFrame) -> DataFrame:
    """Pull the two most-used payload fields out of the JSON text."""
    number = F.coalesce(
        F.get_json_object("payload_json", "$.issue.number"),
        F.get_json_object("payload_json", "$.pull_request.number"),
        F.get_json_object("payload_json", "$.number"),
    )
    return events.withColumns(
        {
            "payload_action": F.get_json_object("payload_json", "$.action"),
            "item_number": number.try_cast("int"),
        }
    )


# ---------------------------------------------------------------- stages


def land_batch_bronze(
    spark: SparkSession,
    days: list[str],
    raw_dir: Path = RAW_GHARCHIVE_DIR,
    out_dir: Path = BRONZE_BATCH_DIR,
    force: bool = False,
) -> dict[str, Any]:
    """Stage 1: raw JSON -> Bronze Parquet, only for days not landed yet (unless force)."""
    todo, missing = [], []
    for day in days:
        if not any((raw_dir / day).glob("*.json.gz")):
            missing.append(day)
        elif force or not (out_dir / f"dt={day}").exists():
            todo.append(day)
    if missing:
        log.warning("no raw files for %s (run `make download` first)", ", ".join(missing))
    if not todo:
        log.info("batch bronze already landed for all requested days")
        return {"landed_days": [], "raw_rows": 0, "rejected_rows": 0}

    started = time.monotonic()
    paths = [str(raw_dir / day / "*.json.gz") for day in todo]
    read_raw_events(spark, paths).write.mode("overwrite").partitionBy("dt").parquet(str(out_dir))

    counts = (
        spark.read.parquet(str(out_dir))
        .where(F.col("dt").isin(todo))
        .groupBy(F.col("reject_reason").isNull().alias("valid"))
        .count()
        .collect()
    )
    by_validity = {row["valid"]: row["count"] for row in counts}
    raw_rows = sum(by_validity.values())
    seconds = time.monotonic() - started
    log.info(
        "landed %s: %d rows (%d rejected) in %.0fs (%.0f rows/s)",
        todo,
        raw_rows,
        by_validity.get(False, 0),
        seconds,
        raw_rows / max(seconds, 1e-9),
    )
    return {
        "landed_days": todo,
        "raw_rows": raw_rows,
        "rejected_rows": by_validity.get(False, 0),
        "land_seconds": round(seconds, 1),
    }


def read_bronze(
    spark: SparkSession, days: list[str], batch_dir: Path, stream_dir: Path
) -> DataFrame:
    """Union of valid batch Bronze and streamed Bronze rows for the requested days."""
    parts = []
    if batch_dir.exists():
        parts.append(
            spark.read.parquet(str(batch_dir))
            .where(F.col("dt").isin(days) & F.col("reject_reason").isNull())
            .select(*BRONZE_COLUMNS)
            .withColumn("source", F.lit("gharchive_batch"))
        )
    if stream_dir.exists():
        parts.append(
            spark.read.parquet(str(stream_dir))
            .where(F.col("dt").isin(days))
            .select(*BRONZE_COLUMNS)
            .withColumn("source", F.lit("kafka_stream"))
        )
    if not parts:
        raise FileNotFoundError(f"no Bronze data in {batch_dir} or {stream_dir}")
    events = parts[0]
    for part in parts[1:]:
        events = events.unionByName(part)
    return events


SUMMARY_COLUMNS = [
    "event_id",
    "event_type",
    "actor_id",
    "repo_id",
    "created_at",
    "ingested_at",
    "source",
]


def build_silver(
    spark: SparkSession,
    days: list[str],
    batch_dir: Path = BRONZE_BATCH_DIR,
    stream_dir: Path = BRONZE_EVENTS_DIR,
    events_out: Path = SILVER_EVENTS_DIR,
    summary_out: Path = SILVER_SUMMARY_DIR,
    dim_csv: Path = SEED_REPOS_CSV,
) -> dict[str, Any]:
    """Stage 2: Bronze -> de-duplicated Silver events (8 repos) + all-repos daily summary.

    Nothing is cached. Each output reads only what it needs from Parquet:
    - the summary de-duplicates millions of rows using 7 narrow columns (no payload text);
    - the target events are filtered by the broadcast join FIRST, so the de-duplication
      shuffle only moves a few thousand rows. (A duplicate always has the same repo, so
      filtering before de-duplicating gives the same result.)
    """
    started = time.monotonic()
    events = read_bronze(spark, days, batch_dir, stream_dir)
    input_rows = events.count()  # answered from Parquet metadata, cheap
    in_range = F.col("event_date").isin([date.fromisoformat(d) for d in days])

    summary = daily_summary(
        dedupe_latest(events.select(*SUMMARY_COLUMNS))
        .withColumn("event_date", F.to_date("created_at"))
        .where(in_range)
    )
    summary.coalesce(1).write.mode("overwrite").partitionBy("event_date").parquet(str(summary_out))

    targets = (
        dedupe_latest(enrich_target_repos(events, load_dim_repos(spark, dim_csv)))
        .withColumn("event_date", F.to_date("created_at"))
        .where(in_range)
    )
    silver = add_payload_columns(targets).select(*SILVER_COLUMNS).repartition("event_date")
    silver.write.mode("overwrite").partitionBy("event_date", "event_type").parquet(str(events_out))

    # Read the results back (cheap) to report what was written.
    written_summary = spark.read.parquet(str(summary_out)).where(F.col("event_date").isin(days))
    deduped_rows = written_summary.agg(F.sum("event_count")).collect()[0][0] or 0
    target_rows = spark.read.parquet(str(events_out)).where(F.col("event_date").isin(days)).count()

    seconds = time.monotonic() - started
    metrics = {
        "bronze_input_rows": input_rows,
        "rows_after_dedup": deduped_rows,
        "duplicates_removed": input_rows - deduped_rows,
        "silver_target_rows": target_rows,
        "silver_seconds": round(seconds, 1),
        "rows_per_second": round(input_rows / max(seconds, 1e-9)),
    }
    log.info("silver: %s", metrics)
    return metrics


def write_metrics(metrics: dict[str, Any], out_dir: Path = SILVER_METRICS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"run-{datetime.now(UTC):%Y%m%dT%H%M%S}.json"
    path.write_text(json.dumps(metrics, indent=2, default=str))
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument("--days", type=int, default=1)
    parser.add_argument(
        "--force-land", action="store_true", help="re-land raw days already in Bronze"
    )
    args = parser.parse_args(argv)

    setup_logging()
    from spark_jobs.session import build_spark

    days = day_strings(args.start, args.days)
    spark = build_spark("bronze_to_silver")
    try:
        metrics: dict[str, Any] = {"days": days}
        metrics |= land_batch_bronze(spark, days, force=args.force_land)
        metrics |= build_silver(spark, days)
        log.info("metrics written to %s", write_metrics(metrics))
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
