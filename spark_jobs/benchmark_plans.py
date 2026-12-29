"""Measure what the Spark optimizations buy us and save the proof to docs/spark_plans/.

Runs on batch Bronze for the given days (run bronze_to_silver first) and records:
  1. Join: sort-merge join with AQE off  vs  broadcast join with AQE on
     (same events x 8-repo dimension, timed end to end with Spark's no-op sink)
  2. Scan: parsing the raw JSON  vs  reading the same events from Parquet
  3. Storage: raw JSON (uncompressed and gzip) vs zstd Parquet for the same events

Outputs: join_sort_merge_plan.txt, join_broadcast_plan.txt, benchmark.json, README.md

Example:
    python -m spark_jobs.benchmark_plans --start 2025-01-06 --days 1
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import platform
import re
import statistics
import time
from collections.abc import Callable
from contextlib import redirect_stdout
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from ingestion.config import (
    BRONZE_BATCH_DIR,
    DATA_DIR,
    RAW_GHARCHIVE_DIR,
    SPARK_PLANS_DIR,
    setup_logging,
)
from spark_jobs.bronze_to_silver import (
    BRONZE_COLUMNS,
    RAW_JSON_SCHEMA,
    day_strings,
    enrich_target_repos,
    load_dim_repos,
)

log = logging.getLogger("benchmark_plans")


def explain_text(df: DataFrame) -> str:
    """The formatted physical plan, with local paths shortened so it can be committed."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        df.explain(mode="formatted")
    text = buffer.getvalue().replace(f"file:{DATA_DIR.resolve()}", "data")
    return text.replace(str(DATA_DIR.resolve()), "data")


def count_shuffles(plan: str) -> int:
    """Shuffle (hash) exchanges in the plan tree; a BroadcastExchange is not a shuffle."""
    tree = plan.split("\n\n", 1)[0]
    return len(re.findall(r"(?<!Broadcast)Exchange \(\d+\)", tree))


def time_action(action: Callable[[], Any], runs: int) -> float:
    """Median wall-clock seconds over `runs` (after one warm-up run)."""
    action()
    timings = []
    for _ in range(runs):
        started = time.perf_counter()
        action()
        timings.append(time.perf_counter() - started)
    return round(statistics.median(timings), 2)


def run_noop(df: DataFrame) -> None:
    """Execute the full plan without writing anything (Spark's built-in no-op sink)."""
    df.write.format("noop").mode("overwrite").save()


def dir_bytes(paths: list[Path], pattern: str) -> int:
    return sum(f.stat().st_size for p in paths for f in p.glob(pattern) if f.is_file())


def benchmark_join(spark: SparkSession, events: DataFrame, runs: int) -> dict[str, Any]:
    dim = load_dim_repos(spark)

    spark.conf.set("spark.sql.adaptive.enabled", "false")
    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")  # forbid broadcasting
    sort_merge = enrich_target_repos(events, dim, use_broadcast=False)
    sort_merge_plan = explain_text(sort_merge)
    sort_merge_s = time_action(lambda: run_noop(sort_merge), runs)

    spark.conf.set("spark.sql.adaptive.enabled", "true")
    spark.conf.unset("spark.sql.autoBroadcastJoinThreshold")
    broadcast = enrich_target_repos(events, dim, use_broadcast=True)
    broadcast_plan = explain_text(broadcast)
    broadcast_s = time_action(lambda: run_noop(broadcast), runs)

    assert "SortMergeJoin" in sort_merge_plan, "expected a sort-merge join in the baseline"
    assert "BroadcastHashJoin" in broadcast_plan, "expected a broadcast hash join"
    SPARK_PLANS_DIR.mkdir(parents=True, exist_ok=True)
    (SPARK_PLANS_DIR / "join_sort_merge_plan.txt").write_text(sort_merge_plan)
    (SPARK_PLANS_DIR / "join_broadcast_plan.txt").write_text(broadcast_plan)
    return {
        "sort_merge_join_aqe_off_s": sort_merge_s,
        "broadcast_join_aqe_on_s": broadcast_s,
        "speedup_x": round(sort_merge_s / broadcast_s, 2),
        "sort_merge_shuffles": count_shuffles(sort_merge_plan),
        "broadcast_shuffles": count_shuffles(broadcast_plan),
    }


def benchmark_scan(
    spark: SparkSession, raw_paths: list[str], bronze: DataFrame, runs: int
) -> dict[str, Any]:
    """Same question (events per repo) answered from raw JSON vs from Parquet."""
    from_json = spark.read.schema(RAW_JSON_SCHEMA).json(raw_paths).groupBy("repo.name").count()
    from_parquet = bronze.groupBy("repo_name").count()
    json_s = time_action(lambda: run_noop(from_json), runs)
    parquet_s = time_action(lambda: run_noop(from_parquet), runs)
    return {
        "scan_raw_json_s": json_s,
        "scan_parquet_s": parquet_s,
        "scan_speedup_x": round(json_s / parquet_s, 2),
    }


def benchmark_storage(spark: SparkSession, days: list[str], raw_paths: list[str]) -> dict[str, Any]:
    raw_dirs = [RAW_GHARCHIVE_DIR / d for d in days]
    bronze_dirs = [BRONZE_BATCH_DIR / f"dt={d}" for d in days]
    gz_bytes = dir_bytes(raw_dirs, "*.json.gz")
    parquet_bytes = dir_bytes(bronze_dirs, "*.parquet")
    # Size of the JSON text once decompressed (+1 byte per line for the newline).
    json_bytes = (
        spark.read.text(raw_paths)
        .select(F.sum(F.octet_length("value") + 1).alias("b"))
        .collect()[0]["b"]
    )
    mb = 1024 * 1024
    return {
        "raw_json_mb": round(json_bytes / mb),
        "raw_json_gzip_mb": round(gz_bytes / mb),
        "bronze_parquet_zstd_mb": round(parquet_bytes / mb),
        "compression_vs_json_x": round(json_bytes / parquet_bytes, 1),
        "compression_vs_gzip_x": round(gz_bytes / parquet_bytes, 2),
    }


def write_report(results: dict[str, Any]) -> None:
    j, s, st = results["join"], results["scan"], results["storage"]
    report = f"""# Spark benchmark ({", ".join(results["days"])})

Generated by `python -m spark_jobs.benchmark_plans` on {results["machine"]}.
{results["rows"]:,} GitHub events, Spark {results["spark_version"]}, \
median of {results["runs"]} runs.

| Measurement | Before | After | Gain |
| --- | ---: | ---: | ---: |
| Join events with the 8-repo table | {j["sort_merge_join_aqe_off_s"]} s (sort-merge, AQE off) \
| {j["broadcast_join_aqe_on_s"]} s (broadcast, AQE on) | {j["speedup_x"]}x faster |
| Count events per repo | {s["scan_raw_json_s"]} s (raw JSON) \
| {s["scan_parquet_s"]} s (Parquet) | {s["scan_speedup_x"]}x faster |
| Storage | {st["raw_json_mb"]:,} MB JSON ({st["raw_json_gzip_mb"]:,} MB gzip) \
| {st["bronze_parquet_zstd_mb"]:,} MB Parquet (zstd) \
| {st["compression_vs_json_x"]}x smaller than JSON |

Shuffle exchanges in the join plan: {j["sort_merge_shuffles"]} with sort-merge, \
{j["broadcast_shuffles"]} with broadcast.
Full plans: [`join_sort_merge_plan.txt`](join_sort_merge_plan.txt), \
[`join_broadcast_plan.txt`](join_broadcast_plan.txt).
"""
    (SPARK_PLANS_DIR / "README.md").write_text(report)
    (SPARK_PLANS_DIR / "benchmark.json").write_text(json.dumps(results, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument("--days", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args(argv)

    setup_logging()
    from spark_jobs.session import build_spark

    days = day_strings(args.start, args.days)
    raw_paths = [str(RAW_GHARCHIVE_DIR / d / "*.json.gz") for d in days]
    spark = build_spark("benchmark_plans")
    try:
        events = (
            spark.read.parquet(str(BRONZE_BATCH_DIR))
            .where(F.col("dt").isin(days) & F.col("reject_reason").isNull())
            .select(*BRONZE_COLUMNS)
        )
        rows = events.count()
        if rows == 0:
            raise SystemExit("No batch Bronze rows. Run `make silver` for these days first.")
        log.info("benchmarking on %d events", rows)
        results = {
            "days": days,
            "rows": rows,
            "runs": args.runs,
            "spark_version": spark.version,
            "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores",
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "join": benchmark_join(spark, events, args.runs),
            "scan": benchmark_scan(spark, raw_paths, events, args.runs),
            "storage": benchmark_storage(spark, days, raw_paths),
        }
        write_report(results)
        log.info("results: %s", json.dumps({k: results[k] for k in ("join", "scan", "storage")}))
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
