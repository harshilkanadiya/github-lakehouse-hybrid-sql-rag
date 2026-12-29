"""One place to build the SparkSession, so every job gets the same tuned settings."""

from __future__ import annotations

import os
import sys

from pyspark.sql import SparkSession


def build_spark(app_name: str, shuffle_partitions: int = 64) -> SparkSession:
    """Local multi-core Spark with AQE, dynamic partition overwrite and zstd Parquet.

    Driver memory can be raised with SPARK_DRIVER_MEMORY (default 6g, fine on a 16 GB laptop).
    """
    # Workers must use the same Python as the driver (avoids PYTHON_VERSION_MISMATCH when the
    # system `python3` differs from the virtualenv's).
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName(app_name)
        .master(os.getenv("SPARK_MASTER", "local[*]"))
        .config("spark.driver.memory", os.getenv("SPARK_DRIVER_MEMORY", "6g"))
        .config("spark.sql.session.timeZone", "UTC")
        # Adaptive Query Execution: re-plans joins/shuffles at runtime using real sizes
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        # Re-running a day only replaces that day's partitions (idempotent backfills)
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .config("spark.sql.parquet.compression.codec", "zstd")
        # Read partition values (dt=2025-01-06) back as plain strings, never guessed types
        .config("spark.sql.sources.partitionColumnTypeInference.enabled", "false")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark
