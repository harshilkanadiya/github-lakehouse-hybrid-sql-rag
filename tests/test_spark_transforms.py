"""Spark Bronze -> Silver logic on tiny, hand-made data (needs Java 17+)."""

from __future__ import annotations

import gzip
import io
import json
import shutil
from contextlib import redirect_stdout
from datetime import date, datetime

import pytest

pyspark = pytest.importorskip("pyspark")
if shutil.which("java") is None:
    pytest.skip("Java is not installed; Spark tests need Java 17+", allow_module_level=True)

from pyspark.sql import functions as F  # noqa: E402

from spark_jobs.bronze_to_silver import (  # noqa: E402
    BRONZE_COLUMNS,
    add_payload_columns,
    build_silver,
    daily_summary,
    dedupe_latest,
    enrich_target_repos,
    land_batch_bronze,
    load_dim_repos,
    read_raw_events,
)


@pytest.fixture(scope="module")
def spark():
    from spark_jobs.session import build_spark

    session = build_spark("tests", shuffle_partitions=2)
    yield session
    session.stop()


def _event(
    event_id: str,
    repo: str = "fastapi/fastapi",
    created: str = "2025-01-06T10:00:00Z",
    etype: str = "IssuesEvent",
    payload: dict | None = None,
) -> dict:
    return {
        "id": event_id,
        "type": etype,
        "actor": {"id": 1, "login": "octocat"},
        "repo": {"id": 42, "name": repo},
        "payload": payload if payload is not None else {"action": "opened", "issue": {"number": 7}},
        "public": True,
        "created_at": created,
    }


def _write_raw_hour(tmp_path, day: str, hour: int, lines: list[str]):
    folder = tmp_path / "raw" / day
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / f"{day}-{hour}.json.gz", "wt") as f:
        f.write("\n".join(lines) + "\n")
    return tmp_path / "raw"


def _bronze_df(spark, rows: list[tuple]):
    """rows: (event_id, repo_name, created_at ISO, ingested_at ISO, source)."""
    data = [
        {
            "event_id": eid,
            "event_type": "IssuesEvent",
            "actor_id": 1,
            "actor_login": "octocat",
            "repo_id": 42,
            "repo_name": repo,
            "org_login": None,
            "is_public": True,
            "created_at": datetime.fromisoformat(created),
            "payload_json": json.dumps({"action": "opened", "issue": {"number": 7}}),
            "ingested_at": datetime.fromisoformat(ingested),
            "source": source,
        }
        for eid, repo, created, ingested, source in rows
    ]
    schema = (
        "event_id string, event_type string, actor_id long, actor_login string, repo_id long, "
        "repo_name string, org_login string, is_public boolean, created_at timestamp, "
        "payload_json string, ingested_at timestamp, source string"
    )
    return spark.createDataFrame(data, schema)


def test_raw_json_parsing_keeps_payload_as_text_and_flags_bad_rows(spark, tmp_path):
    good = _event("1", payload={"action": "closed", "issue": {"number": 9, "labels": [1, 2]}})
    lines = [
        json.dumps(good),
        json.dumps(_event("2"))[:40],  # truncated JSON
        json.dumps({k: v for k, v in _event("3").items() if k != "id"}),  # missing id
        json.dumps(_event("4", created="not-a-date")),
        json.dumps(_event("5", created="2025-01-06T10:00:00")),  # no timezone
        json.dumps(_event("6", repo="no-slash")),
        json.dumps(_event("7", etype="Nope")),
    ]
    raw_dir = _write_raw_hour(tmp_path, "2025-01-06", 3, lines)
    result = read_raw_events(spark, [str(raw_dir / "2025-01-06" / "*.json.gz")]).collect()
    rows = {r["event_id"]: r for r in result if r["event_id"]}
    reasons = sorted(r["reject_reason"] or "valid" for r in result)

    assert reasons == sorted(
        [
            "valid",
            "invalid_json",
            "schema_violation: id",
            "schema_violation: created_at",
            "schema_violation: created_at",
            "schema_violation: repo.name",
            "schema_violation: type",
        ]
    )
    assert rows["1"]["reject_reason"] is None
    assert json.loads(rows["1"]["payload_json"]) == good["payload"]
    assert rows["1"]["created_at"] == datetime(2025, 1, 6, 10, 0)  # session time zone is UTC
    assert rows["1"]["dt"] == "2025-01-06"
    assert rows["4"]["reject_reason"] == "schema_violation: created_at"
    assert rows["5"]["reject_reason"] == "schema_violation: created_at"
    assert rows["6"]["reject_reason"] == "schema_violation: repo.name"
    assert rows["7"]["reject_reason"] == "schema_violation: type"


def test_dedupe_keeps_latest_ingested_copy(spark):
    events = _bronze_df(
        spark,
        [
            (
                "1",
                "fastapi/fastapi",
                "2025-01-06T10:00:00",
                "2025-01-06T11:00:00",
                "gharchive_batch",
            ),
            ("1", "fastapi/fastapi", "2025-01-06T10:00:00", "2025-01-06T12:00:00", "kafka_stream"),
            ("1", "fastapi/fastapi", "2025-01-06T10:00:00", "2025-01-06T09:00:00", "kafka_stream"),
            ("2", "duckdb/duckdb", "2025-01-06T10:00:00", "2025-01-06T11:00:00", "gharchive_batch"),
        ],
    )
    result = {r["event_id"]: r for r in dedupe_latest(events).collect()}
    assert len(result) == 2
    assert result["1"]["ingested_at"] == datetime(2025, 1, 6, 12, 0)


def test_dedupe_tie_prefers_stream_copy(spark):
    events = _bronze_df(
        spark,
        [
            (
                "1",
                "fastapi/fastapi",
                "2025-01-06T10:00:00",
                "2025-01-06T11:00:00",
                "gharchive_batch",
            ),
            ("1", "fastapi/fastapi", "2025-01-06T10:00:00", "2025-01-06T11:00:00", "kafka_stream"),
        ],
    )
    assert dedupe_latest(events).collect()[0]["source"] == "kafka_stream"


def test_broadcast_join_filters_enriches_and_avoids_shuffle(spark):
    events = _bronze_df(
        spark,
        [
            (
                "1",
                "fastapi/fastapi",
                "2025-01-06T10:00:00",
                "2025-01-06T11:00:00",
                "gharchive_batch",
            ),
            ("2", "someone/else", "2025-01-06T10:00:00", "2025-01-06T11:00:00", "gharchive_batch"),
        ],
    )
    joined = enrich_target_repos(events, load_dim_repos(spark), use_broadcast=True)
    rows = joined.collect()
    assert [r["repo_name"] for r in rows] == ["fastapi/fastapi"]
    assert rows[0]["repo_category"] == "infrastructure"

    plan = io.StringIO()
    with redirect_stdout(plan):
        joined.explain()
    assert "BroadcastHashJoin" in plan.getvalue()


def test_payload_columns(spark):
    df = spark.createDataFrame(
        [
            (json.dumps({"action": "opened", "issue": {"number": 7}}),),
            (json.dumps({"action": "closed", "pull_request": {"number": 8}, "number": 8}),),
            (json.dumps({"ref": "main"}),),
        ],
        "payload_json string",
    )
    rows = add_payload_columns(df).collect()
    assert [(r["payload_action"], r["item_number"]) for r in rows] == [
        ("opened", 7),
        ("closed", 8),
        (None, None),
    ]


def test_daily_summary_counts(spark):
    events = _bronze_df(
        spark,
        [
            ("1", "a/a", "2025-01-06T10:00:00", "2025-01-06T11:00:00", "gharchive_batch"),
            ("2", "b/b", "2025-01-06T12:00:00", "2025-01-06T13:00:00", "gharchive_batch"),
            ("3", "b/b", "2025-01-07T01:00:00", "2025-01-07T02:00:00", "gharchive_batch"),
        ],
    ).withColumn("event_date", F.to_date("created_at"))
    rows = {r["event_date"]: r["event_count"] for r in daily_summary(events).collect()}
    assert rows == {date(2025, 1, 6): 2, date(2025, 1, 7): 1}


def test_end_to_end_rerun_replaces_only_its_own_day(spark, tmp_path):
    """Land two raw days, build Silver, then re-run day 2: day 1 must stay untouched."""
    for day in ("2025-01-06", "2025-01-07"):
        lines = [
            json.dumps(_event(f"{day[-1]}{i}", created=f"{day}T0{i}:00:00Z")) for i in range(3)
        ]
        lines.append(json.dumps(_event(f"{day[-1]}0", created=f"{day}T00:00:00Z")))  # duplicate
        lines.append(
            json.dumps(_event(f"{day[-1]}9", repo="other/repo", created=f"{day}T05:00:00Z"))
        )
        raw_dir = _write_raw_hour(tmp_path, day, 0, lines)

    paths = {
        "batch_dir": tmp_path / "bronze_batch",
        "stream_dir": tmp_path / "bronze_stream",  # does not exist: batch only
        "events_out": tmp_path / "silver_events",
        "summary_out": tmp_path / "silver_summary",
    }
    days = ["2025-01-06", "2025-01-07"]
    landed = land_batch_bronze(spark, days, raw_dir=raw_dir, out_dir=paths["batch_dir"])
    assert landed["raw_rows"] == 10 and landed["rejected_rows"] == 0

    metrics = build_silver(spark, days, **paths)
    assert metrics["duplicates_removed"] == 2
    assert metrics["silver_target_rows"] == 6  # 3 per day, other/repo filtered out

    day1_files = sorted(
        p.name for p in (paths["events_out"] / "event_date=2025-01-06").rglob("*.parquet")
    )
    assert (
        land_batch_bronze(spark, days, raw_dir=raw_dir, out_dir=paths["batch_dir"])["landed_days"]
        == []
    ), "already-landed days are skipped"

    build_silver(spark, ["2025-01-07"], **paths)
    after = sorted(
        p.name for p in (paths["events_out"] / "event_date=2025-01-06").rglob("*.parquet")
    )
    assert after == day1_files, "dynamic overwrite must not touch other days"

    silver = spark.read.parquet(str(paths["events_out"]))
    assert silver.count() == 6
    assert set(silver.columns) >= {"event_id", "repo_category", "payload_action", "item_number"}
    assert set(BRONZE_COLUMNS) <= set(silver.columns)


def test_count_shuffles_ignores_broadcast_exchange():
    from spark_jobs.benchmark_plans import count_shuffles

    sort_merge = "* SortMergeJoin\n:- Exchange (5)\n+- Exchange (10)\n\n\n(5) Exchange\n"
    broadcast = "BroadcastHashJoin\n+- BroadcastExchange (7)\n\n\n(7) BroadcastExchange\n"
    assert count_shuffles(sort_merge) == 2
    assert count_shuffles(broadcast) == 0
