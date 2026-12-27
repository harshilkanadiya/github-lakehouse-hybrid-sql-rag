"""The dead-letter contract: valid events reach Bronze, every bad record is caught with a reason."""

import gzip
import json
import random
from collections import Counter
from datetime import UTC, datetime

import pyarrow.parquet as pq
import pytest

from ingestion.bronze import (
    BRONZE_SCHEMA,
    DLQ_SCHEMA,
    ParquetBatchWriter,
    parse_and_validate,
    to_bronze_row,
    to_dlq_message,
    to_dlq_record,
)
from ingestion.kafka_producer import CORRUPTION_KINDS, corrupt, hour_files_for, iter_lines

NOW = datetime(2025, 1, 6, 16, 0, tzinfo=UTC)


def test_valid_event_passes(valid_line):
    event, error = parse_and_validate(valid_line)
    assert error is None
    assert event.id == "45123456789"
    assert event.created_at == datetime(2025, 1, 6, 15, 4, 5, tzinfo=UTC)


def test_org_is_optional(valid_event):
    del valid_event["org"]
    event, error = parse_and_validate(json.dumps(valid_event).encode())
    assert error is None and event.org is None


@pytest.mark.parametrize(
    ("mutate", "expected_reason"),
    [
        (lambda e: e.pop("id"), "schema_violation: id"),
        (lambda e: e.update(id=""), "schema_violation: id"),
        (lambda e: e.update(id=123), "schema_violation: id"),
        (lambda e: e.update(created_at="not-a-date"), "schema_violation: created_at"),
        (lambda e: e.update(created_at="2025-13-45T99:99:99Z"), "schema_violation: created_at"),
        (lambda e: e.update(created_at="2025-01-06T15:04:05"), "schema_violation: created_at"),
        (lambda e: e.update(type="NotAnEventType"), "schema_violation: type"),
        (lambda e: e["repo"].update(name="no-slash"), "schema_violation: repo.name"),
        (lambda e: e.pop("actor"), "schema_violation: actor"),
        (lambda e: e.update(payload="oops"), "schema_violation: payload"),
    ],
)
def test_schema_violations_are_rejected(valid_event, mutate, expected_reason):
    mutate(valid_event)
    event, error = parse_and_validate(json.dumps(valid_event).encode())
    assert event is None
    assert error.startswith(expected_reason)


@pytest.mark.parametrize("raw", [b"", None, b"{not json", b'{"id": "1"', b"[1, 2, 3]", b"\xff\xfe"])
def test_broken_bytes_are_rejected(raw):
    event, error = parse_and_validate(raw)
    assert event is None
    assert error.split(":")[0] in {"empty_message", "invalid_json"}


@pytest.mark.parametrize("seed", range(30))
def test_every_injected_corruption_is_caught(valid_line, seed):
    broken, kind = corrupt(valid_line, random.Random(seed))
    assert kind in CORRUPTION_KINDS
    event, error = parse_and_validate(broken)
    assert event is None, f"{kind} slipped through"
    assert error


def test_corruption_covers_all_kinds(valid_line):
    rng = random.Random(0)
    kinds = Counter(corrupt(valid_line, rng)[1] for _ in range(300))
    assert set(kinds) == set(CORRUPTION_KINDS)


def test_dlq_message_shape():
    record = to_dlq_record(b"{bad", "invalid_json: x", NOW, 2, 99)
    message = json.loads(to_dlq_message(record))
    assert message == {
        "raw_payload": "{bad",
        "error_reason": "invalid_json: x",
        "failed_at": "2025-01-06T16:00:00+00:00",
    }


def test_bronze_writer_partitions_by_event_date(tmp_path, valid_event):
    writer = ParquetBatchWriter(tmp_path, BRONZE_SCHEMA, partition_column="created_at")
    for day, hour in [(6, 1), (6, 23), (7, 0)]:
        valid_event["created_at"] = f"2025-01-{day:02d}T{hour:02d}:00:00Z"
        event, _ = parse_and_validate(json.dumps(valid_event).encode())
        writer.add(to_bronze_row(event, NOW, kafka_partition=0, kafka_offset=hour))

    assert writer.flush() == 3
    assert len(writer) == 0 and writer.flush() == 0
    assert sorted(p.parent.name for p in writer.files_written) == ["dt=2025-01-06", "dt=2025-01-07"]
    assert not list(tmp_path.rglob(".*.tmp")), "temp files must be renamed"

    table = pq.read_table(tmp_path / "dt=2025-01-06")
    assert table.num_rows == 2
    assert table.schema.field("created_at").type == BRONZE_SCHEMA.field("created_at").type
    row = table.to_pylist()[0]
    assert row["repo_name"] == "fastapi/fastapi"
    assert json.loads(row["payload_json"])["action"] == "opened"


def test_dlq_audit_writer(tmp_path):
    writer = ParquetBatchWriter(tmp_path, DLQ_SCHEMA, partition_column="failed_at")
    writer.add(to_dlq_record(b"\xff", "invalid_json: bad bytes", NOW))
    assert writer.flush() == 1
    rows = pq.read_table(tmp_path).to_pylist()
    assert rows[0]["error_reason"] == "invalid_json: bad bytes"
    assert rows[0]["raw_payload"] == "\ufffd"


def test_producer_reads_hour_files_in_order(tmp_path, valid_event):
    folder = tmp_path / "2025-01-06"
    folder.mkdir()
    for hour in range(24):
        valid_event["id"] = str(hour)
        with gzip.open(folder / f"2025-01-06-{hour}.json.gz", "wb") as f:
            f.write(json.dumps(valid_event).encode() + b"\n\n")

    files = hour_files_for(datetime(2025, 1, 6).date(), raw_dir=tmp_path)
    ids = [json.loads(line)["id"] for line in iter_lines(files)]
    assert ids == [str(h) for h in range(24)]


def test_producer_reports_missing_hours(tmp_path):
    with pytest.raises(FileNotFoundError, match="24 hour file"):
        hour_files_for(datetime(2025, 1, 6).date(), raw_dir=tmp_path)
