"""Pure (Kafka-free) logic for the Bronze layer: validate, shape rows, write Parquet.

Kept separate from the consumer so it can be unit-tested without a broker.
"""

from __future__ import annotations

import json
import os
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ValidationError

from ingestion.schemas import RawGitHubEvent

BRONZE_SCHEMA = pa.schema(
    [
        ("event_id", pa.string()),
        ("event_type", pa.string()),
        ("actor_id", pa.int64()),
        ("actor_login", pa.string()),
        ("repo_id", pa.int64()),
        ("repo_name", pa.string()),
        ("org_login", pa.string()),
        ("is_public", pa.bool_()),
        ("created_at", pa.timestamp("us", tz="UTC")),
        ("payload_json", pa.string()),  # parsed per event type later, in Spark
        ("ingested_at", pa.timestamp("us", tz="UTC")),
        ("kafka_partition", pa.int32()),
        ("kafka_offset", pa.int64()),
    ]
)

DLQ_SCHEMA = pa.schema(
    [
        ("raw_payload", pa.string()),
        ("error_reason", pa.string()),
        ("failed_at", pa.timestamp("us", tz="UTC")),
        ("kafka_partition", pa.int32()),
        ("kafka_offset", pa.int64()),
    ]
)


def parse_and_validate(raw: bytes | None) -> tuple[RawGitHubEvent | None, str | None]:
    """Return (event, None) for a valid record or (None, error_reason) for a bad one."""
    if not raw:
        return None, "empty_message"
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return None, f"invalid_json: {exc}"
    if not isinstance(data, dict):
        return None, "invalid_json: top-level value is not an object"
    try:
        return RawGitHubEvent.model_validate(data), None
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in exc.errors()[:5]
        )
        return None, f"schema_violation: {problems}"


def to_bronze_row(
    event: RawGitHubEvent,
    ingested_at: datetime,
    kafka_partition: int | None = None,
    kafka_offset: int | None = None,
) -> dict[str, Any]:
    return {
        "event_id": event.id,
        "event_type": event.type,
        "actor_id": event.actor.id,
        "actor_login": event.actor.login,
        "repo_id": event.repo.id,
        "repo_name": event.repo.name,
        "org_login": event.org.login if event.org else None,
        "is_public": event.public,
        "created_at": event.created_at,
        "payload_json": json.dumps(event.payload, separators=(",", ":"), ensure_ascii=False),
        "ingested_at": ingested_at,
        "kafka_partition": kafka_partition,
        "kafka_offset": kafka_offset,
    }


def to_dlq_record(
    raw: bytes | None,
    error_reason: str,
    failed_at: datetime,
    kafka_partition: int | None = None,
    kafka_offset: int | None = None,
) -> dict[str, Any]:
    """Row for the dead-letter audit table. `to_dlq_message` turns it into the DLQ topic value."""
    return {
        "raw_payload": (raw or b"").decode("utf-8", errors="replace"),
        "error_reason": error_reason,
        "failed_at": failed_at,
        "kafka_partition": kafka_partition,
        "kafka_offset": kafka_offset,
    }


def to_dlq_message(record: dict[str, Any]) -> bytes:
    """JSON value for gh.events.dlq: {raw_payload, error_reason, failed_at}."""
    message = {
        "raw_payload": record["raw_payload"],
        "error_reason": record["error_reason"],
        "failed_at": record["failed_at"].isoformat(),
    }
    return json.dumps(message, ensure_ascii=False).encode("utf-8")


class ParquetBatchWriter:
    """Buffers rows in memory and writes them as Hive-partitioned Parquet files.

    Files land in `<base_dir>/dt=YYYY-MM-DD/part-*.parquet`. Each file is written under a
    hidden temp name and renamed when complete, so readers (Spark, DuckDB) never see a
    half-written file.
    """

    def __init__(
        self,
        base_dir: Path,
        schema: pa.Schema,
        partition_column: str,
        compression: str = "zstd",
    ) -> None:
        self.base_dir = Path(base_dir)
        self.schema = schema
        self.partition_column = partition_column
        self.compression = compression
        self._rows: list[dict[str, Any]] = []
        self.files_written: list[Path] = []

    def __len__(self) -> int:
        return len(self._rows)

    def add(self, row: dict[str, Any]) -> None:
        self._rows.append(row)

    def flush(self) -> int:
        """Write buffered rows (one file per partition). Returns the number of rows written."""
        if not self._rows:
            return 0
        by_partition: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self._rows:
            ts: datetime = row[self.partition_column]
            by_partition[ts.astimezone(UTC).strftime("%Y-%m-%d")].append(row)

        written = 0
        for dt, rows in sorted(by_partition.items()):
            out_dir = self.base_dir / f"dt={dt}"
            out_dir.mkdir(parents=True, exist_ok=True)
            name = f"part-{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}.parquet"
            tmp_path = out_dir / f".{name}.tmp"
            table = pa.Table.from_pylist(rows, schema=self.schema)
            pq.write_table(table, tmp_path, compression=self.compression)
            final_path = out_dir / name
            os.replace(tmp_path, final_path)
            self.files_written.append(final_path)
            written += len(rows)

        self._rows.clear()
        return written


def utc_now() -> datetime:
    return datetime.now(UTC)
