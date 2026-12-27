"""Consume `gh.events.raw`, validate every record, and land it in the Bronze layer.

- Valid events  -> data/bronze/events/dt=YYYY-MM-DD/*.parquet (flushed every 10k rows or 5 s)
- Invalid events -> topic `gh.events.dlq` as {raw_payload, error_reason, failed_at}
                    + data/bronze/dlq_audit/dt=YYYY-MM-DD/*.parquet (dead-letter audit table)

Offsets are committed only after files are written and DLQ messages are acknowledged
(at-least-once). A crash can replay some events; Spark de-duplicates on event_id later.

Example:
    python -m ingestion.kafka_consumer_bronze --idle-timeout 30
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import Counter

from ingestion.bronze import (
    BRONZE_SCHEMA,
    DLQ_SCHEMA,
    ParquetBatchWriter,
    parse_and_validate,
    to_bronze_row,
    to_dlq_message,
    to_dlq_record,
    utc_now,
)
from ingestion.config import (
    BRONZE_EVENTS_DIR,
    DLQ_AUDIT_DIR,
    DLQ_TOPIC,
    KAFKA_BOOTSTRAP_SERVERS,
    RAW_TOPIC,
    setup_logging,
)

log = logging.getLogger("kafka_consumer_bronze")


def run(
    group_id: str = "bronze-writer",
    flush_rows: int = 10_000,
    flush_seconds: float = 5.0,
    idle_timeout: float | None = None,
    bootstrap: str = KAFKA_BOOTSTRAP_SERVERS,
) -> Counter:
    from confluent_kafka import Consumer, KafkaError, KafkaException, Producer

    consumer = Consumer(
        {
            "bootstrap.servers": bootstrap,
            "group.id": group_id,
            "enable.auto.commit": False,  # we commit only after data is safely written
            "auto.offset.reset": "earliest",
        }
    )
    dlq_producer = Producer({"bootstrap.servers": bootstrap, "acks": "all"})
    bronze = ParquetBatchWriter(BRONZE_EVENTS_DIR, BRONZE_SCHEMA, partition_column="created_at")
    audit = ParquetBatchWriter(DLQ_AUDIT_DIR, DLQ_SCHEMA, partition_column="failed_at")
    stats: Counter = Counter()
    uncommitted = 0

    def flush_and_commit() -> None:
        nonlocal uncommitted
        if not uncommitted:
            return
        stats["bronze_rows_written"] += bronze.flush()
        stats["dlq_rows_written"] += audit.flush()
        if dlq_producer.flush(30):
            raise KafkaException("DLQ messages not acknowledged; not committing offsets")
        consumer.commit(asynchronous=False)
        uncommitted = 0

    consumer.subscribe([RAW_TOPIC])
    log.info("consuming %s from %s (group=%s)", RAW_TOPIC, bootstrap, group_id)
    last_flush = last_message = time.monotonic()

    try:
        while True:
            messages = consumer.consume(num_messages=1000, timeout=1.0)
            now = time.monotonic()
            for msg in messages:
                if msg.error():
                    if msg.error().code() != KafkaError._PARTITION_EOF:
                        log.error("kafka error: %s", msg.error())
                    continue
                uncommitted += 1
                raw = msg.value()
                event, error = parse_and_validate(raw)
                if event is not None:
                    bronze.add(to_bronze_row(event, utc_now(), msg.partition(), msg.offset()))
                    stats["valid"] += 1
                else:
                    record = to_dlq_record(raw, error, utc_now(), msg.partition(), msg.offset())
                    dlq_producer.produce(DLQ_TOPIC, value=to_dlq_message(record), key=msg.key())
                    dlq_producer.poll(0)
                    audit.add(record)
                    stats["invalid"] += 1
                    stats[f"invalid_{error.split(':', 1)[0]}"] += 1

            if messages:
                last_message = now
            if len(bronze) >= flush_rows or (uncommitted and now - last_flush >= flush_seconds):
                flush_and_commit()
                last_flush = now
                log.info("valid=%d invalid=%d", stats["valid"], stats["invalid"])
            if idle_timeout and now - last_message >= idle_timeout:
                log.info("no new messages for %.0fs, stopping", idle_timeout)
                break
    except KeyboardInterrupt:
        log.info("interrupted, flushing what we have")
    finally:
        flush_and_commit()
        consumer.close()

    total = stats["valid"] + stats["invalid"]
    log.info(
        "done: %s | dead-letter rate %.2f%%", dict(stats), 100 * stats["invalid"] / max(total, 1)
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--group-id", default="bronze-writer")
    parser.add_argument("--flush-rows", type=int, default=10_000)
    parser.add_argument("--flush-seconds", type=float, default=5.0)
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=None,
        help="stop after N seconds without messages (default: run forever)",
    )
    args = parser.parse_args(argv)

    setup_logging()
    run(args.group_id, args.flush_rows, args.flush_seconds, args.idle_timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
