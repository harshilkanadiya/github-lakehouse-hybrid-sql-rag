"""Replay one day of downloaded GH Archive events into Redpanda as a simulated live stream.

- Topic `gh.events.raw`, keyed by repo name, so one repo's events stay in order on one partition.
- About 1% of records are deliberately corrupted (missing id, invalid timestamp, truncated
  JSON) to prove the consumer's dead-letter queue catches them.
- `--rate` caps throughput in events/second (0 = as fast as possible).

Example:
    python -m ingestion.kafka_producer --date 2025-01-06 --rate 5000
    python -m ingestion.kafka_producer --date 2025-01-06 --limit 50000 --target-only
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import random
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import date
from pathlib import Path

from ingestion.config import (
    KAFKA_BOOTSTRAP_SERVERS,
    RAW_GHARCHIVE_DIR,
    RAW_TOPIC,
    setup_logging,
    target_repos,
)

log = logging.getLogger("kafka_producer")

CORRUPTION_KINDS = ("missing_id", "invalid_timestamp", "truncated_json")


def hour_files_for(day: date, raw_dir: Path = RAW_GHARCHIVE_DIR) -> list[Path]:
    """The 24 hourly files of a day, in hour order. Raises if any are missing."""
    folder = raw_dir / f"{day:%Y-%m-%d}"
    files = [folder / f"{day:%Y-%m-%d}-{h}.json.gz" for h in range(24)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} hour file(s) missing in {folder} (e.g. {missing[0]}). "
            f"Run: make download START={day:%Y-%m-%d} DAYS=1"
        )
    return files


def iter_lines(files: Iterable[Path]) -> Iterator[bytes]:
    for path in files:
        with gzip.open(path, "rb") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield line


def repo_name_of(line: bytes) -> str | None:
    try:
        return json.loads(line)["repo"]["name"]
    except (ValueError, KeyError, TypeError):
        return None


def corrupt(line: bytes, rng: random.Random) -> tuple[bytes, str]:
    """Break a valid JSON event in one of three realistic ways."""
    kind = rng.choice(CORRUPTION_KINDS)
    if kind == "truncated_json":
        return line[: max(1, len(line) // 2)], kind
    record = json.loads(line)
    if kind == "missing_id":
        record.pop("id", None)
    else:  # invalid_timestamp
        record["created_at"] = rng.choice(["not-a-date", "2025-13-45T99:99:99Z", ""])
    return json.dumps(record, separators=(",", ":")).encode("utf-8"), kind


class RateLimiter:
    """Simple pacing: never run ahead of `rate` events/second."""

    def __init__(self, rate: float) -> None:
        self.rate = rate
        self.start = time.monotonic()
        self.sent = 0

    def tick(self) -> None:
        self.sent += 1
        if self.rate <= 0 or self.sent % 500:
            return
        ahead = self.sent / self.rate - (time.monotonic() - self.start)
        if ahead > 0:
            time.sleep(ahead)


def run(
    day: date,
    rate: float,
    corrupt_rate: float,
    target_only: bool,
    limit: int | None,
    seed: int,
    bootstrap: str = KAFKA_BOOTSTRAP_SERVERS,
) -> Counter:
    from confluent_kafka import KafkaException, Producer  # imported here so tests don't need it

    producer = Producer(
        {
            "bootstrap.servers": bootstrap,
            "enable.idempotence": True,  # no duplicates from producer retries
            "acks": "all",
            "linger.ms": 20,
            "compression.type": "lz4",
        }
    )
    stats: Counter = Counter()

    def on_delivery(err, _msg) -> None:
        stats["delivery_failed" if err else "delivered"] += 1

    rng = random.Random(seed)
    keep = set(target_repos()) if target_only else None
    limiter = RateLimiter(rate)
    started = time.monotonic()

    for line in iter_lines(hour_files_for(day)):
        repo = repo_name_of(line)
        if keep is not None and repo not in keep:
            continue
        if rng.random() < corrupt_rate:
            line, kind = corrupt(line, rng)
            stats[f"corrupted_{kind}"] += 1
        key = repo.encode("utf-8") if repo else None
        while True:
            try:
                producer.produce(RAW_TOPIC, value=line, key=key, on_delivery=on_delivery)
                break
            except BufferError:  # local queue full: let it drain
                producer.poll(0.5)
        producer.poll(0)
        stats["sent"] += 1
        limiter.tick()
        if stats["sent"] % 100_000 == 0:
            log.info(
                "sent %d events (%.0f/s)",
                stats["sent"],
                stats["sent"] / (time.monotonic() - started),
            )
        if limit and stats["sent"] >= limit:
            break

    remaining = producer.flush(60)
    if remaining:
        raise KafkaException(f"{remaining} messages were not delivered")
    stats["seconds"] = round(time.monotonic() - started)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument("--rate", type=float, default=5000, help="events/sec, 0 = unlimited")
    parser.add_argument("--corrupt-rate", type=float, default=0.01)
    parser.add_argument("--target-only", action="store_true", help="only the 8 target repos")
    parser.add_argument("--limit", type=int, default=None, help="stop after N events")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    setup_logging()
    stats = run(args.date, args.rate, args.corrupt_rate, args.target_only, args.limit, args.seed)
    corrupted = sum(v for k, v in stats.items() if k.startswith("corrupted_"))
    log.info("done: %s", dict(stats))
    log.info(
        "corrupted %d of %d (%.2f%%)",
        corrupted,
        stats["sent"],
        100 * corrupted / max(stats["sent"], 1),
    )
    return 1 if stats["delivery_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
