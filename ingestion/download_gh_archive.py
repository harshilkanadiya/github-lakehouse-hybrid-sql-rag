"""Download hourly GitHub Archive dumps (https://www.gharchive.org/).

Each hour of public GitHub activity is one gzipped JSON-lines file, e.g.
https://data.gharchive.org/2025-01-06-15.json.gz  (hours are NOT zero-padded).

Files are saved to data/raw/gharchive/YYYY-MM-DD/YYYY-MM-DD-H.json.gz.
Re-running is safe: files that already exist are skipped, and partial downloads
never take the final name.

Example:
    python -m ingestion.download_gh_archive --start 2025-01-06 --days 14
    python -m ingestion.download_gh_archive --start 2025-01-06 --days 1 --hours 0-2   # quick test
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import httpx

from ingestion.config import RAW_GHARCHIVE_DIR, setup_logging

log = logging.getLogger("download_gh_archive")

BASE_URL = "https://data.gharchive.org"
GZIP_MAGIC = b"\x1f\x8b"


@dataclass(frozen=True)
class HourFile:
    url: str
    dest: Path


def plan_hour_files(
    start: date, days: int, hours: range = range(24), out_dir: Path = RAW_GHARCHIVE_DIR
) -> list[HourFile]:
    """List every (url, local path) pair to fetch for the date range."""
    files = []
    for offset in range(days):
        day = start + timedelta(days=offset)
        for hour in hours:
            name = f"{day:%Y-%m-%d}-{hour}.json.gz"
            files.append(HourFile(f"{BASE_URL}/{name}", out_dir / f"{day:%Y-%m-%d}" / name))
    return files


async def download_one(
    client: httpx.AsyncClient,
    item: HourFile,
    semaphore: asyncio.Semaphore,
    retries: int = 4,
) -> str:
    """Download one hour file. Returns 'skipped', 'downloaded' or 'missing'."""
    if item.dest.exists() and item.dest.stat().st_size > 0:
        return "skipped"

    item.dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = item.dest.with_name(f".{item.dest.name}.part")

    async with semaphore:
        for attempt in range(1, retries + 1):
            try:
                async with client.stream("GET", item.url) as resp:
                    if resp.status_code == 404:
                        log.warning("missing on GH Archive (404): %s", item.url)
                        return "missing"
                    resp.raise_for_status()
                    expected = int(resp.headers.get("content-length", 0)) or None
                    size = 0
                    with tmp.open("wb") as f:
                        async for chunk in resp.aiter_raw(1 << 20):  # raw = exact bytes on the wire
                            f.write(chunk)
                            size += len(chunk)
                if expected is not None and size != expected:
                    raise OSError(f"incomplete download: got {size} of {expected} bytes")
                with tmp.open("rb") as f:
                    if f.read(2) != GZIP_MAGIC:
                        raise OSError("downloaded file is not gzip")
                os.replace(tmp, item.dest)
                log.info("downloaded %s (%.1f MB)", item.dest.name, size / 1e6)
                return "downloaded"
            except (httpx.TransportError, httpx.HTTPStatusError, OSError) as exc:
                tmp.unlink(missing_ok=True)
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None and 400 <= status < 500 and status != 429:
                    raise  # client error: retrying will not help
                if attempt == retries:
                    raise
                wait = 2**attempt + random.random()
                log.warning(
                    "%s failed (%s), retry %d/%d in %.0fs",
                    item.dest.name,
                    exc,
                    attempt,
                    retries - 1,
                    wait,
                )
                await asyncio.sleep(wait)
    raise AssertionError("unreachable")


async def download_all(
    files: list[HourFile], concurrency: int = 4, transport: httpx.AsyncBaseTransport | None = None
) -> dict[str, int]:
    semaphore = asyncio.Semaphore(concurrency)
    timeout = httpx.Timeout(30.0, read=120.0)
    async with httpx.AsyncClient(
        timeout=timeout, follow_redirects=True, transport=transport
    ) as client:
        results = await asyncio.gather(
            *(download_one(client, f, semaphore) for f in files), return_exceptions=True
        )

    counts = {"downloaded": 0, "skipped": 0, "missing": 0, "failed": 0}
    for item, result in zip(files, results, strict=True):
        if isinstance(result, BaseException):
            counts["failed"] += 1
            log.error("failed %s: %s", item.url, result)
        else:
            counts[result] += 1
    return counts


def parse_hours(spec: str) -> range:
    """'0-23' -> range(0, 24); '5' -> range(5, 6)."""
    lo, _, hi = spec.partition("-")
    lo_i, hi_i = int(lo), int(hi or lo)
    if not 0 <= lo_i <= hi_i <= 23:
        raise argparse.ArgumentTypeError("hours must be within 0-23, e.g. '0-23' or '0-2'")
    return range(lo_i, hi_i + 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--hours", type=parse_hours, default=range(24), help="e.g. 0-23 or 0-2")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=RAW_GHARCHIVE_DIR)
    args = parser.parse_args(argv)

    setup_logging()
    files = plan_hour_files(args.start, args.days, args.hours, args.out_dir)
    log.info("planning %d hourly files into %s", len(files), args.out_dir)
    counts = asyncio.run(download_all(files, args.concurrency))
    log.info("done: %s", counts)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
