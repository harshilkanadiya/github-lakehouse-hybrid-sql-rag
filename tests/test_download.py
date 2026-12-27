import argparse
import asyncio
import gzip
from datetime import date

import httpx
import pytest

from ingestion.download_gh_archive import HourFile, download_all, parse_hours, plan_hour_files


def test_plan_uses_unpadded_hours_and_day_folders(tmp_path):
    files = plan_hour_files(date(2025, 1, 31), days=2, hours=range(0, 2), out_dir=tmp_path)
    assert [f.url.rsplit("/", 1)[1] for f in files] == [
        "2025-01-31-0.json.gz",
        "2025-01-31-1.json.gz",
        "2025-02-01-0.json.gz",
        "2025-02-01-1.json.gz",
    ]
    assert files[2].dest == tmp_path / "2025-02-01" / "2025-02-01-0.json.gz"


def test_parse_hours():
    assert parse_hours("0-23") == range(24)
    assert parse_hours("5") == range(5, 6)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_hours("3-24")


def test_download_skips_existing_and_handles_missing(tmp_path):
    body = gzip.compress(b'{"id": "1"}\n')
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path.endswith("-2.json.gz"):
            return httpx.Response(404)
        # stream the body like a real server does (aiter_raw needs an unread stream)
        return httpx.Response(200, stream=httpx.ByteStream(body))

    files = [
        HourFile(
            f"https://data.gharchive.org/2025-01-06-{h}.json.gz",
            tmp_path / f"2025-01-06-{h}.json.gz",
        )
        for h in range(3)
    ]
    files[0].dest.write_bytes(body)  # already downloaded

    counts = asyncio.run(download_all(files, transport=httpx.MockTransport(handler)))

    assert counts == {"downloaded": 1, "skipped": 1, "missing": 1, "failed": 0}
    assert "/2025-01-06-0.json.gz" not in calls
    assert files[1].dest.read_bytes() == body
    assert not list(tmp_path.glob(".*.part"))


def test_download_rejects_non_gzip(tmp_path):
    files = [HourFile("https://data.gharchive.org/x.json.gz", tmp_path / "x.json.gz")]
    transport = httpx.MockTransport(lambda r: httpx.Response(403, text="<html>denied</html>"))
    counts = asyncio.run(download_all(files, transport=transport))
    assert counts["failed"] == 1
    assert not files[0].dest.exists()
