"""Fetch Markdown release notes for the 8 target repos from the GitHub REST API.

Output: data/raw/release_notes/<owner>__<repo>.jsonl, one release per line.
These become part of the text corpus that the RAG assistant searches.

Set GITHUB_TOKEN in .env: without it GitHub allows only 60 requests/hour.

Example:
    python -m ingestion.fetch_release_docs
    python -m ingestion.fetch_release_docs --repos fastapi/fastapi duckdb/duckdb
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx

from ingestion.config import GITHUB_TOKEN, RAW_RELEASES_DIR, setup_logging, target_repos

log = logging.getLogger("fetch_release_docs")

API_URL = "https://api.github.com"
MAX_RATE_LIMIT_WAIT_S = 15 * 60


def make_client(token: str | None, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "github-lakehouse-hybrid-sql-rag",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return httpx.Client(base_url=API_URL, headers=headers, timeout=30.0, transport=transport)


def _get_with_rate_limit(client: httpx.Client, url: str, params: dict[str, Any]) -> httpx.Response:
    """GET that waits out GitHub's rate limit (up to 15 minutes) instead of failing."""
    for _ in range(3):
        resp = client.get(url, params=params)
        limited = resp.status_code == 429 or (
            resp.status_code == 403 and resp.headers.get("x-ratelimit-remaining") == "0"
        )
        if not limited:
            resp.raise_for_status()
            return resp
        reset_at = int(resp.headers.get("x-ratelimit-reset", time.time() + 60))
        wait = max(reset_at - time.time(), 1) + 1
        if wait > MAX_RATE_LIMIT_WAIT_S:
            raise RuntimeError(
                f"GitHub rate limit hit; resets in {wait / 60:.0f} min. Set GITHUB_TOKEN in .env."
            )
        log.warning("rate limited, sleeping %.0fs", wait)
        time.sleep(wait)
    resp.raise_for_status()
    return resp


def normalize_release(repo: str, rel: dict[str, Any]) -> dict[str, Any]:
    return {
        "release_id": rel["id"],
        "repo_name": repo,
        "tag_name": rel.get("tag_name"),
        "name": rel.get("name") or rel.get("tag_name"),
        "body": rel.get("body") or "",
        "url": rel.get("html_url"),
        "author_login": (rel.get("author") or {}).get("login"),
        "is_prerelease": bool(rel.get("prerelease")),
        "created_at": rel.get("created_at"),
        "published_at": rel.get("published_at"),
    }


def fetch_releases(client: httpx.Client, repo: str, max_pages: int = 10) -> list[dict[str, Any]]:
    """All published (non-draft) releases of a repo, newest first."""
    releases: list[dict[str, Any]] = []
    for page in range(1, max_pages + 1):
        resp = _get_with_rate_limit(
            client, f"/repos/{repo}/releases", {"per_page": 100, "page": page}
        )
        batch = resp.json()
        releases.extend(normalize_release(repo, r) for r in batch if not r.get("draft"))
        if len(batch) < 100 or 'rel="next"' not in resp.headers.get("link", ""):
            break
    return releases


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repos", nargs="+", default=list(target_repos()))
    parser.add_argument("--max-pages", type=int, default=10, help="100 releases per page")
    parser.add_argument("--out-dir", type=Path, default=RAW_RELEASES_DIR)
    args = parser.parse_args(argv)

    setup_logging()
    if not GITHUB_TOKEN:
        log.warning("GITHUB_TOKEN not set: limited to 60 requests/hour")

    failed = 0
    with make_client(GITHUB_TOKEN) as client:
        for repo in args.repos:
            try:
                releases = fetch_releases(client, repo, args.max_pages)
            except (httpx.HTTPError, RuntimeError) as exc:
                log.error("%s: %s", repo, exc)
                failed += 1
                continue
            out = args.out_dir / f"{repo.replace('/', '__')}.jsonl"
            write_jsonl(releases, out)
            log.info("%-24s %4d releases -> %s", repo, len(releases), out)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
