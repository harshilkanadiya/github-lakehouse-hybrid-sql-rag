"""Build the small, sanitized fixture lake that CI runs `dbt build` on.

    python tests/fixtures/make_fixtures.py --source data     (a DATA_DIR with real Silver)

Takes 2 days of Silver events for the 8 repos and keeps a coherent slice: for each repo, a few
issues and pull requests with every event about them (opened, comments, reviews, closed,
merged), plus a few other events per day. Then sanitizes the payloads:

- e-mail addresses are replaced, push events keep no commit data (names, e-mails, messages)
- user objects keep only login and type; API URLs and bulky nested objects are dropped
- long texts are cut to 1,500 characters

Release notes are synthetic (one per repo, marked as such). Output: tests/fixtures/data/,
laid out like a real DATA_DIR (silver/events/event_date=.../event_type=..., raw/release_notes).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import duckdb
import pyarrow as pa

OUT = Path(__file__).parent / "data"
DAYS = ("2025-01-07", "2025-01-08")
ITEMS_PER_REPO = {"IssuesEvent": 12, "PullRequestEvent": 12}
OTHER_EVENTS_PER_REPO_DAY = 15
MAX_TEXT = 1_500
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
DROP_KEYS = {
    "head",
    "base",
    "_links",
    "reactions",
    "repo",
    "performed_via_github_app",
    "milestone",
    "sub_issues_summary",
    "author_association",
    "node_id",
}
USER_KEYS = {"user", "assignee", "assignees", "merged_by", "sender", "owner", "requested_reviewers"}


def _clean(value, key: str = ""):
    if isinstance(value, dict):
        if key in USER_KEYS:
            return {k: value[k] for k in ("login", "type") if k in value}
        return {
            k: _clean(v, k)
            for k, v in value.items()
            if k not in DROP_KEYS and not (k.endswith("url") and k != "html_url")
        }
    if isinstance(value, list):
        return [_clean(v, key) for v in value]
    if isinstance(value, str):
        value = EMAIL.sub("user@example.com", value)
        return value[:MAX_TEXT]
    return value


def sanitize_payload(event_type: str, payload_json: str | None) -> str | None:
    if payload_json is None:
        return None
    payload = json.loads(payload_json)
    if event_type == "PushEvent":  # commit authors' names and e-mails: keep nothing
        payload = {k: payload[k] for k in ("size", "distinct_size") if k in payload}
    return json.dumps(_clean(payload), separators=(",", ":"))


def build(source: Path) -> None:
    con = duckdb.connect()
    silver = source / "silver" / "events" / "**" / "*.parquet"
    con.execute(
        f"""create table ev as select * from read_parquet('{silver}', hive_partitioning = true)
        where event_date in ({", ".join(f"date '{d}'" for d in DAYS)})"""
    )
    # Pick items deterministically (by hash), keeping every event about each picked item.
    picks = []
    for event_type, n in ITEMS_PER_REPO.items():
        picks.append(f"""
            select repo_name, item_number from (
                select repo_name, item_number,
                    row_number() over (partition by repo_name order by hash(item_number)) as rn
                from (select distinct repo_name, item_number from ev
                      where event_type = '{event_type}' and item_number is not null)
            ) where rn <= {n}""")
    con.execute(f"create table picked as {' union '.join(picks)}")
    con.execute(
        f"""create table sample as
        select ev.* from ev join picked using (repo_name, item_number)
        union all
        select * exclude (rn) from (
            select *, row_number() over (
                partition by repo_name, event_date order by hash(event_id)) as rn
            from ev where item_number is null
        ) where rn <= {OTHER_EVENTS_PER_REPO_DAY}"""
    )
    rows = con.sql("select * from sample order by created_at, event_id").to_arrow_table()
    cleaned = [
        sanitize_payload(t, p)
        for t, p in zip(
            rows["event_type"].to_pylist(), rows["payload_json"].to_pylist(), strict=True
        )
    ]
    rows = rows.set_column(
        rows.schema.get_field_index("payload_json"), "payload_json", pa.array(cleaned, pa.string())
    )
    con.register("cleaned", rows)

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "silver" / "events").mkdir(parents=True)
    con.execute(
        f"""copy (select * from cleaned) to '{OUT / "silver" / "events"}'
        (format parquet, partition_by (event_date, event_type), compression zstd)"""
    )
    notes = OUT / "raw" / "release_notes"
    notes.mkdir(parents=True)
    repos = [
        r[0] for r in con.execute("select distinct repo_name from cleaned order by 1").fetchall()
    ]
    with (notes / "fixture.jsonl").open("w") as f:
        for i, repo in enumerate(repos, 1):
            f.write(
                json.dumps(
                    {
                        "release_id": i,
                        "repo_name": repo,
                        "tag_name": "v0.0.1-fixture",
                        "name": "Synthetic fixture release",
                        "body": f"## Changes\n- Synthetic release note for CI tests ({repo}).",
                        "url": f"https://github.com/{repo}/releases/tag/v0.0.1-fixture",
                        "author_login": "fixture-bot",
                        "is_prerelease": False,
                        "created_at": "2025-01-07T10:00:00Z",
                        "published_at": "2025-01-07T12:00:00Z",
                    }
                )
                + "\n"
            )
    summary = con.execute(
        "select count(*), count(distinct repo_name), count(distinct event_type) from cleaned"
    ).fetchone()
    print(f"{summary[0]} events, {summary[1]} repos, {summary[2]} event types -> {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="a DATA_DIR with Silver")
    build(parser.parse_args().source)
