"""What the agent can look at: a description of the SQL marts, and helpers around the tools."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from agent.config import ALLOWED_TABLES
from agent.schemas import AskFilters, SQLResult

TABLE_NOTES = {
    "mart_repo_daily_health": (
        "one row per repo per day: issues/bugs opened and closed, PRs opened and merged, "
        "comments, active contributors, 7-day averages and bug_spike_zscore (how unusual "
        "today's bug count is vs the previous 7 days; null until 2 prior days exist)"
    ),
    "mart_pr_velocity": (
        "one row per repo per week (week_start = Monday): PRs merged, median (p50) and p90 "
        "hours from PR opened to merged and to first human review"
    ),
    "mart_contributor_retention": (
        "contributor cohorts: people first seen in cohort_start, still active in "
        "activity_start; retention_rate = active_contributors / cohort_size"
    ),
    "dim_target_repos": "the 8 tracked repos: org, category (ml/data/infrastructure), language",
}


@dataclass
class WarehouseFacts:
    """Facts about the data, given to the LLM so it writes SQL that fits."""

    schema_text: str
    repos: list[str]
    first_day: date | None
    last_day: date | None

    def prompt_block(self) -> str:
        span = (
            f"The data covers {self.first_day} to {self.last_day}. Treat {self.last_day} as "
            "'today': 'last week' means the 7 days ending on it."
            if self.last_day
            else "The data range is unknown."
        )
        return f"{self.schema_text}\n\nRepos: {', '.join(self.repos)}\n{span}"


def load_warehouse_facts(warehouse: Path) -> WarehouseFacts:
    import duckdb

    con = duckdb.connect(str(warehouse), read_only=True)
    try:
        rows = con.execute(
            "select table_name, column_name, data_type from information_schema.columns "
            "where table_schema = 'main' and table_name in "
            f"({', '.join(repr(t) for t in sorted(ALLOWED_TABLES))}) "
            "order by table_name, ordinal_position"
        ).fetchall()
        repos = [
            r[0]
            for r in con.execute("select repo_name from dim_target_repos order by 1").fetchall()
        ]
        first_day, last_day = con.execute(
            "select min(event_date), max(event_date) from mart_repo_daily_health"
        ).fetchall()[0]
    finally:
        con.close()

    tables: dict[str, list[str]] = {}
    for table, column, dtype in rows:
        tables.setdefault(table, []).append(f"{column} {dtype.lower()}")
    lines = [
        f"- {table}({', '.join(columns)})\n  {TABLE_NOTES.get(table, '')}"
        for table, columns in tables.items()
    ]
    return WarehouseFacts("Tables (DuckDB):\n" + "\n".join(lines), repos, first_day, last_day)


def normalize_repos(names: list[str], known: list[str]) -> list[str]:
    """Map what the router extracted ('FastAPI', 'vllm', 'apache/airflow') to known repo names."""
    found = []
    for name in names:
        key = name.strip().lower()
        for repo in known:
            if key in (repo.lower(), repo.split("/")[1].lower()) and repo not in found:
                found.append(repo)
    return found


def filters_from_sql(result: SQLResult, known_repos: list[str]) -> AskFilters:
    """For hybrid questions: narrow the document search to the repo and dates SQL found.

    The hybrid SQL prompt asks for the most relevant row first, so the repo comes from the top
    row's repo_name. Dates: the span of date values in that repo's rows (first 10), widened by 3
    days before (issues are often opened just before a spike) and 7 after (a weekly row covers
    7 days).
    """
    rows = result.rows[:10]
    columns = result.columns
    repos: list[str] = []
    if "repo_name" in columns and rows:
        i = columns.index("repo_name")
        if rows[0][i] in known_repos:
            repos = [rows[0][i]]
            rows = [row for row in rows if row[i] == repos[0]]
    dates: list[date] = []
    for row in rows:
        for value in row:
            if isinstance(value, str) and len(value) >= 10 and value[4:5] == "-":
                try:
                    dates.append(date.fromisoformat(value[:10]))
                except ValueError:
                    pass
    return AskFilters(
        repos=repos or None,
        date_from=min(dates) - timedelta(days=3) if dates else None,
        date_to=max(dates) + timedelta(days=7) if dates else None,
    )


def result_as_markdown(result: SQLResult, max_rows: int = 30) -> str:
    if not result.rows:
        return "(the query returned no rows)"
    header = "| " + " | ".join(result.columns) + " |"
    rule = "| " + " | ".join("---" for _ in result.columns) + " |"
    body = [
        "| " + " | ".join("" if v is None else str(v) for v in row) + " |"
        for row in result.rows[:max_rows]
    ]
    more = [f"... {result.row_count - max_rows} more rows"] if result.row_count > max_rows else []
    return "\n".join([header, rule, *body, *more])
