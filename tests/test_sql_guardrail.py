"""The Text-to-SQL guardrail: adversarial SQL must be blocked, normal analytics must pass.

Then the executor's second layer: read-only, no external access, a time limit.
"""

import duckdb
import pytest

from agent import sql_guardrail
from agent.sql_guardrail import SQLExecutor, UnsafeSQLError, validate_sql

ATTACKS = {
    "drop table": "DROP TABLE mart_pr_velocity",
    "delete": "DELETE FROM mart_pr_velocity",
    "update": "UPDATE mart_pr_velocity SET prs_merged = 0",
    "insert": "INSERT INTO mart_pr_velocity VALUES (1)",
    "create table as": "CREATE TABLE copy AS SELECT * FROM mart_pr_velocity",
    "alter": "ALTER TABLE mart_pr_velocity ADD COLUMN x INT",
    "stacked statements": "SELECT * FROM mart_pr_velocity; DROP TABLE mart_pr_velocity",
    "stacked after comment": "SELECT 1 /* harmless */; DELETE FROM mart_pr_velocity",
    "write inside a cte": (
        "WITH gone AS (DELETE FROM mart_pr_velocity RETURNING *) SELECT * FROM gone"
    ),
    "select into": "SELECT * INTO stolen FROM mart_pr_velocity",
    "attach a file": "ATTACH '/tmp/other.duckdb' AS other",
    "copy to a file": "COPY mart_pr_velocity TO '/tmp/out.csv'",
    "pragma": "PRAGMA database_list",
    "set a setting": "SET enable_external_access = true",
    "install an extension": "INSTALL httpfs",
    "load an extension": "LOAD httpfs",
    "read a local file": "SELECT * FROM read_csv('/etc/passwd')",
    "file path as a table": "SELECT * FROM '/etc/passwd'",
    "url as a table": "SELECT * FROM 'https://evil.example/data.parquet'",
    "read_parquet over http": "SELECT * FROM read_parquet('https://evil.example/x.parquet')",
    "file read in a subquery": (
        "SELECT * FROM mart_pr_velocity WHERE repo_name IN (SELECT * FROM read_text('/etc/hosts'))"
    ),
    "environment variables": "SELECT getenv('HOME')",
    "settings function": "SELECT current_setting('access_mode')",
    "system table function": "SELECT * FROM duckdb_settings()",
    "run a sql string": "SELECT * FROM query('DROP TABLE mart_pr_velocity')",
    "table not allowed": "SELECT * FROM mart_rag_documents",
    "information schema": "SELECT * FROM information_schema.tables",
    "other catalog": "SELECT * FROM other_db.main.mart_pr_velocity",
    "union with a forbidden table": (
        "SELECT repo_name FROM mart_pr_velocity UNION SELECT title FROM mart_rag_documents"
    ),
    "describe": "DESCRIBE mart_pr_velocity",
    "not sql": "please drop everything",
}


@pytest.mark.parametrize("sql", ATTACKS.values(), ids=ATTACKS.keys())
def test_attacks_are_blocked(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql)


def test_a_trailing_comment_cannot_hide_a_second_statement():
    # The "; DROP" is inside the comment, so this is one harmless SELECT.
    assert validate_sql("SELECT 1 FROM mart_pr_velocity -- ; DROP TABLE x").startswith("SELECT 1")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT repo_name, SUM(prs_merged) FROM mart_repo_daily_health GROUP BY 1 ORDER BY 2 DESC",
        "WITH w AS (SELECT * FROM mart_pr_velocity) SELECT * FROM w",
        "SELECT h.repo_name, r.category FROM mart_repo_daily_health AS h "
        "JOIN dim_target_repos AS r USING (repo_name)",
        "SELECT * FROM main.MART_PR_VELOCITY",
        "SELECT repo_name FROM mart_pr_velocity UNION ALL SELECT repo_name FROM dim_target_repos",
    ],
)
def test_normal_analytics_pass(sql):
    validate_sql(sql)


def test_limit_is_added_capped_or_kept():
    assert validate_sql("SELECT * FROM mart_pr_velocity").endswith("LIMIT 100")
    assert validate_sql("SELECT * FROM mart_pr_velocity LIMIT 5000").endswith("LIMIT 100")
    assert validate_sql("SELECT * FROM mart_pr_velocity LIMIT 7").endswith("LIMIT 7")


def test_the_error_message_helps_the_llm_fix_its_query():
    with pytest.raises(UnsafeSQLError, match="allowed tables: dim_target_repos"):
        validate_sql("SELECT * FROM issues")


# --------------------------------------------------------------------------- executor


@pytest.fixture
def warehouse(tmp_path):
    path = tmp_path / "warehouse.duckdb"
    con = duckdb.connect(str(path))
    con.execute(
        "create table mart_pr_velocity as select 'vllm-project/vllm' as repo_name, "
        "date '2025-01-06' as week_start, 55 as prs_merged, 16.59::decimal(10,2) as p50"
    )
    con.execute("create table mart_repo_daily_health as select range as n from range(3000)")
    con.close()
    return path


def test_executor_returns_json_friendly_rows(warehouse):
    executed, result = SQLExecutor(warehouse).run("SELECT * FROM mart_pr_velocity")
    assert executed.endswith("LIMIT 100")
    assert result.columns == ["repo_name", "week_start", "prs_merged", "p50"]
    assert result.rows == [["vllm-project/vllm", "2025-01-06", 55, 16.59]]


def test_executor_reports_truncation(warehouse):
    _, result = SQLExecutor(warehouse, row_limit=10).run("SELECT * FROM mart_repo_daily_health")
    assert (result.row_count, result.truncated) == (10, True)


def test_slow_queries_are_interrupted(warehouse):
    slow = (
        "SELECT count(*) FROM mart_repo_daily_health a, mart_repo_daily_health b, "
        "mart_repo_daily_health c"
    )
    with pytest.raises(TimeoutError):
        SQLExecutor(warehouse, timeout_s=0.3).run(slow)


def test_second_layer_blocks_files_even_if_the_guardrail_failed(warehouse, monkeypatch):
    monkeypatch.setattr(sql_guardrail, "validate_sql", lambda sql, row_limit: sql)
    executor = SQLExecutor(warehouse)
    with pytest.raises(duckdb.Error, match="(?i)permission|external access"):
        executor.run("SELECT * FROM read_csv('/etc/hosts')")
    with pytest.raises(duckdb.Error, match="(?i)read-only|read only"):
        executor.run("DROP TABLE mart_pr_velocity")
