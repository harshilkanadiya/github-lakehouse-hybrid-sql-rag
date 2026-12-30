"""Deterministic safety check for LLM-written SQL, plus a read-only, time-limited executor.

The check works on the parsed syntax tree (sqlglot, DuckDB dialect), never on the text, and is
an allow-list: exactly one query, only plain names of allowed tables (or CTEs defined in the
same query), no write/admin nodes anywhere in the tree, no file/network/system functions. The
outermost query gets LIMIT 100 unless it already has a smaller one.

Execution adds a second, independent layer: DuckDB is opened read-only with external access
(files, HTTP, extensions) disabled, and a query is interrupted after 5 seconds.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import sqlglot
from sqlglot import exp

from agent.config import ALLOWED_TABLES, SQL_ROW_LIMIT, SQL_TIMEOUT_S
from agent.schemas import SQLResult


class UnsafeSQLError(ValueError):
    """The SQL was rejected by the guardrail; the message says why (it is shown to the LLM)."""


# Nodes that write, change settings or reach outside the warehouse, wherever they appear.
FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name)
    for name in (
        "Insert",
        "Update",
        "Delete",
        "Merge",
        "Drop",
        "Alter",
        "Create",
        "TruncateTable",
        "Attach",
        "Detach",
        "Copy",
        "Pragma",
        "Command",  # anything sqlglot could not parse (LOAD, CALL, EXPORT, ...)
        "Set",
        "Use",
        "Install",
        "Transaction",
        "Commit",
        "Rollback",
        "Into",  # SELECT ... INTO new_table
        "Describe",
        "Summarize",
    )
    if hasattr(exp, name)
)

# Function names (lower case) that read files/URLs, run SQL strings or expose the system.
FORBIDDEN_FUNCTION_PREFIXES = ("read_", "pragma_", "duckdb_", "pg_", "sqlite_", "postgres_")
FORBIDDEN_FUNCTIONS = frozenset(
    {
        "glob",
        "getenv",
        "current_setting",
        "query",
        "query_table",
        "parquet_scan",
        "parquet_metadata",
        "parquet_schema",
        "csv_scan",
        "json_scan",
        "sniff_csv",
        "load",
        "install",
        "which_secret",
        "iceberg_scan",
        "delta_scan",
    }
)


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    return node.sql_name().lower()


def validate_sql(sql: str, row_limit: int = SQL_ROW_LIMIT) -> str:
    """Return the safe SQL to run (with a LIMIT), or raise UnsafeSQLError explaining why."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as exc:
        raise UnsafeSQLError(f"could not parse the SQL: {str(exc).splitlines()[0]}") from exc
    if len(statements) != 1:
        raise UnsafeSQLError(f"exactly one statement is allowed, got {len(statements)}")
    root = statements[0]
    if not isinstance(root, exp.Query):
        raise UnsafeSQLError(f"only SELECT queries are allowed, got {root.key.upper()}")

    cte_names = {cte.alias_or_name.lower() for cte in root.find_all(exp.CTE)}
    for node in root.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeSQLError(f"{node.key.upper()} is not allowed")
        if isinstance(node, exp.Table):
            _check_table(node, cte_names)
        elif isinstance(node, exp.Func):
            name = _function_name(node)
            if name in FORBIDDEN_FUNCTIONS or name.startswith(FORBIDDEN_FUNCTION_PREFIXES):
                raise UnsafeSQLError(f"function {name}() is not allowed")

    return _apply_limit(root, row_limit).sql(dialect="duckdb")


def _check_table(table: exp.Table, cte_names: set[str]) -> None:
    if not isinstance(table.this, exp.Identifier):
        # read_csv(...), a table function, or FROM 'some/file.parquet'
        raise UnsafeSQLError(f"only plain table names are allowed, got {table.sql('duckdb')!r}")
    name = table.name.lower()
    if table.catalog or (table.db and table.db.lower() != "main"):
        raise UnsafeSQLError(f"table {table.sql('duckdb')!r} is outside the warehouse")
    if table.db == "" and name in cte_names:
        return
    if name not in ALLOWED_TABLES:
        allowed = ", ".join(sorted(ALLOWED_TABLES))
        raise UnsafeSQLError(f"table {name!r} is not allowed; allowed tables: {allowed}")


def _apply_limit(root: exp.Query, row_limit: int) -> exp.Query:
    limit = root.args.get("limit")
    if isinstance(limit, exp.Limit):
        value = limit.expression
        if isinstance(value, exp.Literal) and value.is_int and int(value.name) <= row_limit:
            return root
    return root.limit(row_limit, copy=True)


# --------------------------------------------------------------------------- execution


@dataclass
class SQLExecutor:
    """Runs validated SQL against the DuckDB warehouse, read-only and with a time limit."""

    warehouse: Path
    row_limit: int = SQL_ROW_LIMIT
    timeout_s: float = SQL_TIMEOUT_S

    def run(self, sql: str) -> tuple[str, SQLResult]:
        """Validate, then execute. Returns (the SQL actually run, its result)."""
        import duckdb

        safe_sql = validate_sql(sql, self.row_limit)  # what we report
        # What we run: one row more, so a result cut off at the cap can be flagged as such.
        probe_sql = validate_sql(sql, self.row_limit + 1)
        con = duckdb.connect(
            str(self.warehouse),
            read_only=True,
            config={"enable_external_access": False, "lock_configuration": True},
        )
        timer = threading.Timer(self.timeout_s, con.interrupt)
        timer.start()
        try:
            cursor = con.execute(probe_sql)
            columns = [d[0] for d in cursor.description]
            rows = cursor.fetchmany(self.row_limit + 1)
        except duckdb.InterruptException as exc:
            raise TimeoutError(f"query took longer than {self.timeout_s:g} s") from exc
        finally:
            timer.cancel()
            con.close()
        truncated = len(rows) > self.row_limit
        rows = [[_jsonable(v) for v in row] for row in rows[: self.row_limit]]
        return safe_sql, SQLResult(
            columns=columns, rows=rows, row_count=len(rows), truncated=truncated
        )


def _jsonable(value):
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    return value
