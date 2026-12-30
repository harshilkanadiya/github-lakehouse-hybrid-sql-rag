"""The contract between dbt and the agent, checked on a real built warehouse.

Runs only when WAREHOUSE_FOR_TESTS points at a warehouse.duckdb (CI builds one from the
fixtures in tests/fixtures/data); skipped otherwise.
"""

import os
from pathlib import Path

import pytest

from agent.config import ALLOWED_TABLES
from agent.sql_guardrail import SQLExecutor
from agent.tools import load_warehouse_facts
from eval.metrics import load_golden

WAREHOUSE = os.getenv("WAREHOUSE_FOR_TESTS")
pytestmark = pytest.mark.skipif(
    not WAREHOUSE, reason="set WAREHOUSE_FOR_TESTS to a built warehouse.duckdb"
)


@pytest.fixture(scope="module")
def warehouse() -> Path:
    path = Path(WAREHOUSE)
    assert path.is_file(), f"{path} does not exist: run dbt build first"
    return path


def test_every_table_the_agent_may_query_exists_and_has_rows(warehouse):
    import duckdb

    con = duckdb.connect(str(warehouse), read_only=True)
    try:
        for table in [*ALLOWED_TABLES, "mart_rag_documents"]:
            assert con.execute(f"select count(*) from {table}").fetchone()[0] > 0, table
    finally:
        con.close()


def test_agent_can_describe_the_warehouse(warehouse):
    facts = load_warehouse_facts(warehouse)
    assert len(facts.repos) == 8 and facts.first_day <= facts.last_day
    for table in ALLOWED_TABLES:
        assert table in facts.schema_text


@pytest.mark.parametrize(
    "case", [c for c in load_golden() if "gold_sql" in c], ids=lambda c: c["id"]
)
def test_every_gold_query_runs_through_the_guardrail(warehouse, case):
    # Column names in the eval set and the prompts must match what dbt actually builds.
    SQLExecutor(warehouse).run(case["gold_sql"])
