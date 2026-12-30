"""Wires the real pieces together: Gemini (or another LLM), DuckDB, pgvector, the reranker."""

from __future__ import annotations

from pathlib import Path

from agent.config import WAREHOUSE_PATH
from agent.graph import Agent
from agent.llm import OpenAICompatibleLLM
from agent.sql_guardrail import SQLExecutor
from agent.tools import WarehouseFacts, load_warehouse_facts


class CachedFacts:
    """Warehouse facts, re-read only when dbt has rebuilt the warehouse file."""

    def __init__(self, warehouse: Path):
        self.warehouse = warehouse
        self._mtime: float | None = None
        self._facts: WarehouseFacts | None = None

    def __call__(self) -> WarehouseFacts:
        mtime = self.warehouse.stat().st_mtime
        if self._facts is None or mtime != self._mtime:
            self._facts, self._mtime = load_warehouse_facts(self.warehouse), mtime
        return self._facts


def build_agent(warehouse: Path = WAREHOUSE_PATH) -> Agent:
    from rag.retriever import HybridRetriever

    if not warehouse.is_file():
        raise FileNotFoundError(f"{warehouse} not found: run `make dbt` first")
    return Agent(
        llm=OpenAICompatibleLLM(),
        executor=SQLExecutor(warehouse),
        retriever=HybridRetriever.connect(),
        facts=CachedFacts(warehouse),
    )
