"""The agent as an explicit LangGraph state machine.

    question ─► route ─┬─ sql ────► generate_sql ─► execute_sql ─┬─► synthesize ─► verify ─► answer
                       │                ▲   (error, < 2 retries) │
                       │                └────────────────────────┤
                       ├─ hybrid ─► (same SQL steps) ────────────┴─► retrieve ─┐
                       └─ rag ─────────────────────────────────────► retrieve ─┴─► synthesize ...

- route: structured LLM output (sql | rag | hybrid) plus the repos the question names.
- generate_sql / execute_sql: Text-to-SQL; the guardrail rejects anything unsafe and errors are
  fed back to the LLM for up to 2 more attempts.
- retrieve: hybrid search (Phase 5), narrowed by the user's filters, the repos the question
  names and, for hybrid questions, the repos and dates the SQL result points at.
- synthesize: writes the answer from the SQL rows and passages only, citing passages as [n]
  with a quote; abstains without calling the LLM when retrieval found nothing convincing.
- verify: deterministic check that every citation points at a retrieved passage and that its
  quote really appears in it; anything else is dropped.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any, TypedDict

from agent.config import ABSTAIN_SCORE_THRESHOLD, RAG_TOP_K, SQL_MAX_RETRIES
from agent.llm import LLM
from agent.schemas import (
    AgentResponse,
    AskFilters,
    Citation,
    GeneratedSQL,
    RouteDecision,
    SQLResult,
    SynthesizedAnswer,
    Usage,
)
from agent.sql_guardrail import SQLExecutor, UnsafeSQLError
from agent.tools import (
    WarehouseFacts,
    filters_from_sql,
    normalize_repos,
    result_as_markdown,
)

# --------------------------------------------------------------------------- prompts

ROUTER_PROMPT = """You route questions about 8 open-source GitHub repositories to the right tool.
- sql: the answer is a number, ranking, trend or comparison from activity data (issues, bugs,
  pull requests, merge times, review times, contributors, retention).
- rag: the answer is in what people wrote: issue discussions or release notes (errors, causes,
  workarounds, breaking changes, what a release changed).
- hybrid: needs both, e.g. find when or where something happened with numbers, then explain it
  from the discussions ("why did bugs spike in X", "what were the slowest-merging repos
  struggling with").
List the repos the question is about, using these names: {repos}.
For rag and hybrid, also write a short search query with the topic words a matching issue or
release note would contain."""

SQL_PROMPT = """You write one DuckDB SELECT query that answers the question from these tables.

{facts}

Rules: one SELECT statement only, no semicolon, only the tables above. Use exact repo names.
Round decimals to 2 places. Return the columns a reader needs (always include repo_name when
comparing repos). If the question is about a period, filter on the date column.{hybrid_hint}"""

HYBRID_HINT = """
This query will also be used to find related discussions, so put the row that answers the
question first and include repo_name. Answer exactly what is asked: for a total over the period,
aggregate per repo (one row per repo, no date column); add event_date or week_start only when
the question is about a specific day or week."""

SYNTH_PROMPT = """You answer questions about open-source GitHub repositories for engineers.
Use ONLY the SQL result and the numbered passages below; never add outside knowledge.
- Put [n] after each statement that comes from passage n, and add a citation with the passage
  number and a short quote copied exactly from that passage (5-25 words).
- Numbers from the SQL result need no citation; state them precisely.
- If the passages describe the problem but contain no cause or fix, still answer: summarise
  what was reported, with citations, and say plainly that the discussion has no cause or fix.
- Set abstained to true when the question itself is not answered, even if you mention related
  facts (for example a forecast, or a period the data does not cover), and when the SQL result
  and passages have nothing relevant; then say briefly what is missing instead of guessing.
- Be concise: at most 6 sentences or a short list."""

ABSTAIN_NO_EVIDENCE = (
    "I could not find issue discussions or release notes that answer this question with "
    "enough confidence, so I won't guess."
)


# --------------------------------------------------------------------------- citation check

_MARKER = re.compile(r"\[(\d+)\]")


def _normalize(text: str) -> str:
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"[`*_]", "", text)
    return " ".join(text.split())


def verify_citations(
    synthesized: SynthesizedAnswer, chunks: list[Any]
) -> tuple[str, list[Citation], int]:
    """Keep only citations whose source exists and whose quote appears in that passage.

    Returns (answer with markers of unverified sources removed, citations, number dropped).
    """
    citations: list[Citation] = []
    dropped = 0
    for claim in synthesized.citations:
        if not 1 <= claim.source <= len(chunks):
            dropped += 1
            continue
        chunk = chunks[claim.source - 1]
        quote = claim.quote.strip().strip('"').strip()
        if not quote or _normalize(quote) not in _normalize(chunk.content):
            dropped += 1
            continue
        citations.append(
            Citation(
                source=claim.source,
                doc_id=chunk.doc_id,
                repo_name=chunk.repo_name,
                url=chunk.url,
                title=chunk.title,
                quote=quote,
            )
        )
    verified = {c.source for c in citations}
    answer = _MARKER.sub(
        lambda m: m.group(0) if int(m.group(1)) in verified else "", synthesized.answer
    )
    answer = re.sub(r"[ \t]+([.,;:])", r"\1", answer)
    return answer.strip(), citations, dropped


# --------------------------------------------------------------------------- state & graph


class AgentState(TypedDict, total=False):
    question: str
    user_filters: AskFilters | None
    route: str
    route_repos: list[str]
    search_query: str
    sql: str
    sql_attempts: int
    sql_error: str | None
    sql_attempt_errors: list[str]
    sql_executed: str | None
    sql_result: SQLResult | None
    retrieval_filters: AskFilters | None
    chunks: list[Any]
    best_score: float | None
    low_confidence: bool
    synthesized: SynthesizedAnswer | None
    answer: str
    abstained: bool
    citations: list[Citation]
    citations_dropped: int
    timings_ms: dict[str, float]


class Agent:
    """Builds the graph once; ask() runs one question through it."""

    def __init__(
        self,
        llm: LLM,
        executor: SQLExecutor,
        retriever: Any,
        facts: WarehouseFacts | Callable[[], WarehouseFacts],
    ):
        self.llm = llm
        self.executor = executor
        self.retriever = retriever
        self._facts = facts
        self.graph = self._build()

    @property
    def facts(self) -> WarehouseFacts:
        return self._facts() if callable(self._facts) else self._facts

    # -- nodes

    def _timed(self, state: AgentState, name: str, started: float) -> dict[str, float]:
        timings = dict(state.get("timings_ms") or {})
        timings[name] = round(timings.get(name, 0) + (time.perf_counter() - started) * 1000, 1)
        return timings

    def route(self, state: AgentState) -> AgentState:
        started = time.perf_counter()
        facts = self.facts
        decision = self.llm.structured(
            RouteDecision, ROUTER_PROMPT.format(repos=", ".join(facts.repos)), state["question"]
        )
        return {
            "route": decision.route,
            "route_repos": normalize_repos(decision.repos, facts.repos),
            "search_query": decision.search_query.strip() or state["question"],
            "sql_attempts": 0,
            "timings_ms": self._timed(state, "route", started),
        }

    def generate_sql(self, state: AgentState) -> AgentState:
        started = time.perf_counter()
        system = SQL_PROMPT.format(
            facts=self.facts.prompt_block(),
            hybrid_hint=HYBRID_HINT if state["route"] == "hybrid" else "",
        )
        user = state["question"]
        if state.get("sql_error"):
            user += (
                f"\n\nYour previous query failed.\nQuery: {state['sql']}\n"
                f"Error: {state['sql_error']}\nWrite a corrected query."
            )
        generated = self.llm.structured(GeneratedSQL, system, user)
        return {
            "sql": generated.sql.strip().rstrip(";"),
            "timings_ms": self._timed(state, "generate_sql", started),
        }

    def execute_sql(self, state: AgentState) -> AgentState:
        import duckdb

        started = time.perf_counter()
        attempts = state.get("sql_attempts", 0) + 1
        try:
            executed, result = self.executor.run(state["sql"])
        except (UnsafeSQLError, TimeoutError, duckdb.Error) as exc:
            return {
                "sql_attempts": attempts,
                "sql_error": f"{type(exc).__name__}: {exc}",
                "sql_attempt_errors": [
                    *(state.get("sql_attempt_errors") or []),
                    f"{type(exc).__name__}: {exc}",
                ],
                "timings_ms": self._timed(state, "execute_sql", started),
            }
        return {
            "sql_attempts": attempts,
            "sql_error": None,
            "sql_executed": executed,
            "sql_result": result,
            "timings_ms": self._timed(state, "execute_sql", started),
        }

    def after_sql(self, state: AgentState) -> str:
        if state.get("sql_error") and state["sql_attempts"] <= SQL_MAX_RETRIES:
            return "generate_sql"
        return "retrieve" if state["route"] == "hybrid" else "synthesize"

    def retrieve(self, state: AgentState) -> AgentState:
        from rag.retriever import Filters

        started = time.perf_counter()
        user = state.get("user_filters") or AskFilters()
        derived = AskFilters()
        if state["route"] == "hybrid" and state.get("sql_result") is not None:
            derived = filters_from_sql(state["sql_result"], self.facts.repos)
        named = state.get("route_repos") or []
        if len(named) == len(self.facts.repos):  # "which repo ..." names them all: no filter
            named = []
        applied = AskFilters(
            # The user's filter first, then what SQL found (hybrid), then what the question names.
            repos=user.repos or derived.repos or named or None,
            date_from=user.date_from or derived.date_from,
            date_to=user.date_to or derived.date_to,
        )
        query = state.get("search_query") or state["question"]
        result = self.retriever.search(query, Filters(**applied.model_dump()), top_k=RAG_TOP_K)
        if not result.chunks and (derived.date_from or derived.date_to):
            # The dates came from SQL, not the user: if nothing matches them, drop them.
            applied = AskFilters(
                repos=applied.repos, date_from=user.date_from, date_to=user.date_to
            )
            result = self.retriever.search(query, Filters(**applied.model_dump()), top_k=RAG_TOP_K)
        best = max((c.score for c in result.chunks), default=None)
        return {
            "chunks": result.chunks,
            "best_score": best,
            # A hybrid search already narrowed to the repo SQL found is relevant by
            # construction ("what were those issues about?" has no topic to score against).
            "low_confidence": best is None
            or (not derived.repos and best < ABSTAIN_SCORE_THRESHOLD),
            "retrieval_filters": applied,
            "timings_ms": self._timed(state, "retrieve", started),
        }

    def synthesize(self, state: AgentState) -> AgentState:
        started = time.perf_counter()
        route = state["route"]
        sql_result = state.get("sql_result")
        if route == "sql" and sql_result is None:
            return {
                "answer": "I could not build a working query for this question "
                f"({state.get('sql_error')}).",
                "abstained": True,
                "synthesized": None,
                "timings_ms": self._timed(state, "synthesize", started),
            }
        if route == "sql" and _is_empty(sql_result):
            facts = self.facts
            return {  # an empty result is "no data", not "zero": don't let the LLM spin it
                "answer": "The data has no rows for this question. It covers "
                f"{', '.join(facts.repos)} from {facts.first_day} to {facts.last_day}.",
                "abstained": True,
                "synthesized": None,
                "timings_ms": self._timed(state, "synthesize", started),
            }
        if route != "sql" and state.get("low_confidence") and sql_result is None:
            return {  # nothing to answer from: abstain without spending an LLM call
                "answer": ABSTAIN_NO_EVIDENCE,
                "abstained": True,
                "synthesized": None,
                "timings_ms": self._timed(state, "synthesize", started),
            }

        parts = [f"Question: {state['question']}"]
        if sql_result is not None:
            table = result_as_markdown(sql_result)
            parts.append(f"SQL query:\n{state['sql_executed']}\n\nSQL result:\n{table}")
        elif route != "rag":
            parts.append(f"SQL result: unavailable ({state.get('sql_error')})")
        chunks = state.get("chunks") or []
        if chunks and not state.get("low_confidence"):
            passages = []
            for i, chunk in enumerate(chunks, start=1):
                passages.append(f"[{i}] {chunk.url}\n{chunk.content[:2000]}")
            parts.append("Passages:\n\n" + "\n\n".join(passages))
        elif route != "sql":
            parts.append("Passages: none relevant were found.")
        synthesized = self.llm.structured(SynthesizedAnswer, SYNTH_PROMPT, "\n\n".join(parts))
        return {"synthesized": synthesized, "timings_ms": self._timed(state, "synthesize", started)}

    def verify(self, state: AgentState) -> AgentState:
        synthesized = state.get("synthesized")
        if synthesized is None:  # deterministic answer from synthesize
            return {"citations": [], "citations_dropped": 0}
        usable = [] if state.get("low_confidence") else (state.get("chunks") or [])
        answer, citations, dropped = verify_citations(synthesized, usable)
        return {
            "answer": answer,
            "abstained": synthesized.abstained,
            "citations": citations,
            "citations_dropped": dropped,
        }

    # -- graph

    def _build(self):
        from langgraph.graph import END, START, StateGraph

        graph = StateGraph(AgentState)
        graph.add_node("route", self.route)
        graph.add_node("generate_sql", self.generate_sql)
        graph.add_node("execute_sql", self.execute_sql)
        graph.add_node("retrieve", self.retrieve)
        graph.add_node("synthesize", self.synthesize)
        graph.add_node("verify", self.verify)

        graph.add_edge(START, "route")
        graph.add_conditional_edges(
            "route",
            lambda s: "retrieve" if s["route"] == "rag" else "generate_sql",
            ["retrieve", "generate_sql"],
        )
        graph.add_edge("generate_sql", "execute_sql")
        graph.add_conditional_edges(
            "execute_sql", self.after_sql, ["generate_sql", "retrieve", "synthesize"]
        )
        graph.add_edge("retrieve", "synthesize")
        graph.add_edge("synthesize", "verify")
        graph.add_edge("verify", END)
        return graph.compile()

    # -- public

    def ask(self, question: str, filters: AskFilters | None = None) -> AgentResponse:
        from langchain_core.callbacks import get_usage_metadata_callback

        from agent.config import LLM_PRICE_INPUT_PER_M, LLM_PRICE_OUTPUT_PER_M

        started = time.perf_counter()
        with get_usage_metadata_callback() as usage_cb:
            state: AgentState = self.graph.invoke({"question": question, "user_filters": filters})
        usage = Usage()
        for model_usage in usage_cb.usage_metadata.values():
            usage.input_tokens += model_usage.get("input_tokens", 0)
            usage.output_tokens += model_usage.get("output_tokens", 0)
        usage.llm_calls = getattr(self.llm, "calls", None) or _count_llm_calls(state)
        if LLM_PRICE_INPUT_PER_M or LLM_PRICE_OUTPUT_PER_M:
            usage.cost_usd = round(
                usage.input_tokens * LLM_PRICE_INPUT_PER_M / 1e6
                + usage.output_tokens * LLM_PRICE_OUTPUT_PER_M / 1e6,
                6,
            )
        attempts = state.get("sql_attempts", 0)
        return AgentResponse(
            question=question,
            route_used=state["route"],
            answer=state.get("answer", ""),
            abstained=state.get("abstained", False),
            low_confidence=bool(state.get("low_confidence")) and state["route"] != "sql",
            sql_executed=state.get("sql_executed"),
            sql_retries=max(attempts - 1, 0),
            sql_attempt_errors=state.get("sql_attempt_errors") or [],
            sql_error=state.get("sql_error")
            if state.get("sql_result") is None and attempts
            else None,
            sql_result=state.get("sql_result"),
            citations=state.get("citations", []),
            citations_dropped=state.get("citations_dropped", 0),
            retrieval_filters=state.get("retrieval_filters"),
            search_query=state.get("search_query") if "chunks" in state else None,
            retrieved_doc_ids=[c.doc_id for c in state.get("chunks") or []],
            best_score=state.get("best_score"),
            usage=usage,
            latency_ms=round((time.perf_counter() - started) * 1000),
            timings_ms=state.get("timings_ms", {}),
        )


def _is_empty(result: SQLResult | None) -> bool:
    """No rows, or only rows of NULLs (e.g. SUM over nothing)."""
    return result is not None and all(v is None for row in result.rows for v in row)


def _count_llm_calls(state: AgentState) -> int:
    """route + every SQL attempt + the synthesis call, if it happened."""
    return 1 + state.get("sql_attempts", 0) + (1 if state.get("synthesized") is not None else 0)
