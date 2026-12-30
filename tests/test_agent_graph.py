"""The LangGraph agent, end to end, with a scripted fake LLM and fake retriever.

The SQL step runs for real against a small DuckDB warehouse, so routing, the retry loop,
filters, abstention and the citation check are all exercised without any network.
"""

from datetime import date, datetime

import duckdb
import pytest

from agent.graph import Agent, verify_citations
from agent.schemas import (
    AskFilters,
    CitedClaim,
    GeneratedSQL,
    RouteDecision,
    SynthesizedAnswer,
)
from agent.sql_guardrail import SQLExecutor
from agent.tools import WarehouseFacts, filters_from_sql, normalize_repos
from rag.retriever import RetrievalResult, RetrievedChunk

REPOS = ["apache/airflow", "fastapi/fastapi", "vllm-project/vllm"]


class ScriptedLLM:
    """Returns the next scripted answer for each schema, and records every prompt."""

    def __init__(self, **script):
        self.script = {name: list(answers) for name, answers in script.items()}
        self.prompts: list[tuple[str, str, str]] = []

    def structured(self, schema, system, user):
        self.prompts.append((schema.__name__, system, user))
        return self.script[schema.__name__].pop(0)


def chunk(n, doc, text, score=0.9, repo="vllm-project/vllm"):
    return RetrievedChunk(
        chunk_id=f"{doc}#{n}",
        doc_id=doc,
        repo_name=repo,
        doc_type="issue_thread",
        issue_number=n,
        title=f"Issue {n}",
        url=f"https://github.com/{repo}/issues/{n}",
        created_at=datetime(2025, 1, 8),
        content=f"[{repo}] Issue #{n}: title\n{text}",
        score=score,
    )


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def search(self, query, filters=None, mode="hybrid_rerank", top_k=5):
        self.calls.append((query, filters))
        return RetrievalResult(query=query, mode=mode, filters=filters, chunks=self.chunks)


@pytest.fixture
def executor(tmp_path):
    path = tmp_path / "warehouse.duckdb"
    con = duckdb.connect(str(path))
    con.execute(
        "create table mart_repo_daily_health as select * from (values "
        "('vllm-project/vllm', date '2025-01-08', 10), ('apache/airflow', date '2025-01-07', 2)) "
        "as t(repo_name, event_date, bugs_opened)"
    )
    con.close()
    return SQLExecutor(path)


FACTS = WarehouseFacts(
    "Tables: mart_repo_daily_health(...)", REPOS, date(2025, 1, 6), date(2025, 1, 9)
)
TOP_BUG_SQL = (
    "SELECT repo_name, event_date, bugs_opened FROM mart_repo_daily_health "
    "ORDER BY bugs_opened DESC LIMIT 1"
)


def make_agent(llm, executor, chunks=()):
    return Agent(llm, executor, FakeRetriever(list(chunks)), FACTS)


def route(name, repos=(), query=""):
    return RouteDecision(route=name, repos=list(repos), search_query=query, reason="test")


def test_sql_route(executor):
    llm = ScriptedLLM(
        RouteDecision=[route("sql")],
        GeneratedSQL=[GeneratedSQL(sql=TOP_BUG_SQL + ";")],
        SynthesizedAnswer=[SynthesizedAnswer(answer="vLLM: 10 bugs.", abstained=False)],
    )
    response = make_agent(llm, executor).ask("Which repo opened the most bugs?")
    assert response.route_used == "sql"
    assert response.sql_result.rows == [["vllm-project/vllm", "2025-01-08", 10]]
    assert (response.sql_retries, response.usage.llm_calls) == (0, 3)
    assert response.answer == "vLLM: 10 bugs." and not response.abstained
    assert "2025-01-09" in llm.prompts[1][1]  # the SQL prompt knows what "today" is


def test_failed_sql_is_retried_with_the_error(executor):
    llm = ScriptedLLM(
        RouteDecision=[route("sql")],
        GeneratedSQL=[
            GeneratedSQL(sql="SELECT * FROM issues"),  # not an allowed table
            GeneratedSQL(sql=TOP_BUG_SQL),
        ],
        SynthesizedAnswer=[SynthesizedAnswer(answer="ok", abstained=False)],
    )
    response = make_agent(llm, executor).ask("Most bugs?")
    assert response.sql_retries == 1 and response.sql_error is None
    retry_prompt = llm.prompts[2][2]
    assert "SELECT * FROM issues" in retry_prompt and "not allowed" in retry_prompt


def test_gives_up_after_two_retries(executor):
    bad = [GeneratedSQL(sql="DROP TABLE mart_repo_daily_health")] * 3
    llm = ScriptedLLM(RouteDecision=[route("sql")], GeneratedSQL=bad)
    response = make_agent(llm, executor).ask("Delete everything")
    assert response.abstained and response.sql_retries == 2
    assert "only SELECT queries are allowed, got DROP" in response.sql_error
    assert response.usage.llm_calls == 4  # route + 3 SQL attempts, no synthesis


def test_rag_abstains_without_an_llm_call_when_evidence_is_weak(executor):
    llm = ScriptedLLM(RouteDecision=[route("rag", query="sourdough")])
    agent = make_agent(llm, executor, [chunk(1, "issue:a", "unrelated", score=0.01)])
    response = agent.ask("How do I bake bread?")
    assert response.abstained and response.low_confidence
    assert response.citations == [] and response.usage.llm_calls == 1


def test_rag_uses_the_search_query_and_named_repos(executor):
    llm = ScriptedLLM(
        RouteDecision=[route("rag", repos=["vllm"], query="gpu out of memory")],
        SynthesizedAnswer=[SynthesizedAnswer(answer="Lower it [1].", abstained=False)],
    )
    agent = make_agent(llm, executor, [chunk(1, "issue:a", "lower gpu_memory_utilization")])
    response = agent.ask("Why does vLLM crash?")
    query, filters = agent.retriever.calls[0]
    assert query == "gpu out of memory" and filters.repos == ["vllm-project/vllm"]
    assert response.retrieval_filters.repos == ["vllm-project/vllm"]


def test_hybrid_narrows_retrieval_to_what_sql_found(executor):
    llm = ScriptedLLM(
        RouteDecision=[route("hybrid", repos=REPOS, query="bug report")],  # names every repo
        GeneratedSQL=[GeneratedSQL(sql=TOP_BUG_SQL)],
        SynthesizedAnswer=[SynthesizedAnswer(answer="ok", abstained=False)],
    )
    agent = make_agent(llm, executor, [chunk(1, "issue:a", "crash")])
    agent.ask("Which repo had the most bugs and why?")
    _, filters = agent.retriever.calls[0]
    assert filters.repos == ["vllm-project/vllm"]  # from the SQL row, not all 8 repos
    assert (filters.date_from, filters.date_to) == (date(2025, 1, 5), date(2025, 1, 15))


def test_user_filters_win(executor):
    llm = ScriptedLLM(
        RouteDecision=[route("rag", repos=["vllm"], query="x")],
        SynthesizedAnswer=[SynthesizedAnswer(answer="ok", abstained=False)],
    )
    agent = make_agent(llm, executor, [chunk(1, "issue:a", "text")])
    agent.ask("anything", AskFilters(repos=["apache/airflow"], date_to=date(2025, 1, 7)))
    _, filters = agent.retriever.calls[0]
    assert filters.repos == ["apache/airflow"] and filters.date_to == date(2025, 1, 7)


def test_unverifiable_citations_are_dropped(executor):
    chunks = [chunk(1, "issue:a", "Set enforce_eager to avoid the CUDA graph OOM.")]
    llm = ScriptedLLM(
        RouteDecision=[route("rag", query="oom")],
        SynthesizedAnswer=[
            SynthesizedAnswer(
                answer="Use eager mode [1]. Buy a bigger GPU [2]. Restart often [1].",
                citations=[
                    CitedClaim(source=1, quote="set enforce_eager to avoid the CUDA graph OOM"),
                    CitedClaim(source=2, quote="buy a bigger GPU"),  # no passage 2
                    CitedClaim(source=1, quote="restart the server every hour"),  # not in it
                ],
                abstained=False,
            )
        ],
    )
    response = make_agent(llm, executor, chunks).ask("How to avoid OOM?")
    assert [c.quote for c in response.citations] == [
        "set enforce_eager to avoid the CUDA graph OOM"
    ]
    assert response.citations[0].url == "https://github.com/vllm-project/vllm/issues/1"
    assert response.citations_dropped == 2
    assert response.answer == "Use eager mode [1]. Buy a bigger GPU. Restart often [1]."


def test_quote_matching_ignores_case_spacing_and_markdown():
    chunks = [chunk(1, "issue:a", "Run   `vllm serve` with\n**--enforce-eager**.")]
    answer = SynthesizedAnswer(
        answer="x [1]",
        citations=[CitedClaim(source=1, quote="run vllm serve with --enforce-eager")],
        abstained=False,
    )
    _, citations, dropped = verify_citations(answer, chunks)
    assert len(citations) == 1 and dropped == 0


def test_normalize_repos_accepts_short_names():
    assert normalize_repos(["FastAPI", "apache/airflow", "nope"], REPOS) == [
        "fastapi/fastapi",
        "apache/airflow",
    ]


def test_filters_from_sql_follow_the_top_row():
    from agent.schemas import SQLResult

    result = SQLResult(
        columns=["repo_name", "event_date", "bugs"],
        rows=[
            ["vllm-project/vllm", "2025-01-08", 10],
            ["apache/airflow", "2025-01-01", 9],
            ["vllm-project/vllm", "2025-01-07", 8],
        ],
        row_count=3,
    )
    filters = filters_from_sql(result, REPOS)
    assert filters.repos == ["vllm-project/vllm"]  # the answer, not every repo in the result
    assert (filters.date_from, filters.date_to) == (date(2025, 1, 4), date(2025, 1, 15))


def test_hybrid_keeps_low_scoring_passages_from_the_repo_sql_found(executor):
    # "What were those bug reports about?" has no topic, so reranker scores are low; the
    # passages are still the right evidence because SQL picked the repo and the days.
    llm = ScriptedLLM(
        RouteDecision=[route("hybrid", query="bug reports")],
        GeneratedSQL=[GeneratedSQL(sql=TOP_BUG_SQL)],
        SynthesizedAnswer=[
            SynthesizedAnswer(
                answer="A crash [1].",
                citations=[CitedClaim(source=1, quote="crash on startup")],
                abstained=False,
            )
        ],
    )
    agent = make_agent(llm, executor, [chunk(1, "issue:a", "crash on startup", score=0.02)])
    response = agent.ask("Which repo had the most bugs and what were they?")
    assert not response.low_confidence and len(response.citations) == 1


def test_empty_sql_result_means_no_data_not_zero(executor):
    llm = ScriptedLLM(
        RouteDecision=[route("sql")],
        GeneratedSQL=[
            GeneratedSQL(
                sql="SELECT sum(bugs_opened) FROM mart_repo_daily_health "
                "WHERE repo_name = 'tensorflow/tensorflow'"
            )
        ],
    )
    response = make_agent(llm, executor).ask("How many bugs did tensorflow open?")
    assert response.abstained and "no rows" in response.answer
    assert "2025-01-06" in response.answer and response.usage.llm_calls == 2  # no synthesis
