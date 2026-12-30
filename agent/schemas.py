"""Pydantic contracts: what the LLM must return at each step, and what the API returns."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

Route = Literal["sql", "rag", "hybrid"]


# --------------------------------------------------------------------------- LLM outputs


class RouteDecision(BaseModel):
    """The router's structured output."""

    route: Route = Field(
        description=(
            "sql: answerable from numbers in the marts (counts, rates, trends, rankings). "
            "rag: needs what people wrote in issues or release notes (reasons, workarounds, "
            "errors, changes). hybrid: needs both, e.g. find a spike with SQL, then explain it."
        )
    )
    repos: list[str] = Field(
        default_factory=list,
        description="Full repo names (owner/name) the question is about, if any.",
    )
    search_query: str = Field(
        default="",
        description=(
            "For rag/hybrid: a short keyword-rich query for searching issue discussions and "
            "release notes, about the topic only (no counts or rankings), e.g. 'async "
            "middleware streaming response error'. Empty for sql."
        ),
    )
    reason: str = Field(description="One short sentence explaining the choice.")


class GeneratedSQL(BaseModel):
    sql: str = Field(description="One DuckDB SELECT statement, no trailing semicolon.")


class CitedClaim(BaseModel):
    source: int = Field(description="The [n] number of the context passage.")
    quote: str = Field(description="A short exact quote (5-25 words) copied from that passage.")


class SynthesizedAnswer(BaseModel):
    answer: str = Field(description="The answer, with [n] markers after claims from passages.")
    citations: list[CitedClaim] = Field(default_factory=list)
    abstained: bool = Field(
        description="True if the data and passages do not contain enough to answer."
    )


# --------------------------------------------------------------------------- API


class AskFilters(BaseModel):
    repos: list[str] | None = None
    date_from: date | None = None
    date_to: date | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    filters: AskFilters | None = None


class Citation(BaseModel):
    source: int  # the [n] used in the answer
    doc_id: str
    repo_name: str
    url: str | None
    title: str | None
    quote: str


class SQLResult(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool = False  # True when the row cap was hit


class Usage(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None


class AgentResponse(BaseModel):
    question: str
    route_used: Route
    answer: str
    abstained: bool
    low_confidence: bool = False  # best reranker score was below the abstention threshold
    sql_executed: str | None = None
    sql_retries: int = 0
    sql_error: str | None = None  # set when every SQL attempt failed
    sql_attempt_errors: list[str] = Field(default_factory=list)  # why each retried attempt failed
    sql_result: SQLResult | None = None
    citations: list[Citation] = Field(default_factory=list)
    citations_dropped: int = 0  # citations removed by the verifier (bad source or fake quote)
    retrieval_filters: AskFilters | None = None
    search_query: str | None = None  # what was searched (the router rewrites the question)
    retrieved_doc_ids: list[str] = Field(default_factory=list)  # in rank order, one per chunk
    best_score: float | None = None  # top reranker score: what the abstention threshold sees
    usage: Usage = Field(default_factory=Usage)
    latency_ms: int
    timings_ms: dict[str, float] = Field(default_factory=dict)
