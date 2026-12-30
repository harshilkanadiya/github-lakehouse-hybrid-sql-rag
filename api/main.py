"""FastAPI service: POST /ask, GET /health, GET /stats, with optional Arize Phoenix tracing.

    uvicorn api.main:app --port 8000        (or: make api)

When PHOENIX_COLLECTOR_ENDPOINT is set (e.g. http://localhost:6006/v1/traces), every request is
traced through OpenTelemetry: each LangGraph node and LLM call becomes a span with its latency
and token counts, visible in the Phoenix UI.
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from agent.config import LLM_MODEL, PHOENIX_COLLECTOR_ENDPOINT, WAREHOUSE_PATH
from agent.schemas import AgentResponse, AskRequest

log = logging.getLogger("api")


def setup_tracing() -> bool:
    if not PHOENIX_COLLECTOR_ENDPOINT:
        return False
    from phoenix.otel import register

    register(
        project_name="oss-intel-agent",
        endpoint=PHOENIX_COLLECTOR_ENDPOINT,
        batch=True,
        auto_instrument=True,  # LangChain/LangGraph spans via OpenInference
        verbose=False,
    )
    log.info("tracing to %s", PHOENIX_COLLECTOR_ENDPOINT)
    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.tracing = setup_tracing()
    if getattr(app.state, "agent", None) is None:  # tests inject their own agent
        from agent.service import build_agent

        agent = build_agent()
        # Load the embedding model and the reranker now, not on the first user's request.
        agent.retriever.search("warm up", top_k=1)
        app.state.agent = agent
    # One question at a time: the agent shares one Postgres connection and one model copy.
    app.state.lock = threading.Lock()
    yield
    retriever = getattr(app.state.agent, "retriever", None)
    if retriever is not None and hasattr(retriever, "close"):
        retriever.close()


app = FastAPI(
    title="OSS Engineering Intelligence API",
    description="Ask questions about 8 open-source repos: SQL analytics, cited RAG, or both.",
    version="0.6.0",
    lifespan=lifespan,
)


@app.post("/ask", response_model=AgentResponse)
def ask(body: AskRequest, request: Request) -> AgentResponse:
    agent = request.app.state.agent
    with request.app.state.lock:
        try:
            return agent.ask(body.question, body.filters)
        except Exception as exc:  # the LLM or a database failed: say which, don't leak a trace
            log.exception("ask failed")
            raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}") from exc


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    checks: dict[str, Any] = {"warehouse": WAREHOUSE_PATH.is_file(), "llm_model": LLM_MODEL}
    retriever = getattr(request.app.state.agent, "retriever", None)
    try:
        retriever.conn.execute("select 1")
        checks["postgres"] = True
    except Exception:
        checks["postgres"] = False
    checks["tracing"] = bool(getattr(request.app.state, "tracing", False))
    ok = checks["warehouse"] and checks["postgres"]
    return {"status": "ok" if ok else "degraded", "checks": checks}


@app.get("/stats")
def stats(request: Request) -> dict[str, Any]:
    """What the assistant knows: data range, mart sizes and the vector index."""
    facts = request.app.state.agent.facts
    out: dict[str, Any] = {
        "data_from": facts.first_day,
        "data_to": facts.last_day,
        "repos": facts.repos,
    }
    import duckdb

    con = duckdb.connect(str(WAREHOUSE_PATH), read_only=True)
    try:
        out["mart_rows"] = {
            table: con.execute(f"select count(*) from {table}").fetchall()[0][0]
            for table in ("mart_repo_daily_health", "mart_pr_velocity", "mart_rag_documents")
        }
    finally:
        con.close()
    conn = request.app.state.agent.retriever.conn
    out["vector_index"] = {
        "chunks": conn.execute("select count(*) from rag_chunks").fetchone()[0],
        "documents": conn.execute("select count(*) from vector_sync_state").fetchone()[0],
    }
    last = conn.execute(
        "select finished_at, docs_total, skip_rate from vector_sync_runs "
        "order by run_id desc limit 1"
    ).fetchone()
    out["last_vector_sync"] = (
        {"finished_at": last[0], "docs_total": last[1], "skip_rate": float(last[2])}
        if last
        else None
    )
    return out
