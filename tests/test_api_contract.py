"""The HTTP contract of the API, with a stub agent (no LLM, no databases)."""

import pytest
from fastapi.testclient import TestClient

from agent.schemas import AgentResponse, AskFilters
from agent.tools import WarehouseFacts


class StubConn:
    def __init__(self, fail=False):
        self.fail = fail

    def execute(self, sql):
        if self.fail:
            raise RuntimeError("postgres down")
        return self


class StubRetriever:
    def __init__(self, fail=False):
        self.conn = StubConn(fail)


class StubAgent:
    def __init__(self, error=None, postgres_down=False):
        self.error = error
        self.retriever = StubRetriever(postgres_down)
        self.facts = WarehouseFacts("", ["vllm-project/vllm"], None, None)
        self.questions = []

    def ask(self, question, filters=None):
        self.questions.append((question, filters))
        if self.error:
            raise self.error
        return AgentResponse(
            question=question,
            route_used="sql",
            answer="vLLM merged the most PRs.",
            abstained=False,
            sql_executed="SELECT 1 LIMIT 100",
            latency_ms=12,
        )


@pytest.fixture
def client_for():
    from api.main import app

    def make(agent):
        app.state.agent = agent
        return TestClient(app)

    yield make
    app.state.agent = None


def test_ask_returns_the_agent_response(client_for):
    agent = StubAgent()
    with client_for(agent) as client:
        r = client.post(
            "/ask",
            json={
                "question": "Who merged the most PRs?",
                "filters": {"repos": ["vllm-project/vllm"]},
            },
        )
    assert r.status_code == 200
    body = r.json()
    assert body["route_used"] == "sql" and body["answer"] == "vLLM merged the most PRs."
    assert {"abstained", "citations", "sql_executed", "latency_ms", "usage"} <= set(body)
    assert agent.questions == [
        ("Who merged the most PRs?", AskFilters(repos=["vllm-project/vllm"]))
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "x" * 1001},
        {"question": "ok?", "filters": {"date_from": "soon"}},
    ],
)
def test_bad_requests_are_rejected(client_for, payload):
    with client_for(StubAgent()) as client:
        assert client.post("/ask", json=payload).status_code == 422


def test_agent_failures_become_502(client_for):
    with client_for(StubAgent(error=RuntimeError("LLM unavailable"))) as client:
        r = client.post("/ask", json={"question": "anything?"})
    assert r.status_code == 502 and "LLM unavailable" in r.json()["detail"]


def test_health_reports_degraded_when_postgres_is_down(client_for):
    with client_for(StubAgent(postgres_down=True)) as client:
        body = client.get("/health").json()
    assert body["status"] == "degraded" and body["checks"]["postgres"] is False
