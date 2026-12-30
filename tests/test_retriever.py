"""Retriever: pure fusion helpers, plus BM25, filters and modes on a real Postgres.

The Postgres tests run only when the database from docker-compose is reachable (`make up`).
They use a throwaway schema and fake models, so they are fast and deterministic.
"""

import uuid
from datetime import date, datetime

import pytest

from rag.retriever import Filters, HybridRetriever, cap_per_doc, rrf_fuse
from rag.sync_vectors import PgVectorStore, sync

DIM = 4

# Each document gets a hand-made vector so the dense ranking is known in advance.
VECTORS = {
    "gpu": [1.0, 0.0, 0.0, 0.0],
    "sql": [0.0, 1.0, 0.0, 0.0],
    "sched": [0.0, 0.0, 1.0, 0.0],
    "other": [0.0, 0.0, 0.0, 1.0],
}


def test_rrf_rewards_items_found_by_both_lists():
    fused = rrf_fuse([["a", "b", "c"], ["c", "a", "d"]], k=60)
    assert [item for item, _ in fused] == ["a", "c", "b", "d"]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_ties_are_broken_deterministically():
    assert [i for i, _ in rrf_fuse([["x"], ["y"]])] == ["x", "y"]


def test_cap_per_doc_keeps_order_and_limits_each_document():
    ranked = [("d1#0", 0.9), ("d1#1", 0.8), ("d1#2", 0.7), ("d2#0", 0.6)]
    doc_of = {"d1#0": "d1", "d1#1": "d1", "d1#2": "d1", "d2#0": "d2"}
    assert cap_per_doc(ranked, doc_of, per_doc=2) == [("d1#0", 0.9), ("d1#1", 0.8), ("d2#0", 0.6)]


# --------------------------------------------------------------------------- real Postgres


class TopicEmbedder:
    """Fake model: a text's vector is the topic named in it (documents and queries alike)."""

    model_name = "topic-fake"

    def count_tokens(self, text):
        return len(text.split())

    def _vector(self, text):
        for topic, vector in VECTORS.items():
            if f"topic:{topic}" in text:
                return vector
        return VECTORS["other"]

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


class LengthReranker:
    """Fake cross-encoder: prefers the longest passage, so its effect is easy to see."""

    def score(self, query, passages):
        return [float(len(p)) for p in passages]


def doc(n, repo, created, text):
    return {
        "doc_id": f"issue:{repo}#{n}",
        "repo_name": repo,
        "doc_type": "issue_thread",
        "issue_number": n,
        "created_at": datetime.fromisoformat(created),
        "url": f"https://github.com/{repo}/issues/{n}",
        "title": f"issue {n}",
        "content_text": text,
        "content_hash": f"h{n}-{len(text)}",
    }


DOCS = [
    doc(1, "vllm-project/vllm", "2025-01-06", "topic:gpu CUDA out of memory while loading weights"),
    doc(2, "pytorch/pytorch", "2025-01-07", "topic:gpu memory allocator fragmentation " * 3),
    doc(3, "duckdb/duckdb", "2025-01-07", "topic:sql window function returns wrong memory total"),
    doc(4, "apache/airflow", "2025-01-08", "topic:sched scheduler stuck, tasks never queued"),
    # "memory" appears in many documents (low IDF); "zebra" only here (high IDF).
    doc(5, "duckdb/duckdb", "2025-01-08", "topic:other zebra crossing memory memory memory"),
]


@pytest.fixture(scope="module")
def retriever():
    psycopg = pytest.importorskip("psycopg")
    from rag.config import postgres_dsn

    try:
        conn = psycopg.connect(postgres_dsn(), connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("Postgres is not running (start it with `make up`)")
    schema = f"test_retr_{uuid.uuid4().hex[:8]}"
    store = PgVectorStore(conn, dim=DIM, schema=schema)
    store.ensure_schema()
    sync(DOCS, store, TopicEmbedder())
    r = HybridRetriever(conn, TopicEmbedder(), reranker=LengthReranker(), schema=schema)
    yield r
    conn.execute(f"drop schema {schema} cascade")
    conn.close()


def ids(result):
    return [c.doc_id.split("#")[-1] for c in result.chunks]


def test_dense_follows_vector_similarity(retriever):
    result = retriever.search("topic:sched why is nothing running", mode="dense", top_k=1)
    assert ids(result) == ["4"]
    assert result.chunks[0].score == pytest.approx(1.0)


def test_bm25_rare_words_beat_repeated_common_words(retriever):
    # Doc 5 says "memory" 3 times but "zebra" once; docs 1-3 say "memory" too.
    result = retriever.search("zebra memory", mode="sparse")
    assert ids(result)[0] == "5"
    assert set(ids(result)) == {"1", "2", "3", "5"}  # any word may match (OR)


def test_bm25_ignores_words_missing_from_the_corpus(retriever):
    assert retriever.search("unicorn", mode="sparse").chunks == []


def test_hybrid_fuses_both_lists(retriever):
    result = retriever.search("topic:sched zebra", mode="hybrid", top_k=2)
    # dense #1 is doc 4, BM25 #1 is doc 5: RRF puts both on top.
    assert set(ids(result)) == {"4", "5"}
    assert all(c.dense_rank or c.sparse_rank for c in result.chunks)


def test_rerank_reorders_the_fused_candidates(retriever):
    result = retriever.search("topic:gpu memory", mode="hybrid_rerank", top_k=2)
    assert ids(result)[0] == "2"  # the longest passage wins with the fake reranker
    assert "rerank" in result.timings_ms


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid", "hybrid_rerank"])
def test_filters_apply_in_every_mode(retriever, mode):
    repo_only = retriever.search("topic:gpu memory", Filters(repos=["duckdb/duckdb"]), mode=mode)
    assert {c.repo_name for c in repo_only.chunks} == {"duckdb/duckdb"}

    jan7 = Filters(date_from=date(2025, 1, 7), date_to=date(2025, 1, 7))
    dated = retriever.search("topic:gpu memory", jan7, mode=mode)
    assert dated.chunks and {c.created_at.date() for c in dated.chunks} == {date(2025, 1, 7)}


def test_unknown_mode_is_rejected(retriever):
    with pytest.raises(ValueError, match="mode"):
        retriever.search("x", mode="magic")
