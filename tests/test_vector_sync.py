"""Incremental vector sync: unit tests on an in-memory store, plus a real Postgres test.

The Postgres test runs only when the database from docker-compose is reachable (`make up`).
"""

import hashlib
import uuid

import pytest

from rag.chunker import whitespace_token_count
from rag.sync_vectors import PgVectorStore, plan_sync, sync

DIM = 8


class FakeEmbedder:
    def __init__(self, model_name: str = "fake-model"):
        self.model_name = model_name
        self.calls: list[int] = []

    def count_tokens(self, text: str) -> int:
        return whitespace_token_count(text)

    def embed_documents(self, texts):
        self.calls.append(len(texts))
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()
            vectors.append([b / 255 for b in digest[:DIM]])
        return vectors


class MemoryStore:
    def __init__(self):
        self.chunks: dict[str, dict] = {}
        self.state: dict[str, tuple[str, str]] = {}
        self.runs: list[dict] = []
        self.stats_refreshes: list[bool] = []

    def synced_state(self):
        return dict(self.state)

    def replace_documents(self, docs, chunks, vectors, model_name):
        ids = {d["doc_id"] for d in docs}
        self.chunks = {k: v for k, v in self.chunks.items() if v["doc_id"] not in ids}
        for chunk, vector in zip(chunks, vectors, strict=True):
            self.chunks[chunk.chunk_id] = {"doc_id": chunk.doc_id, "vector": list(vector)}
        for doc in docs:
            self.state[doc["doc_id"]] = (doc["content_hash"], model_name)

    def delete_documents(self, doc_ids):
        self.chunks = {k: v for k, v in self.chunks.items() if v["doc_id"] not in doc_ids}
        for doc_id in doc_ids:
            self.state.pop(doc_id, None)

    def record_run(self, stats):
        self.runs.append(dict(stats))

    def refresh_search_stats(self, force=False):
        self.stats_refreshes.append(force)


def doc(n: int, text: str = "short body") -> dict:
    return {
        "doc_id": f"issue:duckdb/duckdb#{n}",
        "repo_name": "duckdb/duckdb",
        "doc_type": "issue_thread",
        "issue_number": n,
        "created_at": None,
        "url": f"https://github.com/duckdb/duckdb/issues/{n}",
        "title": f"Issue {n}",
        "content_text": text,
        "content_hash": hashlib.md5(text.encode()).hexdigest(),
    }


def test_plan_sync_sorts_documents_into_four_groups():
    plan = plan_sync(
        current={"a": "h1", "b": "h2", "c": "new-hash"},
        synced={"b": ("h2", "m"), "c": ("old-hash", "m"), "gone": ("h9", "m")},
        index_version="m",
    )
    assert (plan.new, plan.changed, plan.unchanged, plan.deleted) == (["a"], ["c"], ["b"], ["gone"])
    assert plan.skip_rate == pytest.approx(1 / 3)


def test_plan_sync_treats_a_new_model_or_chunker_as_a_change():
    plan = plan_sync({"a": "h1"}, {"a": ("h1", "model|chunker-v1")}, "model|chunker-v2")
    assert plan.changed == ["a"]


def test_changing_the_chunker_re_embeds_everything(monkeypatch):
    store, embedder = MemoryStore(), FakeEmbedder()
    sync([doc(1), doc(2)], store, embedder)
    monkeypatch.setattr("rag.sync_vectors.CHUNKER_VERSION", "chunker-v99")
    stats = sync([doc(1), doc(2)], store, embedder)
    assert (stats["docs_changed"], stats["chunks_written"]) == (2, 2)


def test_first_run_embeds_everything_second_run_skips_everything():
    docs = [doc(i) for i in range(10)]
    store, embedder = MemoryStore(), FakeEmbedder()

    first = sync(docs, store, embedder, batch_docs=4)
    assert (first["docs_new"], first["chunks_written"], first["skip_rate"]) == (10, 10, 0.0)
    assert embedder.calls == [4, 4, 2]  # committed in batches of 4 documents

    second = sync(docs, store, embedder)
    assert (second["docs_unchanged"], second["chunks_written"], second["skip_rate"]) == (10, 0, 1.0)
    assert embedder.calls == [4, 4, 2]  # the model was not called again
    assert len(store.runs) == 2
    # BM25 statistics: rebuilt after the run that wrote chunks, only checked after the other.
    assert store.stats_refreshes == [True, False]


def test_only_changed_documents_are_re_embedded_and_old_chunks_removed():
    long_text = "\n\n".join(" ".join(f"w{p}x{i}" for i in range(300)) for p in range(4))
    docs = [doc(1, long_text), doc(2)]
    store, embedder = MemoryStore(), FakeEmbedder()
    sync(docs, store, embedder)
    assert sum(c["doc_id"] == docs[0]["doc_id"] for c in store.chunks.values()) > 1

    docs[0] = doc(1, "now a short body")  # shorter new version: fewer chunks
    stats = sync(docs, store, embedder)
    assert (stats["docs_changed"], stats["docs_unchanged"], stats["chunks_written"]) == (1, 1, 1)
    assert sorted(store.chunks) == ["issue:duckdb/duckdb#1#0", "issue:duckdb/duckdb#2#0"]


def test_documents_removed_from_the_mart_are_deleted():
    store, embedder = MemoryStore(), FakeEmbedder()
    sync([doc(1), doc(2)], store, embedder)
    stats = sync([doc(1)], store, embedder)
    assert stats["docs_deleted"] == 1
    assert list(store.state) == ["issue:duckdb/duckdb#1"]
    assert all(c["doc_id"] == "issue:duckdb/duckdb#1" for c in store.chunks.values())


def test_dry_run_writes_nothing():
    store, embedder = MemoryStore(), FakeEmbedder()
    stats = sync([doc(1)], store, embedder, dry_run=True)
    assert stats["docs_new"] == 1
    assert (store.chunks, store.state, store.runs, embedder.calls) == ({}, {}, [], [])


def test_duplicate_doc_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        sync([doc(1), doc(1)], MemoryStore(), FakeEmbedder())


# --------------------------------------------------------------------------- real Postgres


@pytest.fixture
def pg_store():
    psycopg = pytest.importorskip("psycopg")
    from rag.config import postgres_dsn

    try:
        conn = psycopg.connect(postgres_dsn(), connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("Postgres is not running (start it with `make up`)")
    schema = f"test_rag_{uuid.uuid4().hex[:8]}"
    store = PgVectorStore(conn, dim=DIM, schema=schema)
    store.ensure_schema()
    yield store
    store.conn.execute(f"drop schema {schema} cascade")  # the test may swap the connection
    store.conn.close()


def test_postgres_round_trip(pg_store):
    import psycopg
    from pgvector.psycopg import register_vector

    from rag.config import postgres_dsn

    embedder = FakeEmbedder()
    docs = [doc(1, "pgvector keeps the embeddings"), doc(2, "tsvector keeps the keywords")]
    assert sync(docs, pg_store, embedder)["chunks_written"] == 2
    pg_store.conn.close()  # the writes must be committed, not just visible to this session
    pg_store.conn = psycopg.connect(postgres_dsn(), autocommit=True)
    pg_store.conn.execute(f"set search_path to {pg_store.schema}, public")
    register_vector(pg_store.conn)
    assert sync(docs, pg_store, embedder)["skip_rate"] == 1.0

    with pg_store.conn.cursor() as cur:
        cur.execute(
            "select doc_id from rag_chunks where content_tsv @@ plainto_tsquery('english', %s)",
            ("keywords",),
        )
        assert cur.fetchall() == [("issue:duckdb/duckdb#2",)]
        cur.execute("select content from rag_chunks where doc_id = %s", (docs[0]["doc_id"],))
        query = embedder.embed_documents([cur.fetchone()[0]])[0]
        cur.execute(
            "select doc_id, embedding <=> %s::vector from rag_chunks order by 2 limit 1",
            (str(query),),
        )
        nearest, distance = cur.fetchone()
        assert nearest == docs[0]["doc_id"] and distance == pytest.approx(0, abs=1e-6)
        cur.execute("select count(*), min(skip_rate), max(skip_rate) from vector_sync_runs")
        assert cur.fetchone() == (2, 0, 1)
