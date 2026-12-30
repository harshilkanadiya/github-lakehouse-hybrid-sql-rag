"""Incremental vector sync: mart_rag_documents (DuckDB) -> rag_chunks (Postgres + pgvector).

Each run compares every document's content_hash with the hash stored in vector_sync_state and
only re-chunks and re-embeds documents that are new or changed, or that were indexed with
another embedding model or chunker version (together: the index_version). Documents that
disappeared from the mart are deleted. Work is committed in small batches, so an interrupted
run loses nothing and the next run picks up where it stopped.
Every run is logged in vector_sync_runs, including its skip rate.

    python -m rag.sync_vectors              # normal incremental run
    python -m rag.sync_vectors --dry-run    # only show what would change
    python -m rag.sync_vectors --full-refresh
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from ingestion.config import setup_logging
from rag.chunker import (
    CHUNKER_VERSION,
    Chunk,
    TokenCounter,
    chunk_document,
    strip_control_chars,
)
from rag.config import EMBEDDING_DIM, MAX_CHUNKS_PER_DOC, WAREHOUSE_PATH, postgres_dsn

log = logging.getLogger("rag.sync_vectors")

DOCUMENT_COLUMNS = (
    "doc_id",
    "repo_name",
    "doc_type",
    "issue_number",
    "created_at",
    "url",
    "title",
    "content_text",
    "content_hash",
)


class EmbedderLike(Protocol):
    model_name: str

    def count_tokens(self, text: str) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...


class VectorStore(Protocol):
    def synced_state(self) -> dict[str, tuple[str, str]]: ...

    def replace_documents(
        self,
        docs: Sequence[Mapping[str, Any]],
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
        index_version: str,
    ) -> None: ...

    def delete_documents(self, doc_ids: Sequence[str]) -> None: ...

    def record_run(self, stats: Mapping[str, Any]) -> None: ...

    def refresh_search_stats(self, force: bool = False) -> None: ...


# --------------------------------------------------------------------------- planning


@dataclass
class SyncPlan:
    new: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)

    @property
    def to_embed(self) -> list[str]:
        return self.new + self.changed

    @property
    def skip_rate(self) -> float:
        """Share of current documents that did not need re-embedding."""
        total = len(self.new) + len(self.changed) + len(self.unchanged)
        return len(self.unchanged) / total if total else 1.0


def plan_sync(
    current: Mapping[str, str],
    synced: Mapping[str, tuple[str, str]],
    index_version: str,
    full_refresh: bool = False,
) -> SyncPlan:
    """current: doc_id -> content_hash; synced: doc_id -> (content_hash, index_version)."""
    plan = SyncPlan()
    for doc_id in sorted(current):
        if doc_id not in synced:
            plan.new.append(doc_id)
        elif full_refresh or synced[doc_id] != (current[doc_id], index_version):
            plan.changed.append(doc_id)
        else:
            plan.unchanged.append(doc_id)
    plan.deleted = sorted(set(synced) - set(current))
    return plan


# --------------------------------------------------------------------------- the sync


def sync(
    documents: Sequence[Mapping[str, Any]],
    store: VectorStore,
    embedder: EmbedderLike,
    *,
    count_tokens: TokenCounter | None = None,
    full_refresh: bool = False,
    dry_run: bool = False,
    batch_docs: int = 64,
) -> dict[str, Any]:
    started = time.perf_counter()
    started_at = datetime.now(UTC)
    index_version = f"{embedder.model_name}|{CHUNKER_VERSION}"
    by_id = {doc["doc_id"]: doc for doc in documents}
    if len(by_id) != len(documents):
        raise ValueError("mart_rag_documents has duplicate doc_id values")

    plan = plan_sync(
        {doc_id: doc["content_hash"] for doc_id, doc in by_id.items()},
        store.synced_state(),
        index_version,
        full_refresh=full_refresh,
    )
    stats: dict[str, Any] = {
        "started_at": started_at,
        "index_version": index_version,
        "full_refresh": full_refresh,
        "docs_total": len(by_id),
        "docs_new": len(plan.new),
        "docs_changed": len(plan.changed),
        "docs_unchanged": len(plan.unchanged),
        "docs_deleted": len(plan.deleted),
        "skip_rate": round(plan.skip_rate, 4),
        "chunks_written": 0,
        "docs_truncated": 0,
    }
    log.info(
        "plan: %d docs | %d new | %d changed | %d unchanged | %d deleted | skip rate %.1f%%",
        stats["docs_total"],
        stats["docs_new"],
        stats["docs_changed"],
        stats["docs_unchanged"],
        stats["docs_deleted"],
        100 * plan.skip_rate,
    )
    if dry_run:
        return stats

    count = count_tokens or embedder.count_tokens
    if plan.deleted:
        store.delete_documents(plan.deleted)

    to_embed = plan.to_embed
    for start in range(0, len(to_embed), batch_docs):
        batch = [by_id[doc_id] for doc_id in to_embed[start : start + batch_docs]]
        chunks: list[Chunk] = []
        for doc in batch:
            doc_chunks = chunk_document(doc, count)
            chunks.extend(doc_chunks)
            if len(doc_chunks) >= MAX_CHUNKS_PER_DOC:  # long pasted logs are cut here
                stats["docs_truncated"] += 1
        vectors = embedder.embed_documents([chunk.content for chunk in chunks])
        store.replace_documents(batch, chunks, vectors, index_version)
        stats["chunks_written"] += len(chunks)
        log.info(
            "embedded %d/%d docs (%d chunks so far)",
            min(start + batch_docs, len(to_embed)),
            len(to_embed),
            stats["chunks_written"],
        )

    # BM25 needs corpus-wide word statistics; rebuild them whenever the chunks changed.
    store.refresh_search_stats(force=bool(to_embed or plan.deleted))
    stats["finished_at"] = datetime.now(UTC)
    stats["seconds"] = round(time.perf_counter() - started, 2)
    store.record_run(stats)
    log.info(
        "done in %.1fs: %d chunks written for %d docs, %d docs deleted, skip rate %.1f%%",
        stats["seconds"],
        stats["chunks_written"],
        len(to_embed),
        len(plan.deleted),
        100 * plan.skip_rate,
    )
    return stats


# --------------------------------------------------------------------------- Postgres


class PgVectorStore:
    """rag_chunks + vector_sync_state + vector_sync_runs in Postgres with pgvector."""

    def __init__(self, conn, dim: int = EMBEDDING_DIM, schema: str = "public"):
        # Autocommit: every `with conn.transaction()` below is then a real, committed
        # transaction. Without it psycopg nests them as savepoints inside one implicit
        # transaction that is rolled back when the connection closes.
        conn.autocommit = True
        self.conn = conn
        self.dim = dim
        self.schema = schema

    @classmethod
    def connect(
        cls, dsn: str | None = None, dim: int = EMBEDDING_DIM, schema: str = "public"
    ) -> PgVectorStore:
        import psycopg

        conn = psycopg.connect(dsn or postgres_dsn(), connect_timeout=10)
        return cls(conn, dim=dim, schema=schema)

    def ensure_schema(self, recreate: bool = False) -> None:
        from pgvector.psycopg import register_vector
        from psycopg import sql

        schema = sql.Identifier(self.schema)
        with self.conn.cursor() as cur:
            cur.execute("create extension if not exists vector")
            cur.execute(sql.SQL("create schema if not exists {}").format(schema))
            cur.execute(sql.SQL("set search_path to {}, public").format(schema))
            if recreate:
                cur.execute(
                    "drop table if exists rag_chunks, vector_sync_state, "
                    "rag_term_stats, rag_corpus_stats"
                )
            cur.execute(
                sql.SQL(
                    """
                    create table if not exists rag_chunks (
                        chunk_id     text primary key,
                        doc_id       text not null,
                        chunk_index  integer not null,
                        repo_name    text not null,
                        doc_type     text not null,
                        issue_number integer,
                        title        text,
                        created_at   timestamptz,
                        url          text,
                        content      text not null,
                        token_count  integer not null,
                        embedding    vector({dim}) not null,
                        content_tsv  tsvector
                            generated always as (to_tsvector('english', content)) stored
                    )
                    """
                ).format(dim=sql.Literal(self.dim))
            )
            cur.execute(
                "create index if not exists idx_chunks_hnsw "
                "on rag_chunks using hnsw (embedding vector_cosine_ops)"
            )
            cur.execute(
                "create index if not exists idx_chunks_tsv on rag_chunks using gin (content_tsv)"
            )
            cur.execute(
                "create index if not exists idx_chunks_meta on rag_chunks (repo_name, created_at)"
            )
            cur.execute("create index if not exists idx_chunks_doc on rag_chunks (doc_id)")
            cur.execute(
                """
                create table if not exists vector_sync_state (
                    doc_id          text primary key,
                    content_hash    text not null,
                    index_version   text not null,  -- embedding model + chunker version
                    chunk_count     integer not null,
                    synced_at       timestamptz not null default now()
                )
                """
            )
            cur.execute(
                """
                create table if not exists vector_sync_runs (
                    run_id          bigint generated always as identity primary key,
                    started_at      timestamptz not null,
                    finished_at     timestamptz not null,
                    index_version   text not null,
                    full_refresh    boolean not null,
                    docs_total      integer not null,
                    docs_new        integer not null,
                    docs_changed    integer not null,
                    docs_unchanged  integer not null,
                    docs_deleted    integer not null,
                    docs_truncated  integer not null,
                    chunks_written  integer not null,
                    skip_rate       numeric(5, 4) not null,
                    seconds         numeric(10, 2) not null
                )
                """
            )
            # Corpus statistics for BM25 keyword search (see refresh_search_stats).
            cur.execute(
                "create table if not exists rag_term_stats "
                "(lexeme text primary key, doc_freq integer not null)"
            )
            cur.execute(
                """
                create table if not exists rag_corpus_stats (
                    chunk_count  integer not null,
                    avg_length   double precision not null,
                    refreshed_at timestamptz not null
                )
                """
            )
            cur.execute(
                "select format_type(atttypid, atttypmod) from pg_attribute "
                "where attrelid = 'rag_chunks'::regclass and attname = 'embedding'"
            )
            (column_type,) = cur.fetchone()
        if column_type != f"vector({self.dim})":
            raise RuntimeError(
                f"rag_chunks.embedding is {column_type} but the model makes vector({self.dim}) "
                "vectors: re-run with --recreate to rebuild the index for the new model"
            )
        register_vector(self.conn)

    def synced_state(self) -> dict[str, tuple[str, str]]:
        with self.conn.cursor() as cur:
            cur.execute("select doc_id, content_hash, index_version from vector_sync_state")
            return {doc_id: (content_hash, version) for doc_id, content_hash, version in cur}

    def replace_documents(self, docs, chunks, vectors, index_version) -> None:
        import numpy as np

        by_id = {doc["doc_id"]: doc for doc in docs}
        chunk_counts = {doc_id: 0 for doc_id in by_id}
        rows = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            doc = by_id[chunk.doc_id]
            chunk_counts[chunk.doc_id] += 1
            rows.append(
                (
                    chunk.chunk_id,
                    chunk.doc_id,
                    chunk.chunk_index,
                    doc["repo_name"],
                    doc["doc_type"],
                    doc.get("issue_number"),
                    strip_control_chars(doc.get("title") or "") or None,
                    doc.get("created_at"),
                    doc.get("url"),
                    chunk.content,
                    chunk.token_count,
                    np.asarray(vector, dtype=np.float32),
                )
            )
        with self.conn.transaction(), self.conn.cursor() as cur:
            # Delete first: a shorter new version must not leave old chunks behind.
            cur.execute("delete from rag_chunks where doc_id = any(%s)", (list(by_id),))
            cur.executemany(
                """
                insert into rag_chunks (chunk_id, doc_id, chunk_index, repo_name, doc_type,
                    issue_number, title, created_at, url, content, token_count, embedding)
                values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                rows,
            )
            cur.executemany(
                """
                insert into vector_sync_state
                    (doc_id, content_hash, index_version, chunk_count, synced_at)
                values (%s, %s, %s, %s, now())
                on conflict (doc_id) do update set
                    content_hash = excluded.content_hash,
                    index_version = excluded.index_version,
                    chunk_count = excluded.chunk_count,
                    synced_at = excluded.synced_at
                """,
                [
                    (doc_id, by_id[doc_id]["content_hash"], index_version, n)
                    for doc_id, n in chunk_counts.items()
                ],
            )

    def delete_documents(self, doc_ids) -> None:
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute("delete from rag_chunks where doc_id = any(%s)", (list(doc_ids),))
            cur.execute("delete from vector_sync_state where doc_id = any(%s)", (list(doc_ids),))

    def record_run(self, stats) -> None:
        columns = (
            "started_at",
            "finished_at",
            "index_version",
            "full_refresh",
            "docs_total",
            "docs_new",
            "docs_changed",
            "docs_unchanged",
            "docs_deleted",
            "docs_truncated",
            "chunks_written",
            "skip_rate",
            "seconds",
        )
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute(
                f"insert into vector_sync_runs ({', '.join(columns)}) "
                f"values ({', '.join(['%s'] * len(columns))})",
                [stats[c] for c in columns],
            )

    def refresh_search_stats(self, force: bool = False) -> None:
        """Rebuild the BM25 statistics: document frequency per word, chunk count, avg length.

        Without force, only builds them when missing (e.g. an index made before Phase 5).
        """
        with self.conn.cursor() as cur:
            cur.execute("select count(*) from rag_corpus_stats")
            if not force and cur.fetchone()[0] > 0:
                return
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute("truncate rag_term_stats, rag_corpus_stats")
            cur.execute(
                "insert into rag_term_stats (lexeme, doc_freq) "
                "select word, ndoc from ts_stat('select content_tsv from rag_chunks')"
            )
            cur.execute(
                "insert into rag_corpus_stats (chunk_count, avg_length, refreshed_at) "
                "select count(*), coalesce(avg(token_count), 0), now() from rag_chunks"
            )

    def close(self) -> None:
        self.conn.close()


# --------------------------------------------------------------------------- CLI


def load_documents(warehouse: Path) -> list[dict[str, Any]]:
    import duckdb

    if not warehouse.is_file():
        raise SystemExit(f"{warehouse} not found: run `make dbt` first")
    try:
        con = duckdb.connect(str(warehouse), read_only=True)
    except duckdb.IOException as exc:  # dbt (or another writer) holds the file lock
        raise SystemExit(f"cannot open {warehouse} (is dbt still running?): {exc}") from exc
    try:
        cursor = con.execute(f"select {', '.join(DOCUMENT_COLUMNS)} from mart_rag_documents")
        return [dict(zip(DOCUMENT_COLUMNS, row, strict=True)) for row in cursor.fetchall()]
    finally:
        con.close()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--warehouse", type=Path, default=WAREHOUSE_PATH)
    parser.add_argument("--dry-run", action="store_true", help="show the plan, write nothing")
    parser.add_argument("--full-refresh", action="store_true", help="re-embed every document")
    parser.add_argument(
        "--recreate", action="store_true", help="drop and rebuild the index (new model)"
    )
    parser.add_argument("--batch-docs", type=int, default=64, help="documents per commit")
    args = parser.parse_args(argv)
    setup_logging()

    documents = load_documents(args.warehouse)
    from rag.embedder import Embedder

    embedder = Embedder()
    store = PgVectorStore.connect(dim=EMBEDDING_DIM)
    try:
        store.ensure_schema(recreate=args.recreate)
        sync(
            documents,
            store,
            embedder,
            full_refresh=args.full_refresh or args.recreate,
            dry_run=args.dry_run,
            batch_docs=args.batch_docs,
        )
    finally:
        store.close()


if __name__ == "__main__":
    main()
