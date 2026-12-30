"""Hybrid retrieval over rag_chunks: pgvector HNSW + BM25 -> RRF -> cross-encoder rerank.

    question ─┬─► dense: bge-small query vector, HNSW cosine search ── top 25 ─┐
              └─► sparse: BM25 over the Postgres full-text index ───── top 25 ─┴─► RRF (k=60)
                                                                                   │ top 20
                                  top 5 (max 2 chunks per document) ◄─ bge-reranker ◄┘

Both searches apply the same filters (repo, date range, document type) inside Postgres, so a
filtered question still gets a full candidate list. Four modes exist so the evaluation can
compare them: dense, sparse, hybrid (RRF only) and hybrid_rerank (the default).

    python -m rag.retriever "why does vllm run out of GPU memory" --repo vllm-project/vllm
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Iterable, Sequence
from datetime import date, datetime, timedelta
from functools import cached_property
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from ingestion.config import setup_logging
from rag.config import (
    BM25_B,
    BM25_K1,
    DENSE_K,
    HNSW_EF_SEARCH,
    RERANK_CANDIDATES,
    RERANKER_MODEL,
    RESULTS_PER_DOC,
    RRF_K,
    SPARSE_K,
    TOP_K,
    postgres_dsn,
)

log = logging.getLogger("rag.retriever")

Mode = Literal["dense", "sparse", "hybrid", "hybrid_rerank"]
MODES: tuple[Mode, ...] = ("dense", "sparse", "hybrid", "hybrid_rerank")


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class Filters(BaseModel):
    """Metadata filters, applied inside both searches."""

    repos: list[str] | None = None  # e.g. ["vllm-project/vllm"]
    date_from: date | None = None  # created on or after
    date_to: date | None = None  # created on or before (inclusive)
    doc_types: list[str] | None = None  # "issue_thread", "release_note"


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    repo_name: str
    doc_type: str
    issue_number: int | None
    title: str | None
    url: str | None
    created_at: datetime | None
    content: str
    score: float  # final score in this mode (cosine similarity, BM25, RRF or reranker)
    dense_rank: int | None = None  # 1-based rank in each candidate list, if present there
    sparse_rank: int | None = None


class RetrievalResult(BaseModel):
    query: str
    mode: Mode
    filters: Filters
    chunks: list[RetrievedChunk]
    timings_ms: dict[str, float] = Field(default_factory=dict)


# --------------------------------------------------------------------------- pure helpers


def rrf_fuse(ranked_lists: Iterable[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(id) = sum over lists of 1 / (k + rank), rank from 1.

    Uses only ranks, so a cosine similarity and a BM25 score never need to be compared.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def cap_per_doc(
    ranked: Iterable[tuple[str, float]], doc_of: dict[str, str], per_doc: int
) -> list[tuple[str, float]]:
    """Keep ranking order but at most per_doc chunks from the same document."""
    seen: dict[str, int] = {}
    kept = []
    for chunk_id, score in ranked:
        doc_id = doc_of[chunk_id]
        if seen.get(doc_id, 0) < per_doc:
            seen[doc_id] = seen.get(doc_id, 0) + 1
            kept.append((chunk_id, score))
    return kept


# --------------------------------------------------------------------------- SQL


def _filter_sql(filters: Filters):
    """WHERE fragments and parameters for the metadata filters (alias c = rag_chunks)."""
    from psycopg import sql

    parts = [sql.SQL("true")]
    params: dict[str, Any] = {}
    if filters.repos:
        parts.append(sql.SQL("c.repo_name = any(%(repos)s)"))
        params["repos"] = list(filters.repos)
    if filters.doc_types:
        parts.append(sql.SQL("c.doc_type = any(%(doc_types)s)"))
        params["doc_types"] = list(filters.doc_types)
    if filters.date_from:
        parts.append(sql.SQL("c.created_at >= %(date_from)s"))
        params["date_from"] = filters.date_from
    if filters.date_to:
        parts.append(sql.SQL("c.created_at < %(date_to_excl)s"))
        params["date_to_excl"] = filters.date_to + timedelta(days=1)
    return sql.SQL(" and ").join(parts), params


# Vector search. With a filter, plain HNSW would find the nearest neighbours first and filter
# them afterwards, often leaving fewer than k rows; iterative scan keeps searching the graph
# until k rows pass the filter. relaxed_order can return rows slightly out of order, hence the
# materialized CTE and the final re-sort (as the pgvector docs recommend).
DENSE_SQL = """
with nearest as materialized (
    select c.chunk_id, c.embedding <=> %(query_vector)s::vector as distance
    from rag_chunks as c
    where {filters}
    order by distance
    limit %(k)s
)
select chunk_id, 1 - distance as similarity from nearest order by distance, chunk_id
"""

# BM25 (Robertson/Sparck Jones) over the tsvector column. The question is turned into
# stemmed lexemes; any of them may match (OR), the GIN index finds the candidates, and each
# candidate is scored with
#   idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg_length))
# using the corpus statistics that the vector sync keeps in rag_term_stats/rag_corpus_stats.
SPARSE_SQL = """
with query_terms as (
    select distinct t.lexeme, s.doc_freq
    from unnest(to_tsvector('english', %(query)s)) as t
    inner join rag_term_stats as s on t.lexeme = s.lexeme
),
corpus as (
    select chunk_count, avg_length from rag_corpus_stats
),
search as (
    select string_agg(quote_literal(lexeme), ' | ')::tsquery as tsq from query_terms
),
candidates as (
    select c.chunk_id, c.content_tsv, c.token_count
    from rag_chunks as c
    cross join search
    where c.content_tsv @@ search.tsq and {filters}
)
select
    candidates.chunk_id,
    sum(
        ln(1 + (corpus.chunk_count - query_terms.doc_freq + 0.5) / (query_terms.doc_freq + 0.5))
        * cardinality(terms.positions) * (%(k1)s + 1)
        / (
            cardinality(terms.positions)
            + %(k1)s * (1 - %(b)s + %(b)s * candidates.token_count / corpus.avg_length)
        )
    ) as bm25
from candidates
cross join lateral unnest(candidates.content_tsv) as terms
inner join query_terms on terms.lexeme = query_terms.lexeme
cross join corpus
group by candidates.chunk_id
order by bm25 desc, candidates.chunk_id
limit %(k)s
"""

DETAILS_SQL = """
select chunk_id, doc_id, repo_name, doc_type, issue_number, title, url, created_at, content
from rag_chunks
where chunk_id = any(%(ids)s)
"""


# --------------------------------------------------------------------------- reranker


class CrossEncoderReranker:
    """BAAI/bge-reranker-base: reads question and passage together, so it judges relevance
    far better than comparing two separately made vectors; too slow to run on everything,
    so it only re-scores the fused top candidates."""

    def __init__(self, model_name: str = RERANKER_MODEL):
        self.model_name = model_name

    @cached_property
    def model(self):
        from sentence_transformers import CrossEncoder

        from rag.embedder import pick_device

        device = pick_device()
        log.info("loading %s on %s", self.model_name, device)
        return CrossEncoder(self.model_name, device=device, max_length=512)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        scores = self.model.predict(
            [(query, passage) for passage in passages], batch_size=16, show_progress_bar=False
        )
        return [float(s) for s in scores]


# --------------------------------------------------------------------------- retriever


class HybridRetriever:
    def __init__(
        self,
        conn,
        embedder: QueryEmbedder,
        reranker: Reranker | None = None,
        schema: str = "public",
    ):
        from pgvector.psycopg import register_vector
        from psycopg import sql

        conn.autocommit = True
        conn.execute(sql.SQL("set search_path to {}, public").format(sql.Identifier(schema)))
        register_vector(conn)
        self.conn = conn
        self.embedder = embedder
        self._reranker = reranker

    @classmethod
    def connect(cls, dsn: str | None = None, **kwargs) -> HybridRetriever:
        import psycopg

        from rag.embedder import Embedder

        conn = psycopg.connect(dsn or postgres_dsn(), connect_timeout=10)
        kwargs.setdefault("embedder", Embedder())
        return cls(conn, **kwargs)

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker()
        return self._reranker

    # -- the two searches

    def dense_search(self, query: str, filters: Filters, k: int = DENSE_K) -> list[tuple]:
        from psycopg import sql

        where, params = _filter_sql(filters)
        vector = self.embedder.embed_query(query)
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute(f"set local hnsw.ef_search = {int(HNSW_EF_SEARCH)}")
            cur.execute("set local hnsw.iterative_scan = relaxed_order")
            cur.execute(
                sql.SQL(DENSE_SQL).format(filters=where),
                {**params, "query_vector": str(vector), "k": k},
            )
            return cur.fetchall()

    def sparse_search(self, query: str, filters: Filters, k: int = SPARSE_K) -> list[tuple]:
        from psycopg import sql

        where, params = _filter_sql(filters)
        with self.conn.cursor() as cur:
            cur.execute(
                sql.SQL(SPARSE_SQL).format(filters=where),
                {**params, "query": query, "k": k, "k1": BM25_K1, "b": BM25_B},
            )
            return cur.fetchall()

    # -- the pipeline

    def search(
        self,
        query: str,
        filters: Filters | None = None,
        mode: Mode = "hybrid_rerank",
        top_k: int = TOP_K,
        per_doc: int = RESULTS_PER_DOC,
    ) -> RetrievalResult:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        filters = filters or Filters()
        timings: dict[str, float] = {}

        def timed(name, fn, *args):
            started = time.perf_counter()
            out = fn(*args)
            timings[name] = round((time.perf_counter() - started) * 1000, 1)
            return out

        dense = timed("dense", self.dense_search, query, filters) if mode != "sparse" else []
        sparse = timed("sparse", self.sparse_search, query, filters) if mode != "dense" else []
        dense_rank = {cid: i for i, (cid, _) in enumerate(dense, start=1)}
        sparse_rank = {cid: i for i, (cid, _) in enumerate(sparse, start=1)}

        if mode == "dense":
            ranked = [(cid, float(score)) for cid, score in dense]
        elif mode == "sparse":
            ranked = [(cid, float(score)) for cid, score in sparse]
        else:
            ranked = rrf_fuse([[cid for cid, _ in dense], [cid for cid, _ in sparse]])

        candidate_ids = [cid for cid, _ in ranked]
        if mode == "hybrid_rerank":
            candidate_ids = candidate_ids[:RERANK_CANDIDATES]
        details = timed("fetch", self._fetch, candidate_ids)

        if mode == "hybrid_rerank" and candidate_ids:
            passages = [details[cid]["content"] for cid in candidate_ids]
            scores = timed("rerank", self.reranker.score, query, passages)
            ranked = sorted(zip(candidate_ids, scores, strict=True), key=lambda p: -p[1])

        doc_of = {cid: row["doc_id"] for cid, row in details.items()}
        kept = cap_per_doc([p for p in ranked if p[0] in details], doc_of, per_doc)[:top_k]
        chunks = [
            RetrievedChunk(
                **details[cid],
                score=round(score, 6),
                dense_rank=dense_rank.get(cid),
                sparse_rank=sparse_rank.get(cid),
            )
            for cid, score in kept
        ]
        timings["total"] = round(sum(timings.values()), 1)
        return RetrievalResult(
            query=query, mode=mode, filters=filters, chunks=chunks, timings_ms=timings
        )

    def _fetch(self, chunk_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        if not chunk_ids:
            return {}
        with self.conn.cursor() as cur:
            cur.execute(DETAILS_SQL, {"ids": list(chunk_ids)})
            columns = [d.name for d in cur.description]
            return {row[0]: dict(zip(columns, row, strict=True)) for row in cur.fetchall()}

    def close(self) -> None:
        self.conn.close()


# --------------------------------------------------------------------------- CLI


def _print_result(result: RetrievalResult) -> None:
    print(f"\n{result.mode}: {result.query!r}  ({result.timings_ms})")
    for i, chunk in enumerate(result.chunks, start=1):
        header, _, body = chunk.content.partition("\n")
        snippet = " ".join(body.split())[:160]
        ranks = f"dense #{chunk.dense_rank or '-'}, bm25 #{chunk.sparse_rank or '-'}"
        print(f"{i}. [{chunk.score:.4f}] {header[:110]}  ({ranks})")
        print(f"   {chunk.url}\n   {snippet}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("query")
    parser.add_argument("--repo", action="append", dest="repos", help="repeat for several")
    parser.add_argument("--since", type=date.fromisoformat, help="created on/after YYYY-MM-DD")
    parser.add_argument("--until", type=date.fromisoformat, help="created on/before YYYY-MM-DD")
    parser.add_argument("--type", action="append", dest="doc_types", help="issue_thread, ...")
    parser.add_argument("--mode", choices=[*MODES, "all"], default="hybrid_rerank")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)
    setup_logging(logging.WARNING)

    filters = Filters(
        repos=args.repos, date_from=args.since, date_to=args.until, doc_types=args.doc_types
    )
    retriever = HybridRetriever.connect()
    try:
        for mode in MODES if args.mode == "all" else (args.mode,):
            result = retriever.search(args.query, filters, mode=mode, top_k=args.top_k)
            if args.json:
                print(json.dumps(result.model_dump(mode="json"), indent=2))
            else:
                _print_result(result)
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
