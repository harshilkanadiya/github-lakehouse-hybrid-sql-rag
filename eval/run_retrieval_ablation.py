"""Retrieval ablation: dense vs BM25 vs hybrid RRF vs hybrid + reranker, on the labelled questions.

Each of the 20 RAG questions (labelled with the issue threads that answer them) comes in two
wordings: "exact" uses the words of the issue (error messages, option names), "paraphrased"
describes the same problem in everyday words. For each wording and retrieval mode, search with
the question, take the top 5 chunks and score them:

- Recall@5: share of the relevant documents that appear in the top 5
- MRR@5: 1 / rank of the first relevant chunk (0 if none in the top 5)
- latency p50 / p95 (warm: one query is run first to load the models)

It also calibrates the abstention threshold: the best reranker score for each answerable
question vs each unanswerable one, and the cut-off that separates them best.

    python -m eval.run_retrieval_ablation            (or: make eval-retrieval)

No LLM calls. Needs Postgres with the vector index (make up-serving, make vectors).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime

from eval.metrics import (
    REPORTS_DIR,
    calibrate_threshold,
    fmt,
    load_golden,
    mean,
    mrr_at_k,
    percentile,
    recall_at_k,
)
from ingestion.config import setup_logging

log = logging.getLogger("eval.retrieval")
MODE_LABELS = {
    "dense": "Dense only (bge-small, pgvector HNSW)",
    "sparse": "Sparse only (BM25 in Postgres)",
    "hybrid": "Hybrid (dense + BM25, RRF)",
    "hybrid_rerank": "Hybrid + cross-encoder rerank",
}
WORDINGS = {"exact": "question", "paraphrased": "paraphrase"}


def known_doc_ids(retriever) -> set[str]:
    return {row[0] for row in retriever.conn.execute("select distinct doc_id from rag_chunks")}


def run(retriever, top_k: int = 5) -> dict:
    from rag.retriever import MODES, Filters

    rag_cases = load_golden(categories=["rag"])
    unanswerable = load_golden(categories=["unanswerable"])
    indexed = known_doc_ids(retriever)

    cases = []
    for case in rag_cases:
        relevant = [d for d in case["relevant_doc_ids"] if d in indexed]
        if not relevant:
            log.warning("%s: none of its documents are in the index, skipped", case["id"])
            continue
        cases.append({**case, "relevant_doc_ids": relevant})

    retriever.search("warm up the models", mode="hybrid_rerank", top_k=1)
    per_case, summary = [], {}
    runs = [(variant, mode) for variant in WORDINGS for mode in MODES]
    for variant, mode in runs:
        recalls, mrrs, latencies = [], [], []
        for case in cases:
            question = case[WORDINGS[variant]]
            started = time.perf_counter()
            result = retriever.search(
                question, Filters(**(case.get("filters") or {})), mode=mode, top_k=top_k
            )
            latency = (time.perf_counter() - started) * 1000
            ranked = [c.doc_id for c in result.chunks]
            r, m = (
                recall_at_k(ranked, case["relevant_doc_ids"], top_k),
                mrr_at_k(ranked, case["relevant_doc_ids"], top_k),
            )
            recalls.append(r)
            mrrs.append(m)
            latencies.append(latency)
            per_case.append(
                {
                    "id": case["id"],
                    "wording": variant,
                    "mode": mode,
                    "recall_at_5": r,
                    "mrr_at_5": m,
                    "latency_ms": round(latency, 1),
                    "retrieved": ranked,
                    "relevant": case["relevant_doc_ids"],
                    "best_score": max((c.score for c in result.chunks), default=None),
                }
            )
        summary.setdefault(variant, {})[mode] = {
            "recall_at_5": mean(recalls),
            "mrr_at_5": mean(mrrs),
            "hit_rate_at_5": mean(1.0 if r > 0 else 0.0 for r in recalls),
            "latency_p50_ms": percentile(latencies, 50),
            "latency_p95_ms": percentile(latencies, 95),
        }
        s = summary[variant][mode]
        log.info(
            "%-11s %-14s recall@5=%.3f mrr@5=%.3f", variant, mode, s["recall_at_5"], s["mrr_at_5"]
        )

    # Abstention threshold: reranker scores of answerable vs unanswerable questions.
    answerable = [p["best_score"] or 0.0 for p in per_case if p["mode"] == "hybrid_rerank"]
    negatives = []
    for case in unanswerable:
        result = retriever.search(case["question"], mode="hybrid_rerank", top_k=top_k)
        negatives.append(max((c.score for c in result.chunks), default=0.0))
    calibration = calibrate_threshold(answerable, negatives)
    calibration["answerable_scores"] = sorted(round(s, 4) for s in answerable)
    calibration["unanswerable_scores"] = sorted(round(s, 4) for s in negatives)

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "questions": len(cases),
        "top_k": top_k,
        "summary": summary,
        "abstention_calibration": calibration,
        "cases": per_case,
    }


def to_markdown(report: dict) -> str:
    lines = [
        f"# Retrieval ablation ({report['questions']} labelled questions, top {report['top_k']})",
        "",
        f"Generated {report['generated_at']} by `python -m eval.run_retrieval_ablation`.",
        "",
        "| Retrieval configuration | Recall@5 exact | MRR@5 exact | Recall@5 paraphrased | "
        "MRR@5 paraphrased | p50 latency | p95 latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    exact, para = report["summary"]["exact"], report["summary"]["paraphrased"]
    for mode in exact:
        e, p = exact[mode], para[mode]
        lines.append(
            f"| {MODE_LABELS[mode]} | {fmt(e['recall_at_5'], 3)} | {fmt(e['mrr_at_5'], 3)} | "
            f"{fmt(p['recall_at_5'], 3)} | {fmt(p['mrr_at_5'], 3)} | "
            f"{fmt(p['latency_p50_ms'], 0)} ms | {fmt(p['latency_p95_ms'], 0)} ms |"
        )
    lines += [
        "",
        "*Exact*: the question uses the issue's own words (error text, option names). "
        "*Paraphrased*: the same problem in everyday words. Latency is for the paraphrased run "
        "(warm, CPU only).",
    ]
    c = report["abstention_calibration"]
    lines += [
        "",
        "## Abstention threshold",
        "",
        f"Best cut-off on the top reranker score: **{c['threshold']}** (answerable questions kept: "
        f"{fmt(c['answerable_kept'], pct=True)}, unanswerable refused: "
        f"{fmt(c['unanswerable_refused'], pct=True)}).",
        "",
        f"- Answerable scores: {c['answerable_scores']}",
        f"- Unanswerable scores: {c['unanswerable_scores']}",
        "",
        "## Misses of the best configuration",
        "",
    ]
    for p in report["cases"]:
        if p["mode"] == "hybrid_rerank" and p["recall_at_5"] < 1:
            lines.append(
                f"- `{p['id']}` ({p['wording']}) recall {p['recall_at_5']:.2f}: wanted "
                f"{p['relevant']}, "
                f"got {list(dict.fromkeys(p['retrieved']))}"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)
    setup_logging()

    from rag.retriever import HybridRetriever

    retriever = HybridRetriever.connect()
    try:
        report = run(retriever, args.top_k)
    finally:
        retriever.close()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "retrieval_ablation.json").write_text(json.dumps(report, indent=2) + "\n")
    markdown = to_markdown(report)
    (REPORTS_DIR / "retrieval_ablation.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
