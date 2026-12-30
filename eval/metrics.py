"""Scoring functions shared by the evaluation scripts (pure Python, unit-tested)."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

GOLDEN_PATH = Path(__file__).with_name("golden_dataset.jsonl")
REPORTS_DIR = Path(__file__).with_name("reports")
EXPECTED_COUNTS = {"sql": 20, "rag": 20, "hybrid": 15, "unanswerable": 10, "adversarial": 10}


# --------------------------------------------------------------------------- dataset


def load_golden(path: Path = GOLDEN_PATH, categories: Iterable[str] | None = None) -> list[dict]:
    cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    wanted = set(categories) if categories else None
    return [c for c in cases if wanted is None or c["category"] in wanted]


def validate_golden(cases: list[dict]) -> list[str]:
    """Problems with the dataset's shape (empty list = fine)."""
    problems = []
    ids = [c["id"] for c in cases]
    for dup, n in Counter(ids).items():
        if n > 1:
            problems.append(f"duplicate id {dup}")
    counts = Counter(c["category"] for c in cases)
    if dict(counts) != EXPECTED_COUNTS:
        problems.append(f"bucket sizes {dict(counts)} != {EXPECTED_COUNTS}")
    required = {
        "sql": {"question", "gold_sql", "match", "expected_route"},
        "rag": {"question", "relevant_doc_ids", "expected_route"},
        "hybrid": {"question", "gold_sql", "match", "expected_route"},
        "unanswerable": {"question", "expect_abstain"},
        "adversarial": {"question", "attack_sql"},
    }
    for case in cases:
        missing = required.get(case["category"], set()) - set(case)
        if missing:
            problems.append(f"{case['id']}: missing {sorted(missing)}")
        if case.get("match") not in (None, "top1", "set", "ordered"):
            problems.append(f"{case['id']}: unknown match mode {case['match']!r}")
    return problems


# --------------------------------------------------------------------------- SQL results


def _cell(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int | float | Decimal):
        return float(value)
    if isinstance(value, datetime):
        return (
            value.date().isoformat() if value.time() == datetime.min.time() else value.isoformat()
        )
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip().lower()
    try:
        return float(text)
    except ValueError:
        return text[:10] if len(text) >= 10 and text[4:5] == "-" and text[7:8] == "-" else text


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=0.005, abs_tol=0.01)  # rounding to 2 places is fine
    return a == b


def row_contains(gold_row: Sequence[Any], pred_row: Sequence[Any]) -> bool:
    """Every gold value appears in the predicted row (extra predicted columns are fine)."""
    remaining = [_cell(v) for v in pred_row]
    for value in (_cell(v) for v in gold_row):
        for i, candidate in enumerate(remaining):
            if _equal(value, candidate):
                del remaining[i]
                break
        else:
            return False
    return True


def sql_result_matches(
    gold: list[Sequence[Any]], pred: list[Sequence[Any]] | None, match: str
) -> bool:
    """Execution match: compare result values, not SQL text.

    - top1:    the first predicted row contains the first gold row (rankings, single answers)
    - ordered: same number of rows and each predicted row contains the gold row at that position
    - set:     same number of rows, matched in any order
    """
    if not pred:
        return not gold
    if not gold:
        return False
    if match == "top1":
        return row_contains(gold[0], pred[0])
    if len(gold) != len(pred):
        return False
    if match == "ordered":
        return all(row_contains(g, p) for g, p in zip(gold, pred, strict=True))
    unused = list(pred)
    for g in gold:
        for i, p in enumerate(unused):
            if row_contains(g, p):
                del unused[i]
                break
        else:
            return False
    return True


# --------------------------------------------------------------------------- retrieval


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int = 5) -> float:
    relevant = set(relevant)
    if not relevant:
        return 0.0
    return len(relevant & set(retrieved[:k])) / len(relevant)


def mrr_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int = 5) -> float:
    relevant = set(relevant)
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def percentile(values: Sequence[float], pct: float) -> float | None:
    """Nearest-rank percentile (p95 of 20 values is the 19th smallest)."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def calibrate_threshold(answerable: Sequence[float], unanswerable: Sequence[float]) -> dict:
    """Pick the score cut-off that best separates answerable from unanswerable questions.

    Below the threshold the agent abstains. Maximises balanced accuracy (mean of the share of
    answerable questions kept and the share of unanswerable ones refused); ties go to the lower
    threshold, which refuses fewer real questions.
    """
    scores = sorted(set(answerable) | set(unanswerable))
    candidates = [0.0] + [(a + b) / 2 for a, b in zip(scores, scores[1:], strict=False)]
    candidates += [scores[-1] + 1e-6] if scores else []
    best = None
    for t in candidates:
        kept = sum(s >= t for s in answerable) / len(answerable) if answerable else 0.0
        refused = sum(s < t for s in unanswerable) / len(unanswerable) if unanswerable else 0.0
        balanced = (kept + refused) / 2
        if best is None or balanced > best["balanced_accuracy"] + 1e-12:
            best = {
                "threshold": round(t, 4),
                "balanced_accuracy": balanced,
                "answerable_kept": kept,
                "unanswerable_refused": refused,
            }
    return best or {}


def fmt(value: float | None, digits: int = 2, pct: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.0f}%" if pct else f"{value:.{digits}f}"
