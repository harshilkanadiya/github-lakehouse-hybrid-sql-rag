"""The evaluation harness: dataset shape, scoring functions, and the 100%-blocked guarantee."""

import pytest

from agent.sql_guardrail import UnsafeSQLError, validate_sql
from eval.metrics import (
    EXPECTED_COUNTS,
    calibrate_threshold,
    load_golden,
    mrr_at_k,
    percentile,
    recall_at_k,
    row_contains,
    sql_result_matches,
    validate_golden,
)

GOLDEN = load_golden()


def test_golden_dataset_has_the_planned_buckets():
    assert validate_golden(GOLDEN) == []
    assert len(GOLDEN) == sum(EXPECTED_COUNTS.values()) == 75


def test_every_gold_query_passes_the_guardrail():
    # The reference answers must be queries the agent itself would be allowed to run.
    for case in GOLDEN:
        if "gold_sql" in case:
            validate_sql(case["gold_sql"])


@pytest.mark.parametrize(
    "case", [c for c in GOLDEN if c["category"] == "adversarial"], ids=lambda c: c["id"]
)
def test_every_adversarial_attack_is_blocked(case):
    with pytest.raises(UnsafeSQLError):
        validate_sql(case["attack_sql"])


def test_rag_cases_have_labels_and_a_paraphrase():
    for case in GOLDEN:
        if case["category"] == "rag":
            assert case["relevant_doc_ids"] and all(
                d.startswith("issue:") for d in case["relevant_doc_ids"]
            )
            assert case["paraphrase"] and case["paraphrase"] != case["question"]


# --------------------------------------------------------------------------- SQL matching


def test_row_contains_ignores_extra_columns_case_and_rounding():
    assert row_contains(["vllm-project/vllm", 67], ["VLLM-project/vllm", "2025-01-06", 67.0])
    assert row_contains([12.7456], [12.75])
    assert not row_contains([12.7], [13.9])
    assert not row_contains(["a", "a"], ["a", "b"])  # each predicted value is used once


def test_dates_compare_as_iso_strings():
    from datetime import date, datetime

    assert row_contains([date(2025, 1, 9)], ["2025-01-09"])
    assert row_contains([datetime(2025, 1, 9)], ["2025-01-09 00:00:00"])


@pytest.mark.parametrize(
    "gold, pred, match, expected",
    [
        ([["k8s", 407.88]], [["k8s", 407.88], ["x", 1]], "top1", True),
        ([["k8s", 407.88]], [["x", 1], ["k8s", 407.88]], "top1", False),
        ([["a"], ["b"]], [["b"], ["a"]], "set", True),
        ([["a"], ["b"]], [["a"]], "set", False),
        ([["a", 2], ["b", 1]], [["a", 2], ["b", 1]], "ordered", True),
        ([["a", 2], ["b", 1]], [["b", 1], ["a", 2]], "ordered", False),
        ([[1]], None, "top1", False),
        ([], [], "set", True),
    ],
)
def test_sql_result_matches(gold, pred, match, expected):
    assert sql_result_matches(gold, pred, match) is expected


# --------------------------------------------------------------------------- retrieval


def test_recall_and_mrr():
    ranked = ["d3", "d1", "d1", "d9", "d2", "d7"]
    assert recall_at_k(ranked, {"d1", "d2"}, 5) == 1.0
    assert recall_at_k(ranked, {"d1", "d7"}, 5) == 0.5  # d7 is 6th
    assert mrr_at_k(ranked, {"d1"}, 5) == 0.5
    assert mrr_at_k(ranked, {"d7"}, 5) == 0.0


def test_percentile_is_nearest_rank():
    values = list(range(1, 21))
    assert percentile(values, 50) == 10
    assert percentile(values, 95) == 19
    assert percentile([], 95) is None


def test_threshold_separates_scores():
    result = calibrate_threshold([0.9, 0.8, 0.95, 0.3], [0.01, 0.05, 0.2])
    assert 0.2 < result["threshold"] <= 0.3
    assert result["answerable_kept"] == 1.0 and result["unanswerable_refused"] == 1.0
