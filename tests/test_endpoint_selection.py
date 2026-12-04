"""Hand-built fixture for scripts/endpoint_compare.py, build step 3 (docs/endpoint-spec.md §5.2, selection).

Synthetic fixtures only: every id and score here is made up, and no test reads data/,
runs/ or judging/. The rule takes ks as an argument; the fixtures use ks = (2, 3) so each
ranking needs only four ranks (k_max + 1).
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import endpoint_compare as ec  # noqa: E402

KS = (2, 3)
NONE_EXCLUDED = {"not_strictly_decreasing": 0, "top_k_not_all_positive": 0, "same_top_k": 0}


def ranked(prefix, scores):
    return [(f"{prefix}{i}", s) for i, s in enumerate(scores, start=1)]


def query(bm25=None, dense=None):
    return {"bm25": bm25 or ranked("b", [9.0, 8.0, 7.0, 6.0]),
            "dense": dense or ranked("d", [0.9, 0.8, 0.7, 0.6])}


def test_a_query_meeting_every_condition_is_selected():
    s = ec.select_queries({"q-1": query()}, ks=KS)
    assert (s.considered, s.selected, s.excluded, s.total_excluded) == (
        1, ["q-1"], NONE_EXCLUDED, 0)


def test_a_tie_within_ranks_1_to_k_plus_1_excludes():
    s = ec.select_queries({"q-1": query(bm25=ranked("b", [9.0, 8.0, 8.0, 6.0]))}, ks=KS)
    assert s.selected == [] and s.excluded["not_strictly_decreasing"] == 1


def test_a_tie_at_rank_k_max_plus_1_excludes():
    s = ec.select_queries({"q-1": query(bm25=ranked("b", [9.0, 8.0, 7.0, 7.0]))}, ks=KS)
    assert s.excluded["not_strictly_decreasing"] == 1


def test_a_tie_after_rank_k_max_plus_1_does_not_exclude():
    s = ec.select_queries({"q-1": query(bm25=ranked("b", [9.0, 8.0, 7.0, 6.0, 6.0]))}, ks=KS)
    assert s.selected == ["q-1"]


def test_fewer_than_k_max_plus_1_results_excludes_as_not_strictly_decreasing():
    s = ec.select_queries({"q-1": query(bm25=ranked("b", [9.0, 8.0, 7.0]))}, ks=KS)
    assert s.excluded["not_strictly_decreasing"] == 1


def test_a_zero_score_in_the_top_k_excludes():
    s = ec.select_queries({"q-1": query(dense=ranked("d", [0.9, 0.8, 0.0, -0.1]))}, ks=KS)
    assert s.excluded == {**NONE_EXCLUDED, "top_k_not_all_positive": 1}


def test_a_non_positive_score_at_rank_k_max_plus_1_does_not_exclude():
    s = ec.select_queries({"q-1": query(dense=ranked("d", [0.9, 0.8, 0.7, -0.1]))}, ks=KS)
    assert s.selected == ["q-1"]


def test_identical_bm25_and_dense_top_k_excludes():
    s = ec.select_queries({"q-1": query(dense=ranked("b", [0.9, 0.8, 0.7, 0.6]))}, ks=KS)
    assert s.excluded == {**NONE_EXCLUDED, "same_top_k": 1}


def test_same_ids_in_another_order_count_as_different():
    dense = [("b2", 0.9), ("b1", 0.8), ("b3", 0.7), ("b4", 0.6)]
    s = ec.select_queries({"q-1": query(dense=dense)}, ks=KS)
    assert s.selected == ["q-1"]


def test_lists_that_agree_at_one_k_only_exclude():
    dense = [("b1", 0.9), ("b2", 0.8), ("d3", 0.7), ("d4", 0.6)]
    s = ec.select_queries({"q-1": query(dense=dense)}, ks=KS)
    assert s.excluded["same_top_k"] == 1


def test_counts_are_per_condition_and_the_total_adds_up():
    rankings = {
        "q-1": query(),
        "q-2": query(bm25=ranked("b", [9.0, 9.0, 0.0, -1.0])),   # tie and a zero: two conditions
        "q-3": query(dense=ranked("b", [0.9, 0.8, 0.7, 0.6])),   # same top-k only
    }
    s = ec.select_queries(rankings, ks=KS)
    assert s.considered == 3 and s.selected == ["q-1"] and s.total_excluded == 2
    assert s.excluded == {"not_strictly_decreasing": 1, "top_k_not_all_positive": 1,
                          "same_top_k": 1}


def test_selected_ids_are_sorted():
    s = ec.select_queries({"q-2": query(), "q-1": query()}, ks=KS)
    assert s.selected == ["q-1", "q-2"]


def test_selection_holds_no_document_id():
    s = ec.select_queries({"q-1": query()}, ks=KS)
    text = repr(dataclasses.astuple(s))
    for doc_id in ("b1", "b2", "b3", "b4", "d1", "d2", "d3", "d4"):
        assert doc_id not in text


def test_no_queries_refuses():
    with pytest.raises(ValueError):
        ec.select_queries({}, ks=KS)


def test_a_missing_system_refuses():
    with pytest.raises(ValueError):
        ec.select_queries({"q-1": {"bm25": ranked("b", [9.0, 8.0, 7.0, 6.0])}}, ks=KS)


def test_a_nan_or_infinite_score_refuses():
    for bad in (float("nan"), float("inf"), float("-inf")):
        for system, prefix in (("bm25", "b"), ("dense", "d")):
            for rank in (2, 4):  # inside the top-k, and at rank k_max + 1
                scores = [9.0, 8.0, 7.0, 6.0]
                scores[rank - 1] = bad
                with pytest.raises(ValueError):
                    ec.select_queries({"q-1": query(**{system: ranked(prefix, scores)})}, ks=KS)
