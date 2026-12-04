"""Hand-built fixture for scripts/endpoint_compare.py, build step 2 (docs/endpoint-spec.md §5.1, §5.2).

Synthetic fixtures only: every id and score here is made up, and no test reads data/,
runs/ or judging/. Score differences are built from powers of two and small integers,
so every expected value below is exact and worked out by hand.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import endpoint_compare as ec  # noqa: E402

K = 3
BM25 = ["doc-a", "doc-b", "doc-c"]
DENSE = ["doc-c", "doc-d", "doc-a"]


# --- negative controls (§5.2) -------------------------------------------------------

def test_swap_two_ranks_swaps_the_first_two_and_leaves_the_input():
    ids = list(BM25)
    assert ec.swap_two_ranks(ids) == ["doc-b", "doc-a", "doc-c"]
    assert ids == BM25


def test_swap_two_ranks_refuses_a_list_shorter_than_two():
    with pytest.raises(ValueError):
        ec.swap_two_ranks(["doc-a"])


def test_both_controls_report_a_mismatch():
    controls = ec.run_controls(BM25, DENSE, k=K)
    assert set(controls) == {"bm25_vs_dense", "swapped_ranks"}
    assert controls["bm25_vs_dense"].match is False
    assert controls["swapped_ranks"].match is False


def test_cross_system_control_reports_a_match_when_the_lists_agree():
    # Selection (§5.2) should make this impossible; the control still reports honestly.
    assert ec.run_controls(BM25, list(BM25), k=K)["bm25_vs_dense"].match is True


def _real(n_matching, n_mismatching=0):
    good = [ec.compare_lists(BM25, list(BM25), k=K) for _ in range(n_matching)]
    bad = [ec.compare_lists(BM25, DENSE, k=K) for _ in range(n_mismatching)]
    return good + bad


def test_check_passes_when_all_real_pairs_match_and_both_controls_mismatch():
    assert ec.check_passes(_real(2), ec.run_controls(BM25, DENSE, k=K)) is True


def test_check_fails_when_a_control_matches_whatever_the_real_pairs_show():
    assert ec.check_passes(_real(2), ec.run_controls(BM25, list(BM25), k=K)) is False


def test_check_fails_when_a_real_pair_mismatches():
    assert ec.check_passes(_real(2, 1), ec.run_controls(BM25, DENSE, k=K)) is False


def test_check_fails_with_no_real_pairs():
    assert ec.check_passes([], ec.run_controls(BM25, DENSE, k=K)) is False


def test_run_controls_refuses_a_list_whose_length_is_not_k():
    # A control that mismatches only because of length proves nothing about the swap or
    # the system difference.
    short, long = BM25[:2], BM25 + ["doc-d"]
    for host_bm25, container_dense in ((short, DENSE), (long, DENSE),
                                       (BM25, DENSE[:2]), (BM25, DENSE + ["doc-e"])):
        with pytest.raises(ValueError):
            ec.run_controls(host_bm25, container_dense, k=K)


def test_check_fails_unless_the_controls_are_exactly_the_two_named():
    # Every real pair matches and every control given mismatches; only the keys are wrong.
    mismatch = ec.compare_lists(BM25, DENSE, k=K)
    for controls in ({},
                     {"bm25_vs_dense": mismatch},
                     {"bm25_vs_dense": mismatch, "swapped_ranks": mismatch, "extra": mismatch}):
        assert ec.check_passes(_real(2), controls) is False


# --- score report (§5.1) ------------------------------------------------------------

def test_thresholds_are_the_spec_values():
    assert ec.SCORE_THRESHOLDS == {"bm25": 1e-9, "dense": 1e-6}


PAIRS = [(1.0, 1.0), (2.0, 2.0 + 2**-20), (3.0, 3.0 - 2**-10), (4.0, 4.0)]
# Absolute differences: 0, 2**-20 (about 9.5e-7), 2**-10 (about 9.8e-4), 0.


def test_max_and_count_above_each_systems_threshold():
    bm25 = ec.score_report(PAIRS, system="bm25")
    dense = ec.score_report(PAIRS, system="dense")
    assert bm25.n == dense.n == 4
    assert bm25.max_abs_diff == dense.max_abs_diff == 2**-10
    assert bm25.count_above == 2   # both nonzero differences exceed 1e-9
    assert dense.count_above == 1  # 2**-20 is below 1e-6


def test_a_difference_equal_to_the_threshold_is_not_counted():
    assert ec.score_report([(0.0, 1e-9)], system="bm25").count_above == 0
    assert ec.score_report([(0.0, 1e-6)], system="dense").count_above == 0


def test_percentiles_are_nearest_rank():
    # Differences 1..20. Nearest rank is ceil(p * n / 100), so p50 is the 10th value,
    # p95 the 19th, p99 the 20th. Linear interpolation would give 10.5, 19.05, 19.81.
    pairs = [(0.0, float(i)) for i in range(20, 0, -1)]
    r = ec.score_report(pairs, system="dense")
    assert (r.p50, r.p95, r.p99, r.max_abs_diff) == (10.0, 19.0, 20.0, 20.0)


def test_absolute_difference_ignores_which_side_is_larger():
    assert ec.score_report([(3.0, 1.0)], system="bm25").max_abs_diff == 2.0
    assert ec.score_report([(1.0, 3.0)], system="bm25").max_abs_diff == 2.0


def test_score_report_refuses_no_pairs():
    with pytest.raises(ValueError):
        ec.score_report([], system="bm25")


def test_score_report_refuses_an_unknown_system():
    with pytest.raises(ValueError):
        ec.score_report(PAIRS, system="hybrid")


def test_score_report_refuses_a_nan_or_infinite_score():
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            ec.score_report([(1.0, bad)], system="dense")
        with pytest.raises(ValueError):
            ec.score_report([(bad, 1.0)], system="dense")
