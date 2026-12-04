#!/usr/bin/env python3
"""Compare core for the endpoint transcript: `docs/endpoint-spec.md` §4 and §6.

Build step 1. A comparison keeps only a match flag, the two list lengths and the two
hashes, so nothing downstream can print a document id from a result. A match needs
identical ordered lists with exactly k ids on each side: two short or empty lists that
agree are a mismatch, the 2026-07-28 lesson that §5.2 carries.

Build step 2 adds the negative controls of §5.2, run once per run, and the score report
of §5.1. The nearest-rank percentiles copy `stage2_rebuild.py`'s formula,
`max(1, ceil(p / 100 * n))`, and do not import it.

Build step 3 adds the selection rule of §5.2. A dev query enters the transcript only if, for
each system and each k, its scores strictly decrease over ranks 1 to k+1, its top-k scores
are positive, and its BM25 and dense top-k lists differ as ordered lists. Each condition is
counted on its own, so one query can count under two.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CompareResult:
    """One (query, system, k) comparison: a flag, two lengths and two hashes, never an id."""

    match: bool
    host_len: int
    container_len: int
    host_sha256: str
    container_sha256: str


def ids_sha256(ids: list[str]) -> str:
    """sha256 of the UTF-8 bytes of json.dumps(ids, separators=(",", ":"), ensure_ascii=False)."""
    if not all(isinstance(doc_id, str) for doc_id in ids):
        raise TypeError("ids_sha256: every id must be a str")
    payload = json.dumps(ids, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compare_lists(host_ids: list[str], container_ids: list[str], *, k: int) -> CompareResult:
    """A match needs identical ordered lists with exactly k ids on each side."""
    match = len(host_ids) == k and len(container_ids) == k and host_ids == container_ids
    return CompareResult(
        match=match,
        host_len=len(host_ids),
        container_len=len(container_ids),
        host_sha256=ids_sha256(host_ids),
        container_sha256=ids_sha256(container_ids),
    )


# --- build step 2: negative controls and the score report ---------------------------

SCORE_THRESHOLDS = {"bm25": 1e-9, "dense": 1e-6}
CONTROL_NAMES = ("bm25_vs_dense", "swapped_ranks")


@dataclass(frozen=True)
class ScoreReport:
    """One system's host-against-container score differences: counts and statistics only."""

    n: int
    max_abs_diff: float
    count_above: int
    p50: float
    p95: float
    p99: float


def swap_two_ranks(ids: list[str]) -> list[str]:
    """A copy of ids with ranks 1 and 2 swapped, for the second negative control (§5.2)."""
    if len(ids) < 2:
        raise ValueError("swap_two_ranks: needs at least two ranks")
    swapped = list(ids)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    return swapped


def run_controls(host_bm25: list[str], container_dense: list[str], *,
                 k: int) -> dict[str, CompareResult]:
    """The two negative controls of §5.2, run once per run: bm25_vs_dense, swapped_ranks."""
    if len(host_bm25) != k or len(container_dense) != k:
        raise ValueError("run_controls: each list must hold exactly k ids")
    return {
        "bm25_vs_dense": compare_lists(host_bm25, container_dense, k=k),
        "swapped_ranks": compare_lists(host_bm25, swap_two_ranks(host_bm25), k=k),
    }


def check_passes(real: list[CompareResult], controls: dict[str, CompareResult]) -> bool:
    """True only when there are real pairs, every one matches, and both controls mismatch."""
    if not real or set(controls) != set(CONTROL_NAMES):
        return False
    return all(r.match for r in real) and not any(c.match for c in controls.values())


def _nearest_rank(sorted_values: list[float], p: int) -> float:
    """stage2_rebuild.py's definition: the value at rank ceil(p / 100 * n), copied, not imported."""
    n = len(sorted_values)
    return sorted_values[max(1, math.ceil(p / 100 * n)) - 1]


def score_report(pairs: list[tuple[float, float]], *, system: str) -> ScoreReport:
    """Absolute host-against-container score differences, against the system's threshold."""
    if system not in SCORE_THRESHOLDS:
        raise ValueError("score_report: unknown system")
    if not pairs:
        raise ValueError("score_report: no score pairs")
    diffs = []
    for host, container in pairs:
        if not (math.isfinite(host) and math.isfinite(container)):
            raise ValueError("score_report: a score is NaN or infinite")
        diffs.append(abs(host - container))
    diffs.sort()
    threshold = SCORE_THRESHOLDS[system]
    return ScoreReport(
        n=len(diffs),
        max_abs_diff=diffs[-1],
        count_above=sum(1 for d in diffs if d > threshold),
        p50=_nearest_rank(diffs, 50),
        p95=_nearest_rank(diffs, 95),
        p99=_nearest_rank(diffs, 99),
    )


# --- build step 3: selection --------------------------------------------------------

EXCLUSION_CONDITIONS = ("not_strictly_decreasing", "top_k_not_all_positive", "same_top_k")
SYSTEMS = ("bm25", "dense")


@dataclass(frozen=True)
class Selection:
    """The §5.2 selection: counts, and the selected dev query ids in sorted order, never a
    document id."""

    considered: int
    selected: list[str]
    excluded: dict[str, int]
    total_excluded: int


def select_queries(rankings: dict[str, dict[str, list[tuple[str, float]]]], *,
                   ks: tuple[int, ...]) -> Selection:
    """Keep a query only if, for each system and each k, its scores strictly decrease over
    ranks 1 to k+1, its top-k scores are positive, and its BM25 and dense top-k lists differ."""
    if not rankings:
        raise ValueError("select_queries: no queries to select from")
    k_max = max(ks)
    excluded = dict.fromkeys(EXCLUSION_CONDITIONS, 0)
    selected = []
    for qid in sorted(rankings):
        by_system = rankings[qid]
        if set(by_system) != set(SYSTEMS):
            raise ValueError("select_queries: each query needs exactly the bm25 and dense rankings")
        if not all(math.isfinite(score) for system in SYSTEMS for _, score in by_system[system]):
            raise ValueError("select_queries: a score is NaN or infinite")
        failed = set()
        for system in SYSTEMS:
            scores = [score for _, score in by_system[system]]
            window = scores[:k_max + 1]
            # Ranks 1 to k_max + 1 cover every k; a list too short to show rank k_max + 1 fails.
            if len(window) < k_max + 1 or any(a <= b for a, b in zip(window, window[1:])):
                failed.add("not_strictly_decreasing")
            if any(score <= 0.0 for score in scores[:k_max]):
                failed.add("top_k_not_all_positive")
        for k in ks:
            if [d for d, _ in by_system["bm25"][:k]] == [d for d, _ in by_system["dense"][:k]]:
                failed.add("same_top_k")
        for condition in failed:
            excluded[condition] += 1
        if not failed:
            selected.append(qid)
    return Selection(considered=len(rankings), selected=selected, excluded=excluded,
                     total_excluded=len(rankings) - len(selected))
