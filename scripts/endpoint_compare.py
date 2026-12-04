#!/usr/bin/env python3
"""Compare core for the endpoint transcript: `docs/endpoint-spec.md` §4 and §6.

Build step 1. A comparison keeps only a match flag, the two list lengths and the two
hashes, so nothing downstream can print a document id from a result. A match needs
identical ordered lists with exactly k ids on each side: two short or empty lists that
agree are a mismatch, the 2026-07-28 lesson that §5.2 carries.

Build step 2 adds the negative controls of §5.2 and the score report of §5.1. Until its
logic commit, those functions are a logic-free stub that raises NotImplementedError.
"""

from __future__ import annotations

import hashlib
import json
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


# --- build step 2: negative controls and the score report (stub) --------------------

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
    raise NotImplementedError


def run_controls(host_bm25: list[str], container_dense: list[str], *,
                 k: int) -> dict[str, CompareResult]:
    """The two negative controls of §5.2, run once per run: bm25_vs_dense, swapped_ranks."""
    raise NotImplementedError


def check_passes(real: list[CompareResult], controls: dict[str, CompareResult]) -> bool:
    """True only when there are real pairs, every one matches, and both controls mismatch."""
    raise NotImplementedError


def score_report(pairs: list[tuple[float, float]], *, system: str) -> ScoreReport:
    """Absolute host-against-container score differences, against the system's threshold."""
    raise NotImplementedError
