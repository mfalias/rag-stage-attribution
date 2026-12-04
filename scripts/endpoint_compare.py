#!/usr/bin/env python3
"""Compare core for the endpoint transcript: `docs/endpoint-spec.md` §4 and §6.

Build step 1. A comparison keeps only a match flag, the two list lengths and the two
hashes, so nothing downstream can print a document id from a result. A match needs
identical ordered lists with exactly k ids on each side: two short or empty lists that
agree are a mismatch, the 2026-07-28 lesson that §5.2 carries.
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
