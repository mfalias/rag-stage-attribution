#!/usr/bin/env python3
"""Compare core for the endpoint transcript: `docs/endpoint-spec.md` §4 and §6.

Build step 1, logic-free stub. It is committed with tests/test_endpoint_compare.py so the
red run shows each test failing on its own; every function raises NotImplementedError
until the logic commit.
"""

from __future__ import annotations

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
    raise NotImplementedError


def compare_lists(host_ids: list[str], container_ids: list[str], *, k: int) -> CompareResult:
    """A match needs identical ordered lists with exactly k ids on each side."""
    raise NotImplementedError
