"""Hand-built fixture for scripts/endpoint_compare.py, build step 1 (docs/endpoint-spec.md §4, §6).

Synthetic fixtures only: every id here is made up, and no test reads data/, runs/ or
judging/. Every expected hash is computed from a literal string written out here, not
from json.dumps, so the tests pin the encoding rather than repeat it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import endpoint_compare as ec  # noqa: E402

K = 3
HOST = ["doc-a", "doc-b", "doc-c"]


def _sha(literal: str) -> str:
    return hashlib.sha256(literal.encode("utf-8")).hexdigest()


# --- the hash encoding (§6) ---------------------------------------------------------

def test_hash_is_over_compact_json_in_utf8():
    assert ec.ids_sha256(["doc-a", "doc-b"]) == _sha('["doc-a","doc-b"]')


def test_hash_keeps_non_ascii_unescaped():
    assert ec.ids_sha256(["dóc-1"]) == _sha('["dóc-1"]')
    assert ec.ids_sha256(["dóc-1"]) != _sha('["d\\u00f3c-1"]')


def test_hash_of_an_empty_list():
    assert ec.ids_sha256([]) == _sha("[]")


def test_hash_depends_on_order():
    assert ec.ids_sha256(["doc-a", "doc-b"]) != ec.ids_sha256(["doc-b", "doc-a"])


def test_hash_refuses_a_non_string_id():
    with pytest.raises(TypeError):
        ec.ids_sha256(["doc-a", 7])


# --- the match (§4) -----------------------------------------------------------------

def test_identical_lists_match():
    r = ec.compare_lists(HOST, list(HOST), k=K)
    assert r.match is True
    assert (r.host_len, r.container_len) == (3, 3)
    assert r.host_sha256 == r.container_sha256 == ec.ids_sha256(HOST)


def test_same_ids_in_another_order_is_a_mismatch():
    r = ec.compare_lists(HOST, ["doc-a", "doc-c", "doc-b"], k=K)
    assert r.match is False
    assert r.host_sha256 != r.container_sha256


def test_different_lengths_are_a_mismatch():
    r = ec.compare_lists(HOST, HOST[:2], k=K)
    assert r.match is False
    assert (r.host_len, r.container_len) == (3, 2)


def test_identical_lists_shorter_than_k_are_a_mismatch():
    # The 2026-07-28 lesson: agreement on a degenerate input is not a match.
    r = ec.compare_lists(HOST[:2], HOST[:2], k=K)
    assert r.match is False


def test_identical_lists_longer_than_k_are_a_mismatch():
    longer = HOST + ["doc-d"]
    r = ec.compare_lists(longer, list(longer), k=K)
    assert r.match is False
    assert (r.host_len, r.container_len) == (4, 4)


def test_two_empty_lists_are_a_mismatch():
    r = ec.compare_lists([], [], k=K)
    assert r.match is False
    assert (r.host_len, r.container_len) == (0, 0)


# --- the result carries no document id (§6) -----------------------------------------

def test_result_holds_only_flag_lengths_and_hashes():
    r = ec.compare_lists(HOST, list(HOST), k=K)
    assert {f.name for f in dataclasses.fields(r)} == {
        "match", "host_len", "container_len", "host_sha256", "container_sha256"}
    for value in dataclasses.astuple(r):
        for doc_id in HOST:
            assert doc_id not in str(value)
