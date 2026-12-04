#!/usr/bin/env python3
"""Startup check 1 and check 2 for the containerised endpoint: `docs/endpoint-spec.md` §3
and its 2026-12-04 annotations.

Build step 4, logic-free stub. It is committed with tests/test_endpoint_startup.py so the
red run shows each test failing on its own; every function raises NotImplementedError
until the logic commit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class StartupRefusal(Exception):
    """A failed startup check: a fixed label, a fixed reason, and counts only."""


@dataclass(frozen=True)
class ArtefactReport:
    label: str
    sha256: str
    match: bool


@dataclass(frozen=True)
class TreeReport:
    checked: int
    missing: int
    mismatched: int
    extra: int
    digest: str


@dataclass(frozen=True)
class RowsReport:
    rows: int
    dev_ids: int
    matched: int
    missing: int
    extra: int


def file_sha256(path: Path) -> str:
    """sha256 of a file's bytes."""
    raise NotImplementedError


def check_artefact(label: str, path: Path, expected: str) -> ArtefactReport:
    """One mounted file's bytes against its expected sha256."""
    raise NotImplementedError


def expected_sha256(path: Path, field_path: tuple[str, ...], *, label: str,
                    require_outcome: bool = True) -> str:
    """The expected sha256 at field_path in a committed JSON file."""
    raise NotImplementedError


def check_corpus_tree(manifest_path: Path, tree_dir: Path) -> TreeReport:
    """47a: every manifest id present with a matching sha256; extras counted, not refused."""
    raise NotImplementedError


def check_window_store(build_record: Path, store_dir: Path,
                       windows_file: Path) -> list[ArtefactReport]:
    """67a: the store manifest against the build record, then the files it hashes."""
    raise NotImplementedError


def check_bound_digest(label: str, path: Path, row_keys: list[str], dimension: int,
                       expected: str) -> ArtefactReport:
    """54c: embeddings.matrix_sha256 over the mounted matrix and its row keys."""
    raise NotImplementedError


def check_query_rows(row_ids: list[str], dev_suite: Path) -> RowsReport:
    """Check 2 under 48b: the same ids as the dev suite, no duplicates, the same count."""
    raise NotImplementedError
