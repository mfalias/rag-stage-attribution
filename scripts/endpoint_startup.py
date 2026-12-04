#!/usr/bin/env python3
"""Startup check 1 and check 2 for the containerised endpoint: `docs/endpoint-spec.md` §3
and its 2026-12-04 annotations.

Host and container each run these before serving and refuse on any failure. A refusal
names a fixed label and, where it helps, counts. It never names a path, a document id, a
query id or a chunk key, and every refusal is raised from None, so no OSError or decode
error carrying a path survives in the traceback.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import embeddings  # noqa: E402

# The checks whose expected value comes from a committed file with no outcome field (65a):
# the two bound digests (stage 1 embedding manifest, dense selections record) and the two
# files the window store manifest hashes.
NO_OUTCOME_LABELS = frozenset(
    {"document_bound_digest", "query_bound_digest", "window_vectors", "window_texts"})
STORE_MANIFEST_NAME = "store-manifest.json"  # build_windows.STORE_MANIFEST_NAME (decision 76)
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


class StartupRefusal(Exception):
    """A failed startup check: a fixed label, a fixed reason, and counts only."""

    def __init__(self, label: str, reason: str, counts: dict | None = None) -> None:
        self.label, self.reason, self.counts = label, reason, counts
        detail = "" if counts is None else " " + " ".join(f"{k}={v}" for k, v in counts.items())
        super().__init__(f"{label} refused: {reason}{detail}")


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
    """sha256 of a file's bytes, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(value) -> str:
    """The id-hash encoding of endpoint_compare.ids_sha256, for any JSON value."""
    payload = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_json(path: Path, label: str):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise StartupRefusal(label, "file missing or unreadable") from None


def check_artefact(label: str, path: Path, expected: str) -> ArtefactReport:
    """One mounted file's bytes against its expected sha256."""
    try:
        got = file_sha256(path)
    except OSError:
        raise StartupRefusal(label, "file missing or unreadable") from None
    if got != expected:
        raise StartupRefusal(label, "sha256 differs from the committed value") from None
    return ArtefactReport(label, got, True)


def expected_sha256(path: Path, field_path: tuple[str, ...], *, label: str,
                    require_outcome: bool = True) -> str:
    """The expected sha256 at field_path in a committed JSON file. A step record must have
    outcome "completed"; only NO_OUTCOME_LABELS may read a file with no outcome."""
    if not require_outcome and label not in NO_OUTCOME_LABELS:
        raise StartupRefusal(label, "this check may not skip the outcome check") from None
    data = _load_json(path, label)
    if require_outcome and (not isinstance(data, dict) or data.get("outcome") != "completed"):
        raise StartupRefusal(label, "the record did not complete") from None
    value = data
    for key in field_path:
        if not isinstance(value, dict) or key not in value:
            raise StartupRefusal(label, "the record lacks the expected field") from None
        value = value[key]
    if not isinstance(value, str) or not _SHA256_HEX.fullmatch(value):
        raise StartupRefusal(label, "the expected value is not a sha256") from None
    return value


def check_corpus_tree(manifest_path: Path, tree_dir: Path) -> TreeReport:
    """47a: every manifest id present with a matching sha256; extras counted, not refused."""
    manifest = _load_json(manifest_path, "corpus_manifest")
    documents = manifest.get("documents") if isinstance(manifest, dict) else None
    if not isinstance(documents, list) or not all(
            isinstance(e, dict) and isinstance(e.get("id"), str)
            and isinstance(e.get("sha256"), str) for e in documents):
        raise StartupRefusal("corpus_manifest", "the manifest is not in the expected shape") from None
    ids = [entry["id"] for entry in documents]
    if len(set(ids)) != len(ids):
        raise StartupRefusal("corpus_manifest", "duplicate document ids") from None
    tree = Path(tree_dir)
    missing = mismatched = 0
    try:
        for entry in documents:
            path = tree / f"{entry['id']}.txt"
            if not path.is_file():
                missing += 1
            elif file_sha256(path) != entry["sha256"]:
                mismatched += 1
        expected_names = {f"{doc_id}.txt" for doc_id in ids}
        extra = sum(1 for name in os.listdir(tree)
                    if name.endswith(".txt") and name not in expected_names)
    except OSError:
        raise StartupRefusal("corpus_tree", "a document or the tree could not be read") from None
    counts = {"checked": len(documents), "missing": missing, "mismatched": mismatched,
              "extra": extra}
    if missing or mismatched:
        raise StartupRefusal("corpus_tree", "documents missing or mismatched", counts) from None
    digest = _canonical_sha256([[entry["id"], entry["sha256"]] for entry in documents])
    return TreeReport(digest=digest, **counts)


def check_window_store(build_record: Path, store_dir: Path,
                       windows_file: Path) -> list[ArtefactReport]:
    """67a: the store manifest against the build record, then the vectors and windows
    files against the hashes the store manifest holds."""
    store_manifest = Path(store_dir) / STORE_MANIFEST_NAME
    reports = [check_artefact(
        "window_store_manifest", store_manifest,
        expected_sha256(build_record, ("store_manifest_sha256",), label="window_store_manifest"))]
    manifest = _load_json(store_manifest, "window_store_manifest")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("vectors_file"), str):
        raise StartupRefusal("window_store_manifest", "the manifest is not in the expected shape") from None
    reports.append(check_artefact(
        "window_vectors", Path(store_dir) / manifest["vectors_file"],
        expected_sha256(store_manifest, ("vectors_sha256",), label="window_vectors",
                        require_outcome=False)))
    reports.append(check_artefact(
        "window_texts", windows_file,
        expected_sha256(store_manifest, ("windows_sha256",), label="window_texts",
                        require_outcome=False)))
    return reports


def check_bound_digest(label: str, path: Path, row_keys: list[str], dimension: int,
                       expected: str) -> ArtefactReport:
    """54c: embeddings.matrix_sha256 over the mounted matrix and its row keys. The size is
    checked before any reshape; a refusal names no row key."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        raise StartupRefusal(label, "file missing or unreadable") from None
    itemsize = np.dtype(embeddings.DTYPE).itemsize
    if len(raw) != len(row_keys) * dimension * itemsize:
        raise StartupRefusal(label, "matrix size differs from rows x dimension") from None
    matrix = np.frombuffer(raw, dtype=embeddings.DTYPE).reshape(len(row_keys), dimension)
    got = embeddings.matrix_sha256(matrix, list(row_keys))
    if got != expected:
        raise StartupRefusal(label, "bound digest differs from the committed value") from None
    return ArtefactReport(label, got, True)


def check_query_rows(row_ids: list[str], dev_suite: Path) -> RowsReport:
    """Check 2 under 48b: the same ids as the dev suite, no duplicates on either side, the
    same count. Counts only."""
    suite = _load_json(dev_suite, "dev_suite")
    dev = suite.get("query_ids") if isinstance(suite, dict) else None
    if not isinstance(dev, list) or not all(isinstance(q, str) for q in dev):
        raise StartupRefusal("dev_suite", "the suite is not in the expected shape") from None
    rows, devs = set(row_ids), set(dev)
    counts = {"rows": len(row_ids), "dev_ids": len(dev), "matched": len(rows & devs),
              "missing": len(devs - rows), "extra": len(rows - devs)}
    duplicates = len(rows) != len(row_ids) or len(devs) != len(dev)
    if duplicates or counts["missing"] or counts["extra"] or len(row_ids) != len(dev):
        reason = "duplicate ids" if duplicates else "rows differ from the dev suite"
        raise StartupRefusal("query_rows", reason, counts) from None
    return RowsReport(**counts)


# --- running every check from the 49a config --------------------------------------------

CONFIG_LABELS = frozenset({
    "corpus_manifest", "corpus_tree", "dev_queries", "dev_queries_step_record",
    "dev_query_vectors", "document_matrix", "compare_manifest_record",
    "compare_queries_record", "stage2_manifest", "stage1_embedding_manifest",
    "dense_selections_record", "window_build_record", "window_store", "window_texts",
    "dev_suite"})
# Files whose own sha256 is printed under their label (46c; stage2_manifest per 66a).
RECORD_LABELS = ("dev_queries_step_record", "compare_manifest_record", "compare_queries_record",
                 "window_build_record", "stage1_embedding_manifest", "dense_selections_record",
                 "corpus_manifest", "dev_suite", "stage2_manifest")
# (artefact label, record label, field path): each step record's committed file hash.
ARTEFACT_SOURCES = (
    ("dev_queries", "dev_queries_step_record", ("output", "sha256")),
    ("document_matrix", "compare_manifest_record", ("matrices", "new", "sha256")),
    ("dev_query_vectors", "compare_queries_record", ("matrices", "new_query", "sha256")),
)
QUERY_DIMENSION = 1024  # stage2_rebuild.QUERY_DIMENSION; a code constant (2026-11-05)


@dataclass(frozen=True)
class StartupReport:
    artefacts: list
    corpus: TreeReport
    rows: RowsReport
    record_hashes: dict


def load_config(path: Path) -> dict[str, Path]:
    """The 49a config: exactly CONFIG_LABELS, each mapped to an absolute path. Names no path."""
    data = _load_json(path, "endpoint_config")
    if (not isinstance(data, dict) or set(data) != CONFIG_LABELS
            or not all(isinstance(v, str) for v in data.values())):
        raise StartupRefusal("endpoint_config", "labels differ from the fixed set") from None
    if not all(Path(v).is_absolute() for v in data.values()):
        raise StartupRefusal("endpoint_config", "every path must be absolute") from None
    return {label: Path(value) for label, value in data.items()}


def stage2_rows(path: Path) -> tuple[list[str], list[str]]:
    """The stage 2 manifest's chunk keys and query ids (66a). Refusals name no key or id."""
    manifest = _load_json(path, "stage2_manifest")
    dimension = manifest.get("embedding_dimension") if isinstance(manifest, dict) else None
    if type(dimension) is not int or dimension != QUERY_DIMENSION:
        raise StartupRefusal("stage2_manifest", "embedding dimension differs") from None
    chunks, query_ids = manifest.get("chunks"), manifest.get("query_ids")
    if (not isinstance(chunks, list) or not isinstance(query_ids, list)
            or not all(isinstance(q, str) for q in query_ids)):
        raise StartupRefusal("stage2_manifest", "the manifest is not in the expected shape") from None
    try:
        chunk_keys = [embeddings.ChunkRef.from_dict(c).key for c in chunks]
    except (KeyError, TypeError, ValueError):
        raise StartupRefusal("stage2_manifest", "a chunk is not in the expected shape") from None
    return chunk_keys, query_ids


def run_startup_checks(config_path: Path) -> StartupReport:
    """Every check of §3 and its annotations, in order. The first refusal stops the run."""
    c = load_config(config_path)
    record_hashes = {}
    for label in RECORD_LABELS:
        try:
            record_hashes[label] = file_sha256(c[label])
        except OSError:
            raise StartupRefusal(label, "file missing or unreadable") from None
    artefacts = [check_artefact(a, c[a], expected_sha256(c[r], f, label=a))
                 for a, r, f in ARTEFACT_SOURCES]
    artefacts += check_window_store(c["window_build_record"], c["window_store"], c["window_texts"])
    corpus = check_corpus_tree(c["corpus_manifest"], c["corpus_tree"])
    chunk_keys, query_ids = stage2_rows(c["stage2_manifest"])
    artefacts.append(check_bound_digest(
        "document_bound_digest", c["document_matrix"], chunk_keys, QUERY_DIMENSION,
        expected_sha256(c["stage1_embedding_manifest"], ("embedding_matrix_sha256",),
                        label="document_bound_digest", require_outcome=False)))
    artefacts.append(check_bound_digest(
        "query_bound_digest", c["dev_query_vectors"], query_ids, QUERY_DIMENSION,
        expected_sha256(c["dense_selections_record"], ("query_source", "bound_sha256"),
                        label="query_bound_digest", require_outcome=False)))
    rows = check_query_rows(query_ids, c["dev_suite"])
    return StartupReport(artefacts, corpus, rows, record_hashes)
