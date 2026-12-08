"""Round 2: endpoint_startup.run_startup_checks end to end (tests 51 to 54).

These test build step 4's logic with the real functions, so they are expected green at the
round 2 red run. One complete synthetic fixture set under tmp_path: three documents, a
stage 2 manifest with four chunks and two query ids, 1024-wide float32 matrices, the step
records, the window store and the dev suite. Bound digests come from
embeddings.matrix_sha256, whose formula test_endpoint_startup.py pins by hand. Texts use
neutral placeholder tokens. Nothing under data/, runs/, docs/stage2/ or docs/windows/ is
read.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import embeddings  # noqa: E402
import endpoint_startup as es  # noqa: E402

TEXTS = {"doc-a": b"alpha bravo\n", "doc-b": b"charlie delta\n", "doc-c": b"echo foxtrot\n"}
CHUNKS = [embeddings.ChunkRef("doc-a", 0, 0, 8), embeddings.ChunkRef("doc-a", 1, 8, 12),
          embeddings.ChunkRef("doc-b", 0, 0, 8), embeddings.ChunkRef("doc-c", 0, 0, 8)]
QUERY_IDS = ["dq-1", "dq-2"]
DEV_TEXTS = ["alpha", "charlie"]
DIM = es.QUERY_DIMENSION
ARTEFACT_LABELS = ["dev_queries", "document_matrix", "dev_query_vectors",
                   "window_store_manifest", "window_vectors", "window_texts",
                   "document_bound_digest", "query_bound_digest"]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(path: Path, value) -> Path:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


def _bytes(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def _matrix(rows: int, offset: float) -> np.ndarray:
    m = np.arange(rows * DIM, dtype=np.float32).reshape(rows, DIM) / 4096 + offset
    return m.astype(np.float32)


def _chunk_dict(ref) -> dict:
    # embeddings.ChunkRef.from_dict's four fields, written out by hand (stage2_rows, 66a).
    return {"doc_id": ref.doc_id, "chunk_index": ref.chunk_index,
            "start_token": ref.start_token, "end_token": ref.end_token}


def build_fixture(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    m = tmp_path / "mounts"
    m.mkdir()
    p: dict[str, Path] = {}
    tree = m / "corpus"
    tree.mkdir()
    for doc_id, data in TEXTS.items():
        (tree / f"{doc_id}.txt").write_bytes(data)
    p["corpus_tree"] = tree
    p["corpus_manifest"] = _json(m / "corpus-manifest.json", {"documents": [
        {"id": d, "sha256": _sha(b)} for d, b in TEXTS.items()]})
    dev = "".join(json.dumps({"query_id": q, "query": t}) + "\n"
                  for q, t in zip(QUERY_IDS, DEV_TEXTS)).encode("utf-8")
    p["dev_queries"] = _bytes(m / "dev-queries.jsonl", dev)
    p["dev_queries_step_record"] = _json(m / "dev-queries-step.json", {
        "outcome": "completed", "output": {"sha256": _sha(dev)}})
    doc_matrix, query_matrix = _matrix(len(CHUNKS), 0.0), _matrix(len(QUERY_IDS), 0.5)
    p["document_matrix"] = _bytes(m / "document-matrix.f32", doc_matrix.tobytes())
    p["dev_query_vectors"] = _bytes(m / "dev-query-vectors.f32", query_matrix.tobytes())
    p["compare_manifest_record"] = _json(m / "compare-manifest.json", {
        "outcome": "completed", "matrices": {"new": {"sha256": _sha(doc_matrix.tobytes())}}})
    p["compare_queries_record"] = _json(m / "compare-queries.json", {
        "outcome": "completed",
        "matrices": {"new_query": {"sha256": _sha(query_matrix.tobytes())}}})
    p["stage2_manifest"] = _json(m / "stage2-manifest.json", {
        "embedding_dimension": DIM, "chunks": [_chunk_dict(c) for c in CHUNKS],
        "query_ids": QUERY_IDS})
    p["stage1_embedding_manifest"] = _json(m / "embedding-manifest.json", {
        "embedding_matrix_sha256": embeddings.matrix_sha256(doc_matrix, [c.key for c in CHUNKS])})
    p["dense_selections_record"] = _json(m / "selections.json", {
        "query_source": {"bound_sha256": embeddings.matrix_sha256(query_matrix, list(QUERY_IDS))}})
    store = m / "store"
    store.mkdir()
    vectors, windows = b"\x00" * 16, b'{"w":1}\n'
    (store / "vectors.f32").write_bytes(vectors)
    p["window_texts"] = _bytes(m / "windows.jsonl", windows)
    store_manifest = (json.dumps({"vectors_file": "vectors.f32",
                                  "vectors_sha256": _sha(vectors),
                                  "windows_sha256": _sha(windows)}, indent=2) + "\n").encode()
    (store / es.STORE_MANIFEST_NAME).write_bytes(store_manifest)
    p["window_store"] = store
    p["window_build_record"] = _json(m / "window-build.json", {
        "outcome": "completed", "store_manifest_sha256": _sha(store_manifest)})
    p["dev_suite"] = _json(m / "dev.json", {
        "suite": "dev", "n_queries": 2, "query_ids": list(reversed(QUERY_IDS))})
    assert set(p) == es.CONFIG_LABELS
    config = _json(tmp_path / "endpoint-config.json", {k: str(v) for k, v in p.items()})
    return config, p


def _flip(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))


def _replace_once(path: Path, old: bytes, new: bytes) -> None:
    data = path.read_bytes()
    assert len(old) == len(new) and old in data
    path.write_bytes(data.replace(old, new, 1))


# (case id, config label, member inside a folder, same-length edit or None to flip a byte,
#  expected refusal label)
CASES = [
    ("corpus-document", "corpus_tree", "doc-b.txt", None, "corpus_tree"),
    ("dev-queries", "dev_queries", None, None, "dev_queries"),
    ("document-matrix", "document_matrix", None, None, "document_matrix"),
    ("query-vectors", "dev_query_vectors", None, None, "dev_query_vectors"),
    ("store-manifest", "window_store", es.STORE_MANIFEST_NAME, None, "window_store_manifest"),
    ("window-vectors", "window_store", "vectors.f32", None, "window_vectors"),
    ("window-texts", "window_texts", None, None, "window_texts"),
    ("stage2-chunk", "stage2_manifest", None, (b'"doc-a"', b'"doc-d"'), "document_bound_digest"),
    ("stage2-query-id", "stage2_manifest", None, (b'"dq-1"', b'"dq-3"'), "query_bound_digest"),
    ("dev-suite-id", "dev_suite", None, (b'"dq-1"', b'"dq-3"'), "query_rows"),
]


def _refusal(tmp_path, label, member, edit) -> es.StartupRefusal:
    config, paths = build_fixture(tmp_path)
    target = paths[label] / member if member else paths[label]
    if edit is None:
        _flip(target)
    else:
        _replace_once(target, *edit)
    with pytest.raises(es.StartupRefusal) as exc:
        es.run_startup_checks(config)
    return exc.value


def test_51_the_real_checks_pass_on_a_complete_fixture_set(tmp_path):
    config, _ = build_fixture(tmp_path)
    report = es.run_startup_checks(config)
    assert [(a.label, a.match) for a in report.artefacts] == [(x, True) for x in ARTEFACT_LABELS]
    c = report.corpus
    assert (c.checked, c.missing, c.mismatched, c.extra) == (3, 0, 0, 0)
    pairs = [[d, _sha(b)] for d, b in TEXTS.items()]
    assert c.digest == _sha(json.dumps(pairs, separators=(",", ":"),
                                       ensure_ascii=False).encode("utf-8"))
    r = report.rows
    assert (r.rows, r.dev_ids, r.matched, r.missing, r.extra) == (2, 2, 2, 0, 0)
    assert set(report.record_hashes) == set(es.RECORD_LABELS)


@pytest.mark.parametrize("case, label, member, edit, expected", CASES, ids=[c[0] for c in CASES])
def test_52_one_changed_byte_refuses_under_that_artefacts_label(
        tmp_path, case, label, member, edit, expected):
    assert _refusal(tmp_path, label, member, edit).label == expected


def test_53_record_hashes_equal_each_record_files_sha256(tmp_path):
    config, paths = build_fixture(tmp_path)
    report = es.run_startup_checks(config)
    assert report.record_hashes == {
        label: _sha(paths[label].read_bytes()) for label in es.RECORD_LABELS}


@pytest.mark.parametrize("case, label, member, edit, expected", CASES, ids=[c[0] for c in CASES])
def test_54_no_fixture_path_appears_in_any_refusal(tmp_path, case, label, member, edit, expected):
    exc = _refusal(tmp_path, label, member, edit)
    message = f"{exc} {exc.counts!r}"
    for part in (str(tmp_path), "mounts", "endpoint-config", ".txt", ".f32", ".json"):
        assert part not in message
    assert exc.__suppress_context__ is True
