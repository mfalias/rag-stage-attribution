"""Hand-built fixture for scripts/endpoint_startup.py, build step 4, checks 1 and 2
(docs/endpoint-spec.md §3 and its 2026-12-04 annotations).

Synthetic fixtures only: every file lives in tmp_path, every id is made up, every hash is
computed here from literal bytes, and no test reads data/, runs/, docs/stage2/,
docs/windows/ or the corpus manifest. Bound digests are written out by hand, not taken
from embeddings, so a change to embeddings.matrix_sha256 breaks these tests.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import endpoint_startup as es  # noqa: E402

TEXTS = {"doc-1": b"first text\n", "doc-2": b"second text\n", "doc-3": b"third text\n"}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tree(tmp_path, texts=TEXTS, order=None):
    tree = tmp_path / "tree"
    tree.mkdir()
    for doc_id, data in texts.items():
        (tree / f"{doc_id}.txt").write_bytes(data)
    manifest = tmp_path / "corpus-manifest.json"
    manifest.write_text(json.dumps({"documents": [
        {"id": d, "sha256": _sha(texts[d]), "words": 2} for d in (order or list(texts))]},
        ensure_ascii=False), encoding="utf-8")
    return tree, manifest


def _pairs_literal(ids, texts=TEXTS) -> bytes:
    # Written out by hand, not with json.dumps, so the test pins the encoding.
    return ("[" + ",".join(f'["{d}","{_sha(texts[d])}"]' for d in ids) + "]").encode("utf-8")


# --- one artefact against its expected hash -----------------------------------------

def test_file_sha256_is_over_the_file_bytes(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"\x00\x01abc")
    assert es.file_sha256(f) == _sha(b"\x00\x01abc")


def test_a_matching_artefact_reports_its_label_and_hash(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    r = es.check_artefact("document_matrix", f, _sha(b"abc"))
    assert (r.label, r.sha256, r.match) == ("document_matrix", _sha(b"abc"), True)


def test_a_mismatching_artefact_refuses_naming_only_the_label(tmp_path):
    f = tmp_path / "telling-name.bin"
    f.write_bytes(b"abc")
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_artefact("document_matrix", f, _sha(b"abd"))
    assert exc.value.label == "document_matrix"
    assert "telling-name" not in str(exc.value) and str(tmp_path) not in str(exc.value)


def test_a_missing_artefact_refuses_naming_only_the_label(tmp_path):
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_artefact("window_vectors", tmp_path / "absent.bin", _sha(b"abc"))
    assert exc.value.label == "window_vectors"
    assert str(tmp_path) not in str(exc.value)
    assert exc.value.__suppress_context__ is True  # no OSError carrying the path


# --- the expected hash, read from its owning record ---------------------------------

def _record(tmp_path, outcome="completed", output=None):
    rec = tmp_path / "step.json"
    rec.write_text(json.dumps({"outcome": outcome, "output": output if output is not None
                               else {"path": "x", "rows": 2, "sha256": "ab" * 32}}),
                   encoding="utf-8")
    return rec


def test_the_expected_hash_is_read_from_the_named_field(tmp_path):
    assert es.expected_sha256(_record(tmp_path), ("output", "sha256"),
                              label="dev_queries") == "ab" * 32


def test_a_record_that_did_not_complete_refuses(tmp_path):
    with pytest.raises(es.StartupRefusal):
        es.expected_sha256(_record(tmp_path, outcome="failed"), ("output", "sha256"),
                           label="dev_queries")


def test_a_record_without_the_field_refuses(tmp_path):
    with pytest.raises(es.StartupRefusal):
        es.expected_sha256(_record(tmp_path, output={"path": "x"}), ("output", "sha256"),
                           label="dev_queries")


def test_a_field_that_is_not_a_sha256_refuses(tmp_path):
    with pytest.raises(es.StartupRefusal):
        es.expected_sha256(_record(tmp_path, output={"sha256": "not-a-hash"}),
                           ("output", "sha256"), label="dev_queries")


def test_a_missing_record_file_refuses_naming_only_the_label(tmp_path):
    with pytest.raises(es.StartupRefusal) as exc:
        es.expected_sha256(tmp_path / "absent.json", ("output", "sha256"),
                           label="dev_queries")
    assert exc.value.label == "dev_queries"
    assert str(tmp_path) not in str(exc.value)
    assert exc.value.__suppress_context__ is True


# --- reading committed files with and without an outcome (65a) ---------------------

def test_a_manifest_value_is_read_without_an_outcome(tmp_path):
    m = tmp_path / "embedding-manifest.json"
    m.write_text(json.dumps({"embedding_matrix_sha256": "cd" * 32}), encoding="utf-8")
    assert es.expected_sha256(m, ("embedding_matrix_sha256",), label="document_bound_digest",
                              require_outcome=False) == "cd" * 32


def test_the_outcome_is_still_required_by_default(tmp_path):
    m = tmp_path / "embedding-manifest.json"
    m.write_text(json.dumps({"embedding_matrix_sha256": "cd" * 32}), encoding="utf-8")
    with pytest.raises(es.StartupRefusal):
        es.expected_sha256(m, ("embedding_matrix_sha256",), label="document_bound_digest")


def test_only_the_named_labels_may_skip_the_outcome_check(tmp_path):
    assert es.NO_OUTCOME_LABELS == frozenset(
        {"document_bound_digest", "query_bound_digest", "window_vectors", "window_texts"})
    m = tmp_path / "no-outcome.json"
    m.write_text(json.dumps({"output": {"sha256": "ab" * 32}}), encoding="utf-8")
    with pytest.raises(es.StartupRefusal):
        es.expected_sha256(m, ("output", "sha256"), label="dev_queries", require_outcome=False)


# --- the corpus tree (47a) ----------------------------------------------------------

def test_a_verified_tree_passes_with_counts_and_digest(tmp_path):
    tree, manifest = _tree(tmp_path)
    r = es.check_corpus_tree(manifest, tree)
    assert (r.checked, r.missing, r.mismatched, r.extra) == (3, 0, 0, 0)
    assert r.digest == _sha(_pairs_literal(["doc-1", "doc-2", "doc-3"]))


def test_the_digest_follows_manifest_order(tmp_path):
    tree, manifest = _tree(tmp_path, order=["doc-3", "doc-1", "doc-2"])
    assert es.check_corpus_tree(manifest, tree).digest == _sha(
        _pairs_literal(["doc-3", "doc-1", "doc-2"]))


def test_the_digest_keeps_non_ascii_unescaped(tmp_path):
    texts = {"dóc-1": b"x\n"}
    tree, manifest = _tree(tmp_path, texts=texts)
    assert es.check_corpus_tree(manifest, tree).digest == _sha(
        _pairs_literal(["dóc-1"], texts))


def test_a_drifted_document_refuses_naming_no_document(tmp_path):
    tree, manifest = _tree(tmp_path)
    (tree / "doc-2.txt").write_bytes(b"second text, drifted\n")
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_corpus_tree(manifest, tree)
    assert exc.value.label == "corpus_tree"
    assert exc.value.counts == {"checked": 3, "missing": 0, "mismatched": 1, "extra": 0}
    for doc_id in TEXTS:
        assert doc_id not in str(exc.value)
    assert str(tmp_path) not in str(exc.value)


def test_a_missing_document_refuses(tmp_path):
    tree, manifest = _tree(tmp_path)
    (tree / "doc-3.txt").unlink()
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_corpus_tree(manifest, tree)
    assert exc.value.counts == {"checked": 3, "missing": 1, "mismatched": 0, "extra": 0}


def test_an_extra_file_is_counted_and_does_not_refuse(tmp_path):
    tree, manifest = _tree(tmp_path)
    (tree / "doc-9.txt").write_bytes(b"not in the manifest\n")
    r = es.check_corpus_tree(manifest, tree)
    assert (r.checked, r.missing, r.mismatched, r.extra) == (3, 0, 0, 1)


def test_a_missing_corpus_manifest_refuses_with_its_label(tmp_path):
    tree, manifest = _tree(tmp_path)
    manifest.unlink()
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_corpus_tree(manifest, tree)
    assert exc.value.label == "corpus_manifest"
    assert str(tmp_path) not in str(exc.value)
    assert exc.value.__suppress_context__ is True


def test_a_malformed_corpus_manifest_refuses(tmp_path):
    tree, manifest = _tree(tmp_path)
    manifest.write_text(json.dumps({"documents": [{"id": "doc-1"}]}), encoding="utf-8")
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_corpus_tree(manifest, tree)
    assert exc.value.label == "corpus_manifest"


def test_a_duplicate_id_in_the_corpus_manifest_refuses_naming_no_id(tmp_path):
    tree, manifest = _tree(tmp_path, order=["doc-1", "doc-1", "doc-2", "doc-3"])
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_corpus_tree(manifest, tree)
    assert exc.value.label == "corpus_manifest"
    for doc_id in TEXTS:
        assert doc_id not in str(exc.value)


def test_an_unreadable_document_refuses_naming_no_path_or_id(tmp_path, monkeypatch):
    tree, manifest = _tree(tmp_path)

    def denied(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(es, "file_sha256", denied)
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_corpus_tree(manifest, tree)
    assert exc.value.label == "corpus_tree"
    assert str(tmp_path) not in str(exc.value)
    for doc_id in TEXTS:
        assert doc_id not in str(exc.value)
    assert exc.value.__suppress_context__ is True


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                    reason="root reads a folder without read permission")
def test_a_tree_that_cannot_be_listed_refuses(tmp_path):
    tree, manifest = _tree(tmp_path)
    (tree / "doc-9.txt").write_bytes(b"not in the manifest\n")
    tree.chmod(0o300)  # execute and write, no read: files open by name, the folder will not list
    try:
        with pytest.raises(es.StartupRefusal) as exc:
            es.check_corpus_tree(manifest, tree)
    finally:
        tree.chmod(0o700)
    assert exc.value.label == "corpus_tree"
    assert str(tmp_path) not in str(exc.value)
    assert exc.value.__suppress_context__ is True


# --- the window store chain (67a) ----------------------------------------------------

def _store(tmp_path, *, vectors=b"\x00" * 16, windows=b'{"w":1}\n', build_outcome="completed"):
    store = tmp_path / "store"
    store.mkdir()
    (store / "vectors.f32").write_bytes(vectors)
    windows_file = tmp_path / "windows.jsonl"
    windows_file.write_bytes(windows)
    manifest_bytes = (json.dumps({"vectors_file": "vectors.f32",
                                  "vectors_sha256": _sha(b"\x00" * 16),
                                  "windows_sha256": _sha(b'{"w":1}\n')}, indent=2)
                      + "\n").encode("utf-8")
    (store / "store-manifest.json").write_bytes(manifest_bytes)
    build = tmp_path / "build.json"
    build.write_text(json.dumps({"outcome": build_outcome,
                                 "store_manifest_sha256": _sha(manifest_bytes)}),
                     encoding="utf-8")
    return build, store, windows_file


def test_a_consistent_window_store_passes_under_three_labels(tmp_path):
    reports = es.check_window_store(*_store(tmp_path))
    assert [(r.label, r.match) for r in reports] == [
        ("window_store_manifest", True), ("window_vectors", True), ("window_texts", True)]


def test_vectors_differing_from_the_store_manifest_refuse(tmp_path):
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_window_store(*_store(tmp_path, vectors=b"\x01" * 16))
    assert exc.value.label == "window_vectors"


def test_a_windows_file_differing_from_the_store_manifest_refuses(tmp_path):
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_window_store(*_store(tmp_path, windows=b'{"w":2}\n'))
    assert exc.value.label == "window_texts"


def test_a_store_manifest_differing_from_the_build_record_refuses(tmp_path):
    build, store, windows_file = _store(tmp_path)
    (store / "store-manifest.json").write_bytes(b"{}\n")
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_window_store(build, store, windows_file)
    assert exc.value.label == "window_store_manifest"


def test_a_build_record_not_completed_refuses(tmp_path):
    with pytest.raises(es.StartupRefusal):
        es.check_window_store(*_store(tmp_path, build_outcome="failed"))


def test_a_missing_windows_file_refuses_naming_only_the_label(tmp_path):
    build, store, windows_file = _store(tmp_path)
    windows_file.unlink()
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_window_store(build, store, windows_file)
    assert exc.value.label == "window_texts"
    assert str(tmp_path) not in str(exc.value)
    assert exc.value.__suppress_context__ is True


def test_a_malformed_store_manifest_refuses_even_when_its_hash_matches(tmp_path):
    build, store, windows_file = _store(tmp_path)
    malformed = b"[]\n"
    (store / "store-manifest.json").write_bytes(malformed)
    build.write_text(json.dumps({"outcome": "completed",
                                 "store_manifest_sha256": _sha(malformed)}),
                     encoding="utf-8")
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_window_store(build, store, windows_file)
    assert exc.value.label == "window_store_manifest"


def test_the_store_manifest_name_is_build_windows_name():
    assert es.STORE_MANIFEST_NAME == "store-manifest.json"


# --- bound digests (54c, 59a) --------------------------------------------------------

def _matrix_file(tmp_path, rows=2, dim=3):
    m = np.arange(rows * dim, dtype=np.float32).reshape(rows, dim)
    f = tmp_path / "m.f32"
    f.write_bytes(m.tobytes())
    return f, m


def _bound(m, keys) -> str:
    # matrix_sha256 written out: shape, the keys joined by newlines, then the bytes.
    h = hashlib.sha256(struct.pack("<II", *m.shape))
    h.update("\n".join(keys).encode())
    h.update(m.astype(np.float32).tobytes())
    return h.hexdigest()


def test_a_query_bound_digest_matches(tmp_path):
    f, m = _matrix_file(tmp_path)
    r = es.check_bound_digest("query_bound_digest", f, ["q-1", "q-2"], 3,
                              _bound(m, ["q-1", "q-2"]))
    assert (r.label, r.match) == ("query_bound_digest", True)


def test_row_keys_in_another_order_refuse(tmp_path):
    f, m = _matrix_file(tmp_path)
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_bound_digest("query_bound_digest", f, ["q-2", "q-1"], 3,
                              _bound(m, ["q-1", "q-2"]))
    assert exc.value.label == "query_bound_digest"


def test_a_matrix_of_the_wrong_size_refuses_without_a_reshape_error(tmp_path):
    f, m = _matrix_file(tmp_path)
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_bound_digest("query_bound_digest", f, ["q-1", "q-2", "q-3"], 3,
                              _bound(m, ["q-1", "q-2"]))
    assert exc.value.__suppress_context__ is True


def test_a_document_digest_refusal_names_no_chunk_key(tmp_path):
    f, m = _matrix_file(tmp_path)
    keys = ["doc-1:0:0:5", "doc-1:1:3:9"]
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_bound_digest("document_bound_digest", f, keys, 3, "ef" * 32)
    for key in keys + ["doc-1"]:
        assert key not in str(exc.value)


def test_a_missing_matrix_file_refuses_naming_only_the_label(tmp_path):
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_bound_digest("query_bound_digest", tmp_path / "absent.f32", ["q-1"], 3,
                              "ab" * 32)
    assert exc.value.label == "query_bound_digest"
    assert str(tmp_path) not in str(exc.value)
    assert exc.value.__suppress_context__ is True


# --- check 2 under 48b ----------------------------------------------------------------

def _dev(tmp_path, ids):
    d = tmp_path / "dev.json"
    d.write_text(json.dumps({"suite": "dev", "n_queries": len(ids), "query_ids": ids}),
                 encoding="utf-8")
    return d


def test_rows_matching_the_dev_suite_pass_in_any_order(tmp_path):
    r = es.check_query_rows(["q-2", "q-1"], _dev(tmp_path, ["q-1", "q-2"]))
    assert (r.rows, r.dev_ids, r.matched, r.missing, r.extra) == (2, 2, 2, 0, 0)


def test_a_dev_id_with_no_row_refuses_with_counts(tmp_path):
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_query_rows(["q-1"], _dev(tmp_path, ["q-1", "q-2"]))
    assert exc.value.counts == {"rows": 1, "dev_ids": 2, "matched": 1, "missing": 1, "extra": 0}


def test_a_row_outside_the_dev_suite_refuses(tmp_path):
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_query_rows(["q-1", "q-2", "q-9"], _dev(tmp_path, ["q-1", "q-2"]))
    assert exc.value.counts["extra"] == 1
    assert "q-9" not in str(exc.value)


def test_a_duplicate_row_id_refuses(tmp_path):
    with pytest.raises(es.StartupRefusal):
        es.check_query_rows(["q-1", "q-1", "q-2"], _dev(tmp_path, ["q-1", "q-2"]))


def test_a_duplicate_dev_id_refuses(tmp_path):
    with pytest.raises(es.StartupRefusal):
        es.check_query_rows(["q-1", "q-2"], _dev(tmp_path, ["q-1", "q-2", "q-2"]))


def test_a_missing_dev_suite_refuses_naming_only_the_label(tmp_path):
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_query_rows(["q-1"], tmp_path / "absent-dev.json")
    assert exc.value.label == "dev_suite"
    assert str(tmp_path) not in str(exc.value)
    assert exc.value.__suppress_context__ is True


def test_a_malformed_dev_suite_refuses(tmp_path):
    d = tmp_path / "dev.json"
    d.write_text(json.dumps({"query_ids": "q-1"}), encoding="utf-8")
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_query_rows(["q-1"], d)
    assert exc.value.label == "dev_suite"


def test_a_check_2_mismatch_carries_the_label_query_rows(tmp_path):
    with pytest.raises(es.StartupRefusal) as exc:
        es.check_query_rows(["q-1"], _dev(tmp_path, ["q-1", "q-2"]))
    assert exc.value.label == "query_rows"
