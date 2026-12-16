"""Hand-built fixture for run_startup_checks and stage2_rows in scripts/endpoint_startup.py
(build step 4; docs/endpoint-spec.md §3 and its 2026-12-04 annotations).

Synthetic fixtures only: config paths are tmp_path / <label>, so every recorded call shows
which config entry fed which check. No test reads data/, runs/, docs/ or manifests/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import endpoint_startup as es  # noqa: E402

REAL_FILE_SHA256 = es.file_sha256  # captured before any spy replaces it

ALL_LABELS = {"corpus_manifest", "corpus_tree", "dev_queries", "dev_queries_step_record",
              "dev_query_vectors", "document_matrix", "compare_manifest_record",
              "compare_queries_record", "stage2_manifest", "stage1_embedding_manifest",
              "dense_selections_record", "window_build_record", "window_store", "window_texts",
              "dev_suite"}
RECORD_LABELS = {"dev_queries_step_record", "compare_manifest_record", "compare_queries_record",
                 "window_build_record", "stage1_embedding_manifest", "dense_selections_record",
                 "corpus_manifest", "dev_suite", "stage2_manifest"}
CHECKS = ("check_artefact", "expected_sha256", "check_window_store", "check_corpus_tree",
          "check_bound_digest", "check_query_rows", "file_sha256", "stage2_rows")


def _config(tmp_path, labels=ALL_LABELS, override=None):
    c = tmp_path / "endpoint-config.json"
    paths = {label: str(tmp_path / label) for label in sorted(labels)}
    paths.update(override or {})
    c.write_text(json.dumps(paths), encoding="utf-8")
    return c


@pytest.fixture
def spy(monkeypatch):
    calls = []
    corpus = es.TreeReport(3, 0, 0, 0, "corpus-digest")
    rows = es.RowsReport(2, 2, 2, 0, 0)

    def expected(path, fp, *, label, require_outcome=True):
        calls.append(("expected", Path(path).name, fp, label, require_outcome))
        return f"from:{Path(path).name}"          # a distinct value per source file

    def artefact(label, path, exp):
        calls.append(("artefact", label, Path(path).name, exp))
        return es.ArtefactReport(label, exp, True)

    def window(b, s, w):
        calls.append(("window", Path(b).name, Path(s).name, Path(w).name))
        return [es.ArtefactReport(label, "cd" * 32, True)
                for label in ("window_store_manifest", "window_vectors", "window_texts")]

    def tree(m, t):
        calls.append(("tree", Path(m).name, Path(t).name))
        return corpus

    def bound(label, path, keys, dim, exp):
        calls.append(("bound", label, Path(path).name, tuple(keys), dim, exp))
        return es.ArtefactReport(label, exp, True)

    def query_rows(ids, dev):
        calls.append(("rows", tuple(ids), Path(dev).name))
        return rows

    def stage2(path):
        calls.append(("stage2", Path(path).name))
        return ["k-1", "k-2"], ["q-1", "q-2"]

    fakes = {"expected_sha256": expected, "check_artefact": artefact,
             "check_window_store": window, "check_corpus_tree": tree,
             "check_bound_digest": bound, "check_query_rows": query_rows,
             "file_sha256": lambda path: f"sha:{Path(path).name}", "stage2_rows": stage2}
    for name, fake in fakes.items():
        monkeypatch.setattr(es, name, fake)
    return SimpleNamespace(calls=calls, corpus=corpus, rows=rows)


# --- the config ----------------------------------------------------------------------

def test_the_config_labels_are_the_fixed_set():
    assert es.CONFIG_LABELS == ALL_LABELS


def test_a_config_missing_a_label_refuses_naming_no_path(tmp_path):
    with pytest.raises(es.StartupRefusal) as exc:
        es.run_startup_checks(_config(tmp_path, ALL_LABELS - {"dev_suite"}))
    assert exc.value.label == "endpoint_config" and str(tmp_path) not in str(exc.value)


def test_a_config_with_an_unknown_label_refuses(tmp_path):
    with pytest.raises(es.StartupRefusal) as exc:
        es.run_startup_checks(_config(tmp_path, ALL_LABELS | {"extra"}))
    assert exc.value.label == "endpoint_config"


def test_a_relative_path_in_the_config_refuses_naming_no_path(tmp_path):
    with pytest.raises(es.StartupRefusal) as exc:
        es.run_startup_checks(_config(tmp_path, override={"dev_suite": "suites/telling.json"}))
    assert exc.value.label == "endpoint_config"
    assert "telling" not in str(exc.value) and str(tmp_path) not in str(exc.value)


# --- which value reaches which check (85a) -------------------------------------------

def test_each_expected_value_comes_from_its_record_field(tmp_path, spy):
    es.run_startup_checks(_config(tmp_path))
    assert [c for c in spy.calls if c[0] == "expected"] == [
        ("expected", "dev_queries_step_record", ("output", "sha256"), "dev_queries", True),
        ("expected", "compare_manifest_record", ("matrices", "new", "sha256"), "document_matrix", True),
        ("expected", "compare_queries_record", ("matrices", "new_query", "sha256"),
         "dev_query_vectors", True),
        ("expected", "stage1_embedding_manifest", ("embedding_matrix_sha256",),
         "document_bound_digest", False),
        ("expected", "dense_selections_record", ("query_source", "bound_sha256"),
         "query_bound_digest", False),
    ]


def test_each_check_gets_its_own_mount_and_its_own_expected_value(tmp_path, spy):
    es.run_startup_checks(_config(tmp_path))
    assert [c for c in spy.calls if c[0] == "artefact"] == [
        ("artefact", "dev_queries", "dev_queries", "from:dev_queries_step_record"),
        ("artefact", "document_matrix", "document_matrix", "from:compare_manifest_record"),
        ("artefact", "dev_query_vectors", "dev_query_vectors", "from:compare_queries_record")]
    assert ("window", "window_build_record", "window_store", "window_texts") in spy.calls
    assert ("tree", "corpus_manifest", "corpus_tree") in spy.calls
    assert ("stage2", "stage2_manifest") in spy.calls
    assert [c for c in spy.calls if c[0] == "bound"] == [
        ("bound", "document_bound_digest", "document_matrix", ("k-1", "k-2"), 1024,
         "from:stage1_embedding_manifest"),
        ("bound", "query_bound_digest", "dev_query_vectors", ("q-1", "q-2"), 1024,
         "from:dense_selections_record")]
    assert [c for c in spy.calls if c[0] == "rows"] == [("rows", ("q-1", "q-2"), "dev_suite")]


def test_each_record_hash_comes_from_its_own_file(tmp_path, spy):
    report = es.run_startup_checks(_config(tmp_path))
    assert report.record_hashes == {label: f"sha:{label}" for label in RECORD_LABELS}


def test_the_report_carries_corpus_and_rows(tmp_path, spy):
    report = es.run_startup_checks(_config(tmp_path))
    assert report.corpus is spy.corpus and report.rows is spy.rows


def test_the_report_carries_every_artefact_label_in_order(tmp_path, spy):
    report = es.run_startup_checks(_config(tmp_path))
    assert [r.label for r in report.artefacts] == [
        "dev_queries", "document_matrix", "dev_query_vectors", "window_store_manifest",
        "window_vectors", "window_texts", "document_bound_digest", "query_bound_digest"]


# --- refusals --------------------------------------------------------------------------

@pytest.mark.parametrize("name", CHECKS)
def test_a_refusal_in_any_check_stops_the_run(tmp_path, spy, monkeypatch, name):
    def refuse(*args, **kwargs):
        raise es.StartupRefusal(name, "probe")
    monkeypatch.setattr(es, name, refuse)
    with pytest.raises(es.StartupRefusal) as exc:
        es.run_startup_checks(_config(tmp_path))
    assert exc.value.label == name


@pytest.mark.parametrize("missing", sorted(RECORD_LABELS))
def test_an_unreadable_record_refuses_under_its_own_label(tmp_path, spy, monkeypatch, missing):
    monkeypatch.setattr(es, "file_sha256", REAL_FILE_SHA256)
    for label in RECORD_LABELS - {missing}:
        (tmp_path / label).write_bytes(b"{}")
    with pytest.raises(es.StartupRefusal) as exc:
        es.run_startup_checks(_config(tmp_path))
    assert exc.value.label == missing
    assert str(tmp_path) not in str(exc.value)
    assert exc.value.__suppress_context__ is True


def test_the_query_dimension_is_stage2_rebuilds():
    assert es.QUERY_DIMENSION == 1024


# --- stage2_rows (66a, 86a; ChunkRef per R14) ----------------------------------------

CHUNK = {"doc_id": "doc-1", "chunk_index": 0, "start_token": 0, "end_token": 5}


def _stage2(tmp_path, **fields):
    m = tmp_path / "stage2-manifest.json"
    m.write_text(json.dumps({"embedding_dimension": 1024, "chunks": [CHUNK],
                             "query_ids": ["q-1", "q-2"], **fields}), encoding="utf-8")
    return m


def _refuses(path):
    with pytest.raises(es.StartupRefusal) as exc:
        es.stage2_rows(path)
    assert exc.value.label == "stage2_manifest"
    for text in ("doc-1", "q-1", "q-2"):
        assert text not in str(exc.value)
    return exc.value


def test_stage2_rows_returns_chunk_keys_and_query_ids(tmp_path):
    # ChunkRef.key written out: the four fields joined by tabs.
    assert es.stage2_rows(_stage2(tmp_path)) == (["doc-1\t0\t0\t5"], ["q-1", "q-2"])


def test_a_string_query_ids_refuses(tmp_path):
    _refuses(_stage2(tmp_path, query_ids="q-1"))


def test_chunks_that_are_not_a_list_refuse(tmp_path):
    _refuses(_stage2(tmp_path, chunks={"a": CHUNK}))


def test_a_non_string_query_id_refuses(tmp_path):
    _refuses(_stage2(tmp_path, query_ids=[1, "q-2"]))


def test_a_dimension_other_than_1024_refuses(tmp_path):
    _refuses(_stage2(tmp_path, embedding_dimension=768))


def test_a_chunk_missing_a_field_refuses_naming_no_key(tmp_path):
    _refuses(_stage2(tmp_path, chunks=[{k: v for k, v in CHUNK.items() if k != "end_token"}]))


def test_a_chunk_with_a_non_integer_offset_refuses(tmp_path):
    _refuses(_stage2(tmp_path, chunks=[{**CHUNK, "start_token": "x"}]))


def test_a_missing_stage2_manifest_refuses_naming_no_path(tmp_path):
    exc = _refuses(tmp_path / "absent.json")
    assert str(tmp_path) not in str(exc) and exc.__suppress_context__ is True
