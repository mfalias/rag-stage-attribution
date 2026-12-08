"""Round 2: the endpoint app through TestClient (tests 32 to 41, 55 and 56).

Synthetic fixtures only: a corpus tree and a corpus manifest under tmp_path, dev texts in
a dict, and hand-built matrices. Ids are fixture labels, and texts use neutral placeholder
tokens (alpha, bravo, ...), as in test_pool_candidates.py. Nothing under data/, runs/ or
judging/ is read. The guard is not installed here; tests 49 and 50 serve under it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import embeddings  # noqa: E402
import endpoint_app as ea  # noqa: E402
import endpoint_guard as eg  # noqa: E402
import endpoint_ranking as er  # noqa: E402
import endpoint_startup as es  # noqa: E402
import pool_candidates as pc  # noqa: E402

# Twelve documents that score for "alpha" with distinct term counts, plus one that does not.
DOCS = {f"doc-{i:02d}": " ".join(["alpha"] * i + ["kilo"] * (12 - i)) for i in range(1, 13)}
DOCS["doc-00"] = " ".join(["kilo"] * 12)
DOC_IDS = sorted(DOCS)
DEV_TEXTS = {"dq-1": "alpha", "dq-2": "alpha bravo"}
OUTSIDE_ID = "dq-9"  # shaped like a dev id, outside the dev suite
UNKNOWN_ID = "never-seen"
SENTINEL_ID = "dq-sentinel"
SENTINEL_TEXT = "alpha sentinel-text"

# One chunk per document; dq-1 scores doc-i at i/12, dq-2 at 1 - i/12.
CHUNKS = [embeddings.ChunkRef(d, 0, 0, 8) for d in DOC_IDS]
MATRIX = np.array([[i / 12, 1 - i / 12] for i in range(13)], dtype=embeddings.DTYPE)
QUERY_MATRIX = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=embeddings.DTYPE)


@pytest.fixture(autouse=True)
def keep_corpus_globals(monkeypatch):
    monkeypatch.setattr(pc, "CORPUS_DIR", pc.CORPUS_DIR)
    monkeypatch.setattr(pc, "MANIFEST_PATH", pc.MANIFEST_PATH)


def make_served(tmp_path: Path, report: dict | None = None) -> ea.Served:
    tree = tmp_path / "corpus"
    tree.mkdir()
    for doc_id, text in DOCS.items():
        (tree / f"{doc_id}.txt").write_text(text, encoding="utf-8")
    manifest = tmp_path / "corpus-manifest.json"
    manifest.write_text(json.dumps({"documents": [
        {"id": d, "sha256": hashlib.sha256(t.encode("utf-8")).hexdigest()}
        for d, t in DOCS.items()]}), encoding="utf-8")
    er.repoint_corpus(tree, manifest)
    adapter = er.DenseAdapter(MATRIX, QUERY_MATRIX, CHUNKS, list(DEV_TEXTS))
    return ea.Served(doc_ids=DOC_IDS, dev_texts=dict(DEV_TEXTS), adapter=adapter,
                     report=report if report is not None else {})


def client(served: ea.Served) -> TestClient:
    return TestClient(ea.build_app(served))


def rank(c: TestClient, **body):
    return c.post("/rank", json=body)


def expected(ranking) -> dict:
    return {"ids": {str(k): [d for d, _ in er.top_k(ranking, k)] for k in ea.KS},
            "scores": {str(k): [s for _, s in er.top_k(ranking, k)] for k in ea.KS}}


def refusal(label: str) -> dict:
    return {"error": label}


def test_32_bm25_text_returns_ordered_ids_with_scores_apart_for_each_k(tmp_path):
    r = rank(client(make_served(tmp_path)), system="bm25", text="alpha")
    assert r.status_code == 200
    assert r.json() == expected(er.bm25_ranking("alpha", DOC_IDS))
    assert [len(r.json()["ids"][str(k)]) for k in ea.KS] == list(ea.KS)


def test_33_bm25_text_with_a_matching_dev_id_is_served(tmp_path):
    c = client(make_served(tmp_path))
    with_id = rank(c, system="bm25", text="alpha", query_id="dq-1")
    assert with_id.status_code == 200
    assert with_id.json() == rank(c, system="bm25", text="alpha").json()


@pytest.mark.parametrize("system", ea.SYSTEMS)
def test_34_text_differing_from_the_dev_ids_text_is_refused(tmp_path, system):
    r = rank(client(make_served(tmp_path)), system=system, text="alpha kilo", query_id="dq-1")
    assert r.status_code == ea.STATUS_REFUSED
    assert r.json() == refusal(ea.LABEL_TEXT_MISMATCH)


def test_35_dense_with_a_dev_id_returns_ordered_ids_and_scores(tmp_path):
    served = make_served(tmp_path)
    r = rank(client(served), system="dense", text="alpha", query_id="dq-1")
    assert r.status_code == 200
    assert r.json() == expected(er.dense_ranking(served.adapter, "dq-1", DOC_IDS))


def test_36_dense_with_no_query_id_is_refused(tmp_path):
    r = rank(client(make_served(tmp_path)), system="dense", text="kilo")
    assert r.status_code == ea.STATUS_REFUSED
    assert r.json() == refusal(ea.LABEL_DENSE_NEEDS_ID)


def test_37_dense_with_text_alone_is_refused_even_when_it_equals_a_dev_text(tmp_path):
    r = rank(client(make_served(tmp_path)), system="dense", text=DEV_TEXTS["dq-1"])
    assert r.status_code == ea.STATUS_REFUSED
    assert r.json() == refusal(ea.LABEL_DENSE_NEEDS_ID)


@pytest.mark.parametrize("system", ea.SYSTEMS)
def test_38_unknown_and_outside_dev_ids_get_byte_identical_refusals(tmp_path, system):
    c = client(make_served(tmp_path))
    unknown = rank(c, system=system, text="alpha", query_id=UNKNOWN_ID)
    outside = rank(c, system=system, text="alpha", query_id=OUTSIDE_ID)
    assert unknown.status_code == outside.status_code == ea.STATUS_REFUSED
    assert unknown.content == outside.content
    assert unknown.json() == refusal(er.LABEL_UNKNOWN_QUERY)


def test_39_responses_hold_ids_and_scores_only_and_refusals_name_no_id_or_path(tmp_path):
    c = client(make_served(tmp_path))
    assert set(rank(c, system="bm25", text="alpha").json()) == {"ids", "scores"}
    refused = [rank(c, system="bm25", text="alpha kilo", query_id="dq-1"),
               rank(c, system="dense", text="alpha", query_id=OUTSIDE_ID),
               rank(c, system="bm25", text="x y")]  # no indexable terms, as in test 26
    for r in refused:
        assert r.status_code == ea.STATUS_REFUSED
        assert set(r.json()) == {"error"}
        for leak in ("dq-1", OUTSIDE_ID, "x y", str(tmp_path)):
            assert leak not in r.text


def test_40_no_generation_route_exists(tmp_path):
    app = ea.build_app(make_served(tmp_path))
    assert {route.path for route in app.routes} == set(ea.ROUTES)
    c = TestClient(app)
    assert c.post("/generate", json={"text": "alpha"}).status_code == 404
    assert c.get("/openapi.json").status_code == 404
    assert c.get("/docs").status_code == 404


def test_41_report_returns_labels_hashes_counts_and_the_guard_count(tmp_path):
    startup = es.StartupReport(
        artefacts=[es.ArtefactReport("dev_queries", "a1" * 32, True),
                   es.ArtefactReport("document_bound_digest", "b2" * 32, True)],
        corpus=es.TreeReport(checked=13, missing=0, mismatched=0, extra=1, digest="c3" * 32),
        rows=es.RowsReport(rows=2, dev_ids=2, matched=2, missing=0, extra=0),
        record_hashes={"dev_suite": "d4" * 32, "stage2_manifest": "e5" * 32})
    r = client(make_served(tmp_path, ea.report_body(startup))).get("/report")
    assert r.status_code == 200
    assert r.json() == {
        "artefacts": {"dev_queries": "a1" * 32, "document_bound_digest": "b2" * 32},
        "records": {"dev_suite": "d4" * 32, "stage2_manifest": "e5" * 32},
        "corpus": {"checked": 13, "missing": 0, "mismatched": 0, "extra": 1, "digest": "c3" * 32},
        "rows": {"rows": 2, "dev_ids": 2, "matched": 2, "missing": 0, "extra": 0},
        "guard_blocked": eg.blocked_count(),
    }
    for leak in ("doc-", "dq-", str(tmp_path)):
        assert leak not in r.text


INVALID_BODIES = {
    "missing-text": {"system": "bm25", "query_id": SENTINEL_ID},
    "empty-text": {"system": "bm25", "text": "", "query_id": SENTINEL_ID},
    "unknown-system": {"system": "sparse", "text": SENTINEL_TEXT, "query_id": SENTINEL_ID},
    "extra-field": {"system": "bm25", "text": SENTINEL_TEXT, "path": "<tmp>"},
    "text-not-a-string": {"system": "bm25", "text": 7, "query_id": SENTINEL_ID},
    "id-not-a-string": {"system": "dense", "text": SENTINEL_TEXT, "query_id": 7},
}


def _assert_nothing_leaks(r, capsys, caplog, tmp_path):
    out = capsys.readouterr()
    for leak in (SENTINEL_ID, SENTINEL_TEXT, str(tmp_path)):
        for where in (r.text, out.out, out.err, caplog.text):
            assert leak not in where


@pytest.mark.parametrize("case", [*INVALID_BODIES, "not-json"])
def test_55_a_validation_error_returns_a_fixed_label_and_leaks_nothing(
        tmp_path, capsys, caplog, case):
    caplog.set_level(logging.DEBUG)
    c = client(make_served(tmp_path))
    if case == "not-json":
        r = c.post("/rank", content=f"{SENTINEL_ID} {tmp_path} {SENTINEL_TEXT}".encode(),
                   headers={"content-type": "application/json"})
    else:
        r = rank(c, **{k: str(tmp_path) if v == "<tmp>" else v
                       for k, v in INVALID_BODIES[case].items()})
    assert r.status_code == ea.STATUS_INVALID
    assert r.json() == refusal(ea.LABEL_INVALID_REQUEST)
    _assert_nothing_leaks(r, capsys, caplog, tmp_path)


@pytest.mark.parametrize("system, target", [("bm25", "bm25_ranking"), ("dense", "dense_ranking")])
def test_56_an_unexpected_exception_returns_a_fixed_500_and_leaks_nothing(
        tmp_path, monkeypatch, capsys, caplog, system, target):
    caplog.set_level(logging.DEBUG)
    served = make_served(tmp_path)

    def boom(*args, **kwargs):
        raise RuntimeError(f"{SENTINEL_ID} {tmp_path / 'corpus'} {SENTINEL_TEXT}")

    monkeypatch.setattr(er, target, boom)
    r = rank(client(served), system=system, text=DEV_TEXTS["dq-1"], query_id="dq-1")
    assert r.status_code == ea.STATUS_INTERNAL
    assert r.json() == refusal(ea.LABEL_INTERNAL)
    _assert_nothing_leaks(r, capsys, caplog, tmp_path)
