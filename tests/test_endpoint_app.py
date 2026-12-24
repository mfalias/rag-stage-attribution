"""Round 2: the endpoint app through TestClient (tests 32 to 41, 55 and 56;
task 8: 144 to 157; limits: 174 to 177; body cap: 178 to 185; unparseable bodies: 187 to 189).

Synthetic fixtures only: a corpus tree and a corpus manifest under tmp_path, dev texts in
a dict, and hand-built matrices. Ids are fixture labels, and texts use neutral placeholder
tokens (alpha, bravo, ...), as in test_pool_candidates.py. Nothing under data/, runs/ or
judging/ is read. The guard is not installed here; tests 49 and 50 serve under it.
"""

from __future__ import annotations

import asyncio
import dataclasses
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
import endpoint_log as el  # noqa: E402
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
# The /rank length limits of 2026-12-22, in characters, and a value one over each.
TEXT_MAX = 4000
ID_MAX = 64
OVER_TEXT = SENTINEL_TEXT.ljust(TEXT_MAX + 1, "x")
OVER_ID = SENTINEL_ID.ljust(ID_MAX + 1, "x")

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
    "text-too-long": {"system": "bm25", "text": OVER_TEXT, "query_id": SENTINEL_ID},
    "id-too-long": {"system": "bm25", "text": SENTINEL_TEXT, "query_id": OVER_ID},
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


# --- task 8: request logging through build_app's log argument (spec §8; tests 144 to 157) ---
# Every log is opened inside a test body, never in a fixture, so a stub failure is a test
# failure. Sentinels are the fixture values above; nothing outside tmp_path is read.


def logged(tmp_path: Path, environ: dict | None = None):
    """A served fixture, a TestClient whose app logs to a fresh file, and that file's path."""
    served = make_served(tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    log = el.open_log({**(environ or {}), el.LOG_DIR_ENV: str(log_dir)}, "host")
    return served, client_with_log(served, log), log.path


def client_with_log(served: ea.Served, log) -> TestClient:
    return TestClient(ea.build_app(served, log=log))


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def section_6(ids: list[str]) -> str:
    payload = json.dumps(ids, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def whole_us(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def fixed_versions(monkeypatch):
    monkeypatch.setattr(ea.ev, "version_record", lambda path, environ: {"fixture": True})


def test_144_one_record_per_request_on_each_route(tmp_path, monkeypatch):
    fixed_versions(monkeypatch)
    _, c, path = logged(tmp_path)
    assert rank(c, system="bm25", text=DEV_TEXTS["dq-1"], query_id="dq-1").status_code == 200
    assert c.get("/report").status_code == 200
    assert c.get("/versions").status_code == 200
    got = records(path)
    assert [r["seq"] for r in got] == [1, 2, 3]
    assert [(r["route"], r["status"], r["outcome"]) for r in got] == [
        ("/rank", 200, "ok"), ("/report", 200, "ok"), ("/versions", 200, "ok")]
    assert all(r["schema"] == el.SCHEMA and r["side"] == "host" for r in got)
    assert set(got[1]) == set(got[2]) == set(el.COMMON_FIELDS)


@pytest.mark.parametrize("system", ["bm25", "dense"])
def test_145_a_served_ranking_is_logged_as_hashes_and_counts(tmp_path, system):
    _, c, path = logged(tmp_path)
    text = DEV_TEXTS["dq-1"]
    body = rank(c, system=system, text=text, query_id="dq-1").json()
    (r,) = records(path)
    assert set(r) == set(el.COMMON_FIELDS) | set(el.RANK_FIELDS)
    assert (r["system"], r["query_id"], r["query_id_present"], r["free_text"]) == (
        system, "dq-1", True, False)
    assert r["text_chars"] == len(text)
    assert r["text_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert r["ids"] == {k: {"n": len(ids), "sha256": section_6(ids)}
                        for k, ids in body["ids"].items()}


@pytest.mark.parametrize("query_id", [OUTSIDE_ID, UNKNOWN_ID])
def test_146_a_refused_id_is_never_logged(tmp_path, query_id):
    _, c, path = logged(tmp_path)
    assert rank(c, system="bm25", text="alpha", query_id=query_id).status_code == 400
    (r,) = records(path)
    assert r["outcome"] == er.LABEL_UNKNOWN_QUERY
    assert r["query_id_present"] is True
    assert [r["query_id"], r["text_chars"], r["text_sha256"], r["ids"]] == [None] * 4
    assert query_id.encode("utf-8") not in path.read_bytes()


def test_147_a_text_mismatch_logs_the_dev_id_and_no_text(tmp_path):
    _, c, path = logged(tmp_path)
    assert rank(c, system="bm25", text=SENTINEL_TEXT, query_id="dq-1").status_code == 400
    (r,) = records(path)
    assert (r["outcome"], r["query_id"], r["text_chars"], r["text_sha256"]) == (
        ea.LABEL_TEXT_MISMATCH, "dq-1", len(SENTINEL_TEXT), None)
    assert b"sentinel" not in path.read_bytes()


def test_148_free_text_logs_its_length_only(tmp_path):
    _, c, path = logged(tmp_path)
    assert rank(c, system="bm25", text=SENTINEL_TEXT).status_code == 200
    (r,) = records(path)
    assert (r["free_text"], r["query_id_present"], r["query_id"], r["text_sha256"]) == (
        True, False, None, None)
    assert r["text_chars"] == len(SENTINEL_TEXT)
    assert b"sentinel" not in path.read_bytes()


def test_149_dense_without_an_id_is_logged_as_its_refusal(tmp_path):
    _, c, path = logged(tmp_path)
    assert rank(c, system="dense", text="alpha").status_code == 400
    (r,) = records(path)
    assert (r["outcome"], r["system"], r["free_text"], r["ids"]) == (
        ea.LABEL_DENSE_NEEDS_ID, "dense", True, None)
    assert r["stages"]["select_us"] is None and r["stages"]["serialise_us"] is None


def test_150_an_invalid_request_logs_the_common_fields_only(tmp_path):
    _, c, path = logged(tmp_path)
    assert rank(c, system="bm25", text="alpha", extra=SENTINEL_TEXT).status_code == 422
    (r,) = records(path)
    assert set(r) == set(el.COMMON_FIELDS)
    assert (r["route"], r["status"], r["outcome"]) == ("/rank", 422, ea.LABEL_INVALID_REQUEST)
    assert b"sentinel" not in path.read_bytes()


def test_151_an_internal_error_logs_its_label_and_nothing_of_the_exception(tmp_path,
                                                                           monkeypatch):
    _, c, path = logged(tmp_path)

    def failing(*args, **kwargs):
        raise RuntimeError(f"a failure that names {SENTINEL_ID}")

    monkeypatch.setattr(er, "bm25_ranking", failing)
    assert rank(c, system="bm25", text="alpha").status_code == 500
    (r,) = records(path)
    assert r["outcome"] == ea.LABEL_INTERNAL
    data = path.read_bytes()
    assert SENTINEL_ID.encode("utf-8") not in data and b"Traceback" not in data


def test_152_other_paths_and_methods_are_not_logged(tmp_path, monkeypatch):
    fixed_versions(monkeypatch)
    _, c, path = logged(tmp_path)
    assert c.get("/versions").status_code == 200
    assert c.get("/rank").status_code == 405
    assert c.post("/not-a-route", json={}).status_code == 404
    assert [r["route"] for r in records(path)] == ["/versions"]
    assert b"not-a-route" not in path.read_bytes()


def test_153_stage_timings_are_whole_microseconds_or_null(tmp_path):
    _, c, path = logged(tmp_path)
    rank(c, system="bm25", text=DEV_TEXTS["dq-1"], query_id="dq-1")
    rank(c, system="bm25", text="alpha", query_id=UNKNOWN_ID)
    served_ok, refused = records(path)
    assert all(whole_us(served_ok["stages"][s]) for s in el.STAGES)
    assert served_ok["total_us"] >= sum(served_ok["stages"].values())
    assert whole_us(refused["stages"]["check_us"])
    assert [refused["stages"][s] for s in el.STAGES[1:]] == [None, None, None]


def test_154_rank_returns_the_same_with_or_without_a_timer(tmp_path):
    served = make_served(tmp_path)
    for system in ("bm25", "dense"):
        plain = ea.rank(served, system, DEV_TEXTS["dq-1"], "dq-1")
        timed = ea.rank(served, system, DEV_TEXTS["dq-1"], "dq-1", timer=el.StageTimer())
        assert timed == plain


def test_155_an_app_built_without_a_log_writes_nothing(tmp_path):
    served = make_served(tmp_path)
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    response = rank(client(served), system="bm25", text="alpha")
    assert response.status_code == 200
    assert response.json() == expected(er.bm25_ranking("alpha", served.doc_ids))
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before


def test_156_no_document_id_reaches_the_log(tmp_path):
    _, c, path = logged(tmp_path)
    for query_id, text in DEV_TEXTS.items():
        for system in ("bm25", "dense"):
            assert rank(c, system=system, text=text, query_id=query_id).status_code == 200
    data = path.read_bytes()
    assert len(records(path)) == 4
    assert [d for d in DOC_IDS if d.encode("utf-8") in data] == []


def test_157_no_environment_value_and_no_path_reaches_the_log(tmp_path):
    _, c, path = logged(tmp_path, {"FIXTURE_SETTING": "fixture-env-sentinel",
                                   "CODE_COMMIT": "not-a-commit"})
    assert rank(c, system="bm25", text="alpha").status_code == 200
    data = path.read_bytes()
    (r,) = records(path)
    assert r["code_commit"] is None
    assert b"fixture-env-sentinel" not in data and b"not-a-commit" not in data
    assert str(tmp_path).encode("utf-8") not in data


# --- length limits on /rank (ruled 2026-12-22; tests 174 to 177, and two rows of test 55) ---


@pytest.mark.parametrize("fill", ["x", "\N{LATIN SMALL LETTER E WITH ACUTE}"], ids=["ascii", "non-ascii"])
def test_174_a_text_at_the_limit_is_served(tmp_path, fill):
    text = "alpha ".ljust(TEXT_MAX, fill)
    assert len(text) == TEXT_MAX  # characters, not bytes
    r = rank(client(make_served(tmp_path)), system="bm25", text=text)
    assert r.status_code == 200
    assert r.json() == expected(er.bm25_ranking(text, DOC_IDS))


@pytest.mark.parametrize("system", ea.SYSTEMS)
def test_175_an_unknown_id_at_the_limit_gets_the_usual_refusal(tmp_path, system):
    c = client(make_served(tmp_path))
    at_limit = rank(c, system=system, text="alpha", query_id=UNKNOWN_ID.ljust(ID_MAX, "x"))
    unknown = rank(c, system=system, text="alpha", query_id=UNKNOWN_ID)
    assert at_limit.status_code == ea.STATUS_REFUSED
    assert at_limit.content == unknown.content
    assert at_limit.json() == refusal(er.LABEL_UNKNOWN_QUERY)


def test_176_an_explicit_null_query_id_is_accepted(tmp_path):
    c = client(make_served(tmp_path))
    null_id = rank(c, system="bm25", text="alpha", query_id=None)
    assert null_id.status_code == 200
    assert null_id.json() == rank(c, system="bm25", text="alpha").json()


@pytest.mark.parametrize("over", [{"text": OVER_TEXT}, {"query_id": OVER_ID}], ids=["text", "query-id"])
def test_177_an_oversized_request_logs_the_common_fields_only(tmp_path, over):
    _, c, path = logged(tmp_path)
    assert rank(c, **{"system": "bm25", "text": "alpha", **over}).status_code == 422
    (r,) = records(path)
    assert set(r) == set(el.COMMON_FIELDS)
    assert (r["route"], r["status"], r["outcome"]) == ("/rank", 422, ea.LABEL_INVALID_REQUEST)
    assert b"sentinel" not in path.read_bytes()


# --- body cap on /rank (ruled 2026-12-23 and 2026-12-24; tests 178 to 185) ---

BODY_MAX = 65_536  # bytes, a literal: a changed constant in the app must fail here
TOO_LARGE = "request body is too large"
JSON_TYPE = {"content-type": "application/json"}


def body_of(size: int, **fields) -> bytes:
    """A /rank body padded to size bytes with trailing spaces, which JSON allows."""
    raw = json.dumps({"system": "bm25", "text": "alpha", **fields}).encode("utf-8")
    assert len(raw) <= size
    return raw.ljust(size, b" ")


def split(body: bytes, size: int = 16_384) -> list[bytes]:
    return [body[i:i + size] for i in range(0, len(body), size)]


def escaped(value: str) -> str:
    """value as a JSON string with every character written as a \\u escape."""
    raw = value.encode("utf-16-be")
    return '"' + "".join(f"\\u{raw[i]:02x}{raw[i + 1]:02x}"
                         for i in range(0, len(raw), 2)) + '"'


def drive(app, chunks: list[bytes], headers=(), complete: bool = True):
    """POST /rank straight to the ASGI app, one message per chunk, with no Content-Length
    unless headers gives one. With complete=False the client leaves after the last chunk.
    Returns the status, the JSON and the messages taken."""
    taken, sent = 0, []

    async def receive():
        nonlocal taken
        if taken == len(chunks):
            return {"type": "http.disconnect"}
        taken += 1
        return {"type": "http.request", "body": chunks[taken - 1],
                "more_body": taken < len(chunks) or not complete}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": "/rank", "raw_path": b"/rank",
             "root_path": "", "query_string": b"", "client": ("127.0.0.1", 1),
             "server": ("127.0.0.1", 80),
             "headers": [(b"content-type", b"application/json"), *headers]}
    asyncio.run(app(scope, receive, send))
    body = b"".join(m.get("body", b"") for m in sent)
    return sent[0]["status"], json.loads(body), taken


def test_178_a_body_at_the_cap_is_not_refused_for_size(tmp_path):
    c = client(make_served(tmp_path))
    r = c.post("/rank", content=body_of(BODY_MAX), headers=JSON_TYPE)
    assert r.request.headers["content-length"] == str(BODY_MAX)
    assert r.status_code == 200
    assert r.json() == rank(c, system="bm25", text="alpha").json()


@pytest.mark.parametrize("case", ["valid", "not-json"])
def test_179_one_byte_over_the_cap_gets_a_fixed_413(tmp_path, capsys, caplog, case):
    caplog.set_level(logging.DEBUG)
    body = body_of(BODY_MAX + 1, text=SENTINEL_TEXT, query_id=SENTINEL_ID)
    if case == "not-json":
        body = SENTINEL_TEXT.encode().ljust(BODY_MAX + 1, b"x")
    r = client(make_served(tmp_path)).post("/rank", content=body, headers=JSON_TYPE)
    assert r.status_code == 413
    assert r.json() == refusal(TOO_LARGE)
    _assert_nothing_leaks(r, capsys, caplog, tmp_path)


@pytest.mark.parametrize("size, status", [(BODY_MAX, 200), (BODY_MAX + 1, 413)])
def test_180_the_cap_holds_without_a_content_length(tmp_path, size, status):
    app = ea.build_app(make_served(tmp_path))
    got, body, _ = drive(app, split(body_of(size)))
    assert got == status
    assert (body == refusal(TOO_LARGE)) is (status == 413)


def test_181_a_chunked_body_is_not_read_past_the_cap(tmp_path):
    app = ea.build_app(make_served(tmp_path))
    status, _, taken = drive(app, [b" " * 16_384] * 256)
    assert (status, taken) == (413, 5)  # four chunks reach the cap, the fifth passes it


def test_182_a_declared_oversize_is_refused_before_any_body_is_read(tmp_path):
    app = ea.build_app(make_served(tmp_path))
    declared = [(b"content-length", str(BODY_MAX + 1).encode())]
    status, body, taken = drive(app, split(body_of(BODY_MAX + 1)), declared)
    assert (status, body, taken) == (413, refusal(TOO_LARGE), 0)


def test_183_the_largest_request_the_field_limits_allow_is_served(tmp_path):
    # Characters outside the BMP take two \u escapes, 12 bytes: the worst case.
    text, query_id = "\U0001F600" * TEXT_MAX, "\U0001F601" * ID_MAX
    served = dataclasses.replace(
        make_served(tmp_path), dev_texts={query_id: text},
        adapter=er.DenseAdapter(MATRIX, QUERY_MATRIX, CHUNKS, [query_id, "dq-2"]))
    fields = {"system": "dense", "text": text, "query_id": query_id}
    body = ("{" + ", ".join(f"{escaped(k)}: {escaped(v)}" for k, v in fields.items())
            + "}").encode("ascii")
    assert json.loads(body) == fields
    assert len(body) == 48_930 < BODY_MAX
    r = client(served).post("/rank", content=body, headers=JSON_TYPE)
    assert r.status_code == 200
    assert r.json() == expected(er.dense_ranking(served.adapter, query_id, DOC_IDS))


@pytest.mark.parametrize("declared", [True, False], ids=["content-length", "chunked"])
def test_184_a_413_logs_the_common_fields_only(tmp_path, declared):
    _, c, path = logged(tmp_path)
    body = body_of(BODY_MAX + 1, text=SENTINEL_TEXT, query_id=SENTINEL_ID)
    headers = [(b"content-length", str(len(body)).encode())] if declared else []
    status, answer, _ = drive(c.app, split(body), headers)
    assert (status, answer) == (413, refusal(TOO_LARGE))
    (r,) = records(path)
    assert set(r) == set(el.COMMON_FIELDS)
    assert (r["route"], r["status"], r["outcome"]) == ("/rank", 413, TOO_LARGE)
    assert (r["schema"], r["log_dropped"]) == (1, 0)
    assert b"sentinel" not in path.read_bytes()


def test_185_the_cap_applies_to_post_rank_only(tmp_path):
    c = client(make_served(tmp_path))
    over = b" " * (BODY_MAX + 1)
    assert c.request("GET", "/report", content=over).status_code == 200
    assert c.post("/not-a-route", content=over).status_code == 404
    assert c.put("/rank", content=over).status_code == 405


# --- bodies FastAPI cannot parse (ruled 2026-12-24; tests 187 to 189) ---

UNPARSEABLE = {
    "not-utf-8": b'{"system": "bm25", "text": "' + SENTINEL_TEXT.encode() + b'\xff"}',
    "deeply-nested": b"[" * 30_000 + b"]" * 30_000,
    "long-number": b'{"system": "bm25", "text": ' + b"7" * 5_000 + b"}",
    "client-left": b'{"system": "bm25", "text": "' + SENTINEL_TEXT.encode(),
}


def send_unparseable(app, case: str):
    return drive(app, [UNPARSEABLE[case]], complete=case != "client-left")


@pytest.mark.parametrize("case", UNPARSEABLE)
def test_187_an_unparseable_body_gets_the_fixed_422(tmp_path, capsys, caplog, case):
    caplog.set_level(logging.DEBUG)
    status, answer, _ = send_unparseable(ea.build_app(make_served(tmp_path)), case)
    assert (status, answer) == (ea.STATUS_INVALID, refusal(ea.LABEL_INVALID_REQUEST))
    out = capsys.readouterr()
    for leak in (SENTINEL_TEXT, str(tmp_path)):
        for where in (out.out, out.err, caplog.text):
            assert leak not in where


@pytest.mark.parametrize("case", UNPARSEABLE)
def test_188_an_unparseable_body_logs_the_common_fields_only(tmp_path, case):
    _, c, path = logged(tmp_path)
    send_unparseable(c.app, case)
    (r,) = records(path)
    assert set(r) == set(el.COMMON_FIELDS)
    assert (r["route"], r["status"], r["outcome"], r["log_dropped"]) == (
        "/rank", 422, ea.LABEL_INVALID_REQUEST, 0)
    assert b"sentinel" not in path.read_bytes()


@pytest.mark.parametrize("method, path, status, detail, allow", [
    ("POST", "/not-a-route", 404, "Not Found", None),
    ("GET", "/rank", 405, "Method Not Allowed", "POST"),
])
def test_189_a_404_and_a_405_keep_the_default_answer(tmp_path, method, path, status, detail, allow):
    r = client(make_served(tmp_path)).request(method, path)
    assert r.status_code == status
    assert r.json() == {"detail": detail}
    assert r.headers.get("allow") == allow
