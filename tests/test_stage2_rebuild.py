"""Tests for `scripts/stage2_rebuild.py`: step records, the matrix check and the CLI.

Stage 2 design: decisions/portfolio.md in the vault, the 2026-10-05 entry and its
annotations. Temporary paths only: no key, no network, no tokenizer, and no read of
runs/, judging/, manifests/ or suites/.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import embed_corpus as ec  # noqa: E402
import embeddings as emb  # noqa: E402

GOOD = {"outcome": "completed", "rows": 3,
        "reads": {"queries_file": "data/stage2/dev-queries.jsonl", "corpus_texts": None}}


@pytest.fixture
def sr():
    """The module under test, imported here so that until it exists every test errors at
    setup with the same ModuleNotFoundError, instead of the file failing to collect."""
    import stage2_rebuild
    return stage2_rebuild


@pytest.fixture
def record_dir(tmp_path, monkeypatch, sr):
    """The record base, patched on both modules, so no test can write under the real
    docs/stage2 whichever constant the script reads."""
    base = tmp_path / "stage2"
    monkeypatch.setattr(ec, "STAGE2_RECORD_DIR", base)
    monkeypatch.setattr(sr, "STAGE2_RECORD_DIR", base, raising=False)
    return base


def _files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and not p.is_symlink()}


def _matrix(tmp_path: Path, rows: int = 3, dim: int = 4) -> tuple[Path, bytes]:
    data = np.arange(rows * dim, dtype=np.float32).tobytes()
    path = tmp_path / "m.docs.f32"
    path.write_bytes(data)
    return path, data


@pytest.mark.parametrize("bad", ["", "-r", "../r", "r/s", "r..s", "r" * 101, "r é"])
def test_a_run_id_outside_the_rule_is_refused(sr, record_dir, bad):
    with pytest.raises(SystemExit, match="^run id refused"):
        sr.claim_step_record(bad, "dev-queries")
    assert not record_dir.exists()


def test_a_step_record_is_never_overwritten(sr, record_dir, tmp_path):
    sr.fill_step_record(sr.claim_step_record("r1", "dev-queries"), GOOD)
    path = record_dir / "r1" / "dev-queries.json"
    expected = {"step": "dev-queries", "run_id": "r1", **GOOD}
    assert path.read_text() == json.dumps(expected, sort_keys=True, indent=2,
                                          ensure_ascii=True) + "\n"
    before = _files(tmp_path)
    with pytest.raises(SystemExit, match="already exists; a record is never overwritten"):
        sr.claim_step_record("r1", "dev-queries")
    assert _files(tmp_path) == before


def test_only_the_five_steps_are_accepted(sr, record_dir):
    assert sr.STEPS == ("embed", "dev-queries", "compare-manifest", "compare-rankings",
                        "compare-queries", "batch-probe")
    for step in ("rank", "embed.json", "../embed", ""):
        with pytest.raises(SystemExit, match="^step refused"):
            sr.claim_step_record("r2", step)
    assert not record_dir.exists()


def test_each_step_record_names_its_reads(sr, record_dir, tmp_path, monkeypatch):
    fake_root = tmp_path / "repo"
    (fake_root / "data" / "stage2").mkdir(parents=True)
    monkeypatch.setattr(emb, "REPO_ROOT", fake_root)
    assert sr.repo_relative(fake_root / "data" / "stage2" / "dev-queries.jsonl") \
        == "data/stage2/dev-queries.jsonl"
    assert sr.repo_relative(tmp_path / "outside.jsonl") is None
    with pytest.raises(SystemExit, match="^record refused: no reads"):
        sr.check_record({"outcome": "completed"})


def test_a_record_value_that_is_an_absolute_path_is_refused(sr):
    for value in ("/tmp/x.jsonl", "~/rag-corpus-stage1-verified"):
        with pytest.raises(SystemExit, match="^record refused: absolute path"):
            sr.check_record({"outcome": "completed", "reads": {"corpus_texts": value}})


def test_a_record_value_of_another_type_is_refused(sr):
    for value in (b"bytes", {1, 2}, Path("data/x"), object()):
        with pytest.raises(SystemExit, match="^record refused: type"):
            sr.check_record({"outcome": "completed", "reads": {}, "x": value})
    with pytest.raises(SystemExit, match="^record refused: type"):
        sr.check_record({"outcome": "completed", "reads": {}, 1: "non-str key"})


def test_a_record_holding_a_document_id_is_refused(sr):
    # A made-up id in the corpus's id shape, not a real document.
    with pytest.raises(SystemExit, match="^record refused: document id"):
        sr.check_record({"outcome": "completed", "reads": {}, "note": "1234-56789"})


def test_a_matrix_of_the_right_size_and_digest_is_reported(sr, tmp_path):
    path, data = _matrix(tmp_path)
    digest = hashlib.sha256(data).hexdigest()
    report = {"sha256": digest, "size_bytes": 48, "size_ok": True}
    assert sr.check_matrix(path, rows=3, dimension=4, expected_sha256=digest) == report
    assert sr.check_matrix(path, rows=3, dimension=4) == report


def test_a_matrix_of_the_wrong_size_is_refused(sr, tmp_path):
    path, _ = _matrix(tmp_path)
    with pytest.raises(SystemExit, match="^matrix refused: size"):
        sr.check_matrix(path, rows=4, dimension=4)


def test_a_matrix_with_the_wrong_digest_is_refused(sr, tmp_path):
    path, _ = _matrix(tmp_path)
    with pytest.raises(SystemExit, match="^matrix refused: sha256"):
        sr.check_matrix(path, rows=3, dimension=4, expected_sha256="0" * 64)


def test_the_cli_refuses_no_subcommand(sr, capsys):
    for argv in ([], ["rank-everything"]):
        with pytest.raises(SystemExit) as exc:
            sr.main(argv)
        assert exc.value.code == 2
        assert "usage:" in capsys.readouterr().err


def test_stage2_rebuild_defines_no_record_dir_of_its_own(sr):
    """The script reads embed_corpus.STAGE2_RECORD_DIR at call time and defines none of its
    own, so the two record bases cannot drift. This test does not use the record_dir
    fixture, because that fixture creates the attribute on the module."""
    assert "STAGE2_RECORD_DIR" not in vars(sr)


def test_a_refused_record_leaves_the_claim_empty(sr, record_dir):
    claim = sr.claim_step_record("r3", "dev-queries")
    with pytest.raises(SystemExit, match="^record refused: no reads"):
        sr.fill_step_record(claim, {"outcome": "completed"})
    path = record_dir / "r3" / "dev-queries.json"
    assert path.exists() and path.stat().st_size == 0
    with pytest.raises(SystemExit, match="already exists; a record is never overwritten"):
        sr.claim_step_record("r3", "dev-queries")


def test_a_run_id_shaped_like_a_document_id_keeps_its_record(sr, record_dir):
    """fill_step_record validates the supplied record before it adds step and run_id, so the
    run-id rule stays exactly check_run_id and a run id in the document-id shape (made up
    here, not a real document) is not refused."""
    sr.fill_step_record(sr.claim_step_record("1234-56789", "dev-queries"), GOOD)
    written = json.loads((record_dir / "1234-56789" / "dev-queries.json").read_text())
    assert written["run_id"] == "1234-56789"


DEV_IDS = ["dq-01", "dq-02", "dq-03"]
SENTINEL_ID = "zz-holdout-sentinel-77"
SENTINEL_TEXT = "PLUM-HOLDOUT-SENTINEL question text"

# The audit pattern of tests/test_embed_corpus.py: every open and listing raises an
# event; with `deny` set a match is blocked as well as recorded; paths are compared
# by realpath, so direct, "..", relative and symlinked forms all match.
_AUDIT: dict = {"active": False, "root": None, "touched": [], "deny": False}


def _audit(event: str, args: tuple) -> None:
    if not _AUDIT["active"] or event not in ("open", "os.listdir", "os.scandir", "glob.glob"):
        return
    target = args[0] if args else None
    if isinstance(target, (str, bytes, os.PathLike)):
        path = os.path.realpath(os.fsdecode(target))
        root = os.path.realpath(_AUDIT["root"])
        if path == root or path.startswith(root + os.sep):
            _AUDIT["touched"].append(path)
            if _AUDIT["deny"]:
                raise PermissionError(f"audit hook denied {event} on {path}")


sys.addaudithook(_audit)


def _suite_doc(ids: list[str]) -> dict:
    canonical = "\n".join(sorted(ids)) + "\n"
    return {"suite": "dev", "n_queries": len(ids),
            "content_hash": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "query_ids": sorted(ids)}


def _write_inputs(queries: Path, dev: Path) -> None:
    """Three dev rows and one made-up holdout row whose id and text are distinctive, in a
    file order (dq-03, the holdout row, dq-01, dq-02) that differs from dev.json's sorted
    order. Each dev row's text is "dev question N", N its index in DEV_IDS."""
    text = {q: f"dev question {i}" for i, q in enumerate(DEV_IDS)}
    rows = [{"query_id": "dq-03", "query": text["dq-03"]},
            {"query_id": SENTINEL_ID, "query": SENTINEL_TEXT},
            {"query_id": "dq-01", "query": text["dq-01"]},
            {"query_id": "dq-02", "query": text["dq-02"]}]
    queries.parent.mkdir(parents=True, exist_ok=True)
    queries.write_text("".join(json.dumps(r) + "\n" for r in rows))
    dev.write_text(json.dumps(_suite_doc(DEV_IDS)))


@pytest.fixture
def dq(tmp_path):
    inputs = tmp_path / "inputs"
    paths = {"queries": inputs / "queries.jsonl", "dev": inputs / "dev.json",
             "out": tmp_path / "data" / "stage2" / "dev-queries.jsonl"}
    _write_inputs(paths["queries"], paths["dev"])
    return paths


def _dev_queries(sr, paths: dict, run_id: str = "d1") -> int:
    return sr.main(["dev-queries", "--run-id", run_id, "--queries", str(paths["queries"]),
                    "--dev", str(paths["dev"]), "--out", str(paths["out"])])


def test_dev_queries_writes_only_dev_rows(sr, record_dir, dq):
    assert _dev_queries(sr, dq) == 0
    rows = [json.loads(line) for line in dq["out"].read_text().splitlines()]
    # DEV_IDS order, the sorted order of dev.json, not the query file's order.
    assert rows == [{"query_id": q, "query": f"dev question {i}"} for i, q in enumerate(DEV_IDS)]


def test_dev_queries_output_holds_no_non_dev_text(sr, record_dir, dq, capsys):
    assert _dev_queries(sr, dq) == 0
    printed = capsys.readouterr()
    for text in (printed.out, printed.err, dq["out"].read_text(),
                 (record_dir / "d1" / "dev-queries.json").read_text()):
        assert SENTINEL_ID not in text and "PLUM-HOLDOUT-SENTINEL" not in text
    assert [json.loads(line)["query_id"] for line in dq["out"].read_text().splitlines()] \
        == DEV_IDS


def test_dev_queries_record_names_its_reads_and_the_output_digest(
        sr, record_dir, tmp_path, monkeypatch):
    fake_root = tmp_path / "repo"
    paths = {"queries": fake_root / "suites" / "queries.jsonl",
             "dev": fake_root / "suites" / "dev.json",
             "out": fake_root / "data" / "stage2" / "dev-queries.jsonl"}
    _write_inputs(paths["queries"], paths["dev"])
    monkeypatch.setattr(emb, "REPO_ROOT", fake_root)
    assert _dev_queries(sr, paths, run_id="d3") == 0
    out_bytes = paths["out"].read_bytes()
    record = json.loads((record_dir / "d3" / "dev-queries.json").read_text())
    assert record == {
        "step": "dev-queries", "run_id": "d3", "outcome": "completed", "exception_type": None,
        "reads": {"queries_file": "suites/queries.jsonl", "dev_suite": "suites/dev.json"},
        "dev_ids": 3, "rows_read": 4, "rows_kept": 3, "rows_dropped": 1, "missing": 0,
        "output": {"path": "data/stage2/dev-queries.jsonl",
                   "sha256": hashlib.sha256(out_bytes).hexdigest(), "rows": 3},
    }


def test_dev_queries_refuses_an_existing_output(sr, record_dir, dq):
    dq["out"].parent.mkdir(parents=True)
    dq["out"].write_bytes(b"old\n")
    _AUDIT.update(active=True, root=dq["queries"], touched=[], deny=True)
    try:
        with pytest.raises(SystemExit, match="^dev-queries refused: the output already exists"):
            _dev_queries(sr, dq)
    finally:
        _AUDIT.update(active=False, deny=False)
    assert _AUDIT["touched"] == []
    assert dq["out"].read_bytes() == b"old\n"
    assert not record_dir.exists()


def test_dev_queries_reports_dev_ids_missing_from_the_query_file(sr, record_dir, dq, capsys):
    dq["dev"].write_text(json.dumps(_suite_doc(DEV_IDS + ["dq-99"])))
    with pytest.raises(SystemExit,
                       match="^dev-queries refused: dev ids missing from the query file: 1") as exc:
        _dev_queries(sr, dq, run_id="d5")
    assert "dq-99" not in str(exc.value) and "dq-99" not in capsys.readouterr().err
    assert not dq["out"].exists()
    record = json.loads((record_dir / "d5" / "dev-queries.json").read_text())
    assert record["outcome"] == "refused: dev ids missing from the query file"
    assert record["missing"] == 1 and record["output"] is None


BAD_QUERY_LINES = {
    "duplicate": json.dumps({"query_id": SENTINEL_ID, "query": "again"}) + "\n",
    "invalid json": '{"query_id": "zz-holdout-sentinel-88", "query": "PLUM-HOLDOUT-SENTINEL broken\n',
    "empty field": json.dumps({"query_id": "zz-holdout-sentinel-88", "query": ""}) + "\n",
}


@pytest.mark.parametrize("form", list(BAD_QUERY_LINES))
def test_dev_queries_refuses_a_bad_query_file_without_showing_why(
        sr, record_dir, dq, capsys, form):
    with dq["queries"].open("a") as fh:
        fh.write(BAD_QUERY_LINES[form])
    with pytest.raises(SystemExit,
                       match="^dev-queries refused: the query file could not be read as queries"
                       ) as exc:
        _dev_queries(sr, dq, run_id="d6")
    printed = capsys.readouterr()
    trace = "".join(traceback.format_exception(type(exc.value), exc.value,
                                               exc.value.__traceback__))
    record_text = (record_dir / "d6" / "dev-queries.json").read_text()
    for text in (str(exc.value), printed.out, printed.err, trace, record_text):
        assert "zz-holdout-sentinel" not in text and "PLUM-HOLDOUT-SENTINEL" not in text
    assert not dq["out"].exists()
    record = json.loads(record_text)
    assert record["outcome"] == "refused: the query file could not be read as queries"
    assert record["output"] is None


def test_dev_queries_never_opens_the_real_suites(sr, record_dir, dq, tmp_path, monkeypatch):
    # Self-check on a temporary stand-in: deny mode blocks and records each path form.
    stand_dir = tmp_path / "stand-in"
    stand_dir.mkdir()
    stand = stand_dir / "queries.jsonl"
    stand.write_text("{}\n")
    link = tmp_path / "stand-in-link.jsonl"
    os.symlink(str(stand), link)
    monkeypatch.chdir(stand_dir)
    probes = [str(stand), str(stand_dir / ".." / "stand-in" / "queries.jsonl"),
              "queries.jsonl", str(link)]
    _AUDIT.update(active=True, root=stand, touched=[], deny=True)
    try:
        for probe in probes:
            with pytest.raises(PermissionError):
                open(probe).close()
    finally:
        _AUDIT.update(active=False, deny=False)
    assert len(_AUDIT["touched"]) == len(probes)

    _AUDIT.update(active=True, root=emb.REPO_ROOT / "suites", touched=[], deny=True)
    try:
        assert _dev_queries(sr, dq, run_id="d7") == 0
    finally:
        _AUDIT.update(active=False, deny=False)
    assert _AUDIT["touched"] == []


@pytest.mark.parametrize("option", ["--run-id", "--queries", "--dev", "--out"])
def test_dev_queries_requires_each_argument(sr, record_dir, dq, capsys, option):
    argv = ["dev-queries", "--run-id", "d8", "--queries", str(dq["queries"]),
            "--dev", str(dq["dev"]), "--out", str(dq["out"])]
    i = argv.index(option)
    del argv[i:i + 2]
    with pytest.raises(SystemExit) as exc:
        sr.main(argv)
    assert exc.value.code == 2
    assert f"the following arguments are required: {option}" in capsys.readouterr().err
    assert not dq["out"].exists()
    assert not record_dir.exists()


def test_dev_queries_refuses_an_undecodable_query_file_without_showing_why(
        sr, record_dir, dq, capsys):
    """A byte that is not valid UTF-8 makes the read raise something other than the
    SystemExit that load_queries uses for its own refusals. dev-queries must replace that
    exception with its fixed message, and `from None` must leave no chained original. The
    decode error's message holds no sentinel text, so the sentinel check alone cannot tell
    a chained original from a clean refusal; the checks for the codec wording can."""
    with dq["queries"].open("ab") as fh:
        fh.write(b'{"query_id": "zz-holdout-sentinel-88", "query": "PLUM-HOLDOUT-SENTINEL \xff"}\n')
    with pytest.raises(
            SystemExit,
            match="^dev-queries refused: the query file could not be read as queries") as exc:
        _dev_queries(sr, dq, run_id="d9")
    printed = capsys.readouterr()
    trace = "".join(traceback.format_exception(
        type(exc.value), exc.value, exc.value.__traceback__))
    record_text = (record_dir / "d9" / "dev-queries.json").read_text()
    for text in (str(exc.value), printed.out, printed.err, trace, record_text):
        assert "zz-holdout-sentinel" not in text and "PLUM-HOLDOUT-SENTINEL" not in text
        assert "UnicodeDecodeError" not in text and "codec" not in text
    assert not dq["out"].exists()
    record = json.loads(record_text)
    assert record["outcome"] == "refused: the query file could not be read as queries"
    assert record["output"] is None


# ---------------------------------------------------------------------------------------
# compare-manifest. Design: the 2026-10-05 stage 2 entry and its three 2026-10-20
# annotations (the dev subset; the checks and the record; the arguments, exit status and
# record details). Each test works in a named temporary directory that the `cm` fixture
# makes and removes, never tmp_path. Vectors come from MockEmbedder only, the dev subset
# from a temporary suites/dev.json, and both manifests from EmbeddingStore.write. No test
# opens the real suites/ or manifests/.

REAL_ROOT = emb.REPO_ROOT  # captured at import, before any test patches REPO_ROOT
DIM = 8
DOC_MARK = "zz-doc-sentinel"
PLAN = [(f"{DOC_MARK}-a", 0, 0, 10), (f"{DOC_MARK}-b", 0, 0, 32000),
        (f"{DOC_MARK}-b", 1, 28800, 40000), (f"{DOC_MARK}-c", 0, 0, 7)]
STORED_QIDS = DEV_IDS + [SENTINEL_ID]
REQUIRED = ("chunks", "query_ids", "matrix_path", "embedding_matrix_sha256",
            "embedding_dimension", "chunking")
BYTES_KEYS = ("schema", "n_rows", "n_documents", "corpus_sha256", "doc_ids_sha256",
              "embedding_model", "embedding_dimension", "embedding_version", "similarity")
CHUNKING_KEYS = ("max_tokens", "overlap_fraction", "boundary", "aggregation",
                 "chunk_plan_sha256", "n_chunks", "n_documents")


def _vectors(plan, salt: str = "") -> np.ndarray:
    keys = [emb.ChunkRef(*p).key for p in plan]
    return emb.MockEmbedder(dimension=DIM).embed([salt + k for k in keys])


def _build(where: Path, query_ids: list[str], plan=PLAN, matrix=None) -> Path:
    """Write one side with EmbeddingStore.write and return its manifest path."""
    embedder = emb.MockEmbedder(dimension=DIM)
    store = emb.EmbeddingStore(
        chunks=[emb.ChunkRef(*p) for p in plan],
        matrix=_vectors(plan) if matrix is None else matrix,
        model=embedder.name, dimension=DIM, version=embedder.version,
        corpus_sha256="c" * 64, query_ids=list(query_ids),
        query_matrix=embedder.embed(list(query_ids), kind="query"))
    manifest = where / "embedding-manifest.json"
    store.write(directory=where / "matrices", manifest=manifest)
    return manifest


@pytest.fixture
def cm(sr, monkeypatch):
    """A named temporary repo root holding both sides and suites/dev.json, with REPO_ROOT
    and the record base pointing inside it. mkdtemp made it, so it is removed afterwards."""
    root = Path(tempfile.mkdtemp(prefix="test-compare-manifest-"))
    try:
        monkeypatch.setattr(emb, "REPO_ROOT", root)
        monkeypatch.setattr(ec, "STAGE2_RECORD_DIR", root / "docs" / "stage2")
        dev = root / "suites" / "dev.json"
        dev.parent.mkdir(parents=True)
        dev.write_text(json.dumps(_suite_doc(DEV_IDS)))
        yield {"root": root, "dev": dev, "records": root / "docs" / "stage2",
               "stored": _build(root / "manifests", STORED_QIDS),
               "new": _build(root / "data" / "stage2" / "new", DEV_IDS)}
    finally:
        shutil.rmtree(root)


def _cm(sr, cm, run_id: str = "c1", new: Path | None = None) -> int:
    return sr.main(["compare-manifest", "--run-id", run_id, "--stored", str(cm["stored"]),
                    "--new", str(new or cm["new"]), "--dev", str(cm["dev"])])


def _record(cm, run_id: str = "c1") -> dict:
    return json.loads((cm["records"] / run_id / "compare-manifest.json").read_text())


def _edit(manifest: Path, change) -> None:
    data = json.loads(manifest.read_text())
    change(data)
    manifest.write_text(json.dumps(data, indent=2) + "\n")


def _matrix_file(cm, side: str) -> Path:
    return cm["root"] / json.loads(cm[side].read_text())["matrix_path"]


def _replace(cm, side: str, query_ids, plan=PLAN, matrix=None) -> None:
    where = cm[side].parent
    shutil.rmtree(where)
    cm[side] = _build(where, query_ids, plan, matrix)


def _refused(sr, cm, outcome: str) -> dict:
    with pytest.raises(SystemExit, match=f"^compare-manifest {outcome}"):
        _cm(sr, cm)
    record = _record(cm)
    assert record["outcome"] == outcome and record["exception_type"] is None
    assert record["identical"] is None
    return record


def _turned(u: np.ndarray, w: np.ndarray, cosine: float) -> np.ndarray:
    v = w - np.dot(w, u) * u
    v /= np.linalg.norm(v)
    return cosine * u + math.sqrt(1.0 - cosine * cosine) * v


def test_compare_manifest_same_plan_gives_a_true_verdict(sr, cm):
    """The stored side holds a holdout-like id outside the dev subset: filtered out, not
    counted as missing."""
    assert _cm(sr, cm) == 0
    r = _record(cm)
    assert r["outcome"] == "completed" and r["exception_type"] is None
    assert r["identical"] is True
    assert r["keys"] == {"only_in_stored": [], "only_in_new": []}
    assert r["fields"] == {k: "equal" for k in BYTES_KEYS}
    assert r["chunking"] == {k: "equal" for k in CHUNKING_KEYS}
    assert r["query_ids"] == {"matched": 3, "missing": 0, "extra": 0, "order_same": True}
    assert r["chunk_plan"] == {"digest_equal": True, "matched": None, "missing": None,
                               "extra": None, "order_same": None}


def test_compare_manifest_exempt_values_may_differ(sr, cm):
    nudged = _vectors(PLAN) + 1e-3 * _vectors(PLAN, salt="nudge")
    nudged /= np.linalg.norm(nudged, axis=1, keepdims=True)
    _replace(cm, "new", DEV_IDS, matrix=nudged.astype(np.float32))
    stored, new = (json.loads(cm[s].read_text()) for s in ("stored", "new"))
    for key in ("embedding_matrix_sha256", "embedding_query_matrix_sha256",
                "matrix_path", "query_matrix_path"):
        assert stored[key] != new[key]
    assert _cm(sr, cm) == 0
    r = _record(cm)
    assert r["identical"] is True and r["cosine"]["min"] < 1.0


@pytest.mark.parametrize("key", ["embedding_query_matrix_sha256", "query_matrix_path"])
def test_compare_manifest_an_exempt_key_must_be_present(sr, cm, key):
    _edit(cm["new"], lambda d: d.pop(key))
    assert _cm(sr, cm) == 0
    r = _record(cm)
    assert r["identical"] is False
    assert r["keys"] == {"only_in_stored": [key], "only_in_new": []}


def test_compare_manifest_a_key_on_one_side_only_is_named_and_fails_the_verdict(sr, cm):
    def change(d):
        d.pop("similarity")
        d["added_key"] = 1
    _edit(cm["new"], change)
    assert _cm(sr, cm) == 0
    r = _record(cm)
    assert r["identical"] is False
    assert r["keys"] == {"only_in_stored": ["similarity"], "only_in_new": ["added_key"]}


@pytest.mark.parametrize("side", ["stored", "new"])
@pytest.mark.parametrize("key", REQUIRED)
def test_compare_manifest_refuses_a_missing_required_key(sr, cm, side, key):
    _edit(cm[side], lambda d: d.pop(key))
    _refused(sr, cm, "refused: missing key")


def test_compare_manifest_compares_values_as_canonical_json_bytes(sr, cm):
    _edit(cm["new"], lambda d: d.update(n_rows=float(d["n_rows"])))
    assert _cm(sr, cm) == 0
    r = _record(cm)
    assert [k for k, v in r["fields"].items() if v == "differs"] == ["n_rows"]
    assert r["identical"] is False


def test_compare_manifest_names_a_differing_chunking_subkey(sr, cm):
    _edit(cm["new"], lambda d: d["chunking"].update(boundary="sentence"))
    assert _cm(sr, cm) == 0
    r = _record(cm)
    assert r["chunking"] == {k: ("differs" if k == "boundary" else "equal")
                             for k in CHUNKING_KEYS}
    assert r["identical"] is False


@pytest.mark.parametrize("new_ids, counts", [
    ([DEV_IDS[0], DEV_IDS[2]], {"matched": 2, "missing": 1, "extra": 0}),
    (DEV_IDS + [SENTINEL_ID], {"matched": 3, "missing": 0, "extra": 1}),
])
def test_compare_manifest_counts_query_ids_as_sets_against_the_dev_subset(
        sr, cm, new_ids, counts):
    _edit(cm["new"], lambda d: d.update(query_ids=new_ids))
    assert _cm(sr, cm) == 0
    r = _record(cm)
    assert r["query_ids"] == {**counts, "order_same": None}
    assert r["identical"] is False


def test_compare_manifest_query_order_is_reported_only(sr, cm):
    _edit(cm["new"], lambda d: d.update(query_ids=list(reversed(DEV_IDS))))
    assert _cm(sr, cm) == 0
    r = _record(cm)
    assert r["query_ids"] == {"matched": 3, "missing": 0, "extra": 0, "order_same": False}
    assert r["identical"] is True


@pytest.mark.parametrize("side", ["stored", "new"])
def test_compare_manifest_refuses_a_plan_digest_its_chunks_do_not_give(sr, cm, side):
    _edit(cm[side], lambda d: d["chunking"].update(chunk_plan_sha256="0" * 64))
    _refused(sr, cm, "refused: plan digest")


def test_compare_manifest_counts_a_different_plan_and_skips_the_cosine(sr, cm):
    _replace(cm, "new", DEV_IDS, plan=PLAN[:-1] + [(f"{DOC_MARK}-d", 0, 0, 9)])
    assert _cm(sr, cm) == 0
    r = _record(cm)
    assert r["chunk_plan"] == {"digest_equal": False, "matched": 3, "missing": 1,
                               "extra": 1, "order_same": None}
    assert isinstance(r["cosine"]["skipped"], str) and r["cosine"]["skipped"]
    assert r["cosine"]["rows"] is None
    assert r["identical"] is False


def test_compare_manifest_an_order_only_plan_difference_fails_the_verdict(sr, cm):
    _replace(cm, "new", DEV_IDS, plan=list(reversed(PLAN)))
    assert _cm(sr, cm) == 0
    r = _record(cm)
    assert r["chunk_plan"] == {"digest_equal": False, "matched": 4, "missing": 0,
                               "extra": 0, "order_same": False}
    assert r["chunking"]["chunk_plan_sha256"] == "differs"
    assert r["fields"]["doc_ids_sha256"] == "differs"
    assert r["cosine"]["skipped"] and r["identical"] is False


@pytest.mark.parametrize("side", ["stored", "new"])
def test_compare_manifest_refuses_a_matrix_of_the_wrong_size(sr, cm, side):
    path = _matrix_file(cm, side)
    path.write_bytes(path.read_bytes()[:-4])
    _refused(sr, cm, "refused: matrix size")


@pytest.mark.parametrize("side", ["stored", "new"])
def test_compare_manifest_refuses_a_matrix_its_bound_digest_does_not_match(sr, cm, side):
    path = _matrix_file(cm, side)
    path.write_bytes(np.float32(7.0).tobytes() + path.read_bytes()[4:])
    _refused(sr, cm, "refused: bound digest")


@pytest.mark.parametrize("side", ["stored", "new"])
@pytest.mark.parametrize("form", ["not json", "not an object", "absent"])
def test_compare_manifest_refuses_an_unreadable_manifest(sr, cm, side, form):
    if form == "absent":
        cm[side].unlink()
    else:
        cm[side].write_text("{not json" if form == "not json" else "[]")
    _refused(sr, cm, "refused: manifest unreadable")


def test_compare_manifest_records_failed_with_only_the_exception_type(sr, cm):
    cm["dev"].write_text(json.dumps({"suite": "dev"}))
    with pytest.raises(KeyError):
        _cm(sr, cm)
    r = _record(cm)
    assert r["outcome"] == "failed" and r["exception_type"] == "KeyError"


def test_compare_manifest_cosine_counts_and_nearest_rank_percentiles(sr, cm):
    plan = PLAN + [(f"{DOC_MARK}-e", 0, 0, 5)]
    base = _vectors(plan).astype(np.float64)
    other = _vectors(plan, salt="other").astype(np.float64)
    new = base.copy()
    for i, cosine in ((1, 0.99995), (2, 0.9995), (3, 0.99)):
        new[i] = _turned(base[i], other[i], cosine)
    new[4] = 0.0
    _replace(cm, "stored", STORED_QIDS, plan=plan)
    _replace(cm, "new", DEV_IDS, plan=plan, matrix=new.astype(np.float32))
    assert _cm(sr, cm) == 0
    r = _record(cm)
    c = r["cosine"]
    assert c["skipped"] is None
    assert (c["rows"], c["zero_norm_rows"], c["below_0_999"], c["below_0_9999"]) == (4, 1, 1, 2)
    for key, value in (("min", 0.99), ("p1", 0.99), ("p5", 0.99), ("p50", 0.9995)):
        assert c[key] == pytest.approx(value, abs=1e-5)
    assert r["identical"] is True


def test_compare_manifest_reads_no_query_matrix_and_never_calls_read(sr, cm, monkeypatch):
    for side in ("stored", "new"):
        (cm["root"] / json.loads(cm[side].read_text())["query_matrix_path"]).unlink()

    def refuse(*args, **kwargs):
        raise AssertionError("EmbeddingStore.read was called")
    monkeypatch.setattr(emb.EmbeddingStore, "read", refuse)
    assert _cm(sr, cm) == 0
    assert _record(cm)["outcome"] == "completed"


@pytest.mark.parametrize("scenario", ["same plan", "different plan", "order only",
                                      "missing key", "bound digest"])
def test_compare_manifest_output_and_record_hold_no_chunk_or_query_value(
        sr, cm, capsys, scenario):
    if scenario == "different plan":
        _replace(cm, "new", DEV_IDS + [SENTINEL_ID],
                 plan=PLAN[:-1] + [(f"{DOC_MARK}-d", 0, 0, 9)])
    elif scenario == "order only":
        _replace(cm, "new", list(reversed(DEV_IDS)), plan=list(reversed(PLAN)))
    elif scenario == "missing key":
        _edit(cm["new"], lambda d: d.pop("chunks"))
    elif scenario == "bound digest":
        path = _matrix_file(cm, "new")
        path.write_bytes(np.float32(7.0).tobytes() + path.read_bytes()[4:])
    try:
        _cm(sr, cm)
        message = ""
    except SystemExit as exc:
        message = str(exc)
    printed = capsys.readouterr()
    record_text = (cm["records"] / "c1" / "compare-manifest.json").read_text()
    for text in (message, printed.out, printed.err, record_text):
        assert DOC_MARK not in text and SENTINEL_ID not in text
        assert not any(q in text for q in DEV_IDS)
    assert json.loads(record_text)["outcome"] in (
        "completed", "refused: missing key", "refused: bound digest")


def test_compare_manifest_names_its_reads_by_fixed_label(sr, cm):
    assert _cm(sr, cm) == 0
    text = (cm["records"] / "c1" / "compare-manifest.json").read_text()
    r = json.loads(text)
    assert r["reads"] == {"dev_suite": "suites/dev.json",
                          "stored_manifest": "manifests/embedding-manifest.json",
                          "stored_doc_matrix": None,
                          "new_manifest": "data/stage2/new/embedding-manifest.json",
                          "new_doc_matrix": None}
    assert ".docs.f32" not in text
    assert set(r["checks_run"]) == {"size", "bound_digest", "plan_digest"}
    for side in ("stored", "new"):
        data = _matrix_file(cm, side).read_bytes()
        assert r["matrices"][side] == {"sha256": hashlib.sha256(data).hexdigest(),
                                       "size_bytes": len(data), "size_ok": True}


def test_compare_manifest_records_a_new_side_outside_the_repo_by_label_only(sr, cm):
    outside = Path(tempfile.mkdtemp(prefix="test-compare-manifest-outside-"))
    try:
        assert _cm(sr, cm, new=_build(outside / "new", DEV_IDS)) == 0
        text = (cm["records"] / "c1" / "compare-manifest.json").read_text()
        r = json.loads(text)
        assert r["reads"] == {"dev_suite": "suites/dev.json",
                              "stored_manifest": "manifests/embedding-manifest.json",
                              "stored_doc_matrix": None,
                              "new_manifest": None,
                              "new_doc_matrix": None}
        assert '"/' not in text and '"~' not in text
    finally:
        shutil.rmtree(outside)


def test_compare_manifest_a_refused_run_id_writes_no_record(sr, cm):
    with pytest.raises(SystemExit, match="^run id refused"):
        _cm(sr, cm, run_id="../c1")
    assert not cm["records"].exists()


def test_compare_manifest_never_overwrites_a_record(sr, cm):
    path = cm["records"] / "c1" / "compare-manifest.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"old\n")
    with pytest.raises(SystemExit, match="already exists; a record is never overwritten"):
        _cm(sr, cm)
    assert path.read_bytes() == b"old\n"


@pytest.mark.parametrize("option", ["--run-id", "--stored", "--new", "--dev"])
def test_compare_manifest_requires_each_argument(sr, cm, capsys, option):
    argv = ["compare-manifest", "--run-id", "c1", "--stored", str(cm["stored"]),
            "--new", str(cm["new"]), "--dev", str(cm["dev"])]
    i = argv.index(option)
    del argv[i:i + 2]
    with pytest.raises(SystemExit) as exc:
        sr.main(argv)
    assert exc.value.code == 2
    assert f"the following arguments are required: {option}" in capsys.readouterr().err
    assert not cm["records"].exists()


def test_compare_manifest_never_opens_the_real_suites_or_manifests(sr, cm):
    for i, real in enumerate((REAL_ROOT / "suites", REAL_ROOT / "manifests")):
        _AUDIT.update(active=True, root=real, touched=[], deny=True)
        try:
            assert _cm(sr, cm, run_id=f"c{i + 2}") == 0
        finally:
            _AUDIT.update(active=False, deny=False)
        assert _AUDIT["touched"] == []


# ---------------------------------------------------------------------------------------
# compare-rankings. Design: the 2026-10-05 stage 2 entry, its three 2026-10-20 annotations
# and the 2026-10-21 annotation on compare-rankings' dev subset, gate and baseline guard.
# Each test works in a named temporary directory that the `rk` fixture makes and removes,
# never tmp_path. Vectors come from MockEmbedder only, the new store from
# EmbeddingStore.write, the baseline, the gate record and suites/dev.json from temporary
# files, and the labels from a patched label_overrides.load. No test opens the real runs/,
# suites/, labels/, manifests/ or judging/. Every synthetic id starts "zz-rk-", so one
# substring check covers query ids and document ids alike.

RK_DEV = ["zz-rk-q-1", "zz-rk-q-2", "zz-rk-q-3"]
RK_NON_DEV = "zz-rk-q-nondev"
RK_DOCS = [f"zz-rk-doc-{i:02d}" for i in range(12)]
RK_PLAN = [(d, 0, 0, 10) for d in RK_DOCS]
RK_BASELINE = "runs/rk-baseline/run.json"
RK_MARKER = "[redacted: holdout-only]"
RK_REQUIRED = ("chunks", "query_ids", "matrix_path", "embedding_matrix_sha256",
               "embedding_dimension", "chunking", "query_matrix_path",
               "embedding_query_matrix_sha256")
RK_CHECKS = ["baseline_path", "gate", "marker", "size", "bound_digest", "query_size",
             "plan_digest", "query_bound_digest", "store_read", "query_set"]


def _rk_gate(rk, run_id: str = "r1", outcome: str = "completed", identical=True) -> None:
    path = rk["records"] / run_id / "compare-manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"step": "compare-manifest", "run_id": run_id,
                                "outcome": outcome, "identical": identical}))


def _rk_baseline(rk) -> None:
    """The new rankings' top 10 as [doc, score] pairs, plus one non-dev row, and no reads
    field, as the 2026-09-23 record has none."""
    rankings = {q: [[d, s] for s, d in rk["ranked"][q][:10]] for q in RK_DEV}
    rankings[RK_NON_DEV] = [[d, 0.0] for d in RK_DOCS[:10]]
    rk["baseline"].parent.mkdir(parents=True)
    rk["baseline"].write_text(json.dumps({
        "run_id": "rk-baseline", "system": "dense", "suite": {"name": "dev"},
        "k_values": [10, 5], "metrics": {"thresholds": {}, "per_query": {}},
        "rankings": rankings}, indent=2) + "\n")


@pytest.fixture
def rk(sr, monkeypatch):
    """A named temporary repo root holding the new store, suites/dev.json, a completed
    compare-manifest record and a baseline equal to the new rankings, with REPO_ROOT, the
    record base, BASELINE_RUN and label_overrides.load patched. q-1 has a grade-2 label,
    q-2 a grade-1 label and q-3 none; the non-dev query has one. mkdtemp made the root, so
    it is removed afterwards."""
    import label_overrides
    import pool_candidates
    root = Path(tempfile.mkdtemp(prefix="test-compare-rankings-"))
    try:
        monkeypatch.setattr(emb, "REPO_ROOT", root)
        monkeypatch.setattr(ec, "STAGE2_RECORD_DIR", root / "docs" / "stage2")
        monkeypatch.setattr(sr, "BASELINE_RUN", RK_BASELINE, raising=False)
        dev = root / "suites" / "dev.json"
        dev.parent.mkdir(parents=True)
        dev.write_text(json.dumps({"query_ids": RK_DEV}))
        new = _build(root / "data" / "stage2" / "rk-new", RK_DEV, plan=RK_PLAN)
        store = emb.EmbeddingStore.read(new, root=root)
        ranked = pool_candidates.score_corpus_dense(
            [{"query_id": q} for q in RK_DEV], store.doc_ids, store)
        order = {q: [d for _, d in ranked[q]] for q in RK_DEV}
        labels = {(RK_DEV[0], order[RK_DEV[0]][0]): 2, (RK_DEV[1], order[RK_DEV[1]][0]): 1,
                  (RK_NON_DEV, RK_DOCS[0]): 2}
        monkeypatch.setattr(label_overrides, "load", lambda: dict(labels))
        rk = {"root": root, "dev": dev, "new": new, "records": root / "docs" / "stage2",
              "baseline": root / RK_BASELINE, "ranked": ranked, "order": order}
        _rk_gate(rk)
        _rk_baseline(rk)
        yield rk
    finally:
        shutil.rmtree(root)


def _rk(sr, rk, run_id: str = "r1", baseline=None) -> int:
    return sr.main(["compare-rankings", "--run-id", run_id,
                    "--baseline", str(baseline or rk["baseline"]),
                    "--new", str(rk["new"]), "--dev", str(rk["dev"])])


def _rk_record(rk, run_id: str = "r1") -> dict:
    return json.loads((rk["records"] / run_id / "compare-rankings.json").read_text())


def _rk_refused(sr, rk, outcome: str) -> dict:
    with pytest.raises(SystemExit, match=f"^compare-rankings {outcome}"):
        _rk(sr, rk)
    record = _rk_record(rk)
    assert record["outcome"] == outcome and record["exception_type"] is None
    assert record["primary"] is None and record["secondary"] is None
    return record


def _rk_cell(scored: int, excluded: int, equal: int, changed: int) -> dict:
    return {"scored": scored, "excluded": excluded, "metrics_equal": equal,
            "hit_changed": changed}


def _rk_tree(root: Path) -> set[str]:
    return {str(p.relative_to(root)) for p in root.rglob("*")}


def test_compare_rankings_pins_the_2026_09_23_baseline(sr):
    assert sr.BASELINE_RUN == "runs/2026-09-23-dense-dev/run.json"


@pytest.mark.parametrize("dropped", ["--run-id", "--baseline", "--new", "--dev"])
def test_compare_rankings_options_are_all_required(sr, rk, capsys, dropped):
    argv = ["compare-rankings", "--run-id", "r1", "--baseline", str(rk["baseline"]),
            "--new", str(rk["new"]), "--dev", str(rk["dev"])]
    i = argv.index(dropped)
    del argv[i:i + 2]
    with pytest.raises(SystemExit) as exc:
        sr.main(argv)
    assert exc.value.code == 2
    assert "required" in capsys.readouterr().err
    assert not (rk["records"] / "r1" / "compare-rankings.json").exists()


def test_compare_rankings_a_refused_run_id_writes_no_record(sr, rk):
    """The compare-manifest form and match. The gate record already sits under the record
    base, so the check is that nothing under the root changes."""
    before = _rk_tree(rk["root"])
    with pytest.raises(SystemExit, match="^run id refused"):
        _rk(sr, rk, run_id="../c1")
    assert _rk_tree(rk["root"]) == before


@pytest.mark.parametrize("case", ["elsewhere", "missing", "unreadable"])
def test_compare_rankings_path_bar_refuses_before_the_claim(sr, rk, case):
    """A missing or unreadable path gets the bar's message, not an unreadable-baseline
    one, so the file was never opened; no record is claimed and nothing changes."""
    other = rk["root"] / "runs" / "rk-other" / "run.json"
    if case != "missing":
        other.parent.mkdir(parents=True)
        other.write_bytes(rk["baseline"].read_bytes())
    before = _files(rk["root"])
    if case == "unreadable":
        other.chmod(0)
    try:
        with pytest.raises(SystemExit, match="^compare-rankings refused: baseline path$"):
            _rk(sr, rk, baseline=other)
    finally:
        if case == "unreadable":
            other.chmod(0o644)
    assert _files(rk["root"]) == before


@pytest.mark.parametrize("form", ["relative", "dotdot", "symlink"])
def test_compare_rankings_path_bar_accepts_any_path_resolving_to_the_pin(sr, rk, form):
    """Symlinks are not refused (accepted by MF, 2026-12-22): a link resolving to the pinned
    file passes, and the marker check stays the backstop. The record names the pinned path."""
    import os
    if form == "relative":
        given = Path(os.path.relpath(rk["baseline"]))
    elif form == "dotdot":
        given = rk["root"] / "runs" / "rk-baseline" / ".." / "rk-baseline" / "run.json"
    else:
        given = rk["root"] / "links" / "run.json"
        given.parent.mkdir()
        given.symlink_to(rk["baseline"])
    assert _rk(sr, rk, baseline=given) == 0
    assert _rk_record(rk)["reads"]["baseline_run"] == RK_BASELINE


@pytest.mark.parametrize("case,outcome", [
    ("missing", "refused: no compare-manifest record"),
    ("other_run", "refused: no compare-manifest record"),
    ("empty", "refused: compare-manifest not completed"),
    ("unparseable", "refused: compare-manifest not completed"),
    ("refused", "refused: compare-manifest not completed")])
def test_compare_rankings_gate_needs_a_completed_manifest_record(sr, rk, case, outcome):
    gate = rk["records"] / "r1" / "compare-manifest.json"
    if case == "missing":
        gate.unlink()
    elif case == "other_run":
        other = rk["records"] / "r0" / "compare-manifest.json"
        other.parent.mkdir()
        gate.rename(other)
    elif case == "empty":
        gate.write_text("")
    elif case == "unparseable":
        gate.write_text("{")
    else:
        _rk_gate(rk, outcome="refused: plan digest", identical=None)
    _rk_refused(sr, rk, outcome)


def test_compare_rankings_gate_records_a_false_manifest_verdict_and_runs(sr, rk):
    _rk_gate(rk, identical=False)
    assert _rk(sr, rk) == 0
    r = _rk_record(rk)
    assert r["outcome"] == "completed"
    assert r["gate"] == {"outcome": "completed", "identical": False}


RK_UNREADABLE = {
    "rankings_missing": lambda b: b.pop("rankings"),
    "rankings_not_a_dict": lambda b: b.update(rankings=[]),
    "pair_reversed": lambda b: b["rankings"][RK_DEV[0]][0].reverse(),
    "pair_too_long": lambda b: b["rankings"][RK_DEV[0]][0].append(0),
    "depth_nine": lambda b: b["rankings"][RK_DEV[0]].pop(),
}


@pytest.mark.parametrize("case", ["not_json", "absent"] + sorted(RK_UNREADABLE))
def test_compare_rankings_malformed_baseline_is_unreadable(sr, rk, case):
    if case == "not_json":
        rk["baseline"].write_text("{")
    elif case == "absent":
        rk["baseline"].unlink()
    else:
        _edit(rk["baseline"], RK_UNREADABLE[case])
    _rk_refused(sr, rk, "refused: baseline unreadable")


@pytest.mark.parametrize("where", ["rankings", "metrics", "top_level"])
def test_compare_rankings_redaction_marker_anywhere_refuses(sr, rk, where):
    def change(b):
        if where == "rankings":
            b["rankings"][RK_DEV[1]][4][0] = RK_MARKER
        elif where == "metrics":
            b["metrics"]["per_query"] = {"x": {"note": [RK_MARKER]}}
        else:
            b["suite"] = RK_MARKER
    _edit(rk["baseline"], change)
    r = _rk_refused(sr, rk, "refused: baseline redacted")
    assert RK_MARKER not in json.dumps(r)


@pytest.mark.parametrize("case", ["not_json", "not_an_object", "absent"])
def test_compare_rankings_unreadable_new_manifest_refuses(sr, rk, case):
    if case == "absent":
        rk["new"].unlink()
    else:
        rk["new"].write_text("{" if case == "not_json" else "[]")
    _rk_refused(sr, rk, "refused: manifest unreadable")


@pytest.mark.parametrize("key", RK_REQUIRED)
def test_compare_rankings_an_absent_required_key_refuses(sr, rk, key):
    _edit(rk["new"], lambda m: m.pop(key))
    _rk_refused(sr, rk, "refused: missing key")


@pytest.mark.parametrize("key", ["query_matrix_path", "embedding_query_matrix_sha256"])
@pytest.mark.parametrize("value", [None, ""])
def test_compare_rankings_null_query_matrix_fields_are_missing_keys(sr, rk, key, value):
    _edit(rk["new"], lambda m: m.update({key: value}))
    _rk_refused(sr, rk, "refused: missing key")


@pytest.mark.parametrize("case,error", [("absent", FileNotFoundError),
                                        ("not_json", json.JSONDecodeError),
                                        ("no_query_ids", KeyError)])
def test_compare_rankings_a_bad_dev_file_records_failed_and_reraises(sr, rk, case, error):
    """As compare-manifest: the dev file read is not wrapped, so each case records failed
    with its type name and re-raises."""
    if case == "absent":
        rk["dev"].unlink()
    elif case == "not_json":
        rk["dev"].write_text("{")
    else:
        rk["dev"].write_text(json.dumps({"ids": RK_DEV}))
    with pytest.raises(error):
        _rk(sr, rk)
    r = _rk_record(rk)
    assert r["outcome"] == "failed" and r["exception_type"] == error.__name__


def test_compare_rankings_completed_record(sr, rk):
    """The baseline equals the new rankings, carries one non-dev row and no reads field.
    The label paths lie outside the patched REPO_ROOT, so their reads carry no path."""
    baseline_bytes = rk["baseline"].read_bytes()
    assert "reads" not in json.loads(baseline_bytes)
    assert _rk(sr, rk) == 0
    r = _rk_record(rk)
    assert r["outcome"] == "completed" and r["exception_type"] is None
    assert r["gate"] == {"outcome": "completed", "identical": True}
    assert r["baseline"] == {"sha256": hashlib.sha256(baseline_bytes).hexdigest()}
    assert r["network_attempts"] == 0
    assert r["document_vectors_missing"] is None
    assert r["reads"] == {
        "compare_manifest_record": "docs/stage2/r1/compare-manifest.json",
        "baseline_run": RK_BASELINE,
        "new_manifest": "data/stage2/rk-new/embedding-manifest.json",
        "new_doc_matrix": None, "new_query_matrix": None, "dev_suite": "suites/dev.json",
        "relevance_labels": None, "label_overrides": None}
    assert r["checks_run"] == RK_CHECKS
    manifest = json.loads(rk["new"].read_text())
    assert r["matrices"] == {
        "new_doc": sr.check_matrix(rk["root"] / manifest["matrix_path"],
                                   rows=len(RK_PLAN), dimension=DIM),
        "new_query": sr.check_matrix(rk["root"] / manifest["query_matrix_path"],
                                     rows=len(RK_DEV), dimension=DIM)}
    assert r["query_ids"] == {
        "baseline": {"matched": 3, "missing": 0, "extra": 1, "order_same": None},
        "store": {"matched": 3, "missing": 0, "extra": 0, "order_same": True}}
    assert r["primary"] == {"queries": 3, "k5": 3, "k10": 3}
    assert r["secondary"] == {"grade2": {k: _rk_cell(1, 2, 1, 0) for k in ("k5", "k10")},
                              "grade1": {k: _rk_cell(2, 1, 2, 0) for k in ("k5", "k10")}}


def test_compare_rankings_label_reads_carry_repo_relative_paths(sr, rk, monkeypatch):
    """With both label files inside the patched root, each read carries its path. load
    is patched, so neither file is opened."""
    import freeze_suites
    import label_overrides
    monkeypatch.setattr(freeze_suites, "LABELS_OUT", rk["root"] / "labels" / "rk-labels.jsonl")
    monkeypatch.setattr(label_overrides, "OVERRIDES",
                        rk["root"] / "labels" / "rk-overrides.jsonl")
    assert _rk(sr, rk) == 0
    reads = _rk_record(rk)["reads"]
    assert reads["relevance_labels"] == "labels/rk-labels.jsonl"
    assert reads["label_overrides"] == "labels/rk-overrides.jsonl"


@pytest.mark.parametrize("case,k5,k10", [
    ("rescored", 3, 3), ("swap_top5", 2, 2), ("swap_6_to_10", 3, 2)])
def test_compare_rankings_primary_counts_ordered_top_k_ids(sr, rk, case, k5, k10):
    """Scores are ignored; only the order of the ids counts. q-3 has no labels, so the
    swaps leave the secondary counts alone."""
    def change(b):
        rows = b["rankings"][RK_DEV[2]]
        if case == "rescored":
            for q in RK_DEV:
                for pair in b["rankings"][q]:
                    pair[1] += 0.5
        elif case == "swap_top5":
            rows[0], rows[1] = rows[1], rows[0]
        else:
            rows[6], rows[7] = rows[7], rows[6]
    _edit(rk["baseline"], change)
    assert _rk(sr, rk) == 0
    assert _rk_record(rk)["primary"] == {"queries": 3, "k5": k5, "k10": k10}


RK_SECONDARY = {  # (grade2 equal, grade2 changed), (grade1 equal, grade1 changed)
    "identical": ((1, 0), (2, 0)),
    "swap_q1": ((0, 0), (1, 0)),
    "drop_q2": ((1, 0), (1, 1)),
}


@pytest.mark.parametrize("case", sorted(RK_SECONDARY))
def test_compare_rankings_secondary_counts_by_grade_and_k(sr, rk, case):
    """swap_q1 moves q-1's grade-2 document from rank 1 to 2: nDCG differs, hit does not.
    drop_q2 replaces q-2's grade-1 document with the new rank-11 one: hit@k changes at
    grade 1 only, since q-2 is excluded at grade 2. Scored and excluded are computed from
    the labels, so both sides share them."""
    def change(b):
        if case == "swap_q1":
            rows = b["rankings"][RK_DEV[0]]
            rows[0], rows[1] = rows[1], rows[0]
        elif case == "drop_q2":
            b["rankings"][RK_DEV[1]][0] = [rk["order"][RK_DEV[1]][10], 0.0]
    _edit(rk["baseline"], change)
    assert _rk(sr, rk) == 0
    (g2_equal, g2_changed), (g1_equal, g1_changed) = RK_SECONDARY[case]
    assert _rk_record(rk)["secondary"] == {
        "grade2": {k: _rk_cell(1, 2, g2_equal, g2_changed) for k in ("k5", "k10")},
        "grade1": {k: _rk_cell(2, 1, g1_equal, g1_changed) for k in ("k5", "k10")}}


def test_compare_rankings_non_dev_labels_never_reach_score(sr, rk, monkeypatch):
    import score_retrieval
    seen = []
    original = score_retrieval.score

    def spy(rankings, labels, query_ids):
        seen.append(({q for q, _ in labels}, set(query_ids), set(rankings)))
        return original(rankings, labels, query_ids)

    monkeypatch.setattr(score_retrieval, "score", spy)
    assert _rk(sr, rk) == 0
    assert len(seen) == 2
    for label_queries, query_ids, ranked in seen:
        assert label_queries <= set(RK_DEV)
        assert query_ids == set(RK_DEV) and ranked == set(RK_DEV)


@pytest.mark.parametrize("case", ["labels", "query vectors", "document vectors"])
def test_compare_rankings_wrapped_exits_record_counts_and_no_id(sr, rk, monkeypatch, capsys,
                                                                case):
    """The original message names ids and is dropped. The record keeps the counts filled
    before the exit, and the missing-document count when that is the exit.
    MissingDocumentVectors is a SystemExit, so it must not fall into query vectors."""
    import label_overrides
    import pool_candidates

    def exits(*_args, **_kwargs):
        raise SystemExit(f"leak {RK_NON_DEV} {RK_DOCS[0]}")

    def missing(*_args, **_kwargs):
        raise pool_candidates.MissingDocumentVectors(2)

    if case == "labels":
        monkeypatch.setattr(label_overrides, "load", exits)
    else:
        monkeypatch.setattr(pool_candidates, "score_corpus_dense",
                            exits if case == "query vectors" else missing)
    with pytest.raises(SystemExit) as exc:
        _rk(sr, rk)
    assert exc.value.code == f"compare-rankings refused: {case}"
    r = _rk_record(rk)
    assert r["outcome"] == f"refused: {case}" and r["exception_type"] is None
    assert r["query_ids"]["baseline"]["matched"] == 3
    assert r["query_ids"]["store"]["matched"] == 3
    assert r["document_vectors_missing"] == (2 if case == "document vectors" else None)
    out = capsys.readouterr()
    for text in (json.dumps(r), out.out, out.err, str(exc.value.code)):
        assert "zz-rk-" not in text and "leak" not in text


@pytest.mark.parametrize("side", ["baseline", "store"])
def test_compare_rankings_a_dev_id_missing_from_either_side_refuses(sr, rk, side):
    if side == "baseline":
        _edit(rk["baseline"], lambda b: b["rankings"].pop(RK_DEV[2]))
    else:
        where = rk["new"].parent
        shutil.rmtree(where)
        rk["new"] = _build(where, RK_DEV[:2], plan=RK_PLAN)
    r = _rk_refused(sr, rk, "refused: query set")
    assert r["query_ids"][side] == {"matched": 2, "missing": 1,
                                    "extra": 1 if side == "baseline" else 0,
                                    "order_same": None}


RK_DIGESTS = {
    "bound digest": lambda m: m.update(embedding_matrix_sha256="0" * 64),
    "plan digest": lambda m: m["chunking"].update(chunk_plan_sha256="0" * 64),
    "query bound digest": lambda m: m.update(embedding_query_matrix_sha256="0" * 64),
}


@pytest.mark.parametrize("outcome", sorted(RK_DIGESTS))
def test_compare_rankings_digest_mismatches_refuse_before_read(sr, rk, monkeypatch, outcome):
    calls = []
    monkeypatch.setattr(emb.EmbeddingStore, "read",
                        classmethod(lambda cls, *a, **k: calls.append((a, k))))
    _edit(rk["new"], RK_DIGESTS[outcome])
    _rk_refused(sr, rk, f"refused: {outcome}")
    assert calls == []


@pytest.mark.parametrize("key,outcome", [("matrix_path", "refused: matrix size"),
                                         ("query_matrix_path", "refused: query matrix size")])
def test_compare_rankings_matrix_size_refusals(sr, rk, key, outcome):
    path = rk["root"] / json.loads(rk["new"].read_text())[key]
    path.write_bytes(path.read_bytes()[:-4])
    _rk_refused(sr, rk, outcome)


def test_compare_rankings_reads_the_new_store_not_the_default(sr, rk, monkeypatch):
    calls = []
    original = emb.EmbeddingStore.read

    def spy(cls, *args, **kwargs):
        calls.append(dict(zip(("manifest", "root"), args), **kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(emb.EmbeddingStore, "read", classmethod(spy))
    assert _rk(sr, rk) == 0
    assert len(calls) == 1
    assert Path(calls[0]["manifest"]) == rk["new"]
    assert Path(calls[0]["root"]) == rk["root"]


def test_compare_rankings_output_and_record_hold_no_ids(sr, rk, capsys):
    assert _rk(sr, rk) == 0
    out = capsys.readouterr()
    for text in (json.dumps(_rk_record(rk)), out.out, out.err):
        assert "zz-rk-" not in text and RK_MARKER not in text


def test_compare_rankings_record_is_never_overwritten(sr, rk):
    assert _rk(sr, rk) == 0
    path = rk["records"] / "r1" / "compare-rankings.json"
    before = path.read_bytes()
    with pytest.raises(SystemExit, match="already exists; a record is never overwritten"):
        _rk(sr, rk)
    assert path.read_bytes() == before


@pytest.mark.parametrize("key", ["matrix_path", "query_matrix_path"])
def test_compare_rankings_missing_matrix_file_records_failed_and_reraises(sr, rk, key):
    (rk["root"] / json.loads(rk["new"].read_text())[key]).unlink()
    with pytest.raises(FileNotFoundError):
        _rk(sr, rk)
    r = _rk_record(rk)
    assert r["outcome"] == "failed" and r["exception_type"] == "FileNotFoundError"


def test_compare_rankings_writes_nothing_but_its_record(sr, rk):
    before = _files(rk["root"])
    assert _rk(sr, rk) == 0
    after = _files(rk["root"])
    assert set(after) - set(before) == {"docs/stage2/r1/compare-rankings.json"}
    assert {k: after[k] for k in before} == before


def test_compare_rankings_never_opens_the_real_runs_suites_labels_manifests_or_judging(sr, rk):
    """Import-time reads by score_retrieval, freeze_suites and label_overrides are outside
    what this test covers."""
    import score_retrieval  # noqa: F401
    for i, name in enumerate(("runs", "suites", "labels", "manifests", "judging")):
        run_id = f"r{i + 2}"
        _rk_gate(rk, run_id=run_id)
        _AUDIT.update(active=True, root=REAL_ROOT / name, touched=[], deny=True)
        try:
            assert _rk(sr, rk, run_id=run_id) == 0
        finally:
            _AUDIT.update(active=False, deny=False)
        assert _AUDIT["touched"] == []


# Run in a fresh interpreter: argv is the repo root and a module name. Prints the opens and
# listings under a protected path during the import, then after one attempt on a made-up name.
_IMPORT_CHILD = """
import os
import sys
root, name = sys.argv[1:]
names = ("runs", "suites", "labels", "judging", "data", "manifests", "docs", ".env")
protected = [os.path.realpath(os.path.join(root, n)) for n in names]
hits = []
def hook(event, args):
    if event in ("open", "os.listdir", "os.scandir", "glob.glob") and args:
        if isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.path.realpath(os.fsdecode(args[0]))
            if any(path == p or path.startswith(p + os.sep) for p in protected):
                hits.append(1)
                raise PermissionError("a protected path")
sys.addaudithook(hook)
sys.path.insert(0, os.path.join(root, "scripts"))
__import__(name)
during = len(hits)
try:
    open(os.path.join(protected[0], "absent-fixture-file"))
except PermissionError:
    pass
print(during, len(hits))
"""


@pytest.mark.parametrize("name", ["freeze_suites", "label_overrides", "score_retrieval",
                                  "pool_candidates"])
def test_import_opens_nothing_under_a_protected_path(name):
    """Group D items 65 and 79, ruled 2026-12-22: the import-time reads the audit test above
    leaves out. The last attempt shows the hook fires; it names no real file."""
    import subprocess
    result = subprocess.run([sys.executable, "-c", _IMPORT_CHILD, str(SCRIPTS.parent), name],
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                            capture_output=True, text=True, timeout=60)
    assert result.stdout.split() == ["0", "1"]


# compare-queries (decisions/portfolio.md, 2026-11-05). Dimension 1024; synthetic ids.
CQ_DIM = 1024
CQ_DEV = ["zz-cq-dev-1", "zz-cq-dev-2", "zz-cq-dev-3"]
CQ_NON_DEV = [f"zz-cq-hold-{i}" for i in range(1, 8)]
CQ_COSINE_FIELDS = {"rows", "zero_norm_rows", "below_0_999", "below_0_9999",
                    "min", "p1", "p5", "p50", "skipped"}


def _cq_row(query_id: str, salt: str = "") -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256((salt + query_id).encode()).digest()[:8], "big")
    row = np.random.default_rng(seed).standard_normal(CQ_DIM)
    return (row / np.linalg.norm(row)).astype(emb.DTYPE)


def _cq_build(where: Path, rows: dict) -> Path:
    """Write one side with EmbeddingStore.write at dimension 1024, its query rows as given."""
    embedder = emb.MockEmbedder(dimension=CQ_DIM)
    ids = list(rows)
    store = emb.EmbeddingStore(
        chunks=[emb.ChunkRef(*p) for p in PLAN],
        matrix=embedder.embed([emb.ChunkRef(*p).key for p in PLAN]),
        model=embedder.name, dimension=CQ_DIM, version=embedder.version,
        corpus_sha256="c" * 64, query_ids=ids,
        query_matrix=np.stack([rows[q] for q in ids]))
    manifest = where / "embedding-manifest.json"
    store.write(directory=where / "matrices", manifest=manifest)
    return manifest


@pytest.fixture
def cq(sr, monkeypatch):
    """A named temporary repo root holding both sides and suites/dev.json. The stored side
    has ten rows, the dev rows among seven non-dev rows; the new side has the dev rows
    alone, with equal vectors. mkdtemp made the root, so it is removed afterwards."""
    root = Path(tempfile.mkdtemp(prefix="test-compare-queries-"))
    try:
        monkeypatch.setattr(emb, "REPO_ROOT", root)
        monkeypatch.setattr(ec, "STAGE2_RECORD_DIR", root / "docs" / "stage2")
        dev = root / "suites" / "dev.json"
        dev.parent.mkdir(parents=True)
        dev.write_text(json.dumps({"query_ids": CQ_DEV}))
        stored_rows = {q: _cq_row(q) for q in CQ_NON_DEV[:4] + CQ_DEV + CQ_NON_DEV[4:]}
        new_rows = {q: _cq_row(q) for q in CQ_DEV}
        yield {"root": root, "dev": dev, "records": root / "docs" / "stage2",
               "stored_rows": stored_rows, "new_rows": new_rows,
               "stored": _cq_build(root / "manifests", stored_rows),
               "new": _cq_build(root / "data" / "stage2" / "new", new_rows)}
    finally:
        shutil.rmtree(root)


def _cq(sr, cq, run_id: str = "q1") -> int:
    return sr.main(["compare-queries", "--run-id", run_id, "--stored", str(cq["stored"]),
                    "--new", str(cq["new"]), "--dev", str(cq["dev"])])


def _cq_record(cq, run_id: str = "q1") -> dict:
    return json.loads((cq["records"] / run_id / "compare-queries.json").read_text())


def _cq_refused(sr, cq, outcome: str) -> dict:
    with pytest.raises(SystemExit, match=f"^compare-queries {outcome}"):
        _cq(sr, cq)
    record = _cq_record(cq)
    assert record["outcome"] == outcome and record["exception_type"] is None
    assert record["cosine"] is None and record["bytewise_identical"] is None
    assert record["identical"] is None
    return record


def _cq_rebuild(cq, side: str, rows: dict) -> None:
    where = cq[side].parent
    shutil.rmtree(where)
    cq[side] = _cq_build(where, rows)


def _cq_file(cq, side: str, key: str = "query_matrix_path") -> Path:
    return cq["root"] / json.loads(cq[side].read_text())[key]


def _cq_ints(value) -> list:
    if isinstance(value, dict):
        return [n for v in value.values() for n in _cq_ints(v)]
    if isinstance(value, list):
        return [n for v in value for n in _cq_ints(v)]
    return [value] if isinstance(value, int) and not isinstance(value, bool) else []


@pytest.mark.parametrize("missing", ["--run-id", "--stored", "--new", "--dev"])
def test_compare_queries_options_are_all_required(sr, cq, capsys, missing):
    given = {"--run-id": "q1", "--stored": str(cq["stored"]), "--new": str(cq["new"]),
             "--dev": str(cq["dev"])}
    argv = ["compare-queries"] + [x for k, v in given.items() if k != missing for x in (k, v)]
    with pytest.raises(SystemExit):
        sr.main(argv)
    assert f"the following arguments are required: {missing}" in capsys.readouterr().err


def test_compare_queries_a_refused_run_id_writes_no_record(sr, cq):
    with pytest.raises(SystemExit, match="^run id refused"):
        _cq(sr, cq, run_id="../q1")
    assert not cq["records"].exists()


def test_compare_queries_record_names_its_reads(sr, cq):
    assert _cq(sr, cq) == 0
    assert _cq_record(cq)["reads"] == {
        "dev_suite": "suites/dev.json",
        "stored_manifest": "manifests/embedding-manifest.json",
        "new_manifest": "data/stage2/new/embedding-manifest.json",
        "stored_query_matrix": None, "new_query_matrix": None}


def test_compare_queries_completed_record_on_equal_rows(sr, cq):
    assert _cq(sr, cq) == 0
    r = _cq_record(cq)
    assert r["outcome"] == "completed" and r["exception_type"] is None
    assert r["query_ids"] == {"dev": 3, "matched": 3, "missing_stored": 0, "missing_new": 0}
    assert r["bytewise_identical"] is True and r["max_abs_diff"] == 0.0
    assert r["identical"] is True
    assert set(r["cosine"]) == CQ_COSINE_FIELDS
    assert r["cosine"]["rows"] == 3 and r["cosine"]["zero_norm_rows"] == 0
    assert r["cosine"]["below_0_999"] == 0 and r["cosine"]["below_0_9999"] == 0
    assert r["cosine"]["min"] >= 0.9999
    assert r["cosine"]["skipped"] is None


def test_compare_queries_checks_run_in_the_entry_order(sr, cq):
    assert _cq(sr, cq) == 0
    assert _cq_record(cq)["checks_run"] == [
        "required_keys", "dimension", "duplicate_ids",
        "stored_query_size", "stored_query_bound_digest",
        "new_query_size", "new_query_bound_digest"]


@pytest.mark.parametrize("side", ["stored", "new"])
@pytest.mark.parametrize("key", ["query_ids", "embedding_dimension", "query_matrix_path",
                                 "embedding_query_matrix_sha256"])
def test_compare_queries_an_absent_required_key_refuses(sr, cq, side, key):
    _edit(cq[side], lambda data: data.pop(key))
    _cq_refused(sr, cq, "refused: missing key")


@pytest.mark.parametrize("side", ["stored", "new"])
def test_compare_queries_a_dimension_other_than_1024_refuses(sr, cq, side):
    _edit(cq[side], lambda data: data.update(embedding_dimension=512))
    _cq_refused(sr, cq, "refused: embedding dimension")


@pytest.mark.parametrize("side,query_id", [("stored", CQ_DEV[0]), ("stored", CQ_NON_DEV[0]),
                                           ("new", CQ_DEV[0])])
def test_compare_queries_a_duplicate_id_refuses(sr, cq, side, query_id):
    _edit(cq[side], lambda data: data["query_ids"].append(query_id))
    _cq_refused(sr, cq, "refused: duplicate id")


@pytest.mark.parametrize("side", ["stored", "new"])
def test_compare_queries_matrix_size_refusals(sr, cq, side):
    path = _cq_file(cq, side)
    path.write_bytes(path.read_bytes()[:-4])
    _cq_refused(sr, cq, "refused: query matrix size")


@pytest.mark.parametrize("side", ["stored", "new"])
def test_compare_queries_digest_mismatch_refuses(sr, cq, side):
    _edit(cq[side], lambda data: data.update(embedding_query_matrix_sha256="0" * 64))
    _cq_refused(sr, cq, "refused: query bound digest")


def test_compare_queries_the_stored_side_is_checked_first(sr, cq):
    _edit(cq["stored"], lambda data: data.update(embedding_query_matrix_sha256="0" * 64))
    path = _cq_file(cq, "new")
    path.write_bytes(path.read_bytes()[:-4])
    record = _cq_refused(sr, cq, "refused: query bound digest")
    assert "new_query_size" not in record["checks_run"]


@pytest.mark.parametrize("side", ["stored", "new"])
def test_compare_queries_an_unreadable_manifest_refuses(sr, cq, side):
    cq[side].write_text("{not json")
    _cq_refused(sr, cq, "refused: manifest unreadable")


def test_compare_queries_stored_file_sha256_is_recorded_not_compared(sr, cq):
    assert _cq(sr, cq) == 0
    stored = hashlib.sha256(_cq_file(cq, "stored").read_bytes()).hexdigest()
    new = hashlib.sha256(_cq_file(cq, "new").read_bytes()).hexdigest()
    r = _cq_record(cq)
    assert stored != new and r["outcome"] == "completed"
    assert r["matrices"]["stored_query"]["sha256"] == stored


def test_compare_queries_bound_digests_are_not_compared(sr, cq):
    stored = json.loads(cq["stored"].read_text())["embedding_query_matrix_sha256"]
    new = json.loads(cq["new"].read_text())["embedding_query_matrix_sha256"]
    assert stored != new
    assert _cq(sr, cq) == 0 and _cq_record(cq)["bytewise_identical"] is True


def test_compare_queries_records_no_stored_size_or_non_dev_count(sr, cq):
    assert _cq(sr, cq) == 0
    r = _cq_record(cq)
    assert "size_bytes" not in r["matrices"]["stored_query"]
    seen = set(_cq_ints(r))
    assert sum(n in seen for n in (7, 10, 10 * CQ_DIM * 4)) == 0


def test_compare_queries_does_not_call_embedding_store_read(sr, cq, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("EmbeddingStore.read was called")
    monkeypatch.setattr(emb.EmbeddingStore, "read", boom)
    assert _cq(sr, cq) == 0


def test_compare_queries_rows_are_matched_by_id_not_position(sr, cq):
    _cq_rebuild(cq, "new", dict(reversed(list(cq["new_rows"].items()))))
    assert _cq(sr, cq) == 0
    r = _cq_record(cq)
    assert r["bytewise_identical"] is True and r["cosine"]["rows"] == 3


def test_compare_queries_a_changed_row_reports_cosine_and_max_abs_diff(sr, cq):
    rows = dict(cq["new_rows"])
    u = rows[CQ_DEV[0]].astype(np.float64)
    w = _cq_row(CQ_DEV[0], "other").astype(np.float64)
    rows[CQ_DEV[0]] = _turned(u / np.linalg.norm(u), w / np.linalg.norm(w), 0.9995).astype(emb.DTYPE)
    _cq_rebuild(cq, "new", rows)
    assert _cq(sr, cq) == 0
    r = _cq_record(cq)
    expected = np.abs(rows[CQ_DEV[0]].astype(np.float64)
                      - cq["stored_rows"][CQ_DEV[0]].astype(np.float64)).max()
    assert r["bytewise_identical"] is False
    assert r["identical"] is False
    assert r["max_abs_diff"] == pytest.approx(float(expected), abs=1e-6)
    assert r["cosine"]["below_0_9999"] == 1 and r["cosine"]["below_0_999"] == 0
    assert r["cosine"]["min"] == pytest.approx(0.9995, abs=1e-5)


def test_compare_queries_a_zero_norm_row_is_counted_apart(sr, cq):
    rows = dict(cq["new_rows"])
    rows[CQ_DEV[1]] = np.zeros(CQ_DIM, dtype=emb.DTYPE)
    _cq_rebuild(cq, "new", rows)
    assert _cq(sr, cq) == 0
    cosine = _cq_record(cq)["cosine"]
    assert cosine["zero_norm_rows"] == 1 and cosine["rows"] == 2


@pytest.mark.parametrize("side", ["stored", "new"])
def test_compare_queries_a_missing_dev_id_is_counted_and_the_run_completes(sr, cq, side):
    _cq_rebuild(cq, side, {q: v for q, v in cq[side + "_rows"].items() if q != CQ_DEV[2]})
    assert _cq(sr, cq) == 0
    r = _cq_record(cq)
    assert r["outcome"] == "completed" and r["identical"] is False
    assert r["bytewise_identical"] is True
    assert r["query_ids"]["matched"] == 2 and r["query_ids"]["missing_" + side] == 1
    assert r["cosine"]["rows"] == 2


def test_compare_queries_no_matched_dev_id_completes(sr, cq):
    _cq_rebuild(cq, "stored", {q: v for q, v in cq["stored_rows"].items() if q in CQ_NON_DEV})
    assert _cq(sr, cq) == 0
    r = _cq_record(cq)
    assert r["outcome"] == "completed" and r["identical"] is False
    assert r["query_ids"] == {"dev": 3, "matched": 0, "missing_stored": 3, "missing_new": 0}
    c = r["cosine"]
    assert set(c) == CQ_COSINE_FIELDS
    assert (c["rows"], c["zero_norm_rows"], c["below_0_999"], c["below_0_9999"]) == (0, 0, 0, 0)
    assert all(c[k] is None for k in ("min", "p1", "p5", "p50", "skipped"))
    assert r["max_abs_diff"] is None
    assert r["bytewise_identical"] is None


def test_compare_queries_a_record_is_never_overwritten(sr, cq):
    assert _cq(sr, cq) == 0
    with pytest.raises(SystemExit, match="already exists; a record is never overwritten"):
        _cq(sr, cq)


def test_compare_queries_the_document_side_is_not_read(sr, cq):
    _cq_file(cq, "stored", "matrix_path").unlink()
    _cq_file(cq, "new", "matrix_path").unlink()
    assert _cq(sr, cq) == 0


def test_compare_queries_output_and_record_hold_no_ids(sr, cq, capsys):
    assert _cq(sr, cq) == 0
    captured = capsys.readouterr()
    text = captured.out + captured.err + json.dumps(_cq_record(cq))
    assert sum(q in text for q in CQ_DEV + CQ_NON_DEV) == 0


def test_compare_queries_writes_nothing_but_its_record(sr, cq):
    before = _rk_tree(cq["root"])
    assert _cq(sr, cq) == 0
    assert _rk_tree(cq["root"]) - before == {
        "docs", "docs/stage2", "docs/stage2/q1", "docs/stage2/q1/compare-queries.json"}
    assert before <= _rk_tree(cq["root"])


@pytest.mark.parametrize("name", ["runs", "suites", "labels", "manifests", "judging", "data"])
def test_compare_queries_never_opens_the_real_withheld_paths(sr, cq, name):
    _AUDIT.update(active=True, root=REAL_ROOT / name, touched=[], deny=True)
    try:
        assert _cq(sr, cq) == 0
    finally:
        _AUDIT.update(active=False, deny=False)
    assert len(_AUDIT["touched"]) == 0


def test_compare_queries_a_bad_dev_file_records_failed_and_reraises(sr, cq):
    cq["dev"].write_text("not json")
    with pytest.raises(ValueError):
        _cq(sr, cq)
    r = _cq_record(cq)
    assert r["outcome"] == "failed" and r["exception_type"] == "JSONDecodeError"


@pytest.mark.parametrize("side", ["stored", "new"])
def test_compare_queries_a_missing_matrix_records_failed_and_reraises(sr, cq, side):
    _cq_file(cq, side).unlink()
    with pytest.raises(FileNotFoundError):
        _cq(sr, cq)
    r = _cq_record(cq)
    assert r["outcome"] == "failed" and r["exception_type"] == "FileNotFoundError"
