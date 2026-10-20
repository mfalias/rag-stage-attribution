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


def test_only_the_four_steps_are_accepted(sr, record_dir):
    assert sr.STEPS == ("embed", "dev-queries", "compare-manifest", "compare-rankings")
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


@pytest.mark.parametrize("name", ["compare-rankings"])
def test_a_subcommand_not_built_yet_exits_non_zero(sr, name):
    with pytest.raises(SystemExit, match=f"^{name} is not built yet") as exc:
        sr.main([name])
    assert exc.value.code not in (0, None)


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
