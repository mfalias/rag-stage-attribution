"""Tests for `scripts/stage2_rebuild.py`: step records, the matrix check and the CLI.

Stage 2 design: decisions/portfolio.md in the vault, the 2026-10-05 entry and its
annotations. Temporary paths only: no key, no network, no tokenizer, and no read of
runs/, judging/, manifests/ or suites/.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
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


@pytest.mark.parametrize("name", ["compare-manifest", "compare-rankings"])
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
