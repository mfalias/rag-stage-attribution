"""Tests for `scripts/stage2_rebuild.py`: step records, the matrix check and the CLI.

Stage 2 design: decisions/portfolio.md in the vault, the 2026-10-05 entry and its
annotations. Temporary paths only: no key, no network, no tokenizer, and no read of
runs/, judging/, manifests/ or suites/.
"""

from __future__ import annotations

import hashlib
import json
import sys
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


@pytest.mark.parametrize("name", ["dev-queries", "compare-manifest", "compare-rankings"])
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
