"""Fixture tests for scripts/judging_sheets.py: the §4.2 hand-judging sheets.

The fixture is two queries, each answered under four configurations, so a sheet has eight
rows. q1 has a plain grade-2 passage with a write-up and a composite of two segments; q2
has no grade-2 document. No test runs a live judgement or reads the real sheets.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import judging_sheets as js  # noqa: E402

CONFIGS = [("bm25", 5), ("bm25", 10), ("dense", 5), ("dense", 10)]
QUERIES = {"q1": "What does the rule require?", "q2": "Who administers the program?"}
ANSWERS = [{"query_id": q, "system": s, "k": k, "answer": f"Answer to {q} ({n}).",
            "context": f"<passage doc_id=\"D{n}\">text {n}</passage>\n\nQuestion: {QUERIES[q]}"}
           for n, (q, (s, k)) in enumerate(((q, c) for q in QUERIES for c in CONFIGS), start=1)]
PASSAGES = {("q1", "D1"): {"segments": ["The rule requires filing."]},
            ("q1", "D2"): {"segments": ["First segment.", "Second segment."]}}
WRITE_UPS = {("q1", "D1"): "Addresses the one component directly."}


def test_pass1_columns_are_exactly_the_proposal():
    rows = js.build_pass1(ANSWERS, QUERIES, PASSAGES, WRITE_UPS, seed=1)
    assert all(list(r) == js.PASS1_COLUMNS for r in rows)
    assert len(rows) == 8


def test_pass1_withholds_system_k_and_context():
    rows = js.build_pass1(ANSWERS, QUERIES, PASSAGES, WRITE_UPS, seed=1)
    for r in rows:
        blob = " ".join(r.values())
        assert "bm25" not in blob and "dense" not in blob and "<passage" not in blob
        assert not {"system", "k", "context", "passage_in_context"} & set(r)


def test_the_shuffle_is_seeded_and_input_order_does_not_matter():
    a = [r["answer"] for r in js.build_pass1(ANSWERS, QUERIES, PASSAGES, WRITE_UPS, seed=7)]
    b = [r["answer"] for r in js.build_pass1(list(reversed(ANSWERS)), QUERIES, PASSAGES, WRITE_UPS, seed=7)]
    c = [r["answer"] for r in js.build_pass1(ANSWERS, QUERIES, PASSAGES, WRITE_UPS, seed=8)]
    assert a == b and a != c
    assert [r["row_id"] for r in js.build_pass1(ANSWERS, QUERIES, PASSAGES, WRITE_UPS, seed=7)] == \
        [f"r{i:03d}" for i in range(1, 9)]


def test_the_row_key_is_re_derived_and_maps_each_row_back_to_its_configuration():
    rows = js.build_pass1(ANSWERS, QUERIES, PASSAGES, WRITE_UPS, seed=7)
    key = js.row_key(ANSWERS, seed=7)
    by_cfg = {(a["query_id"], a["system"], a["k"]): a["answer"] for a in ANSWERS}
    assert all(by_cfg[key[r["row_id"]]] == r["answer"] for r in rows)
    assert sorted(key.values()) == sorted((q, s, k) for q in QUERIES for s, k in CONFIGS)


def test_reference_shows_passages_segments_and_write_ups_or_says_there_is_none():
    ref = js.reference_text("q1", PASSAGES, WRITE_UPS)
    assert ref == ("[D1] The rule requires filing.\n[D1] write-up: Addresses the one component directly."
                   "\n\n[D2] First segment. [...] Second segment.")
    assert js.reference_text("q2", PASSAGES, WRITE_UPS) == js.NO_REFERENCE


def test_the_sheet_is_written_like_the_labelling_sheets_and_never_overwritten(tmp_path):
    path = tmp_path / "pass1.csv"
    js.write_sheet(path, js.PASS1_COLUMNS, js.build_pass1(ANSWERS, QUERIES, PASSAGES, WRITE_UPS, 1))
    raw = path.read_bytes()
    assert raw.startswith(b"row_id,query_id,query,answer,reference,judgement,") and b"\r\n" in raw
    back = js.read_sheet(path, js.PASS1_COLUMNS)
    assert len(back) == 8 and all(r["judgement"] == "" for r in back)
    with pytest.raises(SystemExit, match="never overwritten"):
        js.write_sheet(path, js.PASS1_COLUMNS, back)


def judged(seed=1, verdicts=None):
    rows = js.build_pass1(ANSWERS, QUERIES, PASSAGES, WRITE_UPS, seed)
    verdicts = verdicts or ["correct", "incorrect", "abstained", "correct",
                            "incorrect", "correct", "incorrect", "abstained"]
    for r, v in zip(rows, verdicts):
        r["judgement"] = v
    return rows


def test_check_pass1_accepts_a_complete_sheet_and_names_every_problem():
    assert js.check_pass1(judged()) == []
    rows = judged()
    rows[0]["judgement"] = "maybe"
    rows[1]["judgement"] = ""
    rows[2]["judgement"] = "cannot_judge"
    problems = js.check_pass1(rows)
    assert len(problems) == 3
    assert "cannot_judge needs a reason" in problems[2]
    rows[2]["cannot_judge_reason"] = "The reference does not settle it."
    assert len(js.check_pass1(rows)) == 2


def test_pass2_carries_only_correct_rows_in_order_with_their_context():
    rows = judged(seed=3)
    key = js.row_key(ANSWERS, seed=3)
    by_cfg = {(a["query_id"], a["system"], a["k"]): a for a in ANSWERS}
    contexts = {rid: by_cfg[cfg]["context"] for rid, cfg in key.items()}
    p2 = js.build_pass2(rows, contexts)
    assert [r["row_id"] for r in p2] == [r["row_id"] for r in rows if r["judgement"] == "correct"]
    assert all(list(r) == js.PASS2_COLUMNS and r["grounded"] == "" for r in p2)
    for r in p2:
        assert r["context"] == by_cfg[key[r["row_id"]]]["context"]


def test_pass2_refuses_an_incompletely_judged_pass1():
    rows = judged()
    rows[4]["judgement"] = ""
    with pytest.raises(SystemExit, match="not fully and validly judged"):
        js.build_pass2(rows, {})


def test_is_committed_requires_tracked_and_unchanged(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for k, v in (("user.email", "t@example.com"), ("user.name", "t")):
        subprocess.run(["git", "-C", str(tmp_path), "config", k, v], check=True)
    seed = tmp_path / "seed.json"
    seed.write_text('{"seed": 1}\n')
    assert not js.is_committed(seed, tmp_path)                   # untracked
    subprocess.run(["git", "-C", str(tmp_path), "add", "seed.json"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "seed"], check=True)
    assert js.is_committed(seed, tmp_path)
    seed.write_text('{"seed": 2}\n')
    assert not js.is_committed(seed, tmp_path)                   # modified since the commit


def test_check_runs_refuses_an_unlisted_or_uncommitted_run_without_opening_it(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for k, v in (("user.email", "t@example.com"), ("user.name", "t")):
        subprocess.run(["git", "-C", str(tmp_path), "config", k, v], check=True)
    gen = tmp_path / "runs" / "gen-a" / "run.json"
    gen.parent.mkdir(parents=True)
    gen.write_text('{"answers": []}\n')
    subprocess.run(["git", "-C", str(tmp_path), "add", "runs"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "gen"], check=True)
    sealed = tmp_path / "runs" / "sealed-b" / "run.json"   # untracked, like the sealed run
    sealed.parent.mkdir()
    sealed.write_text('{"answers": []}\n')
    sealed.chmod(0o000)                                     # any open raises PermissionError
    seed = {"seed": 1, "runs": [{"run_id": "gen-a", "path": "runs/gen-a/run.json"},
                                {"run_id": "sealed-b", "path": "runs/sealed-b/run.json"}]}
    try:
        js.check_runs(["gen-a"], seed, tmp_path)                     # listed and committed
        with pytest.raises(SystemExit, match="not a generation run listed"):
            js.check_runs(["other"], seed, tmp_path)                 # not in the seed's list
        with pytest.raises(SystemExit, match="not committed and unchanged"):
            js.check_runs(["sealed-b"], seed, tmp_path)              # listed but untracked
    finally:
        sealed.chmod(0o600)


def test_main_refuses_a_run_before_load_record_is_called(tmp_path, monkeypatch):
    import score_retrieval as guard
    calls = []
    monkeypatch.setattr(guard, "load_record", lambda run_id: calls.append(run_id) or {"answers": []})
    monkeypatch.setattr(js, "is_committed", lambda *a, **k: True)  # seed and pass-1 stand-ins
    seed = tmp_path / "seed.json"
    seed.write_text('{"seed": 1, "runs": []}\n')
    with pytest.raises(SystemExit, match="not a generation run listed"):
        js.main(["build-pass2", "--run", "sealed-b", "--seed-file", str(seed),
                 "--pass1", str(tmp_path / "pass1.csv"), "--out", str(tmp_path / "pass2.csv")])
    assert calls == []
    assert not (tmp_path / "pass2.csv").exists()
