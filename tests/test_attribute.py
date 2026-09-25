"""Fixture tests for scripts/attribute.py: the one-stage rule, §5 with the 2026-09-25 rulings.

Hand-built windows and passages; no test reads the real labels, sheets, corpus or runs.
Each 2026-09-25 ruling has a test that fails if the ruling is undone:
  1. window texts only        test_a_passage_in_the_query_or_template_is_not_present
  2. own document's window    test_boilerplate_in_another_documents_window_is_not_present
  3. sub-reason precedence    test_retrieved_window_missed_wins_over_not_in_top_k
  5. generated residual file  test_unattributed_markdown_lists_every_residual_case
(Ruling 4, BM25 first, is a matter of which runs are passed, not of the rule.)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import attribute as at  # noqa: E402
import generate  # noqa: E402
import judging_sheets as js  # noqa: E402

PASSAGE = "The agency will hold a public meeting to solicit input."
BOILERPLATE = "The meeting will be held for the purpose of soliciting information."


def one(judgement, windows, passages, excluded=frozenset()):
    return at.attribute_one(judgement, windows, passages, set(excluded))


# --- §5's order: not attributed, residual, then the two stages -----------------------------


def test_a_correct_answer_is_not_attributed():
    r = one("correct", {"A": f"x {PASSAGE} y"}, {"A": [PASSAGE]})
    assert r == {"outcome": "not_attributed", "checkable": True}


def test_a_correct_answer_without_a_usable_passage_is_not_checkable():
    assert one("correct", {"A": "x"}, {}) == {"outcome": "not_attributed", "checkable": False}


def test_cannot_judge_is_residual_even_with_the_passage_present():
    r = one("cannot_judge", {"A": PASSAGE}, {"A": [PASSAGE]})
    assert r["outcome"] == "residual" and r["reason"] == "judged cannot_judge"


def test_a_failure_with_no_usable_passage_is_residual():
    r = one("incorrect", {"A": PASSAGE}, {})
    assert r["outcome"] == "residual" and r["reason"] == "no grade-2 row with a usable passage"


def test_an_unknown_judgement_is_an_error():
    with pytest.raises(ValueError):
        one("wrong", {}, {"A": [PASSAGE]})


def test_passage_in_its_own_window_is_a_generation_failure():
    r = one("incorrect", {"B": "other", "A": f"before {PASSAGE} after"}, {"A": [PASSAGE]})
    assert r["outcome"] == "generation_failure" and r["present_in"] == ["A"]


def test_an_abstention_is_attributed_and_flagged():
    r = one("abstained", {"A": PASSAGE}, {"A": [PASSAGE]})
    assert r["outcome"] == "generation_failure" and r["abstained"] is True
    assert one("incorrect", {"A": PASSAGE}, {"A": [PASSAGE]})["abstained"] is False


# --- ruling 2: presence is in the answering document's own window ---------------------------


def test_boilerplate_in_another_documents_window_is_not_present():
    # A is the answering document and was not retrieved; B shares A's passage word for word.
    r = one("incorrect", {"B": f"notice {BOILERPLATE} end"}, {"A": [BOILERPLATE]})
    assert r["outcome"] == "retrieval_miss" and r["sub_reason"] == "not_in_top_k"


def test_boilerplate_elsewhere_does_not_rescue_a_missed_own_window():
    r = one("incorrect", {"A": "A's selected window, elsewhere in A", "B": BOILERPLATE},
            {"A": [BOILERPLATE]})
    assert r["outcome"] == "retrieval_miss" and r["sub_reason"] == "retrieved_window_missed"


# --- ruling 1: window texts only, never the template or the query ---------------------------


def test_a_passage_in_the_query_or_template_is_not_present():
    query = f"Why does the notice say {PASSAGE}"
    windows = [("A", "A's window says nothing relevant.")]
    context = generate.build_context(query, windows)
    assert PASSAGE in context                                   # the old reading would find it
    r = one("incorrect", dict(windows), {"A": [PASSAGE]})
    assert r["outcome"] == "retrieval_miss"


def test_a_window_survives_build_context_byte_for_byte():
    window = f"  line one\n\n{PASSAGE}\t§ 3  "
    context = generate.build_context("q?", [("A", window), ("B", "b")])
    assert window in context


# --- composites and exclusions --------------------------------------------------------------


def test_a_composite_needs_every_segment_in_the_one_window():
    segs = ["first segment.", "second segment."]
    assert one("incorrect", {"A": "first segment. ..."}, {"A": segs})["outcome"] == "retrieval_miss"
    assert one("incorrect", {"A": "first segment. x second segment."},
               {"A": segs})["outcome"] == "generation_failure"


def test_an_excluded_row_never_counts_as_present():
    r = one("incorrect", {"X": PASSAGE, "A": "no"}, {"X": [PASSAGE], "A": ["missing"]}, {"X"})
    assert r["outcome"] == "retrieval_miss" and r["retrieved_answering_docs"] == ["A"]


def test_a_query_whose_only_rows_are_excluded_is_residual():
    r = one("incorrect", {"X": PASSAGE}, {"X": [PASSAGE]}, {"X"})
    assert r["outcome"] == "residual"


# --- ruling 3: the sub-reason when answering documents' outcomes are mixed ------------------


def test_retrieved_window_missed_wins_over_not_in_top_k():
    r = one("incorrect", {"A": "A's window, without the passage"},
            {"A": ["passage of A"], "B": ["passage of B"]})
    assert r["sub_reason"] == "retrieved_window_missed" and r["retrieved_answering_docs"] == ["A"]


def test_not_in_top_k_when_no_answering_document_was_shown():
    r = one("incorrect", {"C": "unrelated"}, {"A": ["a"], "B": ["b"]})
    assert r["sub_reason"] == "not_in_top_k" and r["retrieved_answering_docs"] == []


def test_any_present_passage_makes_it_a_generation_failure():
    r = one("incorrect", {"A": "no", "B": "has passage of B"}, {"A": ["passage of A"], "B": ["passage of B"]})
    assert r["outcome"] == "generation_failure" and r["present_in"] == ["B"]


# --- the pass: joining, dev only, counts, the residual file ---------------------------------


QUERIES = {"q1": "What does the rule require?", "q2": "Who runs it?"}


def answer(qid, system, k, windows, text="An answer."):
    return {"query_id": qid, "system": system, "k": k, "answer": f"{text} ({qid} {k})",
            "context": generate.build_context(QUERIES[qid], windows),
            "shown_doc_ids": [d for d, _ in windows]}


W1 = [("A", f"x {PASSAGE} y"), ("B", "b")]
W2 = [("C", "c")]
ANSWERS = [answer("q1", "bm25", 10, W1), answer("q1", "bm25", 5, W1[:1]),
           answer("q2", "bm25", 10, W2), answer("q2", "bm25", 5, W2)]
PASSAGES = {("q1", "A"): {"segments": [PASSAGE]}}
JUDGED = {("q1", "bm25", 10): "incorrect", ("q1", "bm25", 5): "correct",
          ("q2", "bm25", 10): "cannot_judge", ("q2", "bm25", 5): "abstained"}


def pass1(answers, seed, judged, reason="unclear question"):
    rows = js.build_pass1(answers, QUERIES, PASSAGES, {}, seed)
    key = js.row_key(answers, seed)
    for r in rows:
        r["judgement"] = judged[key[r["row_id"]]]
        r["cannot_judge_reason"] = reason if r["judgement"] == "cannot_judge" else ""
    return rows


def windows_of(answers):
    items = {("q1", 10): W1, ("q1", 5): W1[:1], ("q2", 10): W2, ("q2", 5): W2}
    return {(a["query_id"], a["system"], a["k"]):
            at.shown_windows(a, {"query": QUERIES[a["query_id"]], "windows": items[(a["query_id"], a["k"])]})
            for a in answers}


def run_pass(answers=ANSWERS, dev=frozenset({"q1", "q2"})):
    joined = at.join_judgements(answers, pass1(answers, 7, JUDGED), 7)
    return at.attribute_pass(answers, joined, windows_of(answers), PASSAGES, set(), set(dev))


def test_the_pass_attributes_each_configuration():
    by = {(r["query_id"], r["configuration"]): r for r in run_pass()}
    assert by[("q1", "bm25 k=10")]["outcome"] == "generation_failure"
    assert by[("q1", "bm25 k=5")]["outcome"] == "not_attributed"
    assert by[("q2", "bm25 k=10")]["reason"] == "judged cannot_judge: unclear question"
    assert by[("q2", "bm25 k=5")]["reason"] == "no grade-2 row with a usable passage"


def test_counts_are_a_two_way_split_per_configuration_with_no_single_score():
    counts = at.tally(run_pass())
    assert set(counts) == {"bm25 k=5", "bm25 k=10"}
    assert counts["bm25 k=10"]["generation_failure"] == 1 and counts["bm25 k=10"]["residual"] == 1
    assert counts["bm25 k=5"]["correct"] == 1 and counts["bm25 k=5"]["residual"] == 1
    flat = str(counts)
    assert "accuracy" not in flat and "score" not in flat


def test_answers_outside_dev_refuse_the_pass():
    with pytest.raises(SystemExit, match="outside dev"):
        run_pass(dev={"q1"})


def test_a_sheet_whose_answer_differs_from_the_run_is_refused():
    rows = pass1(ANSWERS, 7, JUDGED)
    rows[0]["answer"] = "edited"
    with pytest.raises(SystemExit, match="not the run's"):
        at.join_judgements(ANSWERS, rows, 7)


def test_an_incomplete_sheet_is_refused():
    rows = pass1(ANSWERS, 7, JUDGED)
    rows[0]["judgement"] = ""
    with pytest.raises(SystemExit, match="not fully and validly judged"):
        at.join_judgements(ANSWERS, rows, 7)


def test_the_wrong_seed_is_refused_or_caught():
    with pytest.raises(SystemExit):
        at.join_judgements(ANSWERS, pass1(ANSWERS, 7, JUDGED), 8)


def test_windows_that_do_not_reproduce_the_stored_context_are_refused():
    a = answer("q1", "bm25", 10, W1)
    with pytest.raises(SystemExit, match="do not reproduce"):
        at.shown_windows(a, {"query": QUERIES["q1"], "windows": [("A", "other text"), ("B", "b")]})


def test_unattributed_markdown_lists_every_residual_case():
    md = at.unattributed_markdown("RUN", run_pass())
    assert "from run `RUN`" in md and "**2 residual cases.**" in md
    assert "| q2 | bm25 k=10 | judged cannot_judge: unclear question |" in md
    assert "| q2 | bm25 k=5 | no grade-2 row with a usable passage |" in md


def test_the_cli_refuses_while_a_provider_key_is_reachable(monkeypatch, tmp_path):
    import score_retrieval
    monkeypatch.setattr(score_retrieval, "reachable_keys", lambda *a, **k: ["ANTHROPIC_API_KEY"])
    with pytest.raises(SystemExit, match="provider key"):
        at.main(["run", "--gen", "x", "--selections", str(tmp_path / "s.json"),
                 "--seed-file", str(tmp_path / "seed.json"), "--pass1", str(tmp_path / "p.csv")])
