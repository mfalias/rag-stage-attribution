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


def answer(qid, system, k, windows, text="An answer.", stop_reason="end_turn"):
    a = {"query_id": qid, "system": system, "k": k, "answer": f"{text} ({qid} {k})",
         "context": generate.build_context(QUERIES[qid], windows),
         "shown_doc_ids": [d for d, _ in windows]}
    if stop_reason is not None:
        a["stop_reason"] = stop_reason
    return a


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


# --- truncated answers, MF's rulings of 2026-09-30 --------------------------------------------
# Truncated means stop_reason == "max_tokens" only; `counts` is unchanged, with
# `counts_without_truncated` and `truncated_by_configuration` beside it; the residual file marks
# a truncated row in its Reason cell; an answer with no stop_reason refuses the pass.

ORIGINAL_COUNT_FIELDS = {"answers", "correct", "correct_not_checkable", "generation_failure",
                         "retrieval_miss", "retrieval_miss_by_sub_reason", "residual",
                         "abstained_attributed"}


def answers_with(stops):
    """ANSWERS' four answers, with the given stop_reason per (query_id, k); end_turn otherwise."""
    items = {("q1", 10): W1, ("q1", 5): W1[:1], ("q2", 10): W2, ("q2", 5): W2}
    return [answer(q, "bm25", k, w, stop_reason=stops.get((q, k), "end_turn"))
            for (q, k), w in items.items()]


def test_a_max_tokens_stop_is_truncated_and_end_turn_is_not():
    by = {(r["query_id"], r["configuration"]): r
          for r in run_pass(answers_with({("q1", 10): "max_tokens"}))}
    assert by[("q1", "bm25 k=10")]["truncated"] is True
    assert [by[k]["truncated"] for k in (("q1", "bm25 k=5"), ("q2", "bm25 k=10"), ("q2", "bm25 k=5"))] == [False] * 3


def test_a_refusal_is_not_truncated():
    assert at.is_truncated({"stop_reason": "refusal"}) is False
    by = {(r["query_id"], r["configuration"]): r
          for r in run_pass(answers_with({("q1", 10): "refusal"}))}
    assert by[("q1", "bm25 k=10")]["truncated"] is False


def test_an_answer_with_no_stop_reason_refuses_the_pass():
    with pytest.raises(SystemExit, match="no stop_reason"):
        run_pass(answers_with({("q2", 5): None}))


def test_truncated_answers_are_counted_per_configuration():
    results = run_pass(answers_with({("q1", 10): "max_tokens", ("q2", 10): "max_tokens"}))
    assert at.truncated_by_configuration(results) == {"bm25 k=10": 2, "bm25 k=5": 0}


def test_counts_without_truncated_drop_exactly_the_truncated_rows():
    # q1 k=10 is a generation_failure and q2 k=5 a residual; both truncated.
    both = at.counts_both_ways(run_pass(answers_with({("q1", 10): "max_tokens", ("q2", 5): "max_tokens"})))
    assert both["counts"]["bm25 k=10"]["generation_failure"] == 1 and both["counts"]["bm25 k=5"]["residual"] == 1
    w = both["counts_without_truncated"]
    assert (
        w["bm25 k=10"]["answers"] == 1
        and w["bm25 k=10"]["generation_failure"] == 0
        and w["bm25 k=10"]["residual"] == 1
    )
    assert w["bm25 k=5"]["answers"] == 1 and w["bm25 k=5"]["residual"] == 0 and w["bm25 k=5"]["correct"] == 1
    # a truncated retrieval_miss leaves the split and its sub-reason
    rm = [{"configuration": "bm25 k=5", "outcome": "retrieval_miss", "sub_reason": "not_in_top_k", "truncated": True},
          {"configuration": "bm25 k=5", "outcome": "retrieval_miss",
           "sub_reason": "retrieved_window_missed", "truncated": False}]
    c = at.counts_both_ways(rm)["counts_without_truncated"]["bm25 k=5"]
    assert (
        c["retrieval_miss"] == 1
        and c["retrieval_miss_by_sub_reason"] == {"retrieved_window_missed": 1, "not_in_top_k": 0}
    )


def test_counts_are_unchanged_and_both_ways_agree_with_nothing_truncated():
    results = run_pass()
    both = at.counts_both_ways(results)
    assert both["counts"] == at.tally(results)
    assert all(set(c) == ORIGINAL_COUNT_FIELDS for c in both["counts"].values())
    assert both["counts_without_truncated"] == both["counts"]
    assert both["truncated_by_configuration"] == {"bm25 k=10": 0, "bm25 k=5": 0}


def test_unattributed_markdown_marks_a_truncated_residual_row_and_still_lists_it():
    results = run_pass(answers_with({("q2", 10): "max_tokens"}))
    md = at.unattributed_markdown("RUN", results)
    assert "**2 residual cases.**" in md
    assert "| q2 | bm25 k=10 | judged cannot_judge: unclear question (truncated) |" in md
    assert "| q2 | bm25 k=5 | no grade-2 row with a usable passage |" in md
    by = {(r["query_id"], r["configuration"]): r for r in results}
    assert by[("q2", "bm25 k=10")]["reason"] == "judged cannot_judge: unclear question"


def test_an_all_truncated_configuration_shows_zeros_without_truncated():
    rs = [{"configuration": "bm25 k=5", "outcome": "generation_failure", "truncated": True},
          {"configuration": "bm25 k=5", "outcome": "residual", "truncated": True},
          {"configuration": "bm25 k=10", "outcome": "not_attributed", "checkable": True, "truncated": False}]
    both = at.counts_both_ways(rs)
    w = both["counts_without_truncated"]
    assert set(w) == {"bm25 k=5", "bm25 k=10"}
    assert list(w) == list(both["counts"])
    assert set(w["bm25 k=5"]) == ORIGINAL_COUNT_FIELDS and w["bm25 k=5"]["answers"] == 0
    assert all(v == 0 for f, v in w["bm25 k=5"].items() if f != "retrieval_miss_by_sub_reason")
    assert w["bm25 k=5"]["retrieval_miss_by_sub_reason"] == {s: 0 for s in at.SUB_REASONS}
    assert w["bm25 k=10"]["answers"] == 1 and w["bm25 k=10"]["correct"] == 1
    # counts and truncated_by_configuration still list both configurations
    assert set(both["counts"]) == {"bm25 k=5", "bm25 k=10"}
    assert both["truncated_by_configuration"] == {"bm25 k=10": 0, "bm25 k=5": 2}


# --- one residual file per run, MF's ruling of 2026-10-01 -----------------------------------

RESIDUAL = [{"query_id": "q1", "configuration": "bm25 k=5", "outcome": "residual",
             "reason": "judged cannot_judge", "truncated": False}]


def test_each_run_gets_its_own_residual_file_and_none_is_overwritten(tmp_path):
    d = tmp_path / "unattributed"
    at.write_unattributed("RUN-A", RESIDUAL, d)
    at.write_unattributed("RUN-B", RESIDUAL, d)
    assert sorted(p.name for p in d.iterdir()) == ["RUN-A.md", "RUN-B.md"]
    assert "from run `RUN-A`" in (d / "RUN-A.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="never overwritten"):
        at.write_unattributed("RUN-A", RESIDUAL, d)
    assert sorted(p.name for p in d.iterdir()) == ["RUN-A.md", "RUN-B.md"]


def test_a_run_id_is_free_until_its_residual_file_exists(tmp_path):
    assert at.unattributed_free("RUN-A", tmp_path) is True
    at.write_unattributed("RUN-A", RESIDUAL, tmp_path)
    assert at.unattributed_free("RUN-A", tmp_path) is False
    assert at.unattributed_free("RUN-B", tmp_path) is True


@pytest.mark.parametrize("bad, rule", [
    ("../x", "start with"), ("a/b", "characters outside"), ("a\\b", "characters outside"),
    ("", "empty"), (".", "start with"), ("..", "start with"), (".hidden", "start with"),
    ("-x", "start with"), ("/abs", "start with"), ("x ", "characters outside"),
    ("a\x00b", "characters outside"), ("a..b", "'..'"), ("x" * 101, "longer than"),
])
def test_a_bad_run_id_is_refused_and_writes_nothing(tmp_path, bad, rule):
    with pytest.raises(SystemExit, match=rule):
        at.write_unattributed(bad, RESIDUAL, tmp_path / "unattributed")
    with pytest.raises(SystemExit, match=rule):
        at.unattributed_free(bad, tmp_path / "unattributed")
    assert list(tmp_path.rglob("*")) == []


def test_existing_and_ordinary_run_ids_are_accepted(tmp_path):
    for run_id in ("2026-09-23-bm25-dev", "2026-09-23-dense-dev", "2026-09-24-bm25-dev",
                   "2026-09-29-bm25-dev-selections", "2026-09-30-gen-bm25-k10-dev",
                   "2026-09-30-gen-bm25-k5-dev", "2026-10-01-attribution-dev"):
        assert at.check_run_id(run_id) == run_id
        assert at.unattributed_free(run_id, tmp_path) is True


def test_a_bad_run_id_is_refused_before_the_existing_file_check(tmp_path):
    (tmp_path / "a b.md").write_text("present", encoding="utf-8")
    with pytest.raises(SystemExit, match="characters outside") as e:
        at.write_unattributed("a b", RESIDUAL, tmp_path)
    assert "never overwritten" not in str(e.value)
    with pytest.raises(SystemExit, match="characters outside"):
        at.unattributed_free("a b", tmp_path)
    assert (tmp_path / "a b.md").read_text(encoding="utf-8") == "present"
