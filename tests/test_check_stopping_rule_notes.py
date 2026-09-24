"""Tests for the section 3a note checks.

Three of these carry the weight:

* `test_part_a_fails_on_missing_note` and `test_part_b_raises_when_no_alternative`
  prove each part fires. A check never observed to fail is not known to be a
  check.
* `test_structural_markers_alone_do_not_count_as_alternatives` pins the carve-out
  that makes Part B capable of failing at all. `SUMMARY` appears in nearly every
  note and in no query, so counting it as an alternative phrasing would make the
  heuristic pass every row it ever looks at.
* `test_part_b_reads_terms_from_a_dated_addendum` pins the case that broke on
  2026-08-17: q009/2024-01781's alternatives live in an appended dated addendum,
  not in the original `Search terms:` list, and an extractor that stops at the
  first list raises a row that is properly closed.

The exit-code tests exist because Part A and Part B are deliberately unequal in
authority. If Part B ever starts failing runs by default, that difference has
been lost and the guard has become the thing it was written to avoid.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import check_stopping_rule_notes as csn  # noqa: E402

SHEET_COLUMNS = [
    "query_id", "query", "doc_id", "agency", "type", "issue",
    "subject", "path", "label", "answering_passage", "notes",
]

QUERY = "What are the operational criteria for NWS office modernization?"


def write_sheet(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "sheet.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SHEET_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in SHEET_COLUMNS})
    return path


def write_lengths(tmp_path: Path, docs: dict[str, bool]) -> Path:
    path = tmp_path / "lengths.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["doc_id", "words", "over_5000_words", "has_summary_header", "judgements"])
        for doc_id, is_long in docs.items():
            w.writerow([doc_id, 9000 if is_long else 400, "yes" if is_long else "no", "yes", 1])
    return path


def row(doc_id="D1", label="0", notes="", query=QUERY) -> dict:
    return {"query_id": "q009", "query": query, "doc_id": doc_id, "label": label, "notes": notes}


def run(tmp_path, rows, docs, argv=()) -> tuple[int, str]:
    sheet = write_sheet(tmp_path, rows)
    lengths = write_lengths(tmp_path, docs)
    old = sys.argv
    sys.argv = ["check", "--sheet", str(sheet), "--lengths", str(lengths), *argv]
    try:
        code = csn.main()
    finally:
        sys.argv = old
    return code


# --- Part A: presence -------------------------------------------------------


def test_part_a_fails_on_missing_note(tmp_path, capsys):
    code = run(tmp_path, [row(notes="")], {"D1": True})
    out = capsys.readouterr().out
    assert code == 1
    assert "§3a presence check FAILED" in out
    assert "MISSING  q009/D1" in out


def test_part_a_passes_when_note_present(tmp_path, capsys):
    code = run(tmp_path, [row(notes="Search terms: SUMMARY, hurricane")], {"D1": True})
    out = capsys.readouterr().out
    assert code == 0
    assert "§3a presence check PASSED" in out


def test_part_a_ignores_short_documents(tmp_path, capsys):
    """Below 5,000 words the protocol requires no note at all."""
    code = run(tmp_path, [row(notes="")], {"D1": False})
    out = capsys.readouterr().out
    assert code == 0
    assert "long-document zeros in scope : 0" in out


def test_part_a_ignores_non_zero_labels(tmp_path, capsys):
    """The obligation is scoped to label 0; a 1 or 2 owes no search-term note."""
    rows = [row(doc_id="D1", label="1"), row(doc_id="D2", label="2"), row(doc_id="D3", label="")]
    code = run(tmp_path, rows, {"D1": True, "D2": True, "D3": True})
    out = capsys.readouterr().out
    assert code == 0
    assert "long-document zeros in scope : 0" in out


# --- Part B: search-term bias ----------------------------------------------


def test_part_b_raises_when_no_alternative(tmp_path, capsys):
    """Every concept term is the query's own word -- the q009 failure shape."""
    note = "Search terms: SUMMARY, NWS, CRITERIA, OFFICE, MODERN"
    code = run(tmp_path, [row(notes=note)], {"D1": True})
    out = capsys.readouterr().out
    assert code == 0, "Part B raises; it must not fail the run by default"
    assert "no alternative phrasing evidenced     : 1" in out
    assert "RAISED   q009/D1" in out


def test_part_b_clears_when_an_alternative_is_present(tmp_path, capsys):
    note = "Search terms: SUMMARY, NWS, NOAA, meteorolog"
    code = run(tmp_path, [row(notes=note)], {"D1": True})
    out = capsys.readouterr().out
    assert code == 0
    assert "no alternative phrasing evidenced     : 0" in out
    assert "RAISED" not in out


def test_structural_markers_alone_do_not_count_as_alternatives(tmp_path, capsys):
    """SUMMARY is in no query. If it counted, the heuristic could never fire."""
    run(tmp_path, [row(notes="Search terms: SUMMARY, NWS")], {"D1": True})
    out = capsys.readouterr().out
    assert "RAISED   q009/D1" in out


def test_part_b_reads_terms_from_a_dated_addendum(tmp_path, capsys):
    """Alternatives appended later still count -- the 2026-08-17 closure shape."""
    note = (
        "Search terms:SUMMARY, NWS, CRITERIA, OFFICE, MODERN "
        "[2026-08-17] Alternative-phrasing check per search-term-bias sub-rule: "
        "weather, NOAA, National Weather, forecast, meteorolog — 0 hits, all five. "
        "Confirms label=0."
    )
    code = run(tmp_path, [row(notes=note)], {"D1": True})
    out = capsys.readouterr().out
    assert code == 0
    assert "RAISED" not in out


def test_truncations_count_as_the_querys_own_word(tmp_path, capsys):
    """MODERN inside modernization is one lexeme, not a different phrasing."""
    assert csn.alternatives_in(["MODERN"], QUERY) == []
    assert csn.alternatives_in(["FORECAST"], "core components of weather forecasting") == []


def test_note_without_a_term_list_is_not_raised(tmp_path, capsys):
    """No parseable terms means no evidence either way -- Part A already covers it."""
    code = run(tmp_path, [row(notes="Judgement time-boxed at ten minutes.")], {"D1": True})
    out = capsys.readouterr().out
    assert code == 0
    assert "RAISED" not in out


# --- the authority difference between the two parts -------------------------


def test_part_b_does_not_fail_the_run_by_default(tmp_path, capsys):
    note = "Search terms: SUMMARY, NWS, CRITERIA, OFFICE, MODERN"
    code = run(tmp_path, [row(notes=note)], {"D1": True})
    assert code == 0
    assert "RESULT: §3a presence check passed" in capsys.readouterr().out


def test_strict_makes_part_b_fail_the_run(tmp_path, capsys):
    note = "Search terms: SUMMARY, NWS, CRITERIA, OFFICE, MODERN"
    code = run(tmp_path, [row(notes=note)], {"D1": True}, argv=("--strict",))
    assert code == 1
    assert "--strict" in capsys.readouterr().out


def test_presence_only_skips_part_b(tmp_path, capsys):
    note = "Search terms: SUMMARY, NWS, CRITERIA, OFFICE, MODERN"
    code = run(tmp_path, [row(notes=note)], {"D1": True}, argv=("--presence-only",))
    out = capsys.readouterr().out
    assert code == 0
    assert "Part B" not in out


def test_output_never_claims_the_section_is_satisfied(tmp_path, capsys):
    """The load-bearing distinction: presence checked, adequacy not."""
    code = run(tmp_path, [row(notes="Search terms: SUMMARY, NOAA")], {"D1": True})
    out = capsys.readouterr().out
    assert code == 0
    assert "presence check" in out
    # the only permitted occurrence is the disclaimer that denies it
    assert out.count("§3a satisfied") == 1
    assert 'never a finding of "§3a satisfied"' in out


# --- Part B's three-way reporting, and Part C ------------------------------
#
# Added 2026-08-31 with section 3a's comprehension-read addendum. The tests that
# carry weight here are the two that pin the *reporting* gap rather than the new
# note shape: a skip that does not print is the defect this split was made to
# close, and a term-list note must keep its old classification exactly.


def test_skipped_count_prints_even_when_zero(tmp_path, capsys):
    """The whole point of the split: coverage is never inferred from a missing line."""
    run(tmp_path, [row(notes="Search terms: SUMMARY, NOAA")], {"D1": True})
    out = capsys.readouterr().out
    assert "skipped (comprehension-read, not checked) : 0" in out


def test_comprehension_read_note_is_skipped_not_raised(tmp_path, capsys):
    code = run(tmp_path, [row(notes="Full-document read performed")], {"D1": True})
    out = capsys.readouterr().out
    assert code == 0
    assert "skipped (comprehension-read, not checked) : 1" in out
    assert "SKIPPED  q009/D1" in out
    assert "RAISED" not in out


def test_comprehension_read_tolerates_case_and_the_hyphen(tmp_path, capsys):
    for note in ("full document read performed", "FULL-DOCUMENT READ PERFORMED"):
        assert csn.classify_note(note) == "comprehension", note


def test_a_read_claim_in_the_wrong_form_is_malformed_and_fails(tmp_path, capsys):
    """Part C is decisive, the same tier as Part A."""
    code = run(tmp_path, [row(notes="Read the full document, nothing on point.")], {"D1": True})
    out = capsys.readouterr().out
    assert code == 1
    assert "MALFORMED  q009/D1" in out
    assert "Part C format check FAILED" in out
    # A malformed row is accounted for, as the fifth term of the reconciliation.
    assert "0 + 0 + 0 + 0 + 1 malformed = 1 of 1" in out
    assert "UNACCOUNTED" not in out


def test_time_box_note_is_not_treated_as_malformed(tmp_path, capsys):
    """Section 3a sanctions a time-box note. Part C claims no jurisdiction over it."""
    assert csn.classify_note("Judgement time-boxed at ten minutes.") == "other"
    code = run(tmp_path, [row(notes="Judgement time-boxed at ten minutes.")], {"D1": True})
    out = capsys.readouterr().out
    assert code == 0
    assert "MALFORMED" not in out


def test_a_term_list_note_keeps_its_old_classification(tmp_path, capsys):
    """Order matters: a term list wins even when the note also mentions a read.

    This is what guarantees no existing row changes behaviour.
    """
    note = "Search terms: SUMMARY, NWS, CRITERIA, OFFICE, MODERN. Full-document read performed."
    assert csn.classify_note(note) == "term-list"
    code = run(tmp_path, [row(notes=note)], {"D1": True})
    out = capsys.readouterr().out
    assert code == 0
    assert "RAISED   q009/D1" in out
    # not the disclaimer prose, which mentions SKIPPED unconditionally
    assert "SKIPPED  q009/D1" not in out


def test_part_c_states_that_it_cannot_verify_the_read(tmp_path, capsys):
    """A guard that overstates its scope is the failure this script exists to avoid."""
    run(tmp_path, [row(notes="Full-document read performed")], {"D1": True})
    out = capsys.readouterr().out
    assert "does not verify that a read happened" in out
    assert "does not verify" in out and "thorough" in out


def test_the_separator_is_required_not_optional(tmp_path, capsys):
    """`Fulldocument` is rejected, and rejected loudly.

    The separator was optional until 2026-08-31, which accepted the run-glued
    form through a quantifier rather than a decision. It must now fail Part C
    rather than fall through to `other` and pass unseen -- that fall-through is
    the failure this pins.
    """
    assert csn.classify_note("Fulldocument read performed") == "malformed"
    code = run(tmp_path, [row(notes="Fulldocument read performed")], {"D1": True})
    out = capsys.readouterr().out
    assert code == 1
    assert "MALFORMED  q009/D1" in out
    # Part C's own exit path, not the reconciliation's: both exit 1, so the exit code
    # alone cannot tell them apart, and until 2026-09-24 this test passed on the
    # reconciliation's failure while reading as a Part C check (docket item 47).
    assert "RESULT: §3a presence check passed; Part C format check FAILED" in out
    assert "UNACCOUNTED" not in out
    assert "do not account for every examined row" not in out
