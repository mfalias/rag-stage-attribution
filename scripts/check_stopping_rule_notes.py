#!/usr/bin/env python3
"""Check the labelling sheet against section 3a's note obligations.

Three parts, deliberately unequal in authority:

    Part A -- PRESENCE.  Every long-document zero carries a non-empty `notes`
              field.  Mechanical, complete, and decisive: it fails the run.

    Part B -- SEARCH-TERM BIAS.  An advisory heuristic that looks for evidence
              that at least one alternative phrasing was tried.  It RAISES rows
              for a human to read.  It never decides, and by default it never
              fails the run.

    Part C -- COMPREHENSION-READ NOTE FORMAT.  Section 3a's 2026-08-31 addendum
              lets a full-document read satisfy the alternative-phrasing rule in
              place of a term search, recorded as `Full-document read performed`.
              Part C checks that a note *claiming* such a read is written in the
              sanctioned form.  Mechanical and decisive, the same tier as Part A,
              and scoped just as narrowly.

              WHAT PART C CANNOT DO, STATED SO IT IS NEVER READ AS MORE:
              it does not verify that a read happened, and it does not verify
              that a read was thorough or competent.  It checks the FORMAT OF A
              NOTE and nothing else.  A fabricated note in the correct form
              passes Part C.  No mechanical check can reach read quality or
              occurrence, and this one does not pretend to.

Why the two parts are not equal, and why that is written into the output
-----------------------------------------------------------------------
Part A tests whether a note exists.  It cannot test whether the note is any
good.  On 2026-08-17 that distinction stopped being theoretical: q009/2024-01781
carried the note `Search terms:SUMMARY, NWS, CRITERIA, OFFICE, MODERN`, which
satisfies section 3a's stopping rule ("A stopping rule, because 'not found'
means different things", `docs/labelling-protocol.md`) and fails the same
section's search-term-bias sub-rule ("The one that damages the measurement:
search-term bias") -- every recorded term is either the query's own word or a
truncation of one.  Had this script existed that morning
and reported "section 3a satisfied", the gap would have been certified closed
instead of found.

So this script never says "section 3a satisfied".  It says "section 3a PRESENCE
check passed", and it prints what that does and does not cover, every run.  A
guard that overstates its own scope is worse than no guard: it converts an open
question into a settled one without touching the question.

The scope of each rule, from the protocol rather than from memory
----------------------------------------------------------------
Both obligations attach to the same rows: label 0 on a document over 5,000
words.  Membership comes from `labels/doc-lengths.csv` (`over_5000_words`),
which `pool_document_stats.py` generates and re-verifies, so this script never
recounts words itself and cannot disagree with the corpus figures.

Part B's heuristic, stated so it can be disputed
------------------------------------------------
The sub-rule asks for at least one alternative phrasing per key concept before
concluding a document does not answer the query.  Nothing mechanical can judge
whether a phrasing is a good alternative.  What is checkable is the weaker,
purely negative signal:

    does the note record ANY term that is not already in the query?

If every recorded concept term appears verbatim inside the query text, no
alternative phrasing is evidenced, and the row is raised.  Substring matching is
used on purpose, so that truncations count as the query's own word: `MODERN`
inside `modernization`, `FORECAST` inside `forecasting`, `REGULATE` inside
`regulated`.  Those are morphological variants of one lexeme, not different ways
of saying it.

STRUCTURAL_MARKERS is the one exception that has to be carved out, and it is
carved out from the protocol rather than by taste.  Section 3a's "use the
document's own structure first" names `SUMMARY`, `ACTION` and `DATES` as
Federal Register header markers.  They appear in nearly every note and in no
query, so counting them as alternative phrasings would make the heuristic pass
every row it looks at -- a check that cannot fail.

The heuristic is one-sided.  A raised row may be perfectly well judged; the
labeller may have tried alternatives and recorded only the hits.  It cannot
detect a note whose alternatives are present but useless.  It converts an
invisible gap into a visible one, and that is its whole claim.

Why Part B now reports three numbers instead of two
---------------------------------------------------
Part B used to print rows examined and rows raised.  A reader saw "112 examined,
9 raised" and reasonably concluded the other 103 had been checked and cleared.
They had not necessarily: a note carrying no parseable term list is skipped by
`extract_terms`, and a skipped row was counted in "examined" while being
evidence of nothing.

Section 3a's 2026-08-31 addendum makes that shape deliberately more common --
a comprehension-read note carries no term list by design -- so the gap would
have widened silently as the amendment was adopted.  Part B therefore reports
RAISED, PASSED and SKIPPED separately, and the skipped count PRINTS EVEN WHEN
IT IS ZERO.  A coverage figure a reader has to infer from an absent line is the
kind of quiet narrowing this script exists to avoid.

There are TWO skip counts, not one, and both obey that rule as of 2026-09-22.
A row is skipped either because its note is a sanctioned comprehension read, or
because no parseable term list could be pulled from it at all -- a note in some
other shape, or one whose term-list marker yielded nothing.  The second count
was printed only when non-zero until 2026-09-22, so the rule this file argues
for held for one of its own counters and not the other.  It was invisible
exactly when the run was clean, which is when a reader is likeliest to read
EXAMINED, RAISED and PASSED as though they accounted for everything.

What neither count can do, stated so the fix is not read as more than it is:
reporting the skipped rows makes the shrinking coverage VISIBLE.  It does not
extend Part B's reach to them.  A skipped row is still evidence of nothing, and
the heuristic still cannot judge a phrasing.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SHEET = REPO_ROOT / "labels" / "labelling-sheet-bm25.csv"
LENGTHS = REPO_ROOT / "labels" / "doc-lengths.csv"

# Federal Register structural headers named by section 3a's "use the document's
# own structure first".  Reading a header is navigation, not a concept search,
# so these never count as evidence of an alternative phrasing.
STRUCTURAL_MARKERS = frozenset({"SUMMARY", "ACTION", "DATES"})

# A term list is introduced by a "search terms:"-style marker and runs until a
# sentence end, a bracketed date, or an em dash.  Both note shapes in use are
# covered: the original `Search terms: A, B, C` and a dated addendum's
# `...sub-rule: A, B, C -- 0 hits`.
_TERM_LIST = re.compile(r"(?:search\s*terms|sub-rule)\s*:\s*([^.\[—]+)", re.IGNORECASE)

# Section 3a's sanctioned comprehension-read note.  The addendum states a CLOSED
# specification -- the accepted forms are enumerated there and nowhere else -- so
# this pattern and that text are two statements of one rule and must not drift.
#
# The separator is `[-\s]`, REQUIRED, not `[-\s]?`.  It was optional until
# 2026-08-31, which silently accepted `Fulldocument read performed`: a tolerance
# no one had sanctioned and which the addendum did not describe.  Tightened so
# that the run-glued form is REJECTED, and rejected loudly -- `_CLAIMS_A_READ`
# below is deliberately left loose, so the glued form is classified `malformed`
# and fails the run rather than falling through to `other` and passing unseen.
_COMPREHENSION_READ = re.compile(r"full[-\s]document\s+read\s+performed", re.IGNORECASE)

# A note that appears to CLAIM a read without being written in the sanctioned
# form.  This is what Part C flags.  It is deliberately narrow: a note that
# claims nothing about a read -- section 3a's time-box note, say -- is none of
# Part C's business and is left alone rather than called malformed.
_CLAIMS_A_READ = re.compile(
    r"\bfull[-\s]?document\b|\bfull\s+read\b|\bread\s+performed\b|\bcomprehension\s+read\b",
    re.IGNORECASE,
)


def classify_note(notes: str) -> str:
    """Which section 3a note shape this is: term-list, comprehension, malformed, other.

    Order matters.  A note carrying a term list is a term-list note whatever else
    it says, so Part B's existing behaviour is preserved exactly for every note
    that has ever been written.
    """
    if _TERM_LIST.search(notes):
        return "term-list"
    if _COMPREHENSION_READ.search(notes):
        return "comprehension"
    if _CLAIMS_A_READ.search(notes):
        return "malformed"
    return "other"


def extract_terms(notes: str) -> list[str]:
    """Pull recorded search terms out of a free-text notes field."""
    terms: list[str] = []
    for segment in _TERM_LIST.findall(notes):
        for raw in segment.split(","):
            term = raw.strip()
            if term:
                terms.append(term)
    return terms


def concept_terms(terms: list[str]) -> list[str]:
    """Drop structural navigation markers; what remains is concept searching."""
    return [t for t in terms if t.upper() not in STRUCTURAL_MARKERS]


def alternatives_in(terms: list[str], query: str) -> list[str]:
    """Recorded concept terms that do not appear inside the query text."""
    haystack = query.casefold()
    return [t for t in concept_terms(terms) if t.casefold() not in haystack]


def load_rows(sheet: Path, lengths: Path) -> list[dict]:
    """Long-document zeros -- the rows both obligations are scoped to."""
    with lengths.open(newline="", encoding="utf-8") as fh:
        long_docs = {
            r["doc_id"] for r in csv.DictReader(fh) if r["over_5000_words"] == "yes"
        }
    with sheet.open(newline="", encoding="utf-8") as fh:
        return [
            r
            for r in csv.DictReader(fh)
            if r["label"].strip() == "0" and r["doc_id"] in long_docs
        ]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sheet", type=Path, default=SHEET)
    p.add_argument("--lengths", type=Path, default=LENGTHS)
    p.add_argument("--presence-only", action="store_true", help="run Part A only")
    p.add_argument(
        "--strict",
        action="store_true",
        help="also exit non-zero when Part B raises rows (off by default: Part B raises, it does not decide)",
    )
    args = p.parse_args()

    rows = load_rows(args.sheet, args.lengths)
    missing = [r for r in rows if not r["notes"].strip()]

    print("Part A — §3a presence check")
    print(f"  long-document zeros in scope : {len(rows)}")
    print(f"  carrying a note              : {len(rows) - len(missing)}")
    print(f"  missing a note               : {len(missing)}")
    for r in missing:
        print(f"    MISSING  {r['query_id']}/{r['doc_id']}")
    presence_ok = not missing
    print(f"  verdict: §3a presence check {'PASSED' if presence_ok else 'FAILED'}")
    print("  scope: this tests that a note exists. It does not test whether the")
    print("         note is adequate, and it is never a finding of \"§3a satisfied\".")

    raised: list[tuple[dict, list[str]]] = []
    passed: list[dict] = []
    skipped: list[dict] = []
    malformed: list[dict] = []
    other: list[dict] = []
    # Decisive, unlike the rest of Part B. A row falling in no bucket is not an
    # advisory judgement about a label -- it means the coverage numbers printed
    # above are false. A reconciliation that printed a failure and still exited 0
    # would be a check that cannot fail, which is the shape this script exists to
    # avoid reproducing.
    reconciliation_failed = False
    if not args.presence_only:
        print()
        print("Part B — search-term-bias sub-rule (ADVISORY: raises, does not decide)")
        for r in rows:
            if not r["notes"].strip():
                continue
            kind = classify_note(r["notes"])
            if kind == "term-list":
                terms = extract_terms(r["notes"])
                if not terms:
                    other.append(r)
                elif alternatives_in(terms, r["query"]):
                    passed.append(r)
                else:
                    raised.append((r, concept_terms(terms)))
            elif kind == "comprehension":
                skipped.append(r)
            elif kind == "malformed":
                malformed.append(r)
            else:
                other.append(r)
        checked = len(rows) - len(missing)
        print(f"  notes examined                        : {checked}")
        # The first two labels are unchanged wording on purpose: they are the
        # strings this script's tests have pinned since it was written, and a
        # cosmetic rename would break them for no gain.
        print(f"  no alternative phrasing evidenced     : {len(raised)}")
        print(f"  alternative phrasing evidenced        : {len(passed)}")
        # BOTH skipped counts print unconditionally, zero included: a coverage
        # number a reader has to infer from a missing line is the gap this split
        # was made to close.  The second one was conditional until 2026-09-22,
        # which meant the rule this script argues for held for one of its own two
        # skip counters and not the other -- invisible precisely when the run was
        # clean, which is when a reader is most likely to read the totals as
        # coverage.
        print(f"  skipped (comprehension-read, not checked) : {len(skipped)}")
        print(f"  skipped, no term list                     : {len(other)}")
        # Five buckets, disjoint and exhaustive over the examined rows: Part B's
        # four, plus Part C's malformed notes, whose count prints under Part C below.
        # This is arithmetic the reader should not have to do by hand -- the point
        # of splitting the counts is lost if recombining them is still an exercise.
        #
        # 2026-09-24: until this fix the sum had four terms and this comment called
        # them exhaustive. They were not: a malformed note is examined and falls in
        # none of Part B's four buckets, so every malformed row failed the run on
        # this reconciliation, before Part C could report it (docket item 47).
        # With five terms the sum is exhaustive by construction, so the only way
        # left for it to fail is a code change that lets a row through unbucketed.
        accounted = len(raised) + len(passed) + len(skipped) + len(other) + len(malformed)
        print(
            f"  accounted for                             : "
            f"{len(raised)} + {len(passed)} + {len(skipped)} + {len(other)}"
            f" + {len(malformed)} malformed = {accounted} of {checked}"
        )
        if accounted != checked:
            reconciliation_failed = True
            print(f"    UNACCOUNTED  {checked - accounted} examined row(s) fall in no bucket")
        for r, terms in raised:
            print(f"    RAISED   {r['query_id']}/{r['doc_id']}  terms={', '.join(terms)}")
        for r in skipped:
            print(f"    SKIPPED  {r['query_id']}/{r['doc_id']}  comprehension-read note")
        print("  scope: a raised row is a prompt to re-read, not a defect. This cannot")
        print("         judge whether a phrasing is a good alternative, only whether any")
        print("         recorded term falls outside the query's own wording.")
        print("         A SKIPPED row is not evidence either way: Part B's heuristic does")
        print("         not apply to it, and no part of this script checked its adequacy.")

        print()
        print("Part C — comprehension-read note format (DECISIVE: fails the run)")
        print(f"  comprehension-read notes, sanctioned form : {len(skipped)}")
        print(f"  claiming a read, malformed                : {len(malformed)}")
        for r in malformed:
            print(f"    MALFORMED  {r['query_id']}/{r['doc_id']}  {r['notes'][:60]!r}")
        print("  scope: this checks the FORMAT of a note claiming a full-document read.")
        print("         It does not verify that a read happened, and it does not verify")
        print("         that a read was thorough. A fabricated note in the correct form")
        print("         passes. Read quality and occurrence are beyond any check here.")

    print()
    if not presence_ok:
        print("RESULT: §3a presence check FAILED")
        return 1
    if reconciliation_failed:
        print("RESULT: Part B's counts do not account for every examined row")
        return 1
    if malformed:
        print("RESULT: §3a presence check passed; Part C format check FAILED")
        return 1
    if raised and args.strict:
        print("RESULT: §3a presence check passed; Part B raised rows (--strict)")
        return 1
    print("RESULT: §3a presence check passed")
    if raised:
        print(f"        {len(raised)} row(s) raised for re-reading by Part B; not a failure.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
