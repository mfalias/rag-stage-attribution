#!/usr/bin/env python3
"""Check the labelling sheet against section 3a's note obligations.

Two parts, deliberately unequal in authority:

    Part A -- PRESENCE.  Every long-document zero carries a non-empty `notes`
              field.  Mechanical, complete, and decisive: it fails the run.

    Part B -- SEARCH-TERM BIAS.  An advisory heuristic that looks for evidence
              that at least one alternative phrasing was tried.  It RAISES rows
              for a human to read.  It never decides, and by default it never
              fails the run.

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
    if not args.presence_only:
        print()
        print("Part B — search-term-bias sub-rule (ADVISORY: raises, does not decide)")
        for r in rows:
            if not r["notes"].strip():
                continue
            terms = extract_terms(r["notes"])
            if not terms:
                continue
            if not alternatives_in(terms, r["query"]):
                raised.append((r, concept_terms(terms)))
        checked = len(rows) - len(missing)
        print(f"  notes examined                        : {checked}")
        print(f"  no alternative phrasing evidenced     : {len(raised)}")
        for r, terms in raised:
            print(f"    RAISED   {r['query_id']}/{r['doc_id']}  terms={', '.join(terms)}")
        print("  scope: a raised row is a prompt to re-read, not a defect. This cannot")
        print("         judge whether a phrasing is a good alternative, only whether any")
        print("         recorded term falls outside the query's own wording.")

    print()
    if not presence_ok:
        print("RESULT: §3a presence check FAILED")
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
