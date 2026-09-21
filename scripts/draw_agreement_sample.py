#!/usr/bin/env python3
"""Draw the section 7 re-labelling sample, reproducibly.

Two subcommands:

    draw     emit labels/agreement-check-sheet.csv -- the blind re-labelling
             sheet, one row per drawn pair, with no original label on it
    verify   re-derive the sheet from the same seed and compare to the
             committed file, exiting non-zero on any drift

Why this file exists
--------------------
Section 7 of the labelling protocol asks for a random sample of judged pairs
with the "seed fixed and recorded before the draw". A draw done by hand, or in
a throwaway shell, satisfies the letter and leaves nothing a later reader can
re-run. The seed and the pool definition are recorded in
labels/agreement-check-seed.md, written before this script was run; this file
is what makes that record checkable rather than asserted.

Permutation, not a sample of thirty
-----------------------------------
The criterion is ">=30 pairs", which is a floor. Shuffling the whole eligible
pool and taking a prefix means raising the count later extends the sample --
the first thirty rows are unchanged -- rather than drawing a second sample that
overlaps the first by accident. random.sample does not have that property.

The four exclusions, and why they are a constant here
-----------------------------------------------------
docs/label-corrections.md rules eleven rows ineligible across the two sheets,
four of them in this one: their original label was
necessarily visible when they were corrected, so a blind re-judge of them would
measure recall of the correction rather than independent agreement. Section 7
has no exclusion mechanism in code and that file says so in as many words.

They are pinned here as a constant rather than derived from the log, because
parsing prose for a safety exclusion fails open -- a reworded bullet silently
yields an empty exclusion set and the draw looks fine. The two-way check in
load_eligible closes that: an empty or reworded parse leaves pairs in EXCLUDED
with nothing behind them, which is fatal in the second direction, so a broken
parse fails closed. The parse reads only the dated sections, so the preamble's
format example is out of scope by structure rather than by punctuation. The log stays the authority; the constant is checked
against it by code rather than by hand, and every pair in it must still exist
in the sheet or the draw refuses to run.

Blindness
---------
The emitted sheet carries the same columns as the labelling sheet with `label`,
`answering_passage` and `notes` empty. Nothing in it, and nothing this script
prints, reveals what was judged the first time.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CORRECTIONS = REPO / "docs" / "label-corrections.md"

# Shape A, ruled 2026-09-16 in the vault's decisions/portfolio.md under
# "section 7's exclusion constant is per-phase, one for each sheet": one literal
# set per sheet, cross-checked against the log at draw time rather than derived
# from it. The rejected alternative put a markdown parser on the path of every
# draw, which is the failure the dated-section scoping was written to bound.
PHASE = "phase2"

SHEET_BY_PHASE = {
    "phase1": REPO / "labels" / "labelling-sheet-bm25.csv",
    "phase2": REPO / "labels" / "labelling-sheet-dense.csv",
}
OUT_BY_PHASE = {
    "phase1": REPO / "labels" / "agreement-check-sheet.csv",
    "phase2": REPO / "labels" / "agreement-check-phase2-sheet.csv",
}

# docs/label-corrections.md, "Excluded from the section 7 agreement-check draw".
# The log's eleven distinct pairs resolve to four in bm25 and seven in dense,
# none in neither -- measured 2026-09-17 against both sheets, and re-asserted
# against the log at draw time by the two-way check in load_eligible().
EXCLUDED_BY_PHASE = {
    "phase1": frozenset(
        {
            ("q001", "2024-00461"),
            ("q001", "2024-06222"),
            ("q001", "2024-00761"),
            ("q003", "2024-00461"),
        }
    ),
    "phase2": frozenset(
        {
            ("q001", "2024-01347"),
            ("q001", "2024-02869"),
            ("q001", "2024-03163"),
            ("q001", "2024-03167"),
            ("q001", "2024-03660"),
            ("q001", "2024-05129"),
            ("q001", "2024-06418"),
        }
    ),
}

# Both figures are literals. EXPECTED_ELIGIBLE was EXPECTED_JUDGED - len(EXCLUDED),
# which checked the script against its own constant and so could not catch that
# constant drifting; as an independent literal it is a second figure the constant
# is checked against. load_eligible() asserts the two agree.
EXPECTED_JUDGED_BY_PHASE = {"phase1": 500, "phase2": 500}
EXPECTED_ELIGIBLE_BY_PHASE = {"phase1": 496, "phase2": 493}

SHEET = SHEET_BY_PHASE[PHASE]
OUT = OUT_BY_PHASE[PHASE]
EXCLUDED = EXCLUDED_BY_PHASE[PHASE]
EXPECTED_JUDGED = EXPECTED_JUDGED_BY_PHASE[PHASE]
EXPECTED_ELIGIBLE = EXPECTED_ELIGIBLE_BY_PHASE[PHASE]

# Each phase's seed is recorded in its own file before this script is run:
# labels/agreement-check-seed.md for phase 1, committed 2026-08-28, and
# labels/agreement-check-phase2-seed.md for phase 2, committed 2026-09-21 in
# its own commit ahead of any draw commit, as precondition 5 requires.
# Split per phase on 2026-09-21, completing the split every other constant
# above already had. assert_phase_runnable() was removed in the same commit and
# deliberately: it existed only to refuse a phase-2 draw while this constant was
# phase 1's and scalar, and that condition no longer holds. Phase 2's seed does
# not reuse phase 1's -- the same seed over a different pool produces a
# different sample and would imply a continuity that does not exist.
SEED_BY_PHASE = {"phase1": 20260828, "phase2": 20260921}
SEED = SEED_BY_PHASE[PHASE]

# Derived, not written out, for the same reason the constants above are split:
# a hardcoded phase in a printed line goes stale when PHASE moves and nothing
# fails. Both lines in report() said "phase 1" and named phase 1's seed file
# while reporting a phase-2 draw, until 2026-09-21.
SEED_FILE_BY_PHASE = {
    "phase1": "labels/agreement-check-seed.md",
    "phase2": "labels/agreement-check-phase2-seed.md",
}
SEED_FILE = SEED_FILE_BY_PHASE[PHASE]
PHASE_LABEL = {"phase1": "phase 1", "phase2": "phase 2"}[PHASE]

# Minimum required by section 7 / Now #1's criterion. A floor, not a target.
DEFAULT_N = 30

# The bullet shape this pattern targets, written as a schematic rather than
# quoted from the log -- the match stops at the backticked id, so nothing to
# the right of it is part of what this pattern sees:
#     - **<query_id>, doc `<doc_id>` (<sheet> line <n>): <old> -> <new>.**
# The backticked id is required. That alone would also skip the preamble's
# fenced format example, but only by punctuation -- add a backtick there and the
# example parses as a correction. The preamble is excluded structurally instead,
# by DATED_SECTION below, so its contents cannot reach this pattern at all.
LOGGED_ROW = re.compile(r"^-\s+\*\*(q\d+),\s+doc\s+`([^`]+)`", re.MULTILINE)

# The record is the dated sections. Everything above the first one is preamble:
# conventions, the 2026-08-27 amendment note, and a format example. Verified
# 2026-09-15 that it holds no correction bullet and no id but the example's.
DATED_SECTION = re.compile(r"^## ", re.MULTILINE)

BLANKED = ("label", "answering_passage", "notes")


def logged_exclusions(present: set[tuple[str, str]]) -> set[tuple[str, str]]:
    """Rows this sheet's own pairs share with docs/label-corrections.md.

    Every logged row counts. The log's standing rule is that "any future entry
    in this file joins the list unless its entry says otherwise", so exclusion
    is the default and there is no opt-in marker to look for.

    The sheet is not read off the locator. Entries predating the 2026-08-27
    amendment name no sheet at all, and the two pools share no (query_id,
    doc_id) pair -- so intersecting with the sheet's own rows resolves every
    logged pair to exactly one sheet, without parsing a locator that four of
    the eleven entries do not carry.
    """
    if not CORRECTIONS.exists():
        sys.exit(f"{CORRECTIONS.relative_to(REPO)} is missing; it is the exclusion authority")

    text = CORRECTIONS.read_text(encoding="utf-8")
    first = DATED_SECTION.search(text)
    if first is None:
        sys.exit(
            f"no dated section heading in {CORRECTIONS.relative_to(REPO)}; "
            f"the log's structure has moved and this check cannot see it"
        )

    logged = set(LOGGED_ROW.findall(text[first.start():]))
    if not logged:
        sys.exit(
            f"no correction bullets parsed from {CORRECTIONS.relative_to(REPO)}; "
            f"the log's format has moved and this check cannot see it"
        )
    return logged & present


def load_eligible() -> tuple[list[dict], list[str]]:
    """Rows eligible for the draw, sorted, with every guard asserted."""

    if EXPECTED_ELIGIBLE != EXPECTED_JUDGED - len(EXCLUDED):
        sys.exit(
            f"{PHASE}: EXPECTED_ELIGIBLE is {EXPECTED_ELIGIBLE} but "
            f"EXPECTED_JUDGED - len(EXCLUDED) is {EXPECTED_JUDGED - len(EXCLUDED)}; "
            f"the two literals disagree and one of them has drifted"
        )

    with SHEET.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        rows = list(reader)

    if len(rows) != EXPECTED_JUDGED:
        sys.exit(f"sheet holds {len(rows)} rows, expected {EXPECTED_JUDGED}")

    unjudged = [r for r in rows if not (r.get("label") or "").strip()]
    if unjudged:
        sys.exit(f"{len(unjudged)} rows carry no label; section 7 draws judged pairs only")

    present = {(r["query_id"], r["doc_id"]) for r in rows}
    missing = sorted(EXCLUDED - present)
    if missing:
        sys.exit(f"excluded pairs not found in the sheet, constant has drifted: {missing}")

    logged = logged_exclusions(present)
    unguarded = sorted(logged - EXCLUDED)
    if unguarded:
        sys.exit(
            f"logged in {CORRECTIONS.relative_to(REPO)} but absent from EXCLUDED: {unguarded}. "
            f"The log is the authority and the draw would sample rows it rules ineligible. "
            f"Widen EXCLUDED deliberately; do not remove this check."
        )
    unlogged = sorted(EXCLUDED - logged)
    if unlogged:
        sys.exit(
            f"in EXCLUDED with no entry in {CORRECTIONS.relative_to(REPO)}: {unlogged}. "
            f"Either the log lost an entry or the constant carries a pair never logged. "
            f"Stop and raise it; do not reconcile by editing either side."
        )

    eligible = [r for r in rows if (r["query_id"], r["doc_id"]) not in EXCLUDED]
    if len(eligible) != EXPECTED_ELIGIBLE:
        sys.exit(f"{len(eligible)} eligible, expected {EXPECTED_ELIGIBLE}")

    eligible.sort(key=lambda r: (r["query_id"], r["doc_id"]))
    return eligible, fields


def permute(eligible: list[dict]) -> list[dict]:
    order = list(eligible)
    random.Random(SEED).shuffle(order)
    return order


def render(sample: list[dict], fields: list[str]) -> str:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in sample:
        blind = {k: row.get(k, "") for k in fields}
        for k in BLANKED:
            if k in blind:
                blind[k] = ""
        writer.writerow(blind)
    return buf.getvalue()


def build(n: int) -> tuple[str, list[dict]]:
    eligible, fields = load_eligible()
    if n > len(eligible):
        sys.exit(f"asked for {n} of {len(eligible)} eligible")
    sample = permute(eligible)[:n]

    drawn = {(r["query_id"], r["doc_id"]) for r in sample}
    if len(drawn) != n:
        sys.exit("duplicate pair in the draw")
    if drawn & EXCLUDED:
        sys.exit(f"excluded pair survived into the draw: {sorted(drawn & EXCLUDED)}")

    return render(sample, fields), sample


def report(sample: list[dict]) -> None:
    queries = sorted({r["query_id"] for r in sample})
    print(f"seed          : {SEED}")
    print(f"drawn         : {len(sample)} pairs")
    print(f"queries hit   : {len(queries)} of 50")
    print(f"eligible pool : {EXPECTED_ELIGIBLE} ({PHASE_LABEL}, less {len(EXCLUDED)} corrected rows)")
    print("first five    : " + ", ".join(f"{r['query_id']}/{r['doc_id']}" for r in sample[:5]))
    print(f"labels        : withheld by design -- see {SEED_FILE}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw", help="write the blind re-labelling sheet")
    d.add_argument("-n", type=int, default=DEFAULT_N, help=f"sample size (default {DEFAULT_N})")
    v = sub.add_parser("verify", help="re-derive and compare to the committed sheet")
    v.add_argument("-n", type=int, default=DEFAULT_N)
    args = ap.parse_args()

    text, sample = build(args.n)

    if args.cmd == "draw":
        OUT.write_text(text, encoding="utf-8")
        print(f"wrote {OUT.relative_to(REPO)}")
        report(sample)
        return

    if not OUT.exists():
        sys.exit(f"{OUT.relative_to(REPO)} does not exist")
    committed = OUT.read_text(encoding="utf-8")
    if committed != text:
        sys.exit("DRIFT: re-derived sheet differs from the committed one")
    print(f"re-derived and identical: {OUT.relative_to(REPO)}")
    report(sample)


if __name__ == "__main__":
    main()
