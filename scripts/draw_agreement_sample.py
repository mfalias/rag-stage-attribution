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
format example is out of scope by structure rather than by punctuation. The log 
stays the authority; the constant is checked against it by code rather than by 
hand, and every pair in it must still exist in the sheet or the draw refuses to run.

Blindness
---------
The emitted sheet carries the same columns as the labelling sheet with `label`,
`answering_passage` and `notes` empty. Nothing in it, and nothing this script
prints, reveals what was judged the first time.

Two exclusion mechanisms, not one
---------------------------------
`EXCLUDED` and `EXPECTED_ELIGIBLE` are frozen at what a completed draw saw, so
`verify` keeps reproducing it; `EXCLUDED_AS_OF` carries exclusions logged since,
and only a new `draw` reads it. One constant cannot answer both *what did the
draw see* and *what is ineligible now*: on 2026-09-22 three corrections landed
after phase 2's draw, and widening `EXCLUDED` to absorb them made the committed
sheet unreproducible, while leaving it alone left the log and the constant in
disagreement. Ruled by MF, 2026-09-22 -- the vault's `decisions/portfolio.md`.
The two-way log guard checks the UNION, so neither constant can drift from the
log unnoticed.

A guard reads the commit that defines the state, not the working tree
---------------------------------------------------------------------
`verify` compares against the blind sheet AT THE DRAW COMMIT, read from the
object database, because the working-tree file legitimately stopped being the
thing under test: d11c7f4 wrote the re-judgements into it, and the write_up
column widened its schema on 2026-09-22.

This is the second script here to need that fix -- score_agreement.py's
blindness guard reads phase 2 the same way, for the same reason -- and the
pattern generalises: **a check that reads the working tree breaks the moment the
working tree legitimately changes after the state being checked.** The state
lives at a commit; read it from there. Any future guard over a past state should
reach for this first rather than rediscover it. Ruled by MF, 2026-09-22.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import re
import subprocess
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

# Exclusions logged AFTER that phase's draw ran. Kept separate from EXCLUDED
# above, which is frozen at what the draw actually saw.
#
# WHY TWO MECHANISMS AND NOT ONE
# ------------------------------
# EXCLUDED and EXPECTED_ELIGIBLE describe the pool AT DRAW TIME. `verify` exists
# to re-derive a draw that already happened, so it has to see the pool the draw
# saw -- phase 2 drew from 493 rows at 7bc1262, and it always will have.
#
# Corrections keep arriving after a draw. On 2026-09-22 three q042 rows moved
# 2 -> 1 and joined docs/label-corrections.md, which made the log and EXCLUDED
# disagree. Widening EXCLUDED reconciles them and breaks `verify`: a 490-row pool
# permutes differently, so the committed sheet stops reproducing. Leaving EXCLUDED
# alone keeps `verify` working and leaves the guard failing. Neither is right,
# because one constant was being asked to answer two different questions --
# *what did the draw see* and *what is ineligible now*.
#
# So they are two constants. EXCLUDED is history and does not move again.
# EXCLUDED_AS_OF is current state, and a FUTURE draw reads both. Ruled by MF,
# 2026-09-22; the reasoning is in the vault's decisions/portfolio.md.
EXCLUDED_AS_OF_BY_PHASE = {
    "phase1": frozenset(),
    "phase2": frozenset(
        {
            # docs/label-corrections.md, 2026-09-22 -- PRORULEs do not satisfy
            # q042's "enforced", so all three moved 2 -> 1 after the draw.
            ("q042", "2024-05400"),
            ("q042", "2024-00872"),
            ("q042", "2024-00763"),
            # docs/label-corrections.md, 2026-09-23 -- answering passage corrected,
            # grade unchanged at 2; joins under the log's standing rule because the
            # grade was visible when the row was re-judged.
            ("q032", "2023-28384"),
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
EXCLUDED_AS_OF = EXCLUDED_AS_OF_BY_PHASE[PHASE]

# The commit that DEFINES each phase's blind sheet, and the path it had there.
# `verify` compares against this blob, not against the working-tree file.
#
# Phase 2 wrote its re-judgements back into the drawn sheet at d11c7f4, so the
# working tree carries 30 of 30 labels and the blind state exists only at the
# draw commit. A comparison against the file on disk therefore reported DRIFT
# from 2026-09-21 onward -- correctly, but about the wrong thing. Adding the
# write_up column to the labelling sheets on 2026-09-22 gave it a second reason
# to differ, the blind sheet inheriting its field list from the source sheet.
#
# Both are answered the same way, and it is the vault's standing rule: a history
# question is answered from the object database, never from the working tree.
# score_agreement.py's blindness guard already reads phase 2 this way; this is
# the same fix in the second script that needed it. Ruled by MF, 2026-09-22.
DRAW_COMMIT_BY_PHASE = {"phase1": "70837c2", "phase2": "7bc1262"}
BLIND_PATH_AT_DRAW_BY_PHASE = {
    "phase1": "labels/agreement-check-sheet.csv",
    "phase2": "labels/agreement-check-phase2-sheet.csv",
}
DRAW_COMMIT = DRAW_COMMIT_BY_PHASE[PHASE]
BLIND_PATH_AT_DRAW = BLIND_PATH_AT_DRAW_BY_PHASE[PHASE]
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


def blind_sheet_at_draw() -> str:
    """The blind sheet as the draw commit wrote it, read from the object database.

    Fails closed. See DRAW_COMMIT_BY_PHASE for why this is not the file on disk.
    """
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "show", f"{DRAW_COMMIT}:{BLIND_PATH_AT_DRAW}"],
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(
            f"cannot read {BLIND_PATH_AT_DRAW} at {DRAW_COMMIT} from the object "
            f"database: {exc}"
        )
    return out.stdout


def columns_at_draw(committed: str) -> list[str]:
    """The field list the blind sheet had at the draw commit.

    The blind sheet inherits its columns from the labelling sheet, which gains
    them over time -- `write_up` landed 2026-09-22. Re-deriving with today's
    columns and comparing to a sheet written with yesterday's is a schema
    mismatch reported as drift, so the re-derivation is narrowed to the columns
    that existed when the draw ran. A column REMOVED since would fail here
    rather than pass quietly, which is the direction that should fail.
    """
    header = committed.splitlines()[0] if committed else ""
    return next(csv.reader(io.StringIO(header)), [])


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


def load_eligible(as_of: bool) -> tuple[list[dict], list[str]]:
    """Rows eligible for the draw, sorted, with every guard asserted.

    `as_of=False` reproduces a draw that already ran: only the draw-time
    EXCLUDED is applied, and EXPECTED_ELIGIBLE is the pool that draw saw.

    `as_of=True` is what a NEW draw uses: EXCLUDED plus every exclusion logged
    since, so a row corrected after the last draw cannot be sampled. See
    EXCLUDED_AS_OF_BY_PHASE above for why the two are separate constants.
    """

    if EXCLUDED & EXCLUDED_AS_OF:
        sys.exit(
            f"{PHASE}: pairs in both EXCLUDED and EXCLUDED_AS_OF: "
            f"{sorted(EXCLUDED & EXCLUDED_AS_OF)}; a pair belongs to one or the other, "
            f"since EXCLUDED_AS_OF holds only what was logged after the draw"
        )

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
    # Both directions, and across BOTH constants: a logged row must sit in one of
    # them, and neither may carry a pair the log does not. Checking against the
    # union is what lets EXCLUDED stay frozen while the log keeps growing.
    known = EXCLUDED | EXCLUDED_AS_OF
    unguarded = sorted(logged - known)
    if unguarded:
        sys.exit(
            f"logged in {CORRECTIONS.relative_to(REPO)} but absent from EXCLUDED and "
            f"EXCLUDED_AS_OF: {unguarded}. The log is the authority and a draw would sample "
            f"rows it rules ineligible. Add them to EXCLUDED_AS_OF deliberately -- EXCLUDED "
            f"is frozen at what the completed draw saw -- and do not remove this check."
        )
    unlogged = sorted(known - logged)
    if unlogged:
        sys.exit(
            f"in EXCLUDED or EXCLUDED_AS_OF with no entry in {CORRECTIONS.relative_to(REPO)}: "
            f"{unlogged}. Either the log lost an entry or a constant carries a pair never "
            f"logged. Stop and raise it; do not reconcile by editing either side."
        )

    applied = known if as_of else EXCLUDED
    expected = EXPECTED_ELIGIBLE - len(EXCLUDED_AS_OF) if as_of else EXPECTED_ELIGIBLE
    eligible = [r for r in rows if (r["query_id"], r["doc_id"]) not in applied]
    if len(eligible) != expected:
        sys.exit(f"{len(eligible)} eligible, expected {expected}")

    eligible.sort(key=lambda r: (r["query_id"], r["doc_id"]))
    return eligible, fields


def permute(eligible: list[dict]) -> list[dict]:
    order = list(eligible)
    random.Random(SEED).shuffle(order)
    return order


def render(sample: list[dict], fields: list[str]) -> str:
    """Rows rendered over exactly `fields`, in that order."""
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


def build(n: int, as_of: bool) -> tuple[str, list[dict]]:
    eligible, fields = load_eligible(as_of)
    if n > len(eligible):
        sys.exit(f"asked for {n} of {len(eligible)} eligible")
    sample = permute(eligible)[:n]

    drawn = {(r["query_id"], r["doc_id"]) for r in sample}
    if len(drawn) != n:
        sys.exit("duplicate pair in the draw")
    applied = (EXCLUDED | EXCLUDED_AS_OF) if as_of else EXCLUDED
    if drawn & applied:
        sys.exit(f"excluded pair survived into the draw: {sorted(drawn & applied)}")

    return render(sample, fields), sample


def report(sample: list[dict], as_of: bool) -> None:
    queries = sorted({r["query_id"] for r in sample})
    # The pool figure follows which set was applied. Printing the draw-time
    # number while sampling from the current one is the stale-description
    # failure this file already fixed once, for the phase label and seed.
    pool = EXPECTED_ELIGIBLE - len(EXCLUDED_AS_OF) if as_of else EXPECTED_ELIGIBLE
    corrected = len(EXCLUDED) + (len(EXCLUDED_AS_OF) if as_of else 0)
    basis = "current state" if as_of else "draw time"
    print(f"seed          : {SEED}")
    print(f"drawn         : {len(sample)} pairs")
    print(f"queries hit   : {len(queries)} of 50")
    print(f"eligible pool : {pool} ({PHASE_LABEL}, less {corrected} corrected rows, {basis})")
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

    # A new draw reads current state; verify re-derives the draw that already ran.
    text, sample = build(args.n, as_of=(args.cmd == "draw"))

    if args.cmd == "draw":
        OUT.write_text(text, encoding="utf-8")
        print(f"wrote {OUT.relative_to(REPO)}")
        report(sample, as_of=True)
        return

    committed = blind_sheet_at_draw()
    fields_then = columns_at_draw(committed)
    missing = [f for f in fields_then if f not in sample[0]]
    if missing:
        sys.exit(
            f"columns present at {DRAW_COMMIT} and absent from the source sheet now: "
            f"{missing}; a column was removed and the draw cannot be re-derived"
        )
    text = render(sample, fields_then)
    if committed != text:
        sys.exit(
            f"DRIFT: re-derived sheet differs from {BLIND_PATH_AT_DRAW} at {DRAW_COMMIT}"
        )
    print(f"re-derived and identical: {BLIND_PATH_AT_DRAW} at {DRAW_COMMIT}")
    report(sample, as_of=False)


if __name__ == "__main__":
    main()
