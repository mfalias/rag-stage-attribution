# §7 phase-2 agreement check — preconditions, recorded before the seed exists

*Standing note, added 2026-09-24 on MF's ruling closing docket item 40 in the vault: **parts of this file were overtaken after it was written and are annotated below rather than edited.** Before citing a figure or a description of code from it, read on for dated annotations beneath the passage. A forward pointer at the superseded line is deliberately not used.*

**No seed is recorded here, and that is the point of the file.** Phase 1's
`agreement-check-seed.md` was written to fix a seed before its draw; this file is
written before there is a seed to fix. The phase-2 seed is a **separate act**,
barred before **2026-09-18 10:04:32 +0800** by the vault's `decisions/portfolio.md`,
2026-09-11 entry — *"not earlier than 2026-09-18 10:04:32 +0800"* — and when it is
fixed it goes in its own file, not this one. **Nothing here clears a draw.** It
records what must be true before one, so that whoever runs it does not have to
reconstruct the list.

**The freeze/check ordering is ruled — §7's check runs before §6's freeze** (the vault's
`decisions/portfolio.md`, 2026-09-14 entry), and nothing in this file depends on it.
Every precondition below holds whether §6's freeze runs before the phase-2 check or
after it.

## Eligible pool

**493 of 500.** The phase-2 sheet `labels/labelling-sheet-dense.csv` carries 500
judged pairs; seven are excluded below. The derivation is the vault's
`decisions/portfolio.md`, 2026-09-11 entry: *"Excluding the seven leaves the phase-2
eligible pool at **493 of 500**"*.

The phase-1 figure of 496 does not carry over. It was 500 less the **four**
phase-1 exclusions, and the two sheets share no pair.

## Exclusions, applied by hand

**Seven q001 rows, all in `labels/labelling-sheet-dense.csv`:**

- q001 / `2024-01347`
- q001 / `2024-02869`
- q001 / `2024-03163`
- q001 / `2024-03167`
- q001 / `2024-03660`
- q001 / `2024-05129`
- q001 / `2024-06418`

They were moved 2 → 1 at `fa95700` under §3c's compound-query rule, so the original
label was necessarily visible when they were revised and a blind re-judge would
measure recall of the correction rather than independent agreement — the same
property as the phase-1 four. `docs/label-corrections.md` states it: *"**All seven
rows above are ineligible for the phase-2 ≥30-pair agreement-check sample**"*.

**The exclusion is currently passive, and this is the precondition that matters
most.** It lives in `docs/label-corrections.md`, which **no script reads**. Neither
`scripts/draw_agreement_sample.py` nor `scripts/score_agreement.py` carries any of
the seven in its `EXCLUDED` constant — verified 2026-09-14, both hold the phase-1
four and the intersection with the seven is empty. That file says so itself:
*"**Neither list is in code** — `scripts/draw_agreement_sample.py`'s `EXCLUDED`
constant carries the phase-1 four only, and a phase-2 draw needs its own."*

*2026-09-16 — **"no script reads" is overtaken for one of the two scripts, and the
paragraph is half true rather than wrong.** `scripts/draw_agreement_sample.py` reads
`docs/label-corrections.md` as of `b88b7b3`, with the parse scoped to the log's dated
sections at `b36e2b8`, and exits on any logged row absent from `EXCLUDED` — so for a
phase-2 draw the seven are no longer passive; the guard fires rather than passing.
**`scripts/score_agreement.py` still does not read the log**, checked at `b36e2b8`: the
file name appears there in a comment and an error string only, with no path constant and
no read. The sentence holds for that script alone. **The rest of the paragraph was
rechecked, not carried:** neither script carries any of the seven in its `EXCLUDED`
constant — both hold the phase-1 four, and the intersection with the seven is empty.
**Nothing about what must happen before a draw moves.** The guard surfaces the mismatch;
it does not widen the constant, and the widening decision is still unmade. Annotated
rather than corrected in place, on MF's ruling of 2026-09-16: an in-place correction needs
a ruling this file does not have, and the paragraph was accurate when written on
2026-09-14.*

**Docket item 38 is open on the guard that would catch this and does not.** Its
closing condition requires the fix in place **before any phase-2 draw runs**. A draw
against the constants as they stand would sample rows the correction log rules
ineligible, and every guard in both scripts would pass.
*2026-09-21 — **item 38 is now CLOSED, at `aa5b5c3` in the vault, and precondition 2 below is thereby met.** MF's ruling of 2026-09-21: the item's closing condition reads met on its own text. The guard reads `docs/label-corrections.md` and fails on any logged row outside `EXCLUDED` in **both** scripts — `scripts/draw_agreement_sample.py` through its own parse and `scripts/score_agreement.py` by importing it, so there is one parse rather than two transcriptions — live-tested 2026-09-21 across both phases with the log, the draw constant and the scorer constant all three identical, four pairs in phase 1 and seven in phase 2. **The fix landed at `4b5b9f8`, 2026-09-17 11:34:05, before any phase-2 draw ran**, which is the second limb of the item's own condition. **The paragraph above was correct when written and is annotated rather than reworded.** **The phase-2 draw has since run**, at `7bc1262`, 2026-09-21, after all ten preconditions in this file read met.*

## Washout — per row, ruled 2026-09-14

*This section is rewritten rather than corrected value by value: it previously read
"recorded as unruled" and said the substitution was not settled, which was accurate until
2026-09-14 and is now false in its heading and throughout its body. A strikethrough would
have left a section arguing the opposite of its own conclusion. What it said is preserved
here: the basis was unruled, the bound rested on the latest commit touching the sheet, and
no basis was proposed.*

§7 (`736c36e`) states it per row: *"**Washout:** at least 7 days after the original
judgement."* **The basis is ruled**: for each pair, the original judgement is the commit
in which that row first carries a label (the vault's `decisions/portfolio.md`, 2026-09-14
entry). **No per-pair timestamp exists in either sheet — but one exists for every row in
the history**, which is what the earlier reading missed.

**The bound is unchanged at 2026-09-18 10:04:32 +0800.** Under the per-row basis the last
eligible rows to clear are **q045–q050**, whose sixty rows all first carry a label at
`b11230c`, 2026-09-11 10:04:32 +0800; seven days on is the bound already recorded. The
basis was not chosen to move the date and does not move it.

**The hook firing dates sixty rows, not the sheet.** `b11230c` resolves to
*"checkpoint: restart auto-save"* — the `SessionStart` hook's own commit, not a labelling
act — so under the per-row basis those sixty judgements are dated by a hook while every
other row is dated by a deliberate `labels:` commit. **Same date, narrower claim than this
file carried before.** The defect is accepted as bounded for judgements already made and
barred prospectively by the same 2026-09-14 entry: labelling commits are deliberate from
here, and no row reaches history through a checkpoint firing.

## Code state — what still points at phase 1

Read from `scripts/draw_agreement_sample.py` at `170df84`:

- `SHEET = REPO / "labels" / "labelling-sheet-bm25.csv"` — the **phase-1** sheet.
- `OUT = REPO / "labels" / "agreement-check-sheet.csv"` — the **phase-1** blind sheet,
  which is drawn and must not be overwritten.
- `SEED = 20260828` — **barred from reuse.** The 2026-09-11 entry: *"It does not reuse
  seed `20260828`: the same seed over a different pool produces a different sample, and
  reusing it would imply a continuity that does not exist."*
- `EXCLUDED` — the phase-1 four, in **both** scripts.

*2026-09-16 — **the basis above is two commits behind; the four bullets under it are
not.** `170df84` was the tip when this section was written.
`scripts/draw_agreement_sample.py` has moved twice since: `b88b7b3` added the exclusion
guard that reads `docs/label-corrections.md`, and `b36e2b8` scoped that parse to the log's
dated sections. **Rechecked against `b36e2b8` rather than carried forward:** the `SHEET`,
`OUT`, `SEED` and `EXCLUDED` lines are unchanged from their `170df84` values, so **every
bullet above is still true and only the commit they are read from is stale.** **What the
list does not show is the guard**, which is code state this heading's subject does not
cover — the guard does not point at phase 1 — so a reader should not take these four
bullets as the whole of the script at `b36e2b8`. Annotated rather than corrected in place,
on MF's ruling of 2026-09-16: a basis line records what was read and when, so replacing
the commit would destroy that record rather than update it.*

**Widening `EXCLUDED` to all eleven in a single constant does not work, and whoever makes
that decision needs this in front of them.** The eleven logged rows split four into
`labels/labelling-sheet-bm25.csv` and seven into `labels/labelling-sheet-dense.csv`, and the
two pools share no pair. `scripts/draw_agreement_sample.py`'s existing drift check asserts
every pair in `EXCLUDED` is present in the sheet being drawn — *"excluded pairs not found in
the sheet, constant has drifted"* — so an eleven-pair constant makes `EXCLUDED - present`
equal the seven dense rows on a phase-1 run, and a phase-1 draw that is otherwise correct
exits on a false alarm. **Measured 2026-09-15, not reasoned:** four logged pairs resolve into
bm25, seven into dense, none into neither.

*2026-09-16 — **the reason above stands and its scope was narrower than the fault.** The
paragraph says an eleven-pair constant makes a phase-1 draw exit on a false alarm, which
is correct. **It also exits on phase 2.** Measured at `b36e2b8` by simulating the guard
sites against both committed sheets, not reasoned: against
`labels/labelling-sheet-bm25.csv` the drift check fires on the seven dense pairs and the
eligible count reads 496 against an expected 489; against
`labels/labelling-sheet-dense.csv` the drift check fires on the four bm25 pairs and the
count reads 493 against the same expected 489. **Neither direction survives the single
constant**, because `EXPECTED_ELIGIBLE` is derived from the constant's length while either
sheet holds only one phase's share of it. **Nothing about the rejection changes** — the
shape was already ruled out on the phase-1 failure alone, and this widens the record of
why rather than adding a reason.*

**Two shapes survive and neither is chosen here:** a per-phase constant, one for each sheet;
or deriving the constant from the intersection of the log with the sheet being drawn, leaving
the literal as a cross-check. **Nothing is ruled.** This records a constraint on the widening
decision, not a task — the decision itself is MF's and has not been made.

*2026-09-16 — **the widening decision is made: per-phase constants, one for each sheet.**
The paragraph above says the decision is MF's and has not been made, which was true when
written and is now overtaken. Ruled by MF on 2026-09-16 and recorded in the vault's
`decisions/portfolio.md` under that date. **The second shape was not chosen:** deriving
the constant from the log intersected with the sheet puts a markdown parser on the path of
every draw, which is the failure `b36e2b8` was written to bound, and without a literal
cross-check all four guard sites go vacuous by construction; with one, the shape is the
per-phase literals plus a derived set measurably equal to them today. **The mirror in
`scripts/score_agreement.py` is not settled by this** — whether that script gets a parser
of its own is its own decision and is deliberately left open. **No code is changed by this
annotation.*

`scripts/score_agreement.py` carries its own copy under *"Mirrors
draw_agreement_sample.py's EXCLUDED. Re-asserted here so a divergence # between the
draw and the correction log surfaces rather than passing."* — the `#` is the comment's
own line prefix. **It cannot surface a divergence with the correction log**, because
it never reads it; two hand-transcribed copies can only diverge from each other.

## Blindness

Carried forward unchanged. §7 (`736c36e`): *"**Blind:** the re-labelling sheet
withholds the original label. A visible prior label measures memory, not agreement."*
The phase-2 blind sheet must withhold it the same way, and a blind is spent once read
— a second draw over the same pairs measures memory.

*That second clause is an **inference** from §7's Blind rule, not a ruling and not
established practice. It was written into this file on 2026-09-14 as though it were a
rule; it is not one. §7 bars a visible prior label, and a re-drawn pair has been seen by
the person re-judging it, so the inference is a short one — but nothing in the protocol,
in `docs/`, in `labels/` or in the vault's `decisions/` states it, checked 2026-09-14.
**It is available to be ruled and has not been.** Marked rather than struck, because the
claim may well be right and striking it would lose it.*

## Before a draw runs

**This file is not clearance.** Outstanding, as of 2026-09-14:

1. The seed fixed and recorded in its own file, not before 2026-09-18 10:04:32 +0800.
2. Docket item 38 closed — the guard reading `docs/label-corrections.md` and failing
   on any logged row outside `EXCLUDED`.
3. ~~`SHEET`, `OUT`, `SEED` and `EXCLUDED` repointed at phase 2 in both scripts, and the
   expected-count constants with them.~~ **→ CORRECTED and PART-MET 2026-09-17.** *Struck
   rather than deleted, on precondition 4's convention below, so this list shows what was
   outstanding and what cleared.* **Two errors in the struck text.** `scripts/score_agreement.py`
   has no `SHEET`, no `OUT` and no `SEED` — its constants are `BLIND`, `PHASE1`, `REJUDGE`,
   `JOIN`, `DRAW_COMMIT`, `SOURCE_SHEET_AT_DRAW` and `EXPECTED_PAIRS`, enumerated 2026-09-17 —
   so three of the four named were never in that script to repoint. And *repointed* names the
   shape the 2026-09-16 ruling rejected: per-phase constants **keep both phases** rather than
   moving one set from phase 1 to phase 2. **In place 2026-09-17:** `EXCLUDED` split per phase
   in both scripts, and `SHEET`, `OUT`, `EXPECTED_JUDGED` and `EXPECTED_ELIGIBLE` split per
   phase in `scripts/draw_agreement_sample.py` — the two counts now independent literals, where
   `EXPECTED_ELIGIBLE` was previously derived from `len(EXCLUDED)` and so confirmed the script
   against its own constant. Phase 2's constants pass all four guards at 493 eligible, measured
   in memory against the dense sheet without writing anything. **Outstanding:** `SEED` alone,
   barred by precondition 1 and placed by precondition 5, with `assert_phase_runnable()`
   refusing any phase-2 draw until it is fixed and that guard removed deliberately.
4. ~~The washout substitution ruled, or the draw run with its reliance on the current
   bound stated.~~ **→ MET 2026-09-14** (the vault's `decisions/portfolio.md`, 2026-09-14
   entry). *Struck rather than deleted so this list shows what was outstanding and what
   cleared.*
5. Phase 2's seed record committed as **its own commit, before the draw commit**, so the
   ordering holds by two commit timestamps rather than by the seed file's own account of
   itself. Ruled 2026-09-14 (the vault's `decisions/portfolio.md`, 2026-09-14 entry).
