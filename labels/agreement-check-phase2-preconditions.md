# §7 phase-2 agreement check — preconditions, recorded before the seed exists

**No seed is recorded here, and that is the point of the file.** Phase 1's
`agreement-check-seed.md` was written to fix a seed before its draw; this file is
written before there is a seed to fix. The phase-2 seed is a **separate act**,
barred before **2026-09-18 10:04:32 +0800** by the vault's `decisions/portfolio.md`,
2026-09-11 entry — *"not earlier than 2026-09-18 10:04:32 +0800"* — and when it is
fixed it goes in its own file, not this one. **Nothing here clears a draw.** It
records what must be true before one, so that whoever runs it does not have to
reconstruct the list.

**The freeze/check ordering is unruled**, and nothing in this file depends on it.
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

**Docket item 38 is open on the guard that would catch this and does not.** Its
closing condition requires the fix in place **before any phase-2 draw runs**. A draw
against the constants as they stand would sample rows the correction log rules
ineligible, and every guard in both scripts would pass.

## Washout — recorded as unruled

§7 (`736c36e`) states it per-pair: *"**Washout:** at least 7 days after the original
judgement."* **No per-pair judgement timestamp exists in either sheet**, so a
substitution is forced, and which one is not settled. The vault's
`decisions/portfolio.md`, 2026-09-11 entry: *"**The per-pair versus batch
substitution stays unruled, for both phases.**"*

**The 2026-09-18 bound rests on `b11230c`, and the entry that set it calls that a
poor bound** — *"**`b11230c` is a poor bound and this is an argument that the bound
is wrong, not that a different method is right.**"* — with the remedy named as
*"**The remedy for a bad bound is a better record of judgement times, not a different
substitution chosen after the fact.**"*

**What makes it a poor bound, stated as the fact underneath the characterisation.**
`b11230c` resolves to *"checkpoint: restart auto-save"* — the `SessionStart` hook's own
commit, not a labelling act. The 2026-09-18 bound is therefore **seven days after a hook
fired**, not seven days after any judgement. The 2026-09-11 entry's characterisation was
correct when written; this records the fact it rests on and adds nothing to it.

**Nothing here rules it and no basis is proposed.** The bound stands as recorded
because the method was fixed before the dates it produces were compared, and the remedy
quoted above bars changing the substitution after the fact. **This paragraph does not
move the date.**

## Code state — what still points at phase 1

Read from `scripts/draw_agreement_sample.py` at `170df84`:

- `SHEET = REPO / "labels" / "labelling-sheet-bm25.csv"` — the **phase-1** sheet.
- `OUT = REPO / "labels" / "agreement-check-sheet.csv"` — the **phase-1** blind sheet,
  which is drawn and must not be overwritten.
- `SEED = 20260828` — **barred from reuse.** The 2026-09-11 entry: *"It does not reuse
  seed `20260828`: the same seed over a different pool produces a different sample, and
  reusing it would imply a continuity that does not exist."*
- `EXCLUDED` — the phase-1 four, in **both** scripts.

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

## Before a draw runs

**This file is not clearance.** Outstanding, as of 2026-09-14:

1. The seed fixed and recorded in its own file, not before 2026-09-18 10:04:32 +0800.
2. Docket item 38 closed — the guard reading `docs/label-corrections.md` and failing
   on any logged row outside `EXCLUDED`.
3. `SHEET`, `OUT`, `SEED` and `EXCLUDED` repointed at phase 2 in both scripts, and the
   expected-count constants with them.
4. The washout substitution ruled, or the draw run with its reliance on the current
   bound stated.
