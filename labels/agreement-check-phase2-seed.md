# §7 phase-2 agreement check — draw provenance

**Written before the draw, deliberately, and committed as its own commit.** Precondition 5 of
[`agreement-check-phase2-preconditions.md`](agreement-check-phase2-preconditions.md) requires the
seed record to land in its own commit **before** the draw commit, so that the ordering holds by two
commit timestamps rather than by this file's account of itself. Nothing has been drawn when this
file is written.

## Seed

```
20260921
```

**Date-derived, 2026-09-21, on the phase-1 precedent.** `agreement-check-seed.md` records its own
`20260828` as *"Date-derived, on the precedent of the phase-1 sheet's shuffle seed `20260812`"*, and
this continues that pattern rather than inventing one. **The preconditions file specifies no
derivation method** — it fixes only when the seed may be set and where it must go — so the pattern is
taken from the phase-1 record and named here rather than left implicit.

**Not `20260828`.** That seed is barred from reuse by the preconditions file, which quotes the
vault's ruling: *"It does not reuse seed `20260828`: the same seed over a different pool produces a
different sample, and reusing it would imply a continuity that does not exist."*

**The timing bound is cleared.** Precondition 1 bars fixing the seed before **2026-09-18 10:04:32
+0800**; this file is written on 2026-09-21, three days after.

## Method

`random.Random(20260921).shuffle(...)` over the phase-2 eligible pool sorted by
`(query_id, doc_id)` — a **full permutation**, of which the first **30** rows are the sample. The
same method as phase 1, over a different pool: 493 eligible of 500 judged, the seven q001 exclusions
carried by `EXCLUDED_BY_PHASE["phase2"]`.

## What this file does not do

**It does not clear the draw.** Preconditions 1 and 5 are what it answers. **Precondition 2 —
docket item 38 closed — is outstanding at the time of writing**, and this record neither meets it nor
waives it.
