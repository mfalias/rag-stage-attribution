# §7 agreement check — draw provenance

**Written before the draw, deliberately.** §7 requires the seed be *"fixed and
recorded before the draw"*, so this file is committed to disk as its own step and
the sample is generated afterwards. The ordering is the point; a seed recorded
after the fact records nothing.

## Seed

```
20260828
```

Date-derived, on the precedent of the phase-1 sheet's shuffle seed `20260812`.

## Method

`random.Random(20260828).shuffle(...)` over the eligible pool sorted by
`(query_id, doc_id)` — a **full permutation**, of which the first **30** rows are
the sample.

**Permuting the whole pool rather than sampling 30 of it is deliberate.** The
criterion is *≥30*, so the size is a floor and not a fixed number. Taking a prefix
of one permutation means raising it later — to 40, to 50 — keeps the original 30
unchanged and genuinely extends the sample, instead of drawing a second sample
that overlaps the first by accident. `random.sample` would not have that property.

## Eligible pool

**Phase 1 only — 500 pairs, less 4 excluded, = 496 eligible.**

**This is a fact of the current state, not a resolution of §7's open question.**
§7 does not say whether the draw pool is phase-1, phase-2 or both. That ambiguity
was raised 2026-08-27 and **remains open**. It does not bind today's draw for a
reason that has nothing to do with settling it: as of 2026-08-28 **phase 2 holds
zero labelled pairs**, and §7 draws from *judged* pairs, so no phase-2 pair is
eligible under any reading of the question. Whoever next draws — after phase-2
labelling completes and its own seven-day washout runs — meets the question
unavoidably and must answer it then. **Nothing here should be cited as precedent
for phase-1-only.**

## Exclusions, applied by hand

`docs/label-corrections.md` marks four rows ineligible: their original label was
necessarily visible when they were corrected, so a blind re-judge would measure
recall of the correction rather than independent agreement.

- q001 / `2024-00461`
- q001 / `2024-06222`
- q001 / `2024-00761`
- q003 / `2024-00461`

**§7 has no exclusion mechanism in code and the correction log says so.** These
four were removed by matching `(query_id, doc_id)`, and the removal is asserted —
the draw script fails if the eligible count is not exactly 496, and fails if any
excluded pair survives into the permutation.

## Washout

§7: *"at least 7 days after the original judgement."* No per-pair judgement
timestamps exist; commit dates bound each judgement from above. Phase-1 labels
landed between 2026-08-14 and **2026-08-21 14:46:01** (`e48fd56`, q044–q050), so
**2026-08-21 14:46:01 is the latest possible judgement time in the pool**. The
draw was run after **2026-08-28 14:46:01**, which clears seven days on the strict
elapsed-time reading as well as the calendar one, for every pair in the pool.

## Blindness

The generated sheet carries an empty `label` column and no original label
anywhere. **The drawn sample's label distribution is deliberately not recorded in
this file** — publishing it before re-labelling would anchor the re-judge on the
aggregate, which is the same failure §7's blind rule exists to prevent. It is
recoverable from the committed phase-1 sheet at scoring time.
