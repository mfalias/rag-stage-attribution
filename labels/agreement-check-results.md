# §7 agreement check — results

**Two figures, phase 1. Phase 2's two do not exist yet.** §7 says the criterion
"requires the rate be *computed and committed*, not that it clear a bar." This file is
where both phases' figures land, per the vault's `decisions/portfolio.md`, 2026-09-12
entry.

## Phase 1

Thirty pairs, drawn 2026-08-28 and re-judged 2026-09-11.

| Figure | Value |
|---|---|
| exact three-way agreement | **18/30 = 0.6000** |
| agreement after collapsing {1,2} → relevant | **23/30 = 0.7667** |

Both figures are **intra-rater** and both are **phase 1**. §7: *"**Intra-rater**, and
labelled as such wherever the figure appears."* The vault's 2026-09-11 ruling adds the
phase label for the same reason, and bars averaging the two phases.

### What these figures do not measure

They measure consistency, not correctness. §9 says it directly: *"**The agreement figure
is intra-rater**, so it measures consistency, not validity. A consistently wrong labeller
scores well on it."*

There is one labeller. §2: *"**Labelling is single-rater.** MF is the only labeller."* The
reason that matters is on the record — *"the same distinction that
`text-to-sql-eval-harness` recorded when its 90.0% convergence figure turned out to
measure one person against themselves."* These numbers say the same person agreed with
himself on 18 of 30 rows exactly and 23 of 30 after the collapse. They do not say the
labels are right.

### The narrowing that was written before the re-judging

§3b's open question 4 carries a narrowing added at `9c1a28f` on 2026-09-11, before any of
the thirty rows was judged. It was written first so it would constrain how these two
numbers are read, and it says the two are not affected equally:

> The exact three-way figure absorbs the whole of the effect, every upward move counting
> as disagreement, so its meaning is narrowed the further of the two.

> The {1,2} → relevant figure is blind to a 1 → 2 move

So the gap between 0.6000 and 0.7667 is not purely what §7 reads a gap as meaning. Part of
it is the protocol change between the first judgement and the second. A reader comparing
the two figures should not treat the narrowing as cancelling out between them.

## Phase 2 — ~~not yet drawn~~ drawn and re-judged, not yet scored

**There are two figures here today, not four.** The phase-2 draw ~~has not run and cannot
run yet~~ ran at `7bc1262` and its thirty rows were re-judged at `d11c7f4`, both on
2026-09-21; **neither figure is computed**, because no join and no scoring run have
happened. The vault's `decisions/portfolio.md`, 2026-09-11 entry fixed the draw as *"not
earlier than 2026-09-18 10:04:32 +0800"*, a bound that had cleared three days before it
ran, and the same entry *"leaves the phase-2 eligible pool at **493 of 500**"* after seven
q001 rows were excluded.

*(Corrected 2026-09-22: the heading and the "cannot run yet" sentence were true when
written at `170df84` on 2026-09-12 and were falsified by `7bc1262` and `d11c7f4` on
2026-09-21. Both are current-state claims in a standing file, so they are corrected rather
than annotated, on this repo's own 2026-09-14 precedent in `CLAUDE.md`. The 2026-09-11
timing bound is put in the past tense rather than cut — it is why the draw could not have
run earlier, which is still true. This file's opening sentence is unchanged: phase 2's two
figures still do not exist.)*

This is stated rather than left as an empty heading. A missing figure and a figure nobody
has got round to writing look the same in a file with a placeholder in it.

## Provenance

Each link was fixed before the next was derived from it.

| Step | Commit | What it fixed |
|---|---|---|
| the draw | `70837c2` | seed `20260828`, 30 pairs from a 496-pair pool |
| the re-judgements | `14cd3f4` | thirty rows judged, committed before any join |
| the scoring script | `c40f1c1` | written and committed before it was run |
| the join | `54b77e9` | `agreement-check-phase1-join.csv`, sha256 `d9e82cc3be1a2d8ec3b5e7206e5cacb1d06c9059f66a5f3646660deb9750eb62` |

**The figures are fixed by the commit that adds this file, and this file cannot name it.**
That commit does not exist while the file is being written, and making it is the act that
would have to be named. The name is in that commit's message instead, so the chain closes
in the log rather than in the text.

**The rest of the ordering is checkable from the commit graph, not from this file saying
so.** Each commit above is an ancestor of the next. The re-judgements landed before the
join existed, so they cannot have been made with the originals in view; the script was
committed before it ran, so it cannot have been shaped around what it produced.

The join artefact carries one row per pair with both labels and nothing derived, so any
figure here can be checked against it without re-reading the labelling sheets.
