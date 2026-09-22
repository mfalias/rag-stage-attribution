# §7 agreement check — results

**Four figures: two for phase 1 and two for phase 2.** §7 says the criterion "requires
the rate be *computed and committed*, not that it clear a bar." This file is where both
phases' figures land, per the vault's `decisions/portfolio.md`, 2026-09-12 entry. **§7
requires all four and bars averaging across the phases**, because the two phases were
judged under different rule sets.

*(Corrected 2026-09-22: this line read "Two figures, phase 1. Phase 2's two do not exist
yet" from `170df84` until phase 2 was joined and scored today. It was a current-state
claim in a standing file, so it is corrected rather than annotated, on this repo's
2026-09-14 `CLAUDE.md` precedent.)*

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

## Phase 2

Thirty pairs, drawn 2026-09-21 at seed `20260921` and re-judged the same day. The draw was
held until the vault's `decisions/portfolio.md`, 2026-09-11 entry allowed it — *"not
earlier than 2026-09-18 10:04:32 +0800"* — and drew from the 493-row eligible pool that
entry leaves after seven q001 rows were excluded.

| Figure | Value |
|---|---|
| exact three-way agreement | **23/30 = 0.7667** |
| agreement after collapsing {1,2} → relevant | **26/30 = 0.8667** |

Both figures are **intra-rater** and both are **phase 2**, on the same 2026-09-11 ruling
that labels phase 1's and bars averaging the two.

**Do not read phase 2's exact figure against phase 1's collapsed one.** Both print as
`23/30 = 0.7667` and they are different quantities over different draws — phase 1's is 23
pairs agreeing after {1,2} were collapsed, phase 2's is 23 pairs agreeing on the exact
grade. The coincidence is in the numerals, not in what they measure.

**The gap here is 3 pairs, against phase 1's 5.** §7 reads the gap as separating
disagreement about relevance from disagreement about degree. Decomposed from the two join
artefacts: phase 2's **7** exact disagreements are **4** that cross the relevant / not-relevant
boundary and **3** that are degree-only; phase 1's **12** are **7** and **5**. **The smaller gap
here follows from there being fewer disagreements at all, not from a different mix** — the
boundary-crossing share is **4/7 = 0.571** against **7/12 = 0.583**. Neither figure says
either phase was the better-judged one.

*Phase 2's chain, ~~stated here because the Provenance table below covers phase 1 only~~
now also tabulated below:* seed fixed at `b0fc52f` before any draw, draw at `7bc1262`,
re-judgement at `d11c7f4`, and the join at `6874681`, sha256
`b8da18b0358afe2e07d6aeb9bc431c34cd90dd4d02ea60772f2da921669c4831`.

*(Corrected 2026-09-22: the struck clause was the reason this chain was stated in prose
here rather than in the table, and it stopped being true when phase 2's rows were added to
Provenance later the same day. The chain itself is unchanged and is left in place — it
reads in the flow of the argument above it, which the table does not. The join commit,
left unnamed when this was written because it did not yet exist, is `6874681`.)*

**One property phase 1 has and phase 2 does not: the scoring script was not committed
before it ran.** Phase 1's Provenance section below says of `c40f1c1` that *"the script was
committed before it ran, so it cannot have been shaped around what it produced."* Phase 2's
changes to `scripts/score_agreement.py` — the Shape A split and the object-database
blindness read — were written and **run** before being committed, in one session, so that
guarantee is **not available for phase 2 and is not claimed here**. It was not manufactured
after the fact either: deleting the join, committing the script and re-running would have
produced a byte-identical artefact and a commit graph implying an ordering that did not
happen. What does hold is weaker and checkable: the join is deterministic from its inputs,
and the inputs are pinned — the source sheet unmoved since `7bc1262`, and the blind state
read from that commit.

### The blindness check phase 2 needed and phase 1 did not

Phase 1 kept three files: a blind sheet never written to, a re-judge file of its own, and
the source sheet. Phase 2 kept two — **its re-judgements were written back into the drawn
sheet**, which §7 permits on the narrow reading ruled 2026-09-22: the rule bars writing to
`labels/labelling-sheet-*.csv`, and that sheet is not one.

The consequence is that **phase 2's blind state is on disk nowhere**. The drawn sheet
carries thirty labels today, so the working tree cannot answer whether it was blind when
it was drawn. `scripts/score_agreement.py` reads that state from the object database
instead, at `7bc1262`, and checks the same thing phase 1's guard checks: **0 populated
label cells of 30 at the draw commit**. Phase 1's path through that guard is unchanged and
still reads the working tree.

## Provenance

Each link was fixed before the next was derived from it.

### Phase 1

| Step | Commit | What it fixed |
|---|---|---|
| the draw | `70837c2` | seed `20260828`, 30 pairs from a 496-pair pool |
| the re-judgements | `14cd3f4` | thirty rows judged, committed before any join |
| the scoring script | `c40f1c1` | written and committed before it was run |
| the join | `54b77e9` | `agreement-check-phase1-join.csv`, sha256 `d9e82cc3be1a2d8ec3b5e7206e5cacb1d06c9059f66a5f3646660deb9750eb62` |

### Phase 2

*Added 2026-09-22. Every hash below was read from `git log` and each artefact's sha256
recomputed from the committed blob, not carried over from the prose above.*

| Step | Commit | What it fixed |
|---|---|---|
| the draw | `7bc1262` | 30 pairs from the 493-row eligible pool, at seed `20260921` fixed beforehand in its own commit `b0fc52f` |
| the re-judgements | `d11c7f4` | thirty rows judged, **written back into the drawn sheet** rather than a file of their own |
| the scoring script | `6874681` | **run before it was committed** — the ordering phase 1 has is absent here |
| the join | `6874681` | `agreement-check-phase2-join.csv`, sha256 `b8da18b0358afe2e07d6aeb9bc431c34cd90dd4d02ea60772f2da921669c4831` |

**Two rows differ in kind from phase 1's, not merely in value.** The re-judgements went
into `labels/agreement-check-phase2-sheet.csv` itself, so no separate blind artefact
survives and the blind state is read from the object database at `7bc1262` instead — the
section above sets out why that is permitted and what replaces it. And the script and the
join share one commit, because the script was edited and run before being committed; the
two rows name the same hash for that reason and not by transcription error. Both are
recorded here rather than smoothed, on the same reasoning as the disclosure above.

**The seed is the one place phase 2's chain is stronger.** Phase 1 fixed its seed inside
the draw commit `70837c2`; phase 2 committed `b0fc52f` first, so the ordering holds by two
commit timestamps rather than by the seed file's account of itself, which is what the
vault's `decisions/portfolio.md` 2026-09-14 entry requires. Each phase-2 link is an
ancestor of the next, checked rather than asserted.

**The figures are fixed by the commit that adds this file, and this file cannot name it.**
That commit does not exist while the file is being written, and making it is the act that
would have to be named. The name is in that commit's message instead, so the chain closes
in the log rather than in the text.

**The rest of the ordering is checkable from the commit graph, not from this file saying
so.** Each commit above is an ancestor of the next. The re-judgements landed before the
join existed, so they cannot have been made with the originals in view; the script was
committed before it ran, so it cannot have been shaped around what it produced.

*(Scoped 2026-09-22: the final clause is **phase 1's property only**. It was written when
this section tabulated phase 1 alone and was true of what it described; phase 2's table now
sits above it, and phase 2's script was run before it was committed. The clause is scoped
rather than struck because it remains correct of `c40f1c1`. The ancestry sentence and the
re-judgement clause hold for both phases.)*

The join artefact carries one row per pair with both labels and nothing derived, so any
figure here can be checked against it without re-reading the labelling sheets.
