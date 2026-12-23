# Holdout usage log

`suites/holdout.json` — 15 queries of 50, disjoint from `suites/dev.json` by
construction, frozen 2026-09-22 at content hash
`7f1bff0babd0d0741f7b038b6bcbd4b729fbdeb4de08c46951c3f1a65b1c8f1a`.

**The holdout is not touched during tuning.** It exists so a retrieval number is
not contaminated by tuning the retriever to its own evaluation set. Every use is
recorded here with the date and the reason. An unlogged use is a bug in process,
not a shortcut.

This is the same structural fix project 2 made, and for the same reason project 1
needed one: project 1's segmentation validation set was used for checkpoint
selection, so it never gave a clean generalisation estimate. Splitting up front
and refusing to look is the only fix that works, because the alternative —
promising to be careful — is what failed before.

**The split is by query, never by pair.** Splitting pairs would put one query on
both sides and leak `dev` into `holdout`. See
[`labelling-protocol.md`](labelling-protocol.md) §6 steps 2 and 3.

## Rules

1. Milestones only. Never in a development loop, never "just to check".
2. Log **before** running, not after. The one exception on this page is the
   entry below, which records reads that happened before this file existed; it is
   marked as retroactive and no future entry may be.
3. Report the full-precision number produced. A holdout result is not negotiable
   after the fact — if it disappoints, that is the finding.
4. Every use burns a little of its value. Budget accordingly.
5. **What counts as a use.** *Added 2026-09-25 by MF's ruling (the vault's
   `decisions/portfolio.md`, 2026-09-25 entry ruling docket item 54).* A use of
   `holdout` is a read whose output, to a person, a file or a decision, carries
   holdout-row content or a holdout-specific figure. A read whose holdout rows are
   dropped before anything is exposed is not a use. Rules 1 to 4 apply to uses as
   defined here, and to nothing else.
   - **Integrity passes over the whole frozen set are not uses** while their output
     names no holdout row and states no holdout-only figure: the pin check in
     `label_overrides.load()`, the side-file bindings in `answering_passages.load()`,
     and the `verify` commands and dev tools that call them. A count that pools
     holdout rows with dev rows is not a holdout-specific figure.
   - **Output that names a holdout row is a use from that output on**: its id,
     grade, passage or document, or any figure computed over holdout rows alone.
   - **A person reading a holdout row is a use**, as the §7 reads recorded below
     were.

## Retroactive entry — §7's two agreement-check draws read 11 of these 15 queries

**This entry is written after the fact, and says so.** The 2026-09-14 ruling
(the vault's `decisions/portfolio.md`) established two things that together make
it necessary: §7's draw may reach `holdout` rows, and a check that reads one **is
a use** of `holdout` owing an entry here. The same ruling put §7's agreement
check *before* §6's freeze. So both draws ran on 2026-09-11 and 2026-09-21, when
no holdout set existed and no row could be known to be in one; membership was
fixed on 2026-09-22, and only then could the reads be attributed.

**Nothing here was avoidable, and nothing is being excused.** The ordering was
chosen deliberately and the reads were legitimate under it. What this entry does
is make the exposure visible, so that a later holdout number is read knowing
which of its queries had already been seen.

**11 of the 15 holdout queries were read** during one or both draws, covering
**18 of the 60 re-judged rows** — 10 of phase 1's 30 and 8 of phase 2's 30.

| Holdout query | Phase 1 draw (2026-09-11) | Phase 2 draw (2026-09-21) | Rows read |
|---|---|---|---|
| q003 | 1 | 0 | 1 |
| q018 | 1 | 0 | 1 |
| q019 | 1 | 2 | 3 |
| q021 | 1 | 0 | 1 |
| q022 | 2 | 2 | 4 |
| q024 | 1 | 1 | 2 |
| q032 | 0 | 1 | 1 |
| q037 | 0 | 1 | 1 |
| q044 | 1 | 0 | 1 |
| q047 | 2 | 0 | 2 |
| q049 | 0 | 1 | 1 |
| **Total** | **10** | **8** | **18** |

**The 4 holdout queries no draw reached: `q004`, `q007`, `q045`, `q050`.**

**What the reads were.** A §7 re-judge assigns a label to a pair whose original
label is withheld, and by the 2026-09-14 ruling it **cannot move the label of
record**. So no holdout label was changed by these reads, and
`labels/relevance-labels.jsonl` carries the original judgements for all 18 rows.
The exposure is that the queries and documents were seen again, not that the
relevance set moved.

**Why it is bounded.** The draws were blind — the re-labelling sheet withheld
the original label, answering passage and notes — and they were drawn by seed
before any retrieval system existed to tune. No retrieval configuration has been
run against any of these queries. The contamination §6 exists to prevent is
tuning to the evaluation set; nothing has been tuned yet.

**Provenance.** Phase 1: sheet `70837c2` (2026-08-28), re-judgements `943a9a2`
(2026-09-11), join `54b77e9` (2026-09-12). Phase 2: sheet `7bc1262`,
re-judgements `d11c7f4` (both 2026-09-21), join and figures `6874681`
(2026-09-22). Figures in
[`../labels/agreement-check-results.md`](../labels/agreement-check-results.md).

## Log

| date | reason | run record | result |
|---|---|---|---|
| 2026-09-11, 2026-09-21 | §7 agreement-check draws, **retroactively attributed** — see the section above | `943a9a2`, `d11c7f4` | 18 of 60 re-judged rows fell in `holdout`; no label of record moved |
| — | *(no tuning use as of 2026-09-22)* | — | — |
| 2026-12-23 | **Publication.** Making this repository public publishes the holdout files, which is a use under rule 5. Logged before the flip, under rule 2. The holdout pass has not been run | — | no holdout figure produced |
