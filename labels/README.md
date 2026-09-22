# `labels/` — what each file covers, and over how many rows

Every file here joins on `doc_id` or `query_id`, and **they do not all cover the
same population.** That difference is easy to miss and was missed on 2026-08-26,
when a source list said "all 6,835 documents" and `doc-lengths.csv` turned out to
hold 334. Row counts are stated here so the next reader does not rediscover it.

| File | Rows | Population | Written by |
|---|---|---|---|
| `labelling-sheet-bm25.csv` | 500 | phase-1 candidate **pairs**: 50 queries × depth 10 | `pool_candidates.py pool` |
| `phase1-labelled-pairs.jsonl` | 500 | the judged pairs above, as `--exclude` input for phase 2 | `labels_to_exclude.py write` |
| `doc-lengths.csv` | **334** | **phase-1 pooled documents only** — the distinct documents the 500 pairs draw on | `pool_document_stats.py` |
| `doc-token-counts.csv` | **6,835** | **the full corpus** — every document in `manifests/corpus-manifest.json` | tokenizer sweep, 2026-08-26 |

- *2026-08-27: `doc-lengths.csv` now holds **637** rows, not 334 — the union of
  both pools, being the 334 phase-1 pooled documents plus the 303 phase-2
  documents not already in it. The row above describes its phase-1-only
  population, correct at time of writing. It also no longer carries a
  `judgements` column; that count is per-pool rather than a fact about the
  document, and is derived at run time by `pool_document_stats.py`.*

- *2026-08-27: phase 2 added files this table never listed. Rows as they would
  read:*

  | File | Rows | Population | Written by |
  |---|---|---|---|
  | `labelling-sheet-dense.csv` | 500 | phase-2 candidate **pairs**: 50 queries × depth 10, newly-surfaced documents only (366 distinct) | `pool_candidates.py pool --system voyage-4-lite` |
  | `../suites/pool-dense.json` | 500 | the phase-2 pool those pairs are drawn from | `pool_candidates.py pool --system voyage-4-lite` |

  *`pool-dense.json` lives in `suites/`, not here, and its phase-1 counterpart
  `../suites/pool-bm25.json` (500 records, 334 distinct documents) is absent from
  this table for the same reason — this file is scoped to `labels/`. Both are
  named anyway, because the population question this table exists to answer is
  the one a reader asks about the pools too.*

- *2026-09-22: §6's freeze added `relevance-labels.jsonl`, which this table also
  does not list. Rows as it would read:*

  | File | Rows | Population | Written by |
  |---|---|---|---|
  | `relevance-labels.jsonl` | 1,000 | **every judged pair, both phases** — the union of the two labelling sheets, ids and labels only | `freeze_suites.py freeze` |

  *It is the only file here whose population is both pools combined, which is the
  point of it: it is the frozen relevance set §6 step 1 names. Label distribution
  `{0: 543, 1: 359, 2: 98}`. **Label-0 rows are carried explicitly** so that a pair
  judged irrelevant and a pair never judged do not read the same way. It carries
  no `answering_passage` and no `notes` — those stay in the sheets, and
  `docs/corpus-licence.md` records why that distinction matters. Rebuildable from
  the two sheets by `freeze_suites.py verify`, which also recomputes each suite's
  membership hash.*

  *This entry registers one file. **It does not close the nine agreement-check
  files this table still omits** — that gap is tracked separately and is untouched
  here.*

- *2026-09-22: **the ten `agreement-check-*` files are registered here, reversing this
  file's previous practice of not registering them.** The reasoning is in
  `decisions/portfolio.md`, 2026-09-22 — in short, the no-registration precedent was
  defensible for a handful of files that do not raise the differing-populations question,
  and stopped being defensible at ten. Rows as the table would read:*

  | File | Rows | Population | What it is |
  |---|---|---|---|
  | `agreement-check-seed.md` | — | prose | phase 1's draw provenance: seed `20260828`, fixed and recorded before the draw |
  | `agreement-check-sheet.csv` | 30 | phase-1 drawn **pairs**, 25 distinct queries | the blind re-labelling sheet — **0 of 30 label cells populated**, and never written to |
  | `agreement-check-phase1-rejudge.csv` | 30 | the same 30 pairs | phase 1's re-judgements, in **their own file**: 30 of 30 populated |
  | `agreement-check-phase1-join.csv` | 30 | the same 30 pairs | original against re-judged label, 4 columns, nothing derived |
  | `agreement-check-phase1-exposure.md` | — | prose | the §3a exposure recorded before phase 1's rows were judged |
  | `agreement-check-phase2-preconditions.md` | — | prose | phase 2's ten preconditions, recorded before its seed existed |
  | `agreement-check-phase2-seed.md` | — | prose | phase 2's draw provenance: seed `20260921`, its own commit before the draw |
  | `agreement-check-phase2-sheet.csv` | 30 | phase-2 drawn **pairs**, 20 distinct queries | the drawn sheet, blind when drawn and **since written into** — 30 of 30 populated, so its blind state is readable only from the object database at `7bc1262` |
  | `agreement-check-phase2-join.csv` | 30 | the same 30 pairs | original against re-judged label, 4 columns, nothing derived |
  | `agreement-check-results.md` | — | prose | all four §7 figures, two per phase, with the Provenance tables |

  *Two population cautions, which are the reason this table exists at all. **The two
  `-sheet` files are not the same kind of artefact** despite the matching name and row
  count: phase 1's is blind and stayed blind, phase 2's is blind only at its draw commit.
  And **the six prose files carry no row population** — the dash is not an unknown count,
  it is the absence of a joinable table, and joining on one is a category error rather
  than a narrowed denominator.*

  *Each `-join.csv` covers the same 30 pairs as the sheet of its own phase and **no pair
  is shared between the two phases**, so the two joins never need reconciling against each
  other. The distinct-query counts differ, 25 against 20, because the draws were
  independent.*

**The two document-level files are not interchangeable.** `doc-lengths.csv` exists
to make labelling protocol §3a's over-5,000-words threshold exact for the rows a
labeller actually sees, so its population is the pool. `doc-token-counts.csv`
exists to answer a corpus-wide question — which documents exceed the embedding
model's 32,000-token context window — so its population is the corpus. Joining
one where the other belongs silently narrows or widens the denominator.

**`words` appears in both and agrees**, since both derive it from the committed
manifest rather than recounting. `doc-token-counts.csv` adds `tokens`, counted
with the `voyage-4-lite` tokenizer client-side, and `over_32000_tokens`.
