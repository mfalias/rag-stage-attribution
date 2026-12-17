# Retrieval evaluation — specification (Now #2)

**Status: draft for MF's sign-off, written 2026-09-23. Nothing here is built.** The calls
it rests on were ruled by MF on 2026-09-23: the two recall thresholds and the
machine-readable override file. Everything else was proposed the same day and is recorded
here for sign-off.

*2026-09-23, later: **the status line above no longer holds on either count.** The spec was
approved by MF as drafted, with the §5 power note added, and committed at `f3471ac`. And
part of it is built: §2's override file and §2.1's reader, `scripts/label_overrides.py`,
exist and pass their `verify` (`b37fe13`). `scripts/answering_passages.py`, the
attribution-side reader specified in [`attribution-spec.md`](attribution-spec.md) §5.1,
exists and passes its `verify` too (`f516343`), and reads labels through the same `load()`.
The scorer, the run record and the $0.00 enforcement (§3 to §7) are not built.*

This spec says what Now #2 measures, which labels it reads and how, and what counts as a
reproducible number. It is written before the scorer exists, so the scorer is built against
it and not the other way round.

## 1. What is scored

Two retrievers, both already implemented in `scripts/pool_candidates.py` and both used to
build the labelling pools:

- **Baseline: BM25**, via `score_corpus()` unchanged — Okapi with `BM25_K1 = 1.2`,
  `BM25_B = 0.75`, no stoplist, ties broken by ascending document id. The scorer imports
  the function; it does not re-implement it. A second implementation would be a second
  claim about what BM25 means here.
- **Comparison: dense**, via `score_corpus_dense()` unchanged — `voyage-4-lite`, chunked,
  max over a document's chunks, the same tie-break. Query and document vectors are read from
  the pinned store named in `manifests/embedding-manifest.json`, never re-embedded.

**The baseline is scored and committed before any comparison is.** Hybrid and reranking
work is out of scope until both runs exist.

**Both systems are expected to be fully judged at k ≤ 10.** Each built a depth-10 pool,
and the phase-2 pool skipped only pairs phase 1 had already judged, so every document either
system ranks in its top 10 should carry a label. **That is expected from how the pools were
built, not yet checked against a scoring run**, and §4's judged@k is where the first run
checks it. It is a property of these two systems, not of the label set: any new system will
surface unjudged documents, which is why judged@k is reported beside every figure.

**Every recall figure is bounded by the pool**, per `labelling-protocol.md` §4. A relevant
document neither system surfaced can never be counted.

## 2. Labels: the frozen file plus the post-freeze overrides

Labels are read from `labels/relevance-labels.jsonl` **with the post-freeze corrections
applied on top**, as `labelling-protocol.md` §6 *Reading the frozen labels* requires. The
frozen file is never rewritten.

**The override source is a new file, `labels/label-corrections-post-freeze.jsonl`.** It
holds **only corrections made after the freeze at `d9d3429`**, one JSON object per line:

```
{"query_id": "q042", "doc_id": "2024-05400", "sheet": "labelling-sheet-dense.csv", "frozen_label": 2, "corrected_label": 1}
```

Today that is three entries, the q042 rows corrected 2 → 1 on doubt A. The other eleven
entries in `docs/label-corrections.md` predate the freeze, and the frozen file already
carries their corrected grades (checked 2026-09-23 against every entry). Applying them again
would do nothing when it matches and would be wrong if it ever did not, so they are excluded.

**Why a separate file and not a parser over the prose log.** The log is prose, and the date
cannot tell the two kinds apart: the q042 corrections were logged on 2026-09-22, the same
day as the freeze, but after it. Commit ancestry can tell them apart, and §2.1 uses it.

### 2.1 Keeping the two in step

One reader, `scripts/label_overrides.py`, with `load()` used by the Now #2 scorer and the
Now #3 attribution, and a `verify` that fails unless all of these hold:

1. **The frozen file passes its pin** (`freeze_suites.py`'s `LABELS_SHA256`) before
   anything reads it.
2. **Each override's `frozen_label` equals the frozen file's label** for that pair, so an
   override cannot describe a starting grade the file never had.
3. **Each override matches a bullet in `docs/label-corrections.md`**: same pair, same
   sheet, same `a → b`.
4. **The overrides are exactly the correction bullets added to the log after the freeze.**
   Read from the object database: net correction bullets added in `d9d3429..HEAD` to
   `docs/label-corrections.md`, parsed by the log's own bullet pattern. A post-freeze
   correction written in the prose but not in the JSONL fails, and so does the reverse.
5. **No pair appears twice.**

The file and `verify` are built after this spec is approved, committed before `verify`
first runs, and checked the way the labels pin was on 2026-09-23: fire tests in a throwaway
clone for each failure above.

## 3. Queries

**`dev` only** (`suites/dev.json`, 35 queries). **`holdout` is not scored during
development.** The scorer refuses any holdout query unless it is run with `--holdout` and
the run's id already appears in a committed entry in `docs/holdout-log.md`. The log entry
comes first and the run second, on project 2's pattern.

## 4. Metrics

**k = 10 is primary** (the pool depth, where both systems are expected to be fully
judged). **k = 5 is secondary.**

**Recall@k, two thresholds, both reported** (MF, 2026-09-23):

| | Relevant means | Dev queries scored | Left out |
|---|---|---|---|
| **Primary** | grade 2 | **19** | 16 |
| **Secondary** | grade ≥ 1 | **34** | 1 (q002) |

Counts are with the three overrides applied, computed 2026-09-23. **A query with no
qualifying document under a threshold is left out of that threshold's mean and counted, not
scored as zero.** The run record names the excluded ids. Recall@k for a scored query is
|top-k ∩ relevant| / |relevant|, and the reported figure is the mean over scored queries.

**nDCG@k.** Gain is the label itself (0, 1, 2), discount `1 / log2(rank + 1)`, and the
ideal ranking is the query's own judged labels sorted descending. Reported over both query
sets above, so each threshold has an nDCG beside its recall.

**judged@k, beside every figure:** the share of each system's top k that carries a label,
reported as the mean and the minimum over scored queries. For BM25 and dense at k ≤ 10 it
should read 1.0, and the run checks that rather than assuming it.

**Per-query values are in the run record**, not only the means. At 19 queries the per-query
table carries more information than any average.

## 5. The paired comparison

**McNemar's exact test on per-query hit@k**, where hit means at least one relevant document
in the top k. The primary test is **hit@10, grade 2, on the 19 dev queries**. The same test
at k = 5 and at grade ≥ 1 is reported as secondary and labelled that way.

Reported for each: **b** (BM25 hits, dense misses), **c** (the reverse), the two-sided exact
binomial p over the b + c discordant queries, and **the ids in b and c by name**. Concordant
queries are counted and not listed.

**The power is stated in advance, so a null result is not read as equivalence.** With the
exact test, no split of five or fewer discordant queries reaches p < 0.05. The smallest
significant result is six discordant queries all in one direction (p = 0.031). At 19
queries, "no significant difference" is the expected outcome for any modest effect, and the
named moved queries are the finding worth reading.

The grade-2 primary comparison (19 queries; a significant result needs six or more
discordant queries, all in one direction) is likely underpowered to detect anything but a
large effect, so a non-significant primary result is not evidence that the systems perform
the same. The grade-≥1 secondary comparison covers more queries (34), **but McNemar's power
comes from the discordant count b + c, not the query count**. Both systems built the pools
the grade-≥1 labels came from, so both may hit on most queries at k = 10, leaving few
discordant pairs. The run reports b + c for both. **If the two disagree, the one with more
discordant queries is the better-powered result**, and the report says which it was. This
applies to the McNemar comparison only; which threshold is primary for recall and nDCG is
unchanged.

## 6. $0.00, enforced

**Retrieval evaluation makes no model calls, and the run proves it.**

1. **A network guard installed before anything else is imported.** Any socket connection
   raises, so a call fails loudly instead of quietly costing money.
2. **No provider key is reachable.** The scorer refuses to start if `VOYAGE_API_KEY`,
   `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` is set in the environment **or present in
   `.env`**. The environment alone is not enough, because `scripts/embeddings.py` falls back
   to `.env` when the variable is unset.
3. **Spend is recorded, not asserted.** The run record carries a call count and
   `spend_usd`. Zero calls gives `0.00`, and a non-zero count fails the run.

*2026-12-17, MF's ruling of 2026-12-17: the key list gains `ANTHROPIC_AUTH_TOKEN`.* `PROVIDER_KEYS` in `scripts/score_retrieval.py`, and its pinned copies in `scripts/endpoint_guard.py` and `scripts/build_windows.py`, name `VOYAGE_API_KEY`, `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` and `OPENAI_API_KEY` from `1823309`: the Anthropic SDK also authenticates with `ANTHROPIC_AUTH_TOKEN`, so a run that could reach it is not keyless. Item 2 above is not edited.

## 7. Run record and reproduction

Each run writes `runs/<run_id>/run.json`, committed:

- the code commit, the frozen-labels sha256 and the override file's sha256;
- the suite name and its `content_hash`;
- the system and its parameters (BM25 constants; the embedding manifest's model and matrix
  hashes);
- the per-query top-k ranking, document ids and scores;
- call count and `spend_usd`;
- the metrics, per query and aggregated.

**Metrics regenerate from the committed record.** A `recompute` subcommand re-derives every
metric from the rankings and the labels and must reproduce the committed figures exactly.
It needs no corpus. **Re-ranking from scratch does need the corpus**, which is gitignored and
fetched by `scripts/fetch_corpus.py`. That split is stated so the README does not promise
more than a clean checkout gives.

*2026-10-07: the run record now names every file the run read, in a `reads` field that maps a label to a repo-relative path (MF's rulings of 2026-10-07). Every run carries `queries_file`, `corpus_manifest`, `relevance_labels`, `label_overrides` and `suite_file`. A bm25 run adds `corpus_texts`, and a dense run adds `embedding_manifest` and `embedding_matrices`, a sorted list of the matrix paths the manifest names. `env_file` appears when `.env` exists, and `holdout_log` on a holdout run. On a dev run, a document labelled for some query outside the suite and for none inside it is replaced in `rankings` by the placeholder `[redacted: holdout-only]`, at the same position and with its score, so the record holds no holdout-only document id. Metrics are computed before the redaction, and `recompute` reproduces them from the redacted record. A redacted record cannot feed window selection (`passage_windows.py select`); selection and generation work only from records written before this change.*

## 8. What this spec does not cover

- **The index-rebuild criterion** (a rebuild producing a byte-identical manifest). It rests
  on `fetch_corpus.py` and `embed_corpus.py`, which already exist, and is checked separately.
- **Hybrid, reranking or any retriever beyond these two.** Each would come with its own
  comparison against the baseline, and its judged@k would fall below 1.0.
- **Confidence intervals on the means.** Not computed in v1. The paired test and the named
  queries are the uncertainty statement, per `labelling-protocol.md` §9.
- **Now #3.** Attribution reads the same labels through the same `load()`, and is specified
  separately.

*2026-12-17 (ruled by MF): known limitation of the manifest and tokenizer loaders.* `load_manifest` in `scripts/pool_candidates.py` and `scripts/pool_document_stats.py` raises an unreadable, undecodable or malformed corpus manifest as the underlying Python exception, not a fixed refusal. The window build's count and prep stages and dense `select` wrap it; other commands, among them `score_retrieval`'s `rank`, `passage_windows`' BM25 `select` and `verify`, and `pool_candidates`' `pool` and `verify`, show a traceback naming the manifest path. `tests/test_load_manifest.py` pins the current exceptions. `embeddings.LocalVoyageTokenizer` refuses an absent, unreadable, non-UTF-8 or unparsable tokenizer file with fixed messages, but any other read error, or a missing `tokenizers` package, is raised as is. The text above is not edited.
