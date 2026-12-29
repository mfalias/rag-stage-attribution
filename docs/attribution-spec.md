# Stage attribution — specification (Now #3)

**Status: approved by MF as drafted, 2026-09-23, with two rulings folded in (§5.1 and §6).
Nothing here is built except the §5.1 side file.** MF ruled on 2026-09-23 that correctness
is hand-judged under a written rubric; the generator sees passage windows, not whole
documents; each system selects windows with its own scorer; the generator is Sonnet 5; a
USD ceiling is set now and enforced; and the 25-failure criterion is resized as §6 states.
The endpoint and request-logging criteria are out of scope for this spec.

*2026-09-23, later: **"Nothing here is built except the §5.1 side file" no longer holds.**
Both §5.1 side files now exist, `labels/answering-passage-segments.jsonl` and
`labels/answering-passage-corrections.jsonl`, and one reader,
`scripts/answering_passages.py`, covers them both and passes its `verify` (`f516343`).
Labels are read through `scripts/label_overrides.py`, which passes its `verify`
(`b37fe13`). The windows, window selection, generator, judging sheets, the one-stage rule
and the cost enforcement are not built.*

*2026-09-25 — **correction: "are not built" no longer holds for any of the six.** The
windows and window selection are built in `scripts/passage_windows.py` at `c84c5d2`; the
generator and the cost enforcement in `scripts/generate.py` at `f3c32bf`, with the system
prompt and context template frozen at `4c7a17f`; the judging sheets in
`scripts/judging_sheets.py` at `f9295e4`; and the one-stage rule in `scripts/attribute.py`
at `5d166f6`. Dense window selection needs the window store, which is not built. No live
generation call, judging pass or attribution run has been made. The line above is not
reworded; it was correct when written.*

*2026-11-25 (ruled by MF): two sentences of the 2026-09-25 correction above no longer hold.
"Dense window selection needs the window store, which is not built." The window store was
built under run id `2026-11-17-windows-build` (record
`docs/windows/2026-11-17-windows-build/build.json`), and dense window selection ran as
`2026-11-19-dense-dev-selections` (`fba3226`). "No live generation call, judging pass or
attribution run has been made." Live generation calls have been made, in the BM25 dev runs of
2026-09-30 and the dense dev runs of 2026-11-25 (`7c83fc3`), and an attribution run exists at
`runs/2026-10-01-attribution-dev/`. The text above is not edited.*

*2026-12-01 (ruled by MF): the dense dev attribution run was made under run id
`2026-12-01-attribution-dense-dev`, committed at `bfdcd3a`. Its inputs were the dense generation
runs `2026-11-25-gen-dense-k5-dev` and `2026-11-25-gen-dense-k10-dev` (`7c83fc3`), the dense
selection record from `2026-11-19-dense-dev-selections` (`fba3226`), the seed file
`judging/seed-dense-dev.json` (`cb48f52`) and the judged pass-1 sheet (`9b83450`). The code was
`scripts/attribute.py` at `7423522`, not the `5d166f6` named above. It made zero model calls and
zero network attempts, with zero spend. The pass-2 sheet is not an input to the run. Its outputs
were not sealed: dense pass 2 was judged and committed at `9cf3141` before the run, per MF's
ruling of 2026-12-01. The text above is not edited.*

*2026-12-01 (ruled by MF): the §6 hand-check is built as one script, `scripts/hand_check.py`,
with three subcommands, `draw`, `sheet` and `compare`, tested in `tests/test_hand_check.py`
(tests at `6b04ddc`, script at `5d306e1`). The draw takes one pool across the four
configurations of the dev pass, BM25 and dense at k = 5 and k = 10, from the attribution runs
`2026-10-01-attribution-dev` and `2026-12-01-attribution-dense-dev`. Only pairs whose computed
outcome is `generation_failure` or `retrieval_miss` are drawn; residual and not-attributed
pairs are excluded, and truncated pairs stay in the pool. Each of the two strata gets a floor
of 5 where that many exist, and the rest of the 25 are allotted by the largest-remainder rule.
If fewer than 25 pairs exist, every one is checked as a census. The seed is the YYYYMMDD of
the day its own commit is made, in `judging/seed-hand-check-dev.json`, committed before the
draw. The draw writes `judging/hand-check/draw-dev.json`, the blind sheet is
`judging/hand-check/sheet-dev.csv` with its reads named in
`judging/hand-check/sheet-dev-reads.json`, and the check file is
`judging/hand-check/check-dev.json`. The sheet shows row ids, never query ids. Each answering
passage carries its document id. Passages excluded from scoring by the 2026-09-24 ruling are
left off the sheet, as in the rule. The checker sees the query, the context shown and the
answering passages only, not the answer, the pass-1 judgement, the system or the computed
stage; k shows through the context size. Each subcommand refuses while a provider key is
reachable and while the script is uncommitted.
The text above is not edited.*

It reads labels the way Now #2 does, through `scripts/label_overrides.py`'s `load()`
([`retrieval-eval-spec.md`](retrieval-eval-spec.md) §2), so the frozen file and the
post-freeze overrides are composed in one place for both.

## 1. Configurations

**Four:** {BM25, dense} × {k = 5, k = 10}. The systems are the two Now #2 scores, through
the same ranking functions. The k = 5 context is the first five windows of the k = 10 one,
so the two k values for a system are not independent; §6 accounts for that.

## 2. What the generator is shown: passage windows

Some documents are far too long to show whole (manifest maximum **648,112 words**). The
generator is shown **one window per retrieved document**, in the document's rank order.

**Windows.** Each document is cut into windows of **750 words** (about 1,000 tokens at the
corpus's 1.33 tokens per word), **stride 500**. A window is the slice of the original text
between word boundaries, so its whitespace and punctuation are the document's own. A
document of 750 words or fewer is one window.

**Why a 250-word overlap, not the 10% the embedding chunks use.** The recorded answering
passages run to **201 words** at the longest (median 56, p90 129, measured 2026-09-23 over
the 91 that match verbatim). With a 250-word overlap, every passage up to 250 words lies
wholly inside at least one window, so a passage is never split by where a boundary fell.
At 10% overlap (75 words), 28 of the 91 could be.

**Selection, by each system's own scorer** (MF, 2026-09-23):

- **BM25:** the same `BM25_K1` and `BM25_B`, and the document-level IDF `score_corpus()`
  computes, with length normalised over windows (average window length across the corpus).
- **Dense:** cosine between the pinned query vector and a **window embedding**, from a new
  window-level store built with `voyage-4-lite` and pinned by hash on the pattern of
  `manifests/embedding-manifest.json`. The query vectors are the existing pinned ones, from
  the same model.

Ties go to the earliest window. The window a system picks is part of its retrieval, and it
is recorded in the run.

**Context template.** Each window is prefixed with its document id, and the windows are
joined in rank order under a fixed, committed template. The template's hash is recorded in
every run.

*2026-10-28 (ruled by MF): the window store covers the whole corpus: every window of every document in the corpus manifest, cut as above. The build reads no query file and names no holdout query. Generation stays limited to dev queries until a holdout-log entry names the pass (§8); window selection reads only the pre-fix dev run records. The store is 1024-dimensional (embedding_dimension 1024 in `manifests/embedding-manifest.json`). Its manifest lives in `data/windows/`, which is not tracked, and the pin named in §2's Dense bullet is that manifest's sha256, recorded in the tracked build record under `docs/windows/<date>-windows-dev/`. The window builder applies `embed_corpus.py`'s guard to its own paths (ruled by MF, 2026-10-29): the out-dir refusal of `daily/2026-10-19.md`'s "Out-dir pair, ruled and built" (test commit 83ad0a7, logic commit 7869139), and the overwrite refusal in item 10 of `decisions/portfolio.md`'s 2026-10-05 stage 2 design entry ("refuses to write over an existing manifest path"), where, by that entry's 2026-10-05 annotation ruling (8), a refusal "writes no record". The text above is not edited.*

*2026-11-19 (ruled by MF): the 2026-10-28 note above gives the build record's directory as `docs/windows/<date>-windows-dev/`. The tracked records under `docs/windows/` are named by run id: `docs/windows/2026-11-12-windows-prep/` (count.json and prep.json), `docs/windows/2026-11-17-windows-build/` (build.json) and `docs/windows/2026-11-03-holdout-positions/` (count.json, the holdout positions count, not a window-store record), so no tracked directory carries the name `windows-dev`. The window store's build record is therefore `docs/windows/<build-run-id>/build.json`, and the pin is the store manifest's sha256 recorded in that build record, as the note above says. Selection records are not under `docs/windows/`: the BM25 one is at `runs/2026-09-29-bm25-dev-selections/selections.json` and the dense one at `runs/2026-11-19-dense-dev-selections/selections.json`. The text above is not edited.*

## 3. The generator

- **`claude-sonnet-5`** (MF, 2026-09-23). One call per (query, configuration).
- **A fixed, committed system prompt**: answer from the passages provided, cite document
  ids, and say so when the passages do not contain the answer. Its hash is in the run
  record. **No prompt tuning in v1.** The prompt is frozen before the first live call.
  This project measures attribution, not generation quality, and tuning a prompt against
  judged answers would need a tuning split this label set cannot spare.
- **Thinking disabled** (`{type: "disabled"}`, which Sonnet 5 accepts), so billed output is
  the answer. **`max_tokens` 1,024.**
- **Outputs are not reproducible call to call.** Sonnet 5 accepts no sampling parameters,
  so there is no `temperature = 0`. Every response is stored in the run record and in a
  replay cache keyed on (model id, full request hash), project 2's lever. Attribution
  reads the stored answers, never a fresh call.

## 4. What counts as a failure: hand-judged correctness

MF judges each answer under the rubric below, on the relevance-labelling pattern: a
committed sheet, rules written before judging, and corrections logged, never silent.

### 4.1 The rubric

**Correct:** the answer addresses **every named component** of the query, using §3c's
component identity in [`labelling-protocol.md`](labelling-protocol.md), and no claim in it
is contradicted by the query's grade-2 documents.

**Incorrect:** any component unanswered; any claim contradicted by a grade-2 document; or
an answer about a different subject from the one the query names.

**Abstained:** the answer declines, or says the passages do not contain the answer.
**Counted as a failure**, and flagged, so an honest abstention can be told apart from a
confident wrong answer in the report.

*2026-09-30 — **truncated answers, ruled by MF: judged as generated, marked in the results,
and reported both ways.** The live BM25 dev passes of 2026-09-30 (`a375dd1`) have 5 answers
in each run that stopped at `max_tokens`: q017, q030, q033, q035 and q042 at k = 5, and q017,
q027, q030, q033 and q035 at k = 10. `generate.py` records them as `stop_reason:
max_tokens` and sets its own `flagged` field; they are called **truncated** here, because
"flagged" above means an abstention. Within each run the truncated and flagged sets are
identical; across the two runs they differ by q042 (k = 5 only) and q027 (k = 10 only).
q033 and q035 are already excluded as structurally unscoreable from `retrieval_miss`
scoring by the 2026-09-24 ruling; that exclusion does not reach judging. A truncated answer
is hand-judged as generated under the rubric above, and every result is reported both with
and without truncated answers. Truncation is marked in the results, from the run record's
`stop_reason`, not on the judging sheets, which are unchanged. None is excluded, re-run or
re-capped. Before this note the spec said nothing on truncated answers; that was
established by a search of its visible text, with one unit withheld from the search. The
text above is not edited.*

**Cannot judge:** the judge cannot decide from the query and the reference material. The
reason is recorded, and the case goes to the residual class (§5).

### 4.2 What the judge sees, and when

**Pass 1, correctness, blind.** The sheet shows the query, the answer, and the query's
grade-2 `answering_passage` and `write_up` fields as reference. **It withholds** the
system, k, the context shown and whether an answering passage was in it. Rows are shuffled
by a seed committed before the sheet is generated. This is §5's withholding rule from the
labelling protocol, applied to answers.

*2026-09-30 — **the BM25 dev answers are judged as one set, ruled by MF.** The 70 BM25 dev
answers (`2026-09-30-gen-bm25-k5-dev` and `2026-09-30-gen-bm25-k10-dev`) are shuffled and
judged as one set under the committed seed in `judging/seed-bm25-dev.json`. Dense follows
as its own set, with its own seed and sheets, once its window store exists. "Pass" in §6
and §7 is unchanged: the hand-check keeps its four configurations, 76 attributable pairs
and draw of 25, and waits for dense. The spec's visible text never defines "pass";
wherever it counts configurations per pass (§6's 76 attributable pairs and draw of 25,
§7's per-pass call counts), it counts four. That was established by a search of the
visible text, with one unit withheld from the search. The text above is not edited.*

**Pass 2, grounding, after pass 1 is committed.** For each answer judged correct, the
judge records whether its claims are supported by the context shown. **A correct answer
not grounded in the context is not a failure, and it is counted separately**, because
it can hide a retrieval miss the generator covered from its own knowledge.

**Queries with no grade-2 document** are judged like any other. Their failures go to the
residual class, and their correct answers are reported separately as not checkable against
a passage.

## 5. The one-stage rule

**Answering passage:** the `answering_passage` of a grade-2 row, labels read through
`load()` so the post-freeze overrides apply (the three q042 rows are grade 1 and do not
count). `write_up` says why the passage answers, and is shown to the judge. It is not
used by the rule.

For each failed (query, configuration), in order:

1. **Residual** if the query has no grade-2 row with a usable passage, or the answer was
   judged *cannot judge*.
2. **`generation_failure`** if any of the query's answering passages appears, **by exact
   match**, in the context the generator was given.
3. **`retrieval_miss`** otherwise, with a diagnostic sub-reason: the document was not in
   the top k, or it was retrieved and the selected window did not contain the passage.
   The sub-reason is reported. It does not create a third stage.

*2026-09-25 — **correction: step 2's test is narrower than written.** MF's rulings of
2026-09-25 (the vault's `decisions/portfolio.md`, 2026-09-25 entry on the one-stage rule's
build rulings) replace *"appears, **by exact match**, in the context the generator was
given"*. **(1)** The match is searched in the **window texts only**, never in the
template text or the query that the stored context also holds. **(2)** An answering
passage is present only in **its own answering document's selected window**, every
segment by exact match; the same text in another document's window does not count, so a
retriever that surfaces shared boilerplate instead of the answering document is not
credited with finding it. Built in `scripts/attribute.py` at `5d166f6`. Step 2 is not
reworded; it was the approved text when written.*

**Reported as a two-way split with counts, per configuration, plus the residual count.
Never as a single end-to-end score.**

*2026-09-30 — by MF's rulings of 2026-09-30, each attribution record also carries
`counts_without_truncated`, the same counts over the answers that did not stop at
`max_tokens`, and `truncated_by_configuration`, beside `counts`, which is unchanged; see
§4.1's note of the same date. The text above is not edited.*

*2026-10-01 — by MF's ruling of 2026-10-01, a configuration whose answers are all truncated
appears in `counts_without_truncated` with zeros and `answers` 0, where before it was left
out; `counts`, `truncated_by_configuration` and every other case are unchanged. The text above
is not edited.*

**The residual class** is listed case by case in `docs/unattributed.md`: query,
configuration and reason. None is folded into either stage.

*2026-10-01 — by MF's ruling of 2026-10-01, the residual list is written once per run to
`docs/unattributed/<run-id>.md` and never overwritten, in place of the single
`docs/unattributed.md` named above; its case-by-case content is unchanged. The text above is
not edited.*

### 5.1 Four passages that are not verbatim spans

Checked 2026-09-23 against `data/corpus/` for all **95** grade-2 rows after overrides:
**91 appear verbatim** in their document; **4 do not**, and no whitespace normalisation
fixes them. They look like **excerpts joined across paragraphs**, with the seams removed
(e.g. *"March 21, 2024.In the Water Infrastructu…"*):

| Query | Document | Matches up to |
|---|---|---|
| q031 | `2024-03398` | char 394 of 1,049 |
| q032 | `2023-28384` | char 12 of 827 |
| q033 | `2024-00476` | char 789 of 1,226 |
| q035 | `2024-02805` | char 657 of 801 |

Exact match can never find these four, so a context holding one of them would be scored
`retrieval_miss` wrongly. All four queries have other grade-2 rows that do match, so all
**27 answerable queries** keep at least one usable passage.

**Three are composites; one is a copy error.** Split into its longest verbatim pieces,
each of q031, q033 and q035 is **two segments** that join back to the recorded passage
exactly. **q032 / `2023-28384` is not a composite**: its recorded passage is byte-identical
to the one recorded for q032 / `2024-02427`, appears verbatim in one piece in `2024-02427`,
and does not come from `2023-28384` at all (checked 2026-09-23). The same check found no
other passage recorded against a document it does not appear in.

**Ruled by MF, 2026-09-23:**

- **`labels/answering-passage-segments.jsonl` holds the three composites** as their
  verbatim segments, following the 2026-08-13 convention that metadata joins a sheet from
  a side file rather than as new columns. One line per row: `query_id`, `doc_id`, `sheet`,
  `passage_sha256` (of the sheet's `answering_passage`, binding the entry to the text it
  splits) and `segments`. **A composite passage counts as present only if every segment
  is found in the context, by exact match.** The sheets are not edited.

  | Query | Document | Segments (chars) |
  |---|---|---|
  | q031 | `2024-03398` | 394 + 655 |
  | q033 | `2024-00476` | 789 + 437 |
  | q035 | `2024-02805` | 657 + 144 |

  When built, attribution refuses to run unless every entry's `passage_sha256` matches the
  sheet, the segments join to that passage exactly, and each segment appears verbatim in
  its document.
- **q032 / `2023-28384` is a defective row with no usable passage, held pending MF's
  re-judgement.** The rule treats it as never present, and every run lists it as such.
  Its real passage is not reconstructed or guessed. q032 keeps eight other grade-2
  documents, all with verbatim passages, so it stays answerable.

  *2026-09-23, later: **resolved, no longer defective.** MF re-judged the row: grade
  unchanged at 2, passage corrected to one verbatim span of `2023-28384`, logged in
  [`label-corrections.md`](label-corrections.md) under 2026-09-23. The correction lives in
  `labels/answering-passage-corrections.jsonl`, and `scripts/answering_passages.py`'s
  `load()` reads it as an override on the sheet's passage field. The sheet is not edited.*

## 6. The hand-check, resized

**As written in `PLAN.md`:** *"25 failures hand-checked against the computed attribution,
zero mismatches"*. It was carried from project 2, whose sample was larger.

**Why it cannot stand as written.** Only **27 of 50** queries have an answering passage
(19 dev, 8 holdout). Counted per query, 25 attributed failures would need about a 93%
failure rate on that set.

**The unit, redefined: the (query, configuration) pair.** The rule runs once per pair, so
the pair is the unit whose computation is being checked. On dev that gives
**19 × 4 = 76 attributable pairs** per pass.

**The criterion, as ruled by MF on 2026-09-23:**

> **25 attributed failed (query, configuration) pairs from the dev milestone pass,
> hand-checked against the computed stage, zero mismatches.** Drawn with a seed committed
> before the draw, stratified by stage in proportion, with at least 5 of each stage where
> that many exist. **If fewer than 25 attributed failures exist, every one is checked (a
> census) and the count is stated.** The criterion is then met by the census with zero
> mismatches, and the README gives the n rather than 25.

**What "hand-checked" means.** Without seeing the computed stage, the checker reads the
context shown and the answering passages and records the stage themselves. A mismatch is
any disagreement. It would surface a paraphrased passage, a composite passage (§5.1), or an
answering document the labels missed.

**Stated, so the number is not over-read.** 25 pairs are not 25 independent queries. The
same query appears under up to four configurations, and its k = 5 context is a subset of
its k = 10 one. The check file reports how many distinct queries the draw covers. Whether
25 failures exist at all depends on a failure rate nobody has measured. Needing at least
25 of 76 means a rate of **about 33% or more**, which is why the census fallback is part of
the criterion, not an escape from it.

**Holdout pairs are not drawn.** Checking them would be a use of holdout, and the dev pairs
are enough to check the rule.

*2026-12-17 (ruled by MF): known limitation of the hand-check's draw record read.* `_drawn` in `scripts/hand_check.py` reads the draw record without the guards `read_seed` now has, so an unreadable, undecodable or malformed draw record stops `sheet` or `compare` with a Python traceback rather than a fixed refusal; the record must be committed before either runs, and `draw` writes it in the shape they expect. The text above is not edited.

*2026-12-21 (ruled by MF): the consequence of a hand-check mismatch, as the README states it.* In the dev milestone check, one of the 25 pairs mismatched, so the criterion is not met as written. The computed stage was correct: the pair has a third answering document whose passage was fully present in the context shown, and the hand label missed it. The filled sheet and the check file are left as committed, and whether the criterion counts as met is ruled at ship. The text above is not edited.

*2026-12-23 (MF's ruling of 2026-12-22): the hand-check criterion closes NOT MET.* The check ran as written and found 1 mismatch in 25 attributed failed pairs, against a bar of zero. This settles what the 2026-12-21 annotation left to be ruled at ship. The text above is not edited.

## 7. Cost: generation ceiling and embedding cost

**Estimated per full pass: 50 queries × 4 configurations = 200 calls.** Context size uses
each retrieved document's contribution, min(its words, 750), at 1.33 tokens per word. For
BM25 these are its pooled top 10, the true ranking; for dense they are approximate, since
its pool skipped documents phase 1 had judged. Each call adds 500 tokens of overhead.

| Configuration | Context tokens per query, mean | Max |
|---|---|---|
| BM25 k=5 | 4,933 | 4,987 |
| BM25 k=10 | 9,853 | 9,975 |
| Dense k=5 | 4,196 | 4,987 |
| Dense k=10 | 8,209 | 9,975 |

**About 1.46M input tokens per pass.** At Sonnet 5's **$2 / $10 per M** (the claude-api
skill's cached pricing table, dated 2026-06-24, not checked live):

| Output assumption | As estimated | +35% tokenizer margin |
|---|---|---|
| 400 tokens typical | $3.72 | $4.74 |
| 1,024 tokens, the `max_tokens` cap | $4.97 | **$5.99** |

The margin is there because 1.33 tokens per word is Voyage's tokenizer, not Claude's. A
`count_tokens` estimate before the first pass replaces the whole calculation.

**Proposed ceiling: $6.00 per full pass, and $60.00 for Now #3's generation in total.**
That is ten worst-case full passes. With the prompt frozen and one milestone pass planned
(dev, then holdout under a logged entry), the allowance covers re-runs after a fixed
defect, not tuning. A dev-only pass is 140 calls, about $4.20 at worst case, so $60 covers
about fourteen of those.

*2026-09-30 — **the ceiling is resized, ruled by MF: $8.00 per full pass, and $5.60 worst
case for a dev-only pass.** The $6.00 and $4.20 above are superseded as of 2026-09-30 and
are not edited. The basis is the measured BM25 `--estimate-only` of 2026-09-30: k=5
$0.943634 and k=10 $1.515234, 35 requests each, about $0.0351 per call, rounded up to $0.04
per call, so 200 × $0.04 = $8.00 and 140 × $0.04 = $5.60.*

*2026-09-30 — **"ten" and "about fourteen" above are superseded:** $60.00 now covers 7.5
full passes ($60/$8.00) and about 10.7 dev-only passes ($60/$5.60); the figures above are
not edited.*

**Window embeddings (dense selection), one-time: at most about $0.85.** About 42,400
windows at 750 words and stride 500, about 42.3M tokens at `voyage-4-lite`'s $0.02 per M.
That is an upper bound, since short documents are one window. It is above the ~$0.56
first estimated because of the 250-word overlap in §2 (a 10% overlap would be about $0.63).
It falls under the **existing embedding ceiling** of `decisions/portfolio.md`'s 2026-08-13
entry and does not count toward the $60.

*2026-10-05 (ruled by MF): the stage 2 corpus re-embedding (`scripts/embed_corpus.py`) has a ceiling of $2.00 per keyed run. It is priced at the paid rate of $0.02 per million tokens for `voyage-4-lite` (vendor page checked 2026-08-13; `decisions/portfolio.md`, 2026-08-13 entry), even if the free allocation covers it. The recorded corpus size gives about $0.71 for one complete run, so the ceiling is about 2.8 times a complete run. The script refuses to start when the estimate passes the ceiling, and stops before any request that would take billed spend past it. The ceiling applies to one run, not across runs, and is separate from the window-embedding estimate above.*

*2026-10-28 (ruled by MF): the one-time window-store build (the window embeddings above) has a ceiling of $2.00 per keyed run. It applies to one run, not across runs. It is priced at the paid rate of $0.02 per million tokens for `voyage-4-lite` (vendor page checked 2026-08-13; `decisions/portfolio.md`, 2026-08-13 entry), and the price is re-checked against the vendor page and dated in the run record before the keyed run. A keyless prep stage counts every window's tokens and projects the cost; it loads the tokenizer file by path from the local cache, records its sha256 and refuses if the file is absent, so no fetch can happen under the network guard. The build refuses to start when the projection passes the ceiling, and stops before any request that would take billed spend past it. The upper bound above uses §2's 1.33 tokens per word; at the measured 1.510 (`decisions/portfolio.md`, 2026-08-13 entry, 2026-08-26 annotation) it is about $0.96, and the prep stage's count replaces both figures. The ceiling is separate from the $60 for generation and from the stage 2 re-embedding's $2.00. It sits under the 2026-08-13 entry's bar that a full re-embedding stays a single-digit-dollar operation; that entry sets no dollar figure of its own. The exemption from §7.1 in `decisions/portfolio.md`'s 2026-09-24 entry ("the one-time window-store build is exempt") names one build, so the keyed stage refuses if any earlier window-build record shows billed spend, and a second keyed run needs a new ruling. The exemption authorises no spend; the ceiling above is this annotation's own. The text above is not edited.*

*2026-12-17 (ruled by MF): known limitation of the window build's tokenizer load.* The count, prep and build stages refuse a missing tokenizer file under its own reason. An unreadable one is recorded at all three as an unexpected failure, as is a non-UTF-8 or unparsable one at the count and prep stages; the build records a file that is valid UTF-8 but not tokenizer JSON as not valid UTF-8. No request is sent in any of these cases. This must be fixed before any second keyed build run. The text above is not edited.

*2026-12-29 (ruled by MF): the limitation above on the window build's tokenizer load is closed.* As of commit 22d44fb, the count, prep and build stages load the tokenizer through `_load_tokenizer` in `scripts/build_windows.py`. A missing file keeps its own reason. Any other failure to load it, an unreadable, non-UTF-8 or unparsable file included, is a recorded refusal with one reason, "the tokenizer could not be loaded", and the exception type. A second keyed build run still needs a new ruling, as the 2026-10-28 annotation above says. The text above is not edited.

*2026-12-22 (ruled by MF): known limitation of the window prep's count check.* `_completed_count_empty_documents` in `scripts/build_windows.py` reads a completed `count.json` with no `counts.empty_documents` as recording no empty document, so a prep under `skip` or `refuse` goes ahead. The count stage always writes the field, so only a record made or altered by hand reaches this. The code change waits for the error-handling fix that the 2026-12-17 annotation above requires. The text above is not edited.

*2026-12-29 (ruled by MF): the limitation above on the window prep's count check is closed.* As of commit 22d44fb, a completed `count.json` with no `counts.empty_documents` is refused under every empty-document rule, before the prep writes a record, with the message already used for a missing or incomplete count record. The text above is not edited.

*2026-12-22 (ruled by MF): known limitation of the window stages' run ids.* `RUN_ID_PATTERN` and `BUILD_RUN_ID_PATTERN` in `scripts/build_windows.py` check only the shape of a run id: a suffix of `-0` or one with leading zeros passes, and so does a date that does not exist. The id names the run's record and data directories, and no date is taken from it. The text above is not edited.

*2026-12-22 (ruled by MF): known limitation of a failed window prep.* `_prep` in `scripts/build_windows.py` writes `windows.jsonl` last. If that write fails, or the record write after it, the file can stay behind, partial or whole, and the run id cannot be used again, because `_refuse_before_claim` refuses an existing record or window directory. The build cannot use such a file: it needs a completed prep record and checks the file's sha256 against it. The text above is not edited.

*2026-12-22 (ruled by MF): known limitation of the empty-document rules.* Only `one-window` is built. Under `skip` or `refuse`, `_refuse_before_claim` in `scripts/build_windows.py` refuses when `count.json` records an empty document, but `_prep` does not check its own count, so a prep that finds an empty document `count.json` did not record completes as it would under `one-window`. The code change waits for the error-handling fix that the 2026-12-17 annotation above requires. The text above is not edited.

*2026-12-29 (ruled by MF): the limitation above on `_prep` not checking its own count is closed.* As of commit 22d44fb, `_prep` checks its own count under `skip` or `refuse`. If that count finds an empty document, the prep is refused, with a record and before any window text is written. If it finds none, `checks_run` lists `no_empty_document_missed`. Only `one-window` is built, so `skip` and `refuse` still complete only on a corpus with no empty document. The text above is not edited.

*2026-12-22 (ruled by MF): known limitation of the BM25 selection record.* The record that `do_select` in `scripts/passage_windows.py` writes for BM25 has no `reads` field; the dense record has one. It names the ranking run and that run's sha256, but not the query file, the corpus manifest or the corpus texts, which the run also reads. The text above is not edited.

*2026-12-22 (ruled by MF): known limitation of what `doc_text` can raise in window selection.* `docs/endpoint-spec.md` §10.10 and §10.12 record that `doc_text` in `scripts/answering_passages.py` reads the live corpus, and that a missing file raises `SystemExit` with a message naming the path. The corpus texts are named `<doc_id>.txt`, so that path carries a document id. In `scripts/passage_windows.py`, dense selection replaces any failure of that read with a fixed refusal. BM25 selection (`do_select`) and `verify` (`do_verify`) do not, so there the message, with the id, reaches the terminal. Not established: what else `doc_text` can raise, for an undecodable or unreadable file among others, because `scripts/answering_passages.py` was not read for this annotation. The text above is not edited.

*2026-12-26 (ruled by MF): the limitation above on what `doc_text` can raise in window selection is closed.* As of commit 77992a3, BM25 selection (`do_select`) and `verify` (`do_verify`) replace any failure of that read with a fixed refusal, as dense selection does. `verify`'s report output can still print query and document ids, which is a separate item. The text above is not edited.

*2026-12-26 (ruled by MF): the separate item named in the 2026-12-26 note above is closed.* As of commit 29fb81f, the `verify` report in `scripts/passage_windows.py` prints counts only and names no query or document, on passing and failing runs. `check_passages` still returns the split and stale pairs to code that calls it. The text above is not edited.

*2026-12-22 (ruled by MF): known limitation of dense selection's text check.* `_run_dense_selection` in `scripts/passage_windows.py` compares only each selected window's live text with its text in the window store. A change to another window of the same document is not seen when the document still cuts into the same number of windows, and that window is scored on its stored vector. `select_dense` refuses when the number of windows differs. The text above is not edited.

*2026-12-23 (ruled by MF): known limitation of the query embeddings' request shape.* A query's vector depends slightly on the request it was embedded in. In `docs/stage2/2026-11-24-stage2-batch-probe/batch-probe.json`, repeating the same 35-query request gave byte-identical vectors. Splitting it in two moved values by up to 1.7e-3, and adding 15 repeated queries by up to 1.4e-3, with cosine never below 0.99989. The cause is not established. The stored dev query vectors are pinned by hash. No fixed request shape is enforced, so a new query embedding may not match them exactly. The text above is not edited.

### 7.1 Enforced, not asserted

**Generation and attribution run as separate processes.**

- **Generation**, the only process that holds a key: it declares a per-run ceiling, makes a
  `count_tokens` estimate first, and runs a live tracker that **kills the run at 1.2×** its
  ceiling, per the plan's cost strategy. It **refuses to start** if the cumulative recorded
  spend under `runs/` plus the estimate would pass $60. Spend per call comes from the
  response's `usage` and is recorded in the run.
- **Attribution and scoring** run at **$0.00**, enforced as Now #2's spec §6 does it: a
  network guard, no provider key reachable in the environment or `.env`, and a recorded
  call count of zero. Attribution needs no model: the rule is exact match plus the hand
  judgements.
- **No figure from a mock or fixture run is quotable** (project 2's `quotable: false`).

## 8. Holdout

Generation runs on **dev**. A holdout pass happens once, at the milestone, **after** a
committed entry in `docs/holdout-log.md` names it, as in Now #2's spec §3. Holdout answers
are judged under the same rubric. Their attribution is reported and does not feed the
§6 draw.

## 9. What this spec does not cover

- **The endpoint, and structured request logging.** Specified separately.
- **An LLM judge, anywhere in the primary path.** Correctness and grounding are hand-judged.
- **Prompt tuning, generator comparison, or any model other than Sonnet 5.**
- **An intra-rater agreement check on correctness judgements**, on §7's pattern. Not
  proposed for v1. The judge is the labeller, so the §9 caveat about consistency versus
  validity applies here too.
- **Changing `PLAN.md`.** If §6 is approved, the plan's criterion gets a dated annotation
  in the vault in the same session, not an overwrite.
