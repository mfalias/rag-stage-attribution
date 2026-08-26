# Chunking long documents for phase-2 pooling — a proposal

~~**Status: proposal. Nothing here is built, and nothing should be built from it
until it has been reviewed.**~~ **→ REVIEWED AND APPROVED 2026-08-26, and built
the same day** ([decision](https://github.com/mfalias/rag-stage-attribution) — the
entry lives in the private vault at `decisions/portfolio.md`). Drafted 2026-08-26
at MF's instruction, from a working direction MF supplied. Criterion 4 depends on
phase 2, so a design settled badly here is a design frozen into the suites.

**What was decided, against what this document left open.** Aggregation is
**max**, uncapped and unnormalised. Overlap is **10%**. The digest binds **chunk
offsets**. The max-sim length bias identified below was *accepted with
instrumentation* rather than pre-corrected — see `scripts/pool_length_report.py`,
which exists so the post-hoc check cannot be forgotten. Questions 3 and 4 below
were settled by implementation: boundaries are **token-index**, and chunking
applies **uniformly**, with documents inside the window planned as a single chunk
covering all of them. **This document is kept as the reasoning behind that
decision, not as a live proposal.**

## The problem, with its denominators

`voyage-4-lite` has a **32,000-token context window** and truncates past it
silently: HTTP 200, correct shape, unit norm, no warning. Measured over all 6,835
documents with the model's own tokenizer (`labels/doc-token-counts.csv`):

| | |
|---|---|
| Corpus | **32,021,422** tokens, 1.510 tokens/word |
| Documents over the window | **166** — 2.43% by count |
| **Their share of the corpus** | **45.6% by token count** |
| Content dropped if truncating | **28.96%** — 9,274,200 tokens |

**The 2.43% is the misleading number and the 45.6% is the real one.** These are
the documents that carry the corpus. Losing them is not losing a tail, it is
losing nearly half the text while every checksum stays green.

**The design has to hold at the tail, not the median.** Among the 166:

| | Tokens | Context windows |
|---|---|---|
| Median | 51,034 | **1.6×** |
| Largest (`2023-25797`) | 845,594 | **26.4×** |

At 0% overlap that is **548 chunks** from 166 documents — median 2, max **27**,
with **6 documents needing more than 10**. A design that works at 1.6× and
degrades at 26.4× fails on the documents that matter most.

## The direction under evaluation

Split over-limit documents into ≤32K-token segments, embed each, store **multiple
vectors per document** with chunk offsets in provenance, and score with
**max-similarity across a document's chunks** at pooling time rather than
averaging them into one vector.

**Max over mean is right, and it is the part I would keep.** A document is
relevant if *any* passage answers the query; averaging 27 chunks dilutes the one
that answers into 26 that do not, which is exactly the failure that makes long
documents unfindable. Mean-pooling would also interact badly with this corpus's
recorded length skew.

**But max-similarity has a bias that this corpus makes worse, and it needs
deciding before anything is built.** A document with 27 chunks gets 27 draws at
the maximum; a document with one gets one. Under max-sim, long documents are
structurally advantaged, and the phase-1 pool **already leans long** — pooled
documents run a median 3,000 words against the corpus's 829, a 3.6× skew recorded
2026-08-12. Phase 2 exists partly to correct that skew. A scorer that amplifies it
would make phase 2 push the wrong way.

That is the central open question. Three answers are available and I do not think
it should be settled without MF: take max and accept the bias as a stated caveat;
take max with a length normalisation, which reintroduces a tuning knob this stage
deliberately has none of; or cap chunks per document, which trades the bias for
silent truncation again by another name and should probably be refused on the same
grounds as the vendor default.

## What changes

### 1. Provenance schema

`params` for a dense pool currently records model, dimension, version, both matrix
digests and the similarity definition. It would need the chunk plan, because two
pools built from the same documents with different boundaries are not comparable
and nothing currently says so:

```
"chunking": {
  "max_tokens": 32000,
  "overlap_tokens": 0,
  "boundary": "token-index",
  "aggregation": "max-over-chunks",
  "chunk_plan_sha256": "..."
}
```

`aggregation` is recorded because it is the decision above, and a later reader
comparing two pools must be able to see which rule produced each.

### 2. `matrix_sha256` binding

Today it binds `(rows, dimension)`, the **document-id order**, and the float
bytes. With chunking the rows are no longer documents, so that binding no longer
says what it says. It must become a binding over `(doc_id, chunk_index,
start_token, end_token)` per row.

**This matters more than it looks.** Without the offsets in the digest, two
different chunk plans over the same corpus — 32K with no overlap, 32K with 10%
overlap — produce matrices with different row counts but nothing that fails if the
manifest is swapped. Binding only the doc ids would let a re-chunked matrix verify
against a pool it did not produce. **The digest has to bind the plan, not just the
rows.**

### 3. `pool_candidates.py`'s dense scorer

`score_corpus_dense` currently assumes one row per document: it builds
`doc_index`, selects rows by document, and multiplies. Under chunking it needs to

- resolve each document to its **set** of rows,
- score all chunks, then reduce per document by the recorded `aggregation`,
- return the same `dict[qid] -> list[(score, doc_id)]` shape, so `build_pool` and
  the labelling sheet stay untouched — **the pool and the judgement stay
  document-level**, because the protocol's relevance judgement is about documents
  and changing that would invalidate phase 1.

The tie-break stays descending score then ascending document id. Which chunk won
is **not** recorded in the pool: it is a scorer internal, and putting it in the
labelling sheet would anchor the labeller to a passage, which §5 exists to
prevent. It is worth keeping in the *run record* for debugging.

## Cost, which is not the constraint

At 0% overlap: **7,217 vectors** (382 more than documents, +5.6%), ~32.0M tokens,
**$0.64** at the paid rate and $0 against the free allocation. At 10% overlap:
7,271 vectors, ~35.6M tokens, **$0.71**. The difference is seven cents, so overlap
should be chosen on whether it protects answering passages that straddle a
boundary, never on cost.

## Open questions, none settled here

1. **The max-sim length bias above.** The one that changes what gets measured.
2. **Overlap: 0% or ~10%?** A passage split across a boundary is in neither chunk
   in full. Cheap insurance, but it makes chunks non-disjoint, which complicates
   any later claim about coverage.
3. **Token-index boundaries or structure-aware ones?** 91.0% of pooled documents
   carry a literal `SUMMARY:` header within the first 2,000 characters, so
   structure exists to split on. Token-index is crude, reproducible in one line,
   and has no failure mode when the structure is absent. Structure-aware is better
   when it works and needs a fallback when it does not.
4. **Does chunking apply to all documents or only the 166?** Uniform is simpler to
   describe and means one code path; selective keeps 6,669 documents at exactly
   one vector each and avoids changing what is already correct.
5. **Timing.** The protocol allows depth changes only before the first label is
   written. No phase-2 label exists, so the window is open — **and it closes the
   moment phase-2 labelling starts.**

## What I would not do

**Re-enable `truncation`.** It is disabled as a default in `VoyageEmbedder` with
four tests holding it, and the portfolio rule of 2026-08-26 forbids it. A run that
fails on a long document is the system working.

**Build any of this before the review.** Criterion 4's freeze happens after phase
2; a chunk plan chosen casually becomes the plan every recall figure inherits.
