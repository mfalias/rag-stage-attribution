# rag-stage-attribution

Retrieval measured on its own terms, against a frozen relevance set, before any
generation-quality claim is made — and each failed answer attributed to a
stage, where the labels allow it: the passage was not retrieved, or it was
retrieved and the model did not use it.

**How this differs from [text-to-sql-eval-harness](https://github.com/mfalias/text-to-sql-eval-harness):**
that project measures an LLM system end-to-end against ground truth. This one
isolates the retrieval stage, scores it against relevance labels, and only then
asks what generation did with what it was given.

## Status

**Shipped with dev-suite results only. The holdout suite was not run.** Retrieval and stage attribution were measured on the 35 dev queries, for BM25 and dense retrieval.

| Milestone | State |
|---|---|
| Corpus fetched, checksummed, manifest committed | fetched and checksummed, manifest committed; see below |
| Relevance set, labelling protocol, frozen suites | 1,000 labelled pairs over 50 hand-written queries; protocol written and intra-rater agreement measured; dev and holdout suites frozen |
| Retrieval measured against a stated baseline | BM25 and dense retrieval measured on the dev suite |
| Stage attribution and the endpoint | attribution rule committed and run on the dev suite; containerised endpoint and request logging built; a 25-pair hand-check closed NOT MET, with 1 mismatch against a bar of zero |

## The corpus

**US Federal Register, 2024 Q1** — 6,835 documents, 21.2M words, fetched from the
[govinfo Bulk Data Repository](https://www.govinfo.gov/bulkdata) and spanning 114
distinct agencies.

```
python3 -m venv .venv                                   # once
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python scripts/fetch_corpus.py fetch     # download, extract, write the manifest
.venv/bin/python scripts/fetch_corpus.py verify    # re-derive every checksum, non-zero on drift
```

Commands here name `.venv/bin/python` rather than `python3` on purpose.
`requirements.txt` pins the tokenizer exactly because the chunk plan it produces
is hashed into the embedding artefact, and a bare `python3` resolves to whatever
interpreter happens to be first on PATH.

The corpus itself is **not tracked**. `manifests/corpus-manifest.json` carries a
SHA-256 for every document plus a `corpus_sha256` over the sorted `(id, sha256)`
pairs, so a rebuild is checkable rather than assumed. `verify` re-derives all
6,835 checksums from disk and compares — the check is executable, not a claim in
prose.

**Three properties chosen deliberately:**

- **The slice is a frozen historical quarter.** Those issues are published and
  will not change, so the corpus cannot drift underneath the relevance labels.
- **The fetch is anonymous.** `api.govinfo.gov` returns HTTP 401
  `API_KEY_MISSING` without a registered key; the Bulk Data Repository serves the
  same material over plain HTTPS. A stranger with a clean checkout can run the
  fetch with no credentials. `scripts/fetch_corpus.py` must not be ported to the
  API — that would silently break this for everyone who does not hold a key.
- **Extraction is text-only, and the exclusion is counted.** Federal Register
  issues are US Government works and not copyrightable, but two carve-outs sit
  inside them: publications may embed third-party material included by
  permission, and GPO licenses many images non-exclusively. Text-only extraction
  is what makes the public-domain claim true of what this repository actually
  holds. **2,200 graphic elements across 234 documents were dropped**, recorded
  per document in the manifest. Full record: [docs/corpus-licence.md](docs/corpus-licence.md).

## The relevance set

**Built and frozen.** The protocol that governs it is written and committed first,
deliberately — [docs/labelling-protocol.md](docs/labelling-protocol.md). A
protocol written after labelling describes what was done rather than
constraining it, and the relevance set is the artefact every number here
rests on.

```
.venv/bin/python scripts/validate_queries.py       # check the hand-written queries, non-zero on failure
.venv/bin/python scripts/pool_candidates.py pool   # score the corpus, emit candidates + a blank sheet
.venv/bin/python scripts/pool_candidates.py verify # re-derive the pool, non-zero on drift
```

`verify` on a dense pool resolves phase 1's judged pairs automatically, since
phase 2 pooled newly-surfaced documents only and cannot be re-derived without
them; `labels/README.md` records what that set is and what it depends on.

Pooling phase 2 scores against a dense retriever and needs the corpus embedded
first. The matrix is gitignored; `manifests/embedding-manifest.json` is the
committed record, the same arrangement the corpus uses.

```
.venv/bin/python scripts/embed_corpus.py run --queries <dev-only query file> --out-dir <new directory>     # embed the corpus and the query file you pass
.venv/bin/python scripts/embed_corpus.py verify  # re-derive the digest off the bytes on disk
```

Three properties of the design worth stating before reading any number:

- **Every query is hand-written by a person** — not drafted by a model and
  adjudicated, not lifted from corpus text, not taken from a benchmark. A query
  lifted from a document is one that document is guaranteed to answer, which
  manufactures the judgement the protocol is supposed to make independently.
- **Candidates are pooled by retriever, and the cost of that is stated rather
  than buried**: a relevant document that no pooling system surfaces can never
  be labelled relevant, so measured recall is bounded by the pool, not by the
  corpus. Pooling ran in two declared phases, lexical first and then dense with
  `voyage-4-lite`, and the suites were frozen only after both.
- **The labelling sheet withholds the retriever's ordering.** Rank and score are
  removed and rows are shuffled under a fixed seed, so judgements are not
  anchored to the thing being measured.

`validate_queries.py` reports findings by `query_id` and diagnostic and **never
prints query text** — a property asserted by a test, so the author can check
private drafts and share the output freely. It flags runs of six or more tokens
appearing verbatim in the corpus, which catches literal lifting; it cannot reach
paraphrase or read-then-write, and says so rather than implying otherwise.
[docs/corpus-overview.md](docs/corpus-overview.md) gives the aggregate shape of
the corpus — agencies, types, dates, lengths — with no per-document description,
so scope can be calibrated without reading into the collection.

## Results on the dev suite

All figures come from the 35 dev queries. **The holdout suite was not run**, so none of them is a held-out estimate.

### Retrieval

| System, relevance threshold | Queries scored | Recall@10 | Recall@5 | nDCG@10 | nDCG@5 | Hit@10 |
|---|---|---|---|---|---|---|
| BM25, grade 2 (primary) | 19 | 0.5999 | 0.4076 | 0.5875 | 0.5545 | 15 of 19 |
| Dense, grade 2 (primary) | 19 | 0.5147 | 0.3412 | 0.6795 | 0.6498 | 13 of 19 |
| BM25, grade 1 or 2 | 34 | 0.4812 | 0.2864 | 0.5495 | 0.5121 | 30 of 34 |
| Dense, grade 1 or 2 | 34 | 0.6119 | 0.4402 | 0.6518 | 0.6286 | 34 of 34 |

**The primary test shows no significant difference.** On hit@10 at grade 2, BM25 alone hit on 5 queries and dense alone on 3 (exact McNemar, p = 0.7266). That test has little power at this size, so it is not evidence that the systems perform the same.

Three secondary tests were also run:

| Test | BM25 alone | Dense alone | p |
|---|---|---|---|
| hit@5, grade 2 | 5 | 2 | 0.4531 |
| hit@10, grade 1 or 2 | 0 | 4 | 0.1250 |
| hit@5, grade 1 or 2 | 0 | 6 | 0.0312 |

None of the four p-values is corrected for multiple testing, so the last one does not establish a difference.

Records: `runs/2026-09-23-bm25-dev/run.json` and `runs/2026-09-23-dense-dev/run.json`.

### Stage attribution

BM25 and dense retrieval, each at k = 5 and k = 10, gave 140 answers, of which 96 failed. These are counts of answers, not of separate queries.

| Outcome | Failed answers |
|---|---|
| `generation_failure` | 18 |
| `retrieval_miss` | 14 |
| Residual, no stage assigned | 64 |

**The stage split rests on 32 of the 96 failed answers.** The other 64 have no grade-2 row with a usable passage, so the rule cannot place them. They are listed case by case in `docs/unattributed/`.

Per configuration, shown as all answers / truncated answers left out:

| Configuration | Answers | Correct | generation_failure | retrieval_miss | Residual |
|---|---|---|---|---|---|
| BM25, k = 5 | 35 / 30 | 11 / 6 | 4 / 4 | 4 / 4 | 16 / 16 |
| BM25, k = 10 | 35 / 30 | 11 / 6 | 4 / 4 | 4 / 4 | 16 / 16 |
| Dense, k = 5 | 35 / 31 | 10 / 7 | 5 / 5 | 4 / 4 | 16 / 15 |
| Dense, k = 10 | 35 / 26 | 12 / 4 | 5 / 5 | 2 / 2 | 16 / 15 |

23 of the 140 answers were truncated, and 21 of those were counted as correct. Leaving truncated answers out does not change the generation_failure or retrieval_miss counts.

Records: `runs/2026-10-01-attribution-dev/run.json` and `runs/2026-12-01-attribution-dense-dev/run.json`.

## The attribution hand-check

The attribution rule was checked by hand on **n = 25** attributed failed (query, configuration) pairs from the dev milestone pass, covering 10 distinct queries. The checker read the context shown and the answering passages, never the computed stage, and recorded a stage for each pair. The criterion is zero mismatches ([docs/attribution-spec.md](docs/attribution-spec.md) §6).

**One pair mismatched, so the criterion is not met as written.** The computed stage was correct: the pair has a third answering document whose passage was fully present in the context shown, and the hand label missed it. The filled sheet and the check file, `judging/hand-check/check-dev.json`, are left as committed. The criterion is closed **NOT MET**.

## The endpoint

One FastAPI endpoint runs from the same code on the host and in a container. `POST /rank` returns the ordered top 5 and top 10 document ids, with scores in a separate field.

- BM25 accepts any query text. Dense needs a dev query id, because the endpoint makes no query-embedding call.
- Text is limited to 4,000 characters and a query id to 64. The size of the request body is not capped.
- The endpoint refuses to start when a provider key is reachable. Generation runs in a separate client, `scripts/endpoint_generate.py`.
- Each request to `/rank`, `/report` or `/versions` is logged as one JSON line, without query text or document ids.

The host and container must return identical ordered ids. Transcripts are in `docs/endpoint/`, and each is evidence only for the commit it records. `scripts/endpoint_container.py` builds and runs the image.

## Cost

- **Generation:** about $4.00 for the four dev runs, 140 calls: $2.08 for BM25 and $1.92 for dense. The ceiling is $60.00 in total.
- **Corpus embedding, August 2026:** $0.67 for 33,339,822 tokens by our own count, covered by the provider's free allocation. The billed count was not captured.
- **Window embeddings:** $0.90 for 45,246,101 billed tokens.
- **Stage 2 re-embedding:** 33,330,505 billed tokens for the completed run; its record gives no dollar figure.
- **Retrieval scoring and attribution:** no model calls.

Embedding costs are at the paid rate of $0.02 per million tokens, whether or not the free allocation covered them.

## References to a private vault

Some documents and code comments cite files such as `decisions/portfolio.md`, `daily/` and `projects/rag-retrieval/PLAN.md`. They point to a private notes vault that is not included in this repository.

## Why the corpus is this one

Four candidates were licence-checked from source before selection. Two were
declined on fit rather than licence, and one was eliminated on a check that a
licence review alone would have passed:

| Candidate | Licence | Outcome |
|---|---|---|
| **Federal Register (govinfo)** | public domain | **chosen** |
| arXiv abstracts | CC0 1.0 (metadata only) | declined — an abstract is a single passage with nothing to chunk |
| Wikipedia | CC BY-SA 4.0 + GFDL | declined — every embedding model is pretrained on it, so recall figures carry a permanent inflation caveat |
| Stack Exchange | CC BY-SA 4.0 | **eliminated** — dumps went behind a login in 2024; a stranger cannot run the fetch |

Stack Exchange was the strongest fit on structure, being the only candidate with
natural query–answer pairs. It passed the licence check and failed on anonymous
fetchability, which is why both checks are required rather than one.

A measured check settled the corpus shape: govinfo's Bill Summaries collection
was sampled first and is **arXiv-shaped** — median 255 words, only 3.1% of
documents over 500 words. The Federal Register runs a median of 829 words with
**72.9% over 500** and 22.6% over 2,000, which is the difference between a corpus
with passages to retrieve and a corpus of one-passage documents.

## Lint and type check

Lint is gated on ruff with pycodestyle errors and pyflakes only (E and F) at line
length 120, set in `ruff.toml`. mypy is run and its count reported; it is not a
gate. Both are pinned in `requirements-lint.txt` and installed into a venv beside
the checkout rather than inside it, so neither the tools nor their caches land in
the repository or in `.venv/`. Run from the repository root:

```
python3 -m venv ../rag-stage-attribution-lint                                  # once
../rag-stage-attribution-lint/bin/python -m pip install -r requirements-lint.txt

git ls-files -z '*.py' | xargs -0 ../rag-stage-attribution-lint/bin/ruff check --no-cache     # the gate, non-zero on any finding
git ls-files -z '*.py' | xargs -0 ../rag-stage-attribution-lint/bin/mypy --ignore-missing-imports --cache-dir ../rag-stage-attribution-lint/mypy-cache   # reported, not gated
```

## Not in scope

No fine-tuning, no vector database as infrastructure, no chat UI, no multi-hop or
agentic retrieval in v1, no leaderboard attempt, and no LLM judge as the primary
scorer for either retrieval or attribution. Domain-neutral by design: no clinical
or patient corpus.

## Licence

Code in this repository is licensed under Apache-2.0. The corpus is not
redistributed here; see [docs/corpus-licence.md](docs/corpus-licence.md).
