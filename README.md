# rag-stage-attribution

This project tests the search step of a question-answering system separately from
the model that writes the answers. When an answer is wrong, it works out which
step failed, where the labels allow it: the right passage was not retrieved, or it
was retrieved and the model did not use it.

**How this differs from [text-to-sql-eval-harness](https://github.com/mfalias/text-to-sql-eval-harness):**
that project measures an LLM system end-to-end against ground truth. This one
isolates the retrieval stage, scores it against relevance labels, and only then
asks what generation did with what it was given.

## Main results

**Shipped with dev-suite results only. The holdout suite was not run.** The test
queries are split into two sets. The dev suite is the set used during development. The
holdout suite was set aside for a final test on queries the system had not been tuned
on. Every figure here comes from the 35 dev queries, so none of them is a held-out
estimate.

- **Retrieval:** the primary test shows no significant difference between keyword
  search (BM25) and embedding search (dense). BM25 put a fully relevant document in its
  top 10 for 15 of 19 queries, and dense for 13 of 19. Only BM25 did so for 5 queries,
  and only dense for 3 (p = 0.7266). The test has little power at this size, so this is
  not evidence that the two perform the same.
- **Failed answers:** 96 of 140 generated answers failed. Only 32 of the 96 could be
  given a stage: in 18 the passage was retrieved and the model did not use it, and in
  14 it was not retrieved. The other 64 could not be placed.
- **Hand-check of the stage rule:** closed **NOT MET**, with 1 mismatch in 25 against a
  bar of zero.

## How to run it

Run everything from the repository root. The corpus is not stored here. The fetch
script downloads it and needs no account or API key.

```
python3.14 -m venv .venv                                # once
.venv/bin/python -m pip install --require-hashes --no-deps --only-binary=:all: -r requirements.txt
.venv/bin/python -m pip install --no-deps -r requirements-test.txt
.venv/bin/python -m pip check

.venv/bin/python scripts/fetch_corpus.py fetch     # download, extract, write the manifest
.venv/bin/python scripts/fetch_corpus.py verify    # recheck every checksum, non-zero on drift
```

Use `.venv/bin/python` as shown, not a bare `python3`. The exact package versions
matter, and `requirements.in` says why.

To check the queries and rebuild the lists of documents that were labelled:

```
.venv/bin/python scripts/validate_queries.py       # check the hand-written queries, non-zero on failure
.venv/bin/python scripts/pool_candidates.py pool   # score the corpus, emit candidates + a blank sheet
.venv/bin/python scripts/pool_candidates.py verify # re-derive the pool, non-zero on drift
```

The second round of candidates came from embedding search, so it needs the corpus
embedded first. [labels/README.md](labels/README.md) explains how `verify` treats that round.

```
.venv/bin/python scripts/embed_corpus.py run --queries <dev-only query file> --out-dir <new directory>   # needs a Voyage API key, can cost money
.venv/bin/python scripts/embed_corpus.py verify  # re-derive the digest off the bytes on disk
```

`run` reads the key from `VOYAGE_API_KEY`, and Voyage bills for the tokens it uses beyond
any free allocation. Adding `--mock` uses an offline stand-in that needs no key, for
testing only.

`scripts/endpoint_container.py` builds and runs the endpoint's container image.

## Limits

- There are no holdout results, and the primary retrieval test covers only 19 queries.
- Only documents that one of the two search methods returned were labelled. A relevant
  document that neither returned can never be counted, so recall is measured against
  the labelled documents and not the whole corpus.
- The stage split rests on 32 of the 96 failed answers. The other 64 have no fully
  relevant document with a usable passage on record, so the rule cannot place them.
- 23 of the 140 answers were truncated, and 21 of those were counted as correct.
  Leaving them out does not change either stage count.
- None of the p-values is corrected for multiple testing.

## Results in detail

Below, k is how many of the top-ranked documents are used: 5 or 10. Recall@10, for
example, looks at the top 10.

### Retrieval

Each document was graded against a query: 2 for fully relevant, 1 for partially
relevant, 0 for not relevant ([docs/labelling-protocol.md](docs/labelling-protocol.md) §3).
Queries with no document at the threshold are left out of that row.

| System, relevance threshold | Queries scored | Recall@10 | Recall@5 | nDCG@10 | nDCG@5 | Hit@10 |
|---|---|---|---|---|---|---|
| BM25, grade 2 (primary) | 19 | 0.5999 | 0.4076 | 0.5875 | 0.5545 | 15 of 19 |
| Dense, grade 2 (primary) | 19 | 0.5147 | 0.3412 | 0.6795 | 0.6498 | 13 of 19 |
| BM25, grade 1 or 2 | 34 | 0.4812 | 0.2864 | 0.5495 | 0.5121 | 30 of 34 |
| Dense, grade 1 or 2 | 34 | 0.6119 | 0.4402 | 0.6518 | 0.6286 | 34 of 34 |

A hit means at least one relevant document in the top k. The tests below count the
queries where only one of the two systems hit (exact McNemar).

| Test | Only BM25 | Only dense | p |
|---|---|---|---|
| hit@10, grade 2 (primary) | 5 | 3 | 0.7266 |
| hit@5, grade 2 | 5 | 2 | 0.4531 |
| hit@10, grade 1 or 2 | 0 | 4 | 0.1250 |
| hit@5, grade 1 or 2 | 0 | 6 | 0.0312 |

Because the p-values are uncorrected, the last row does not establish a difference.
The method is in [docs/retrieval-eval-spec.md](docs/retrieval-eval-spec.md), and the records are
`runs/2026-09-23-bm25-dev/run.json` and `runs/2026-09-23-dense-dev/run.json`.

### Stage attribution

Each query was answered four times: with BM25 and with dense retrieval, at k = 5 and
at k = 10. The counts are of answers, not of separate queries.

- `generation_failure`: the passage was retrieved and the answer still failed (18).
- `retrieval_miss`: the passage was not retrieved (14).
- Residual: no stage could be assigned (64). These are listed one by one in `docs/unattributed/`.

Each cell shows all answers / truncated answers left out:

| Configuration | Answers | Correct | generation_failure | retrieval_miss | Residual |
|---|---|---|---|---|---|
| BM25, k = 5 | 35 / 30 | 11 / 6 | 4 / 4 | 4 / 4 | 16 / 16 |
| BM25, k = 10 | 35 / 30 | 11 / 6 | 4 / 4 | 4 / 4 | 16 / 16 |
| Dense, k = 5 | 35 / 31 | 10 / 7 | 5 / 5 | 4 / 4 | 16 / 15 |
| Dense, k = 10 | 35 / 26 | 12 / 4 | 5 / 5 | 2 / 2 | 16 / 15 |

The rule is in [docs/attribution-spec.md](docs/attribution-spec.md) §5, and the records are
`runs/2026-10-01-attribution-dev/run.json` and `runs/2026-12-01-attribution-dense-dev/run.json`.

### Hand-check of the stage rule

A person checked **n = 25** failed answers that had been given a stage, covering 10
distinct queries. They read the retrieved context and the answering passages, never
the computed stage, and recorded a stage for each. The bar was zero mismatches
([docs/attribution-spec.md](docs/attribution-spec.md) §6).

**One mismatched, so the criterion is closed NOT MET.** The computed stage was correct.
The model had been shown the full answering passage from a third document, and the
person checking missed it. The filled sheet and the check file,
`judging/hand-check/check-dev.json`, are left as committed.

## The data

The corpus is the **US Federal Register, 2024 Q1**: 6,835 documents and 21.2M words
from 114 agencies, fetched from the
[govinfo Bulk Data Repository](https://www.govinfo.gov/bulkdata). It is a past quarter, so
it will not change under the labels. `manifests/corpus-manifest.json` holds a SHA-256
for every document. Extraction keeps text only.
[docs/corpus-licence.md](docs/corpus-licence.md) covers the licence, what was excluded and
the other corpora considered, and [docs/corpus-overview.md](docs/corpus-overview.md) gives
the corpus's overall shape.

The relevance set has 1,000 labelled pairs over 50 queries. Every query was written by
hand, not by a model and not from corpus text. Candidates came from BM25 first and then
from dense retrieval with `voyage-4-lite`. The labelling sheets hid rank and score and
shuffled the rows. The protocol was committed before any labelling, intra-rater agreement
was measured, and the dev and holdout suites were frozen after both rounds.
[docs/labelling-protocol.md](docs/labelling-protocol.md) has the full rules.

## The endpoint

One FastAPI endpoint runs from the same code on the host and in a container.
`POST /rank` returns the ordered top 5 and top 10 document ids, with scores in a
separate field.

- BM25 accepts any query text. Dense needs a dev query id, because the endpoint makes
  no query-embedding call.
- Text is limited to 4,000 characters and a query id to 64. A `POST /rank` body over
  65,536 bytes gets a 413.
- It refuses to start when a provider key is reachable. Generation runs in a separate
  client, `scripts/endpoint_generate.py`.
- Each request to `/rank`, `/report` or `/versions` is logged as one JSON line, without
  query text or document ids.

The host and container must return identical ordered ids. Transcripts of that check are
in `docs/endpoint/`, and each is evidence only for the commit it records. The full
specification is [docs/endpoint-spec.md](docs/endpoint-spec.md).

## Cost

Generation cost about $4.00 for the four dev runs (140 calls: $2.08 for BM25 and $1.92
for dense), against a total ceiling of $60.00. Retrieval scoring and attribution made
no model calls.

Embedding the corpus in August 2026 came to $0.67. That is our own estimate, because the
billed count was not captured, and the provider's free allocation covered it. Embedding
the shorter passages used to choose what the model is shown came to $0.90. Both use the
paid rate of $0.02 per million tokens, whether or not the free allocation covered them.

## Lint and type check

Lint is gated on ruff, rules E and F, at line length 120 (`ruff.toml`). mypy is run and
its count reported, but it is not a gate, and the aim of a clean type check is closed
**NOT MET**. Both tools are pinned in `requirements-lint.txt` and go in a venv beside the
checkout, so nothing they install lands in the repository:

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

## References to a private vault

Some documents and code comments cite files such as `decisions/portfolio.md`, `daily/` and `projects/rag-retrieval/PLAN.md`. They point to a private notes vault that is not included in this repository.

## Licence

Code in this repository is licensed under Apache-2.0. The corpus is not
redistributed here; see [docs/corpus-licence.md](docs/corpus-licence.md).
