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

**The two document-level files are not interchangeable.** `doc-lengths.csv` exists
to make labelling protocol §3a's over-5,000-words threshold exact for the rows a
labeller actually sees, so its population is the pool. `doc-token-counts.csv`
exists to answer a corpus-wide question — which documents exceed the embedding
model's 32,000-token context window — so its population is the corpus. Joining
one where the other belongs silently narrows or widens the denominator.

**`words` appears in both and agrees**, since both derive it from the committed
manifest rather than recounting. `doc-token-counts.csv` adds `tokens`, counted
with the `voyage-4-lite` tokenizer client-side, and `over_32000_tokens`.
