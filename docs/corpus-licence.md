# Corpus licence record

Written at selection time, before the corpus was committed to — not at
publication. Recording it late is the failure this document exists to prevent.

## What was selected

**US Federal Register, 2024 Q1**, from the
[govinfo Bulk Data Repository](https://www.govinfo.gov/bulkdata).

## Licence status

**Public domain — a work of the US Government.**

Basis: [govinfo.gov/about/policies](https://www.govinfo.gov/about/policies),
**checked 2026-08-11**, which states the position taken from 17 U.S.C. 105:

> "Copyright protection under this title is not available for any work of the
> United States Government."

## The two carve-outs, and what this repository does about them

The public-domain claim is true **of the source**. It is not automatically true
of an arbitrary extract, because two categories of material sit inside otherwise
public-domain government publications:

1. **Third-party copyrighted material included by permission.** A government
   publication may reproduce material it does not own.
2. **Images licensed non-exclusively by GPO.** These retain copyright protection
   and are not public domain.

**Response: extraction is text-only, and the exclusion is counted rather than
asserted.** `scripts/fetch_corpus.py` drops every `<GPH>` and `<GID>` graphic
element while walking the document tree, and records the number dropped per
document in the manifest.

As of the 2026-08-11 fetch: **2,200 graphic elements excluded across 234 of
6,835 documents.** A reader can check that number against
`manifests/corpus-manifest.json` rather than take this page's word for it.

**What this does not claim.** Text-only extraction removes the image carve-out.
It does not, by itself, remove embedded third-party *prose* — text quoted into a
Federal Register document from a copyrighted source would survive extraction. No
instance has been identified, and none has been searched for. This is a stated
limit, not a cleared one, and it is the condition under which the corpus choice
would be revisited.

## Redistribution

**The corpus is not redistributed by this repository.** `data/` is gitignored;
~~only `manifests/corpus-manifest.json` — checksums and metadata — is tracked~~
`manifests/corpus-manifest.json` — checksums and metadata — is tracked, and so
are 98 short answering passages quoted from corpus documents. Anyone reproducing
the corpus fetches it from govinfo directly using the committed script.

*(Corrected 2026-09-22: the struck clause was written before any labelling sheet
existed and stopped being true once one did. **Answering passages for label-2 rows
are intentionally tracked**, in `../labels/labelling-sheet-bm25.csv` (51 passages,
118–984 characters) and `../labels/labelling-sheet-dense.csv` (47 passages, 62–1,288
characters) — 98 in all, and in both sheets the set of rows carrying a passage is
exactly the set labelled 2. This is a deliberate practice, required by
[`labelling-protocol.md`](labelling-protocol.md) §3, which obliges every label of 2
to record the passage that answers the query; a grade-2 judgement nobody can check
against its own evidence is an assertion. The tracking began at `24749da`
(2026-08-12) for the phase-1 sheet and `25a1123` (2026-08-27) for the phase-2 sheet.
**It is distinct from redistributing the corpus, which has not happened and is not
planned**: `data/` remains gitignored, no document is tracked whole, and the 98
passages are quotations selected as evidence rather than a copy of the source. The
heading claim above is therefore kept, not struck. The third-party-prose limit in
the section above is unchanged and applies to these passages as it does to the
corpus.)*

*(2026-09-23: three of the 98 passages are also tracked, split into their verbatim
segments, in `../labels/answering-passage-segments.jsonl`: the composite passages for
q031, q033 and q035, per [`attribution-spec.md`](attribution-spec.md) §5.1. No new corpus
text: each segment is part of a passage already counted above.)*

*(2026-09-23, later: one passage **beyond the 98** is now tracked, the corrected answering
passage for q032 / `2023-28384`, in [`label-corrections.md`](label-corrections.md) and
`../labels/answering-passage-corrections.jsonl`. It is new corpus text, a quotation selected
as evidence on the same footing as the 98. The row's copied passage in the sheet is one of
the 98 and is unchanged.)*

This keeps the repository's own licence story simple: it holds work authored
here, plus checksums of material fetched from elsewhere.

## Fetchability

Recorded alongside the licence because **both checks are required and they are
independent**. A licence says what a reader may *do* with the data; fetchability
says whether they can *obtain* it at all.

- `https://www.govinfo.gov/bulkdata/...` — **HTTP 200, no credential**, verified
  2026-08-11 by anonymous request.
- `https://api.govinfo.gov/collections` — **HTTP 401 `API_KEY_MISSING`**, verified
  the same day. The API requires a registered api.data.gov key.

The fetch script therefore uses the Bulk Data Repository exclusively. Porting it
to the API would break anonymous reproducibility while continuing to work for
whoever holds a key — a failure that would not surface for the person who
introduced it.

## Candidates checked and not selected

All licence-checked from source on **2026-08-11**, recorded so the decision is
not re-litigated from memory.

| Candidate | Licence | Source checked | Outcome |
|---|---|---|---|
| **Federal Register (govinfo)** | Public domain (17 U.S.C. 105) | [govinfo.gov/about/policies](https://www.govinfo.gov/about/policies) | **Selected** |
| arXiv abstracts | CC0 1.0 — metadata only, **not** full text | [arXiv API terms](https://info.arxiv.org/help/api/tou.html) | Declined on fit: an abstract is a single passage with nothing to chunk |
| Wikipedia | CC BY-SA 4.0 + GFDL | [dumps.wikimedia.org/legal.html](https://dumps.wikimedia.org/legal.html) | Declined on fit: universal pretraining contamination inflates recall |
| Stack Exchange | CC BY-SA 4.0 | [archive.org item](https://archive.org/details/stackexchange) | **Eliminated on fetchability** — dumps moved behind a login in 2024; archive copy frozen at 2024-04-02 |

Stack Exchange is the reason both checks exist. Its licence passes without
qualification and it was the **strongest** candidate on structure, being the only
one carrying natural query–answer pairs. A licence-only review would have
selected it, and the failure would have surfaced only once someone tried to run
the fetch from a clean checkout — after labelling effort had been spent.

## Revisit if

The third-party-material carve-out turns out to bite **text** and not only
images — that is, if a sampled document is found carrying embedded third-party
prose that text-only extraction does not exclude. The corpus would then need
either a filtering rule with its own verification, or replacement by arXiv
abstracts, the fallback with the cleanest licence.
