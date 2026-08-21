# Corpus integrity incident, 2026-08-20

Three corpus documents were modified on disk during a roughly six-hour window on
2026-08-20. The corpus is meant to be frozen: `manifests/corpus-manifest.json`
pins a SHA-256 for all 6,835 documents, and the manifest's own slice note says a
published historical quarter "cannot drift under the relevance labels."

Detected 2026-08-21, during the criterion-2 checkpoint. Fully recovered the same
day. No label changed.

## What changed

| Document | Change | Position | On disk at |
|---|---|---|---|
| `2024-02175` | one space inserted | offset 0 | 2026-08-20 16:12:41 |
| `2024-03351` | the characters `fz` inserted | offset 0 | 2026-08-20 10:35:16 |
| `2024-05831` | 317 characters deleted, one contiguous run | offset 3073 | 2026-08-20 16:15:07 |

The first two are single stray characters at the very start of the file, with no
effect on meaning. The third removed a whole sentence and the tail of the one
before it — a passage about the Essential Public Health Services being folded
into the HHS Healthy People initiatives from 2010.

## Window

`scripts/fetch_corpus.py verify` reported **0 mismatches** on 2026-08-19 at 09:56
and again on 2026-08-20 at **09:20**, both recorded in session transcripts. The
three files carry modification times of 10:35, 16:12 and 16:15 that same day. So
the corpus was intact at 09:20 and had drifted by the end of the day.

## Origin: unresolved

No `Write` or `Edit` tool call against any corpus path appears in either
2026-08-20 session transcript, and no Bash command in them touches these files.
Whatever wrote them did so outside any recorded tool call.

**The Layer A `PostToolUse` `Write|Edit` hook is ruled out**, on four independent
grounds:

1. **Mechanism.** `clean_text.py` strips invisible characters and rewrites exotic
   spaces one-for-one. It has no path that inserts characters, and two of these
   three files gained characters.
2. **Measured.** Run `--in-place` on a copy of `2024-05831.txt`, it returned the
   file byte-identical — 65,280 characters and 65,438 bytes before and after.
3. **It never received the path.** The hook acts on the `file_path` of a Write or
   Edit, and no such call named a corpus file.
4. **Wrong content.** The hook removes invisible Unicode. It does not insert
   ASCII letters, which is what `fz` is.

Ruling the hook out does not identify what did it. The shape of all three edits —
stray characters at a file's start, one deleted selection mid-document — is what
hand editing in a text editor looks like, but that is inference from the shape,
not evidence of an actor.

## Effect on the relevance set: none

Five sheet rows draw on the three documents: `q033/2024-03351` (1),
`q038/2024-02175` (0), `q038/2024-05831` (0), `q039/2024-02175` (1),
`q039/2024-05831` (1).

For `2024-02175` and `2024-03351` the drift is one or two junk characters ahead
of the first word, so no judgement could turn on it.

`2024-05831` is the only document that lost content, and **both of its rows were
reviewed by hand against the recovered passage** and confirmed unchanged — q038
stays 0, q039 stays 1. The deleted passage contains none of the search terms
q038's stopping-rule note records (`CDC`, `ENFORCE`, `REGULATE` are all absent
from it), and the document is an Indian Health Service funding announcement
rather than a CDC one.

**No entry is owed to [`label-corrections.md`](label-corrections.md)** — that file
records label changes, and no label value moved.

## How it was caught, and how weak that is

`scripts/pool_candidates.py verify` failed first, reporting that q039's pool held
`2024-05831` where re-derivation produced `2024-05826`. The 317 deleted characters
had lowered that document's BM25 score enough to drop it out of the top-*k*.
`scripts/fetch_corpus.py verify` then named all three drifted documents.

**Only one of the three moved pool membership.** The other two drifted straight
past pool verify, which is the 2026-08-18 caveat exactly: a clean
`pool_candidates.py verify` cannot detect corpus drift that does not move pool
membership. Had `2024-05831` not been the file that lost content, this would have
gone unnoticed.

**A separate weakness, found while checking this.** `fetch_corpus.py verify`
prints `corpus_sha256 : OK` even when it has just reported mismatches, because it
recomputes that digest from the manifest's own recorded pairs rather than from
what is on disk. The per-document loop is what does the real work; the digest line
asserts nothing.

## Recovery

The three source ZIPs cached in `data/cache/` still match the SHA-256 pinned for
them in the manifest. Re-extracting each affected document through
`fetch_corpus.parse_issue` reproduced its manifest checksum exactly, and those
texts were written back over the drifted files.

After the restore:

- `fetch_corpus.py verify` — 6,835 checksums re-derived, **0 mismatches**, exit 0
- `pool_candidates.py verify` — **500 pairs, digests equal**, exit 0
- all 51 rows labelled 2 still carry an answering passage found **verbatim** in
  its document
- 81 tests green
