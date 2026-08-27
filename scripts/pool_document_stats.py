#!/usr/bin/env python3
"""Per-document length and header stats for the pooled documents, re-derivable.

Two subcommands:

    stats    emit labels/doc-lengths.csv -- one row per pooled document, with
             its word count, whether it crosses the protocol's long-document
             threshold, and whether it carries a SUMMARY header
    verify   re-derive the table and compare to the committed file, exiting
             non-zero on any drift

Why this file exists
--------------------
The labelling protocol's section 3a scopes two rules to documents **over 5,000
words**: a negative label must record the search terms tried, and the ~10-minute
time-box applies. The labelling sheet carries no length, so the labeller had no
way to tell which rows those rules govern -- a rule scoped to a threshold nobody
can evaluate is applied by eye, unevenly, and unauditably afterwards.

Why a side file rather than a column on the sheet
-------------------------------------------------
The blank sheet is committed as the state the labeller was presented with;
editing it after the fact destroys that record. Section 5 also withholds rank
and score from the sheet, because showing the retriever's own ordering anchors
the judgement to the thing being measured.

Word count is a weaker case than rank -- it is not the retriever's output, and
it is already visible to anyone who opens the document -- but it *is* correlated
with BM25's length normalisation, so it is kept off the sheet and out of the
per-row eyeline. This file makes the threshold exact when consulted; it does not
put a number beside every judgement.

The SUMMARY predicate, stated rather than assumed
-------------------------------------------------
Extraction flows each document into a single line, so line-anchored patterns
(`^SUMMARY`) match nothing at all and silently report zero. The marker used here
is the literal uppercase `SUMMARY:` within the first HEADER_WINDOW_CHARS
characters:

  * uppercase with a colon is the Federal Register header marker, and
    distinguishes the header from prose such as "provides summary descriptions"
  * a window keeps it a *header* claim rather than an anywhere-in-document one

The count is insensitive to the window between 2,000 and 12,000 characters.

Recorded so it is not re-litigated: an earlier ad-hoc check reported 305 of 334
pooled documents and 114 of 124 long ones. That check's predicate was never
written down and no matcher tried here reproduces both figures. This script's
numbers are what the named predicate yields; the difference is one document in
each count and does not move the rounded percentage or the guidance that a
SUMMARY header is the fastest legitimate way to settle grade 0 on a long rule.

No dependencies outside the standard library, deliberately.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# --- configuration ----------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = REPO_ROOT / "data" / "corpus"
MANIFEST_PATH = REPO_ROOT / "manifests" / "corpus-manifest.json"
# Both committed pools, because the table is one union covering both. A default
# of pool-bm25 alone was correct while phase 1 was the only pool and became a
# defect on 2026-08-27, when the table was extended and `verify` began reporting
# the 303 phase-2 rows as "in committed table but not re-derived".
POOL_PATHS = [
    REPO_ROOT / "suites" / "pool-bm25.json",
    REPO_ROOT / "suites" / "pool-dense.json",
]

# The protocol's section 3a threshold. Strictly greater than: a document of
# exactly 5,000 words is not "over 5,000 words". Changing this changes which
# judgements owe a search-term note, so treat it as a protocol edit.
LONG_DOC_WORDS = 5000

# How far into a document the SUMMARY marker still counts as a header.
HEADER_WINDOW_CHARS = 2000

SUMMARY_MARKER = "SUMMARY:"

# Reported alongside SUMMARY because section 3a quotes rates for these too, and
# they carried the same defect: quoted, but not re-derivable under any recorded
# predicate. Only SUMMARY gets a column -- it is the one the guidance keys on.
REPORTED_MARKERS = ("SUMMARY:", "ACTION:", "DATES:")

# What belongs on this table is a fact about the document. `judgements` was here
# until 2026-08-27 and was never one: it counts how many times a *pool* drew the
# document, so its value depends on which pools you ask about. With one table
# spanning two pools it could not be stored consistently -- the 63 documents both
# pools contain would carry a phase-1 count that a union rebuild contradicts.
# It is derived at run time instead, by `judgement_counts`.
FIELDNAMES = ["doc_id", "words", "over_5000_words", "has_summary_header"]


# --- loading ----------------------------------------------------------------


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    if not path.exists():
        sys.exit(f"manifest not found: {path}")
    return json.loads(path.read_text())


def load_pool(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"pool not found: {path}")
    return json.loads(path.read_text())


def document_text(doc_id: str) -> str:
    path = CORPUS_DIR / f"{doc_id}.txt"
    if not path.exists():
        sys.exit(
            f"corpus document not found: {path}\n"
            "The corpus is gitignored. Run scripts/fetch_corpus.py first."
        )
    return path.read_text(errors="replace")


# --- the two derived properties ---------------------------------------------


def has_summary_header(text: str) -> bool:
    """True when the document carries a SUMMARY header near the top.

    Deliberately not a case-insensitive or line-anchored match -- see the module
    docstring for why each of those is wrong here.
    """
    return SUMMARY_MARKER in text[:HEADER_WINDOW_CHARS]


def is_long(words: int) -> bool:
    return words > LONG_DOC_WORDS


def marker_rates(doc_ids: list[str]) -> dict[str, int]:
    """How many of the given documents carry each reported header marker."""
    counts = dict.fromkeys(REPORTED_MARKERS, 0)
    for doc_id in doc_ids:
        head = document_text(doc_id)[:HEADER_WINDOW_CHARS]
        for marker in REPORTED_MARKERS:
            if marker in head:
                counts[marker] += 1
    return counts


# --- building ---------------------------------------------------------------


def judgement_counts(pools: list[dict]) -> dict[str, int]:
    """How many judgements each document carries, summed across the pools given.

    Derived, never stored. A document drawn by both pools carries the sum, and a
    caller asking about one pool gets that pool's count -- which is exactly why
    this cannot live in the table.
    """
    counts: dict[str, int] = {}
    for pool in pools:
        for record in pool["records"]:
            counts[record["doc_id"]] = counts.get(record["doc_id"], 0) + 1
    return counts


def build_rows(pools: list[dict], manifest: dict) -> list[dict]:
    """One row per distinct pooled document, sorted by doc_id.

    Word counts come from the committed manifest rather than being recomputed,
    so this table cannot disagree with the corpus figures derived from it.

    Takes every pool the table covers. Passing one pool rebuilds only that pool's
    documents, which is what made a single-pool `verify` report the other pool's
    rows as missing.
    """
    words_by_id = {doc["id"]: doc["words"] for doc in manifest["documents"]}
    pooled = judgement_counts(pools)

    rows = []
    for doc_id in sorted(pooled):
        if doc_id not in words_by_id:
            sys.exit(f"pooled document missing from manifest: {doc_id}")
        words = words_by_id[doc_id]
        rows.append(
            {
                "doc_id": doc_id,
                "words": words,
                "over_5000_words": "yes" if is_long(words) else "no",
                "has_summary_header": "yes"
                if has_summary_header(document_text(doc_id))
                else "no",
            }
        )
    return rows


def write_rows(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def report(
    rows: list[dict],
    pool_pairs: int,
    rates: dict[str, int] | None = None,
    judgements: dict[str, int] | None = None,
) -> None:
    """`judgements` is the derived cross-reference, passed in rather than read
    off the rows. It is what §3a's note obligation is counted from."""
    long_rows = [r for r in rows if r["over_5000_words"] == "yes"]
    counts = judgements or {}
    long_judgements = sum(counts.get(r["doc_id"], 0) for r in long_rows)
    with_summary = sum(1 for r in rows if r["has_summary_header"] == "yes")
    long_with_summary = sum(1 for r in long_rows if r["has_summary_header"] == "yes")

    def pct(part: int, whole: int) -> str:
        return f"{100.0 * part / whole:.1f}%" if whole else "n/a"

    print(f"\nPooled documents: {len(rows)}   judgements: {pool_pairs}")
    print(
        f"  over {LONG_DOC_WORDS:,} words: {len(long_rows)} documents "
        f"({pct(len(long_rows), len(rows))}), carrying {long_judgements} judgements "
        f"({pct(long_judgements, pool_pairs)})"
    )
    print(
        f"  SUMMARY header (literal '{SUMMARY_MARKER}' in first "
        f"{HEADER_WINDOW_CHARS:,} chars):"
    )
    print(
        f"    all pooled: {with_summary} of {len(rows)} ({pct(with_summary, len(rows))})"
    )
    print(
        f"    long only:  {long_with_summary} of {len(long_rows)} "
        f"({pct(long_with_summary, len(long_rows))})"
    )
    if rates:
        print("  other header markers, all pooled:")
        for marker, count in rates.items():
            print(f"    {marker:<10} {count} of {len(rows)} ({pct(count, len(rows))})")


# --- subcommands ------------------------------------------------------------


def _pools(args: argparse.Namespace) -> tuple[list[dict], list[Path]]:
    paths = [Path(p) for p in (args.pool or [str(p) for p in POOL_PATHS])]
    return [load_pool(path) for path in paths], paths


def do_stats(args: argparse.Namespace) -> int:
    pools, paths = _pools(args)
    manifest = load_manifest()
    rows = build_rows(pools, manifest)
    pairs = sum(len(pool["records"]) for pool in pools)

    out = Path(args.out)
    write_rows(rows, out)
    print(f"Pools: {', '.join(str(p) for p in paths)}")
    report(rows, pairs, marker_rates([r["doc_id"] for r in rows]), judgement_counts(pools))
    print(f"\n  wrote {out}")
    return 0


def do_verify(args: argparse.Namespace) -> int:
    """Re-derive the table and compare to the committed file.

    A table nobody recomputes is a claim, not a check -- and the figures in this
    one are quoted in the plan and the protocol.
    """
    committed_path = Path(args.out)
    if not committed_path.exists():
        sys.exit(f"doc-lengths table not found: {committed_path}")
    committed = read_rows(committed_path)

    pools, paths = _pools(args)
    manifest = load_manifest()
    print(
        f"Re-deriving {committed_path} from {', '.join(str(p) for p in paths)}, "
        "the manifest and the local corpus..."
    )
    rebuilt = build_rows(pools, manifest)

    failures: list[str] = []
    committed_ids = [r["doc_id"] for r in committed]
    rebuilt_ids = [r["doc_id"] for r in rebuilt]
    for doc_id in sorted(set(committed_ids) - set(rebuilt_ids)):
        failures.append(f"in committed table but not re-derived: {doc_id}")
    for doc_id in sorted(set(rebuilt_ids) - set(committed_ids)):
        failures.append(f"re-derived but not in committed table: {doc_id}")

    rebuilt_by_id = {r["doc_id"]: r for r in rebuilt}
    for row in committed:
        other = rebuilt_by_id.get(row["doc_id"])
        if other is None:
            continue
        for field in FIELDNAMES[1:]:
            if row[field] != str(other[field]):
                failures.append(
                    f"{row['doc_id']}: {field} committed {row[field]!r} "
                    f"!= re-derived {str(other[field])!r}"
                )

    if failures:
        print(f"\nFAILED -- {len(failures)} discrepancies:")
        for line in failures[:40]:
            print(f"  {line}")
        if len(failures) > 40:
            print(f"  ... and {len(failures) - 40} more")
        return 1

    pairs = sum(len(pool["records"]) for pool in pools)
    report(rebuilt, pairs, marker_rates([r["doc_id"] for r in rebuilt]), judgement_counts(pools))
    print(f"\nTable re-derived and matching: {len(committed)} documents.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    stats = sub.add_parser(
        "stats", help="emit the per-document length and header table"
    )
    stats.add_argument(
        "--pool",
        action="append",
        help="committed candidate pool; repeatable, defaults to every committed pool",
    )
    stats.add_argument(
        "--out", default="labels/doc-lengths.csv", help="table output path"
    )
    stats.set_defaults(func=do_stats)

    verify = sub.add_parser(
        "verify", help="re-derive the table and compare to the committed file"
    )
    verify.add_argument(
        "--pool",
        action="append",
        help="committed candidate pool; repeatable, defaults to every committed pool",
    )
    verify.add_argument(
        "--out", default="labels/doc-lengths.csv", help="committed table to check"
    )
    verify.set_defaults(func=do_verify)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
