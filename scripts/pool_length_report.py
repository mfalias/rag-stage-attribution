#!/usr/bin/env python3
"""Compare the length distribution of two pools' documents.

**This exists because a decision depends on it.** The 2026-08-26 chunking
decision took max-over-chunks knowing it structurally advantages documents with
more chunks, and declined to pre-correct with a normalisation formula on the
grounds that any formula chosen then would be an unvalidated assumption. What
stands in for the formula is a measurement after the fact, and its `Revisit if`
reads: *if the length distribution of newly-surfaced documents does not show
meaningfully more diversity than phase-1's 3.6x skew, normalisation or a
rank-based chunk-level approach become live options.*

A check that lives only in a decision entry is a check somebody has to remember.
This is the executable form, so the phase-2 run report cannot omit it.

    pool_length_report.py --phase1 suites/pool-bm25.json --phase2 suites/pool-dense.json

Reports medians, the skew against the corpus median, and the quartile spread.
**It does not decide whether the condition fired** -- it prints what the
condition is about and leaves the judgement to the review, because "meaningfully
more diversity" is not a threshold anyone has defined and inventing one here
would repeat the mistake the decision avoided.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOKENS = REPO_ROOT / "labels" / "doc-token-counts.csv"


def _lengths(pool_path: Path, words: dict[str, int]) -> list[int]:
    pool = json.loads(pool_path.read_text())
    docs = sorted({r["doc_id"] for r in pool["records"]})
    missing = [d for d in docs if d not in words]
    if missing:
        sys.exit(f"{pool_path}: {len(missing)} pooled documents absent from the length table")
    return sorted(words[d] for d in docs)


def _describe(name: str, lengths: list[int], corpus_median: float) -> dict:
    q = statistics.quantiles(lengths, n=4) if len(lengths) > 3 else [0, 0, 0]
    return {
        "pool": name,
        "documents": len(lengths),
        "median": statistics.median(lengths),
        "skew_vs_corpus": statistics.median(lengths) / corpus_median,
        "q1": q[0],
        "q3": q[2],
        "iqr_ratio": (q[2] / q[0]) if q[0] else float("inf"),
        "min": lengths[0],
        "max": lengths[-1],
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--phase1", required=True)
    p.add_argument("--phase2", required=True)
    p.add_argument("--lengths", default=str(TOKENS))
    p.add_argument("--column", default="words", help="'words' or 'tokens'")
    args = p.parse_args()

    import csv

    with open(args.lengths, newline="") as fh:
        words = {r["doc_id"]: int(r[args.column]) for r in csv.DictReader(fh)}
    corpus_median = statistics.median(words.values())

    rows = [
        _describe("phase 1 (BM25)", _lengths(Path(args.phase1), words), corpus_median),
        _describe("phase 2 (dense)", _lengths(Path(args.phase2), words), corpus_median),
    ]
    print(f"corpus median: {corpus_median:,.0f} {args.column}\n")
    print(f"{'pool':<18}{'docs':>7}{'median':>10}{'skew':>8}{'q1':>10}{'q3':>10}{'q3/q1':>8}{'max':>10}")
    for r in rows:
        print(
            f"{r['pool']:<18}{r['documents']:>7,}{r['median']:>10,.0f}{r['skew_vs_corpus']:>7.2f}x"
            f"{r['q1']:>10,.0f}{r['q3']:>10,.0f}{r['iqr_ratio']:>8.2f}{r['max']:>10,}"
        )
    print(
        "\nThe question this is for: does phase 2 surface a *more diverse* length mix "
        "than phase 1's skew, or does max-over-chunks reinforce it? Judgement belongs "
        "to the review, not to this script -- no threshold is defined and inventing "
        "one here would be the assumption the decision declined to make."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
