#!/usr/bin/env python3
"""Check a hand-written query file without disclosing its contents.

    python3 scripts/validate_queries.py

Why this exists
---------------
The standing rule -- every query is hand-written by a person, none lifted from
corpus text -- is enforced by discipline and nothing else. Discipline is not a
check. This file is the executable part of it, and it is deliberately built so
the author can run it on their own drafts and paste the output to anyone,
including a model, without the queries themselves leaking.

**No output line of this script contains query text.** Findings are reported by
`query_id` and by diagnostic only. `tests/test_validate_queries.py` asserts that
property directly rather than trusting it, because it is the whole point.

What it reaches, and what it does not
-------------------------------------
The corpus-overlap check catches **verbatim lifting**: a run of `--ngram` or
more consecutive tokens that appears somewhere in the corpus. That is a real
class and it is the class a tired author actually falls into.

It cannot reach three others, stated here so a passing run is not mistaken for
a clean bill of health:

  1. **Paraphrase.** A query reworded from a document passes every check here.
  2. **Read-then-write.** Opening a document and then composing a query it
     answers leaves no lexical trace at all.
  3. **Whether the query is any good.** Nothing here judges whether a query is
     a real information need, only whether it is structurally sound.

Failures versus warnings
------------------------
FAIL is unambiguous and blocks: malformed JSON, duplicate ids, duplicate query
text, empty fields, a query with no indexable term, or fewer queries than the
bar. WARN is a heuristic worth a human look and blocks nothing -- false
positives are expected and a warning is not a defect.

No dependencies outside the standard library, deliberately.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = REPO_ROOT / "data" / "corpus"
QUERIES_PATH = REPO_ROOT / "suites" / "queries.jsonl"

# docs/labelling-protocol.md section 1. Both bars must be met; this script can
# only see the query half.
MIN_QUERIES = 50

# Consecutive-token run that counts as verbatim overlap with the corpus. Six is
# long enough that natural question phrasing rarely reaches it and short enough
# to catch a lifted clause.
NGRAM = 6

# Occurrence bands for a verbatim corpus run. A run found once or twice is a
# distinctive passage and is the actual signature of lifting; a run found
# hundreds of times is stock phrasing an author would write independently.
RARE_OCCURRENCES = 2
COMMON_OCCURRENCES = 20

# Below this many tokens a query is usually a keyword string rather than a
# stated information need.
MIN_TOKENS = 4
MAX_TOKENS = 40

# Presence of function words distinguishes a question from a keyword string.
# Not a stoplist -- nothing is removed anywhere, this is only a shape test.
FUNCTION_WORDS = frozenset(
    """a an the of to in for on by with from at as is are was were be been
    what which who whom whose when where why how does do did can could should
    would will must may might has have had that this these those and or not
    about into over under between during before after than if any""".split()
)

QUESTION_OPENERS = frozenset(
    "what which who whom whose when where why how does do did can could is are "
    "was were should would will must may might has have had".split()
)


def tokenize(text: str) -> list[str]:
    """Identical tokenizer to pool_candidates, imported rather than copied."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import pool_candidates

    return pool_candidates.tokenize(text)


# --- loading ----------------------------------------------------------------


def read_queries(path: Path) -> tuple[list[dict], list[str]]:
    """Return (queries, fatal errors). Never raises on bad content."""
    errors: list[str] = []
    queries: list[dict] = []
    if not path.exists():
        return [], [f"FAIL  file not found: {path}"]

    seen_ids: set[str] = set()
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"FAIL  line {lineno}: not valid JSON ({exc.msg})")
            continue
        if not isinstance(record, dict):
            errors.append(f"FAIL  line {lineno}: expected a JSON object")
            continue
        missing = [f for f in ("query_id", "query") if not str(record.get(f, "")).strip()]
        if missing:
            errors.append(f"FAIL  line {lineno}: missing or empty {', '.join(missing)}")
            continue
        extra = set(record) - {"query_id", "query"}
        if extra:
            errors.append(
                f"FAIL  line {lineno}: unexpected field(s) {', '.join(sorted(extra))}"
            )
            continue
        qid = str(record["query_id"]).strip()
        if qid in seen_ids:
            errors.append(f"FAIL  line {lineno}: duplicate query_id '{qid}'")
            continue
        seen_ids.add(qid)
        queries.append({"query_id": qid, "query": str(record["query"]).strip(), "line": lineno})
    return queries, errors


# --- checks -----------------------------------------------------------------


def check_structure(queries: list[dict]) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    warnings: list[str] = []

    normalised: dict[tuple[str, ...], str] = {}
    for query in queries:
        tokens = tokenize(query["query"])
        key = tuple(tokens)
        if not tokens:
            failures.append(f"FAIL  {query['query_id']}: no indexable terms")
            continue
        if key in normalised:
            # Identical *after tokenization*, which is the comparison that
            # matters: two queries with the same token sequence retrieve the
            # same candidates and cannot be told apart by any retriever here.
            # Single-character tokens are dropped, so queries differing only by
            # a lone digit or letter collide -- "section 5" and "section 8" both
            # reduce to ("section",).
            failures.append(
                f"FAIL  {query['query_id']}: identical to {normalised[key]} after tokenization"
                " -- no retriever here can tell them apart"
            )
            continue
        normalised[key] = query["query_id"]

        if len(tokens) < MIN_TOKENS:
            warnings.append(
                f"WARN  {query['query_id']}: {len(tokens)} tokens (under {MIN_TOKENS})"
                " -- reads as a keyword string rather than a question"
            )
        elif len(tokens) > MAX_TOKENS:
            warnings.append(
                f"WARN  {query['query_id']}: {len(tokens)} tokens (over {MAX_TOKENS})"
                " -- may be several questions in one"
            )
        if not (set(tokens) & FUNCTION_WORDS):
            warnings.append(
                f"WARN  {query['query_id']}: no function words"
                " -- keyword-shaped queries flatter the lexical baseline"
            )
    return failures, warnings


def check_corpus_overlap(queries: list[dict], corpus_dir: Path, ngram: int) -> list[str]:
    """Flag queries containing a run of `ngram` tokens found verbatim in the corpus."""
    windows: dict[tuple[str, ...], str] = {}
    for query in queries:
        tokens = tokenize(query["query"])
        for start in range(len(tokens) - ngram + 1):
            windows.setdefault(tuple(tokens[start : start + ngram]), query["query_id"])
    if not windows:
        return []

    hits: dict[str, int] = {}
    for path in sorted(corpus_dir.glob("*.txt")):
        tokens = tokenize(path.read_text(errors="replace"))
        for start in range(len(tokens) - ngram + 1):
            window = tuple(tokens[start : start + ngram])
            qid = windows.get(window)
            if qid is not None:
                hits[qid] = hits.get(qid, 0) + 1

    # Occurrence count inverts the meaning, which is the opposite of how a raw
    # "found in the corpus" warning reads. A run appearing hundreds of times is
    # stock regulatory phrasing that any author would produce independently. A
    # run appearing once or twice is a distinctive passage, and that is what
    # lifting actually looks like. Sorted rarest first, so the informative ones
    # are at the top rather than buried among boilerplate.
    findings = []
    for qid, count in sorted(hits.items(), key=lambda kv: (kv[1], kv[0])):
        plural = "s" if count != 1 else ""
        if count <= RARE_OCCURRENCES:
            verdict = (
                f"DISTINCTIVE -- appears only {count} time{plural} in 6,835 documents."
                " This is what lifting looks like; re-check this one against how you"
                " wrote it"
            )
        elif count <= COMMON_OCCURRENCES:
            verdict = f"uncommon ({count} occurrences) -- worth a glance"
        else:
            verdict = (
                f"boilerplate ({count} occurrences) -- stock regulatory phrasing,"
                " almost certainly not lifted"
            )
        findings.append(f"WARN  {qid}: {ngram}-token run found verbatim; {verdict}")
    return findings


def summarise(queries: list[dict]) -> list[str]:
    """Aggregate shape only. Nothing here identifies an individual query."""
    lengths = [len(tokenize(q["query"])) for q in queries]
    openers = Counter(
        tokenize(q["query"])[0] in QUESTION_OPENERS for q in queries if tokenize(q["query"])
    )
    return [
        f"queries            {len(queries)}  (bar: {MIN_QUERIES})",
        f"tokens per query   min {min(lengths)}  median {int(statistics.median(lengths))}"
        f"  max {max(lengths)}",
        f"question-shaped    {openers[True]} of {len(queries)}"
        "  (opens with an interrogative)",
        f"pairs at depth 10  up to {len(queries) * 10}  (bar: 150)",
    ]


# --- entry point ------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--queries", default=str(QUERIES_PATH))
    parser.add_argument("--ngram", type=int, default=NGRAM)
    parser.add_argument(
        "--skip-corpus-check",
        action="store_true",
        help="skip the verbatim-overlap scan (~6s over the full corpus at 50 queries)",
    )
    args = parser.parse_args()

    path = Path(args.queries)
    queries, failures = read_queries(path)

    if queries:
        structural_failures, warnings = check_structure(queries)
        failures.extend(structural_failures)
    else:
        warnings = []

    if len(queries) < MIN_QUERIES:
        failures.append(
            f"FAIL  {len(queries)} queries, bar is {MIN_QUERIES}"
            f" -- {MIN_QUERIES - len(queries)} more needed"
        )

    if queries and not args.skip_corpus_check:
        if not CORPUS_DIR.exists():
            warnings.append(f"WARN  corpus not found at {CORPUS_DIR}, overlap check skipped")
        else:
            print(f"Scanning {len(list(CORPUS_DIR.glob('*.txt')))} documents for verbatim"
                  f" {args.ngram}-token overlap...")
            warnings.extend(check_corpus_overlap(queries, CORPUS_DIR, args.ngram))

    print(f"\n{path}")
    if queries:
        for line in summarise(queries):
            print(f"  {line}")

    if failures:
        print(f"\n{len(failures)} failure(s):")
        for line in failures:
            print(f"  {line}")
    if warnings:
        print(f"\n{len(warnings)} warning(s) -- review, but they block nothing:")
        for line in warnings:
            print(f"  {line}")

    if failures:
        print("\nNOT READY.")
        return 1
    print("\nReady to pool: python3 scripts/pool_candidates.py pool")
    return 0


if __name__ == "__main__":
    sys.exit(main())
