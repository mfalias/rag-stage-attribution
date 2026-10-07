#!/usr/bin/env python3
"""Build the candidate pool that hand-labelling draws from, and re-derive it.

Two subcommands:

    pool     score every corpus document against every hand-written query and
             emit the top-`depth` candidates per query, plus a labelling sheet
    verify   re-derive the pool from the committed queries and corpus and
             compare to the committed pool file, exiting non-zero on any drift

Why a pool exists at all
------------------------
The corpus holds 6,835 documents. Exhaustive judgement -- reading every
document for every query -- is not reachable by hand, and the project's
standing rule forbids the cheap alternative of writing a query *from* a
document, because such a query is one that document is guaranteed to answer.

So candidates are pooled by a retriever, as TREC does. This has a known and
unavoidable cost, stated here rather than discovered later: **a relevant
document that no pooling system surfaces can never be labelled relevant, so
measured recall is bounded by the pool, not by the corpus.** The mitigation is
pooling from more than one system, which is why this script takes a `--system`
name and why the protocol declares two phases before either has run.

Why BM25 for phase 1
--------------------
It is lexical, deterministic, costs nothing to run, and needs no embedding
model -- so phase 1 labelling starts without waiting on a model choice that is
still open. It is *not* neutral: a BM25-only pool would bias every later
baseline-vs-dense comparison toward the lexical side, since the dense
retriever would be scored against candidates BM25 chose. Phase 2 exists to
close that gap before the suites are frozen.

Ordering is withheld from the labeller
--------------------------------------
The labelling sheet presents each query's candidates in a seeded shuffle with
rank and score removed. Showing the retriever's ordering to the person judging
relevance would anchor the judgements to the thing being measured. This mirrors
`text-to-sql-eval-harness`, where the review file withheld the engine's label
for the same reason.

No dependencies outside the standard library, deliberately.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# --- configuration ----------------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import embeddings  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = REPO_ROOT / "data" / "corpus"
MANIFEST_PATH = REPO_ROOT / "manifests" / "corpus-manifest.json"
QUERIES_PATH = REPO_ROOT / "suites" / "queries.jsonl"
# Phase 1's judged pairs, committed at `a653aeb` on 2026-08-26 and unchanged since.
# `verify` resolves this automatically for a dense pool -- see `resolve_exclude`.
PHASE1_EXCLUDE = REPO_ROOT / "labels" / "phase1-labelled-pairs.jsonl"

# BM25 Okapi parameters. Pinned, not tuned. These are the standard defaults;
# changing either one changes which documents get labelled, which invalidates
# every judgement keyed to the old pool. Treat a change as a recorded decision
# and a re-pool, never as a tweak.
BM25_K1 = 1.2
BM25_B = 0.75

# Candidates per query per system. Fixed before any query exists, so it cannot
# be raised later to rescue a recall number. See docs/labelling-protocol.md.
POOL_DEPTH = 10

# Shuffle seed for the labelling sheet. Fixed here, before the draw, on the
# precedent of project 3's hand-check sample.
SHUFFLE_SEED = 20260812

# Lowercase, split on non-alphanumeric, drop single characters. No stemming and
# no stoplist: BM25's IDF term already discounts words that appear everywhere,
# and a hand-built stoplist is a tuning knob this stage should not have.
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1]


# --- inputs -----------------------------------------------------------------


class DuplicateQueryIds(SystemExit):
    """The query file repeats query ids. A SystemExit, so every caller that relies on the
    exit still exits. The message carries the count only, never an id, a path or a line
    number, because the query file holds withheld rows."""

    def __init__(self, count: int) -> None:
        super().__init__(f"duplicate query ids in the query file: {count}")
        self.count = count


class MissingDocumentVectors(SystemExit):
    """The embedding store has no vectors for some corpus documents. A SystemExit, as the
    exit it replaces. The message carries the count only, never a document id."""

    def __init__(self, count: int) -> None:
        super().__init__(f"documents with no stored vectors: {count}")
        self.count = count


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        sys.exit(f"manifest not found: {MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text())


def load_queries(path: Path) -> list[dict]:
    """Read the hand-written queries.

    Every query in this file is hand-written by a person. No query is lifted
    from corpus text, generated by a model, or taken from a benchmark. This
    script never writes to this file, and nothing here invents a query.
    """
    if not path.exists():
        sys.exit(
            f"queries not found: {path}\n"
            "Copy suites/queries.template.jsonl and write the queries by hand first;"
            " see docs/labelling-protocol.md."
        )
    queries: list[dict] = []
    seen: set[str] = set()
    duplicated: set[str] = set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            sys.exit(f"{path}:{lineno}: not valid JSON: {exc}")
        for field in ("query_id", "query"):
            if field not in record or not str(record[field]).strip():
                sys.exit(f"{path}:{lineno}: missing or empty '{field}'")
        qid = str(record["query_id"]).strip()
        if qid in seen:
            duplicated.add(qid)
            continue
        seen.add(qid)
        queries.append({"query_id": qid, "query": str(record["query"]).strip()})
    if duplicated:
        raise DuplicateQueryIds(len(duplicated))
    if not queries:
        sys.exit(f"{path}: no queries found")
    return queries


def load_excluded_pairs(path: Path | None) -> set[tuple[str, str]]:
    """(query_id, doc_id) pairs already labelled, so a later phase skips them."""
    if path is None:
        return set()
    if not path.exists():
        sys.exit(f"exclude file not found: {path}")
    pairs: set[tuple[str, str]] = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        pairs.add((str(record["query_id"]), str(record["doc_id"])))
    return pairs


def resolve_exclude(explicit: str | None, system: str) -> Path | None:
    """Which exclusion set `verify` should use, given the committed pool's system.

    An explicit `--exclude` always wins. Otherwise a **dense** pool defaults to
    `PHASE1_EXCLUDE`, because the phase-2 pool was built over newly-surfaced
    documents only (`docs/labelling-protocol.md` §4) and cannot be re-derived
    without phase 1's judged pairs. A BM25 pool defaults to nothing: phase 1 was
    pooled against the whole corpus and excludes no one.

    Why this is a default rather than a lookup the caller does: before it, a bare
    `verify --pool suites/pool-dense.json` failed with 197 discrepancies and a
    digest mismatch, and the failure was *correct* -- the association between the
    dense pool and its exclusion set lived only in whoever remembered to type the
    flag. A check whose passing depends on an unwritten argument is a check that
    reports a real failure for a reason unrelated to what it is testing.

    Scoped to `verify` deliberately. `pool` still requires the flag: building a
    pool is the act that decides what the exclusion set *is*, and defaulting it
    there would let a pool be constructed against a set nobody named.
    """
    if explicit is not None:
        return Path(explicit)
    if system == "bm25":
        return None
    if not PHASE1_EXCLUDE.exists():
        sys.exit(
            f"exclude file not found: {PHASE1_EXCLUDE}\n"
            f"  a dense pool cannot be re-derived without phase 1's judged pairs;\n"
            f"  regenerate with `labels_to_exclude.py write`, or pass --exclude explicitly"
        )
    return PHASE1_EXCLUDE


# --- scoring ----------------------------------------------------------------


def score_corpus(queries: list[dict], doc_ids: list[str]) -> dict[str, list[tuple[float, str]]]:
    """One pass over the corpus, scoring every document against every query.

    Only the union of query terms is counted per document, so memory stays flat
    in corpus size rather than holding a full inverted index.
    """
    query_terms = {q["query_id"]: tokenize(q["query"]) for q in queries}
    for qid, terms in query_terms.items():
        if not terms:
            sys.exit(f"query '{qid}' contains no indexable terms")
    vocabulary = sorted({term for terms in query_terms.values() for term in terms})

    doc_lengths: dict[str, int] = {}
    term_freqs: dict[str, dict[str, int]] = {}
    doc_freq: Counter[str] = Counter()

    for doc_id in doc_ids:
        text = (CORPUS_DIR / f"{doc_id}.txt").read_text(errors="replace")
        tokens = tokenize(text)
        doc_lengths[doc_id] = len(tokens)
        counts = Counter(tokens)
        present = {term: counts[term] for term in vocabulary if counts[term]}
        term_freqs[doc_id] = present
        doc_freq.update(present.keys())

    n_docs = len(doc_ids)
    avg_length = sum(doc_lengths.values()) / n_docs if n_docs else 0.0
    idf = {
        term: math.log(1.0 + (n_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
        for term in vocabulary
    }

    ranked: dict[str, list[tuple[float, str]]] = {}
    for query in queries:
        qid = query["query_id"]
        terms = query_terms[qid]
        scored: list[tuple[float, str]] = []
        for doc_id in doc_ids:
            freqs = term_freqs[doc_id]
            length = doc_lengths[doc_id]
            total = 0.0
            for term in terms:
                freq = freqs.get(term, 0)
                if not freq:
                    continue
                denominator = freq + BM25_K1 * (
                    1.0 - BM25_B + BM25_B * (length / avg_length if avg_length else 0.0)
                )
                total += idf[term] * (freq * (BM25_K1 + 1.0)) / denominator
            if total > 0.0:
                scored.append((total, doc_id))
        # Descending score, ties broken by ascending document id. The tie-break
        # is what makes the pool reproducible rather than merely repeatable.
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        ranked[qid] = scored
    return ranked


def score_corpus_dense(
    queries: list[dict],
    doc_ids: list[str],
    store: "embeddings.EmbeddingStore",
) -> dict[str, list[tuple[float, str]]]:
    """Rank every document against every query, reducing over the document's chunks.

    Returns the same shape as `score_corpus`, with the same tie-break, so
    `build_pool`, the labelling sheet and the judgement all stay document-level.
    That is deliberate: the protocol's relevance judgement is about documents, and
    moving it to chunks would invalidate phase 1.

    **Aggregation is max over a document's chunks** (decided 2026-08-26, recorded
    in the store's provenance and read from it rather than assumed here). Pooling
    is recall-oriented candidate generation: a false positive costs one cheap
    *not relevant* label, a false negative permanently excludes a document from
    the step that exists to catch what BM25 missed. Mean would dilute one
    answering passage across the chunks that do not answer it -- on a 27-chunk
    document, to a twenty-seventh.

    **Both matrices come from the store, never from the API.** A vendor embedding
    call is not promised to be bit-identical across invocations, so re-embedding
    at pool or verify time would make the pool a function of when it was built.

    The winning chunk is not returned. It is a scorer internal: putting it on the
    labelling sheet would anchor the labeller to a passage, which protocol §5
    exists to prevent.
    """
    if store.query_matrix is None or store.query_ids is None:
        sys.exit("embedding store carries no query vectors; re-run embed_corpus.py")
    if store.aggregation != "max":
        sys.exit(
            f"unsupported chunk aggregation '{store.aggregation}'. Only 'max' is "
            "implemented, and changing it is a recorded decision, not a flag."
        )

    stored_queries = set(store.query_ids)
    missing = [q["query_id"] for q in queries if q["query_id"] not in stored_queries]
    if missing:
        sys.exit(f"no stored query vector for: {', '.join(missing[:5])}")

    rows_for_doc = store.rows_for_doc()
    absent = [d for d in doc_ids if d not in rows_for_doc]
    if absent:
        raise MissingDocumentVectors(len(absent))

    # One flat row block, plus the document each row belongs to. Scoring every
    # chunk at once keeps this a single matrix multiply; the reduction is then a
    # grouped maximum over rows.
    flat_rows: list[int] = []
    owner: list[int] = []
    for position, doc_id in enumerate(doc_ids):
        for row in rows_for_doc[doc_id]:
            flat_rows.append(row)
            owner.append(position)
    chunk_matrix = store.matrix[flat_rows]
    owner_index = np.asarray(owner)
    query_index = {qid: i for i, qid in enumerate(store.query_ids)}

    ranked: dict[str, list[tuple[float, str]]] = {}
    for query in queries:
        qid = query["query_id"]
        sims = chunk_matrix @ store.query_matrix[query_index[qid]]
        best = np.full(len(doc_ids), -np.inf, dtype=np.float64)
        np.maximum.at(best, owner_index, sims)
        scored = [(float(score), doc_id) for score, doc_id in zip(best, doc_ids, strict=True)]
        # Identical tie-break to BM25: descending score, ascending document id.
        # Reproducible rather than merely repeatable.
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        ranked[qid] = scored
    return ranked


# --- artefacts --------------------------------------------------------------


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def pool_digest(records: list[dict]) -> str:
    """Content hash over pool membership, order-independent.

    Keyed on (query_id, doc_id) only. Scores are excluded deliberately: the
    membership is what the labelling covers, and a float's repr is not a stable
    thing to hash across platforms.
    """
    pairs = sorted((r["query_id"], r["doc_id"]) for r in records)
    return sha256_text("\n".join(f"{q}\t{d}" for q, d in pairs))


def _params_for(system: str, depth: int, store: "embeddings.EmbeddingStore | None") -> dict:
    """Provenance that describes the scorer that actually ran.

    A pool file is read later by someone deciding whether two pools are
    comparable. BM25 parameters on a dense pool are not merely noise -- they are
    a false answer to that question.
    """
    if system == "bm25":
        return {
            "bm25_k1": BM25_K1,
            "bm25_b": BM25_B,
            "depth": depth,
            "tokenizer": "lowercase [a-z0-9]+ tokens of length > 1; no stemming, no stoplist",
        }
    if store is None:  # pragma: no cover - build_pool exits before reaching here
        raise ValueError(f"dense system '{system}' needs an embedding store")
    return {"depth": depth, **store.provenance()}


def build_pool(
    queries: list[dict],
    system: str,
    depth: int,
    excluded: set[tuple[str, str]],
    manifest: dict,
    store: "embeddings.EmbeddingStore | None" = None,
) -> dict:
    """Score, take the top `depth` per query, and record how it was scored.

    `system` selects the scorer -- it is not a label. Before 2026-08-26 it was:
    `build_pool` always called BM25 and wrote `system` into the metadata, so a
    dense pool would have carried BM25 parameters and a BM25 tokenizer note
    describing scores neither had produced.
    """
    doc_ids = sorted(doc["id"] for doc in manifest["documents"])
    if system == "bm25":
        ranked = score_corpus(queries, doc_ids)
    else:
        if store is None:
            sys.exit(
                f"system '{system}' is a dense system and needs an embedding store; "
                "run scripts/embed_corpus.py first"
            )
        ranked = score_corpus_dense(queries, doc_ids, store)

    records: list[dict] = []
    shortfalls: list[str] = []
    for query in queries:
        qid = query["query_id"]
        kept = 0
        for score, doc_id in ranked[qid]:
            if kept >= depth:
                break
            if (qid, doc_id) in excluded:
                continue
            kept += 1
            records.append(
                {"query_id": qid, "doc_id": doc_id, "rank": kept, "score": round(score, 6)}
            )
        if kept < depth:
            shortfalls.append(f"{qid} ({kept} of {depth})")

    queries_blob = "\n".join(f"{q['query_id']}\t{q['query']}" for q in queries)
    return {
        "schema": "pool/1",
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "system": system,
        "params": _params_for(system, depth, store),
        "corpus_sha256": manifest["corpus"]["corpus_sha256"],
        "n_queries": len(queries),
        "queries_sha256": sha256_text(queries_blob),
        "excluded_pairs": len(excluded),
        "shortfalls": shortfalls,
        "pool_sha256": pool_digest(records),
        "records": records,
    }


def write_labelling_sheet(pool: dict, queries: list[dict], manifest: dict, path: Path) -> None:
    """Emit the blank sheet the labeller fills in.

    Rank and score are withheld and the rows are shuffled under a fixed seed,
    so the judgement is not anchored to the retriever's ordering.

    The `answering_passage` column is captured here rather than later because
    Now #3's attribution rule defines `retrieval_miss` as "the answering passage
    was not in the retrieved set". Without a recorded passage per fully-relevant
    document, that rule has no ground truth to compute against, and
    reconstructing it after the fact means re-reading every judged document.
    """
    by_id = {doc["id"]: doc for doc in manifest["documents"]}
    query_text = {q["query_id"]: q["query"] for q in queries}
    grouped: dict[str, list[dict]] = {}
    for record in pool["records"]:
        grouped.setdefault(record["query_id"], []).append(record)

    rng = random.Random(SHUFFLE_SEED)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "query_id",
                "query",
                "doc_id",
                "agency",
                "type",
                "issue",
                "subject",
                "path",
                "label",
                "answering_passage",
                "notes",
            ]
        )
        for query in queries:
            qid = query["query_id"]
            rows = list(grouped.get(qid, []))
            rng.shuffle(rows)
            for record in rows:
                doc = by_id[record["doc_id"]]
                writer.writerow(
                    [
                        qid,
                        query_text[qid],
                        doc["id"],
                        doc["agency"],
                        doc["type"],
                        doc["issue"],
                        doc["subject"],
                        f"data/corpus/{doc['id']}.txt",
                        "",
                        "",
                        "",
                    ]
                )


# --- commands ---------------------------------------------------------------


def _load_store(args: argparse.Namespace, system: str | None = None):
    """Read the embedding store, but only when the pooling system needs one."""
    system = system if system is not None else args.system
    if system == "bm25":
        return None
    manifest_path = Path(getattr(args, "embeddings", None) or embeddings.EMBEDDING_MANIFEST)
    try:
        return embeddings.EmbeddingStore.read(manifest_path)
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(str(exc))


def do_pool(args: argparse.Namespace) -> int:
    manifest = load_manifest()
    queries = load_queries(Path(args.queries))
    excluded = load_excluded_pairs(Path(args.exclude) if args.exclude else None)

    store = _load_store(args)

    print(f"Queries: {len(queries)}   corpus: {len(manifest['documents'])} documents")
    if excluded:
        print(f"Excluding {len(excluded)} already-labelled pairs")
    if args.system == "bm25":
        print(f"Scoring with BM25(k1={BM25_K1}, b={BM25_B}), depth {args.depth}...")
    else:
        print(
            f"Scoring with {store.model} ({store.dimension}d, cosine) from the stored "
            f"matrix, depth {args.depth}..."
        )

    pool = build_pool(queries, args.system, args.depth, excluded, manifest, store)

    out_pool = Path(args.out)
    out_pool.parent.mkdir(parents=True, exist_ok=True)
    out_pool.write_text(json.dumps(pool, indent=2) + "\n")
    write_labelling_sheet(pool, queries, manifest, Path(args.sheet))

    print(f"\nPooled {len(pool['records'])} candidate pairs across {pool['n_queries']} queries")
    print(f"  pool_sha256    {pool['pool_sha256']}")
    print(f"  queries_sha256 {pool['queries_sha256']}")
    print(f"  pool           {out_pool}")
    print(f"  labelling sheet {args.sheet}  (rank and score withheld, seeded shuffle)")
    if pool["shortfalls"]:
        print(f"\n  {len(pool['shortfalls'])} queries matched fewer than depth documents:")
        for line in pool["shortfalls"]:
            print(f"    {line}")
    return 0


def do_verify(args: argparse.Namespace) -> int:
    """Re-derive the pool and compare to the committed file.

    A pool whose membership nobody recomputes is a claim, not a check.
    """
    committed_path = Path(args.pool)
    if not committed_path.exists():
        sys.exit(f"pool not found: {committed_path}")
    committed = json.loads(committed_path.read_text())

    manifest = load_manifest()
    queries = load_queries(Path(args.queries))
    exclude_path = resolve_exclude(args.exclude, committed["system"])
    excluded = load_excluded_pairs(exclude_path)

    print(f"Re-deriving {committed_path} from {args.queries} and the local corpus...")
    if exclude_path is not None:
        how = "explicit --exclude" if args.exclude is not None else "default for a dense pool"
        print(f"  excluding {len(excluded)} pairs from {exclude_path} ({how})")
    store = _load_store(args, system=committed["system"])
    rebuilt = build_pool(
        queries, committed["system"], committed["params"]["depth"], excluded, manifest, store
    )

    failures: list[str] = []
    # For a dense pool the matrix digest is part of what is being verified: a
    # pool that follows from a *different* matrix than the one it names is not
    # the pool that was committed, even when every pair happens to match.
    for field in ("embedding_matrix_sha256", "embedding_query_matrix_sha256"):
        if field in committed.get("params", {}):
            if committed["params"][field] != rebuilt["params"].get(field):
                failures.append(
                    f"{field}: committed {committed['params'][field]} != "
                    f"rebuilt {rebuilt['params'].get(field)}"
                )
    # The chunk plan is checked separately from the matrix digest. A matrix can
    # match while the plan behind it differs only if the digest failed to bind
    # the offsets, which is the defect the 2026-08-26 binding closes -- so this
    # is the check that would notice if that binding ever regressed.
    committed_plan = (committed.get("params", {}).get("chunking") or {}).get("chunk_plan_sha256")
    rebuilt_plan = (rebuilt.get("params", {}).get("chunking") or {}).get("chunk_plan_sha256")
    if committed_plan is not None and committed_plan != rebuilt_plan:
        failures.append(f"chunk_plan_sha256: committed {committed_plan} != rebuilt {rebuilt_plan}")
    for field in ("corpus_sha256", "queries_sha256", "pool_sha256", "n_queries"):
        if committed.get(field) != rebuilt.get(field):
            failures.append(f"{field}: committed {committed.get(field)} != rebuilt {rebuilt.get(field)}")

    committed_pairs = {(r["query_id"], r["doc_id"]) for r in committed["records"]}
    rebuilt_pairs = {(r["query_id"], r["doc_id"]) for r in rebuilt["records"]}
    missing = sorted(committed_pairs - rebuilt_pairs)
    added = sorted(rebuilt_pairs - committed_pairs)
    for query_id, doc_id in missing:
        failures.append(f"in committed pool but not re-derived: {query_id} / {doc_id}")
    for query_id, doc_id in added:
        failures.append(f"re-derived but not in committed pool: {query_id} / {doc_id}")

    if failures:
        print(f"\nFAILED -- {len(failures)} discrepancies:")
        for line in failures[:40]:
            print(f"  {line}")
        if len(failures) > 40:
            print(f"  ... and {len(failures) - 40} more")
        return 1

    print(f"\nPool re-derived and matching: {len(committed_pairs)} pairs, digests equal.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    pool = sub.add_parser("pool", help="score the corpus and emit the candidate pool")
    pool.add_argument("--queries", default=str(QUERIES_PATH), help="hand-written queries, JSONL")
    pool.add_argument(
        "--system",
        default="bm25",
        help="pooling system: 'bm25', or a dense model name scored from the embedding store",
    )
    pool.add_argument("--depth", type=int, default=POOL_DEPTH, help="candidates per query")
    pool.add_argument("--exclude", default=None, help="already-labelled pairs to skip (JSONL)")
    pool.add_argument("--out", default="suites/pool-bm25.json", help="pool output path")
    pool.add_argument(
        "--sheet", default="labels/labelling-sheet-bm25.csv", help="blank labelling sheet path"
    )
    pool.add_argument(
        "--embeddings",
        default=None,
        help="embedding manifest for a dense system (default: manifests/embedding-manifest.json)",
    )
    pool.set_defaults(func=do_pool)

    verify = sub.add_parser("verify", help="re-derive the pool and compare to the committed file")
    verify.add_argument("--queries", default=str(QUERIES_PATH), help="hand-written queries, JSONL")
    verify.add_argument("--pool", default="suites/pool-bm25.json", help="committed pool to check")
    verify.add_argument(
        "--exclude",
        default=None,
        help=(
            "already-labelled pairs to skip (JSONL); defaults to "
            "labels/phase1-labelled-pairs.jsonl for a dense pool, and to none for bm25"
        ),
    )
    verify.add_argument(
        "--embeddings",
        default=None,
        help="embedding manifest for a dense system (default: manifests/embedding-manifest.json)",
    )
    verify.set_defaults(func=do_verify)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
