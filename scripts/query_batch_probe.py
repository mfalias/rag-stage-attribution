"""Task 3 T2: a keyed probe of whether Voyage query vectors depend on batch composition.

The ruling is decisions/portfolio.md in the vault, 2026-11-24 ("Task 3 T2: keyed
batch-composition probe for the query side"). The 35 dev queries go out in six requests
(A, A2, B, C1, C2, D). Each composition is compared with A, D's repeats with their
originals, and A with stage 2's stored query vectors (E). Only counts, statistics, names,
hashes and the outcome are printed or recorded, never a query id, query text or vector
value.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import embed_corpus  # noqa: E402
import embeddings  # noqa: E402
import pool_candidates  # noqa: E402
from stage2_rebuild import (  # noqa: E402
    QUERY_DIMENSION, QUERY_REQUIRED_KEYS, _check_query_digest, _check_query_size, _cosine,
    _load_manifest, _Refusal, claim_step_record, fill_step_record, repo_relative)

STEP = "batch-probe"
EXPECTED_QUERIES = 35
C_SPLIT = 17        # C: the 35 in two requests, 17 then 18
D_REPEATS = 15      # D: the 35, then the first 15 again
CEILING_USD = 0.05  # provisional until the estimate (the 2026-11-24 entry)


def plan_requests(n: int) -> list[tuple[str, list[int]]]:
    """The six requests as (label, query indices), in the order they are sent."""
    order = list(range(n))
    return [("A", order), ("A2", list(order)), ("B", order[::-1]),
            ("C1", order[:C_SPLIT]), ("C2", order[C_SPLIT:]),
            ("D", order + order[:D_REPEATS])]


def _load_tokenizer(path: Path) -> embeddings.Tokenizer:
    """The given file only. LocalVoyageTokenizer never fetches from the Hub."""
    return embeddings.LocalVoyageTokenizer(path)


def _build_embedder(key: str) -> embeddings.Embedder:
    """Built from the key the caller read from the environment. from_env is not used, so
    .env is never read."""
    return embeddings.VoyageEmbedder(api_key=key)


def _stats(old: np.ndarray, new: np.ndarray) -> dict:
    """compare-queries' statistics. bytewise_identical and max_abs_diff are copied from
    do_compare_queries, where they are inline, and are null when no rows match. The cosine
    is computed whatever the row count, as do_compare_queries computes it, and _cosine then
    reports rows 0 with null statistics."""
    rows = len(old) > 0
    return {"bytewise_identical": old.tobytes() == new.tobytes() if rows else None,
            "max_abs_diff": float(np.abs(old.astype(np.float64)
                                         - new.astype(np.float64)).max()) if rows else None,
            "cosine": _cosine(old, new)}


def _in_order(parts: list[tuple[list[int], np.ndarray]], n: int) -> np.ndarray:
    """Rows put back in file order: row j of a part's vectors belongs to query idx[j]."""
    first = parts[0][1]
    out = np.empty((n, first.shape[1]), dtype=first.dtype)
    for idx, vectors in parts:
        out[np.asarray(idx)] = vectors
    return out


def _compare(vectors: dict, probe_ids: list[str], stage2_ids: list[str],
             stage2_matrix: np.ndarray) -> tuple[dict, dict]:
    """Each composition against A, D's repeats against their originals, and E. E matches
    rows by id; its counts map to compare-queries' as probe = dev, missing_stage2 =
    missing_stored and missing_probe = missing_new."""
    n = len(probe_ids)
    plan = dict(plan_requests(n))
    a = _in_order([(plan["A"], vectors["A"])], n)
    d = vectors["D"]
    comparisons = {
        "A2": _stats(a, _in_order([(plan["A2"], vectors["A2"])], n)),
        "B": _stats(a, _in_order([(plan["B"], vectors["B"])], n)),
        "C": _stats(a, _in_order([(plan["C1"], vectors["C1"]),
                                  (plan["C2"], vectors["C2"])], n)),
        "D": _stats(a, d[:n]),
        "D_within": _stats(d[:D_REPEATS], d[n:]),
    }
    rows_probe = {q: i for i, q in enumerate(probe_ids)}
    rows_stage2 = {q: i for i, q in enumerate(stage2_ids)}
    matched = sorted(set(rows_probe) & set(rows_stage2))
    comparisons["E"] = _stats(stage2_matrix[[rows_stage2[q] for q in matched]],
                              a[[rows_probe[q] for q in matched]])
    counts = {"probe": n, "matched": len(matched),
              "missing_stage2": len(set(probe_ids) - set(rows_stage2)),
              "missing_probe": len(set(probe_ids) - set(rows_probe))}
    return comparisons, counts


def _load_stage2(path: Path, reads: dict, record: dict) -> tuple[list[str], np.ndarray]:
    """Stage 2's manifest and query matrix, checked as compare-queries checks a side. The
    required-keys, dimension and duplicate-id checks are copied from do_compare_queries,
    where they are inline, with the same refusal texts."""
    reads["stage2_manifest"] = repo_relative(path)
    manifest = _load_manifest(path)
    if any(key not in manifest for key in QUERY_REQUIRED_KEYS):
        raise _Refusal("refused: missing key")
    record["checks_run"].append("required_keys")
    if manifest["embedding_dimension"] != QUERY_DIMENSION:
        raise _Refusal("refused: embedding dimension")
    record["checks_run"].append("dimension")
    query_ids = list(manifest["query_ids"])
    if len(set(query_ids)) != len(query_ids):
        raise _Refusal("refused: duplicate id")
    record["checks_run"].append("duplicate_ids")
    reads["stage2_query_matrix"] = None
    matrix_path = embeddings.REPO_ROOT / manifest["query_matrix_path"]
    report = _check_query_size(matrix_path, query_ids, QUERY_DIMENSION)
    record["matrices"] = {"stage2_query": {k: v for k, v in report.items()
                                           if k != "size_bytes"}}
    record["checks_run"].append("stage2_query_size")
    _check_query_digest(matrix_path, query_ids, QUERY_DIMENSION, manifest)
    record["checks_run"].append("stage2_query_bound_digest")
    matrix = np.frombuffer(matrix_path.read_bytes(), dtype=embeddings.DTYPE).reshape(
        len(query_ids), QUERY_DIMENSION)
    return query_ids, matrix


def _estimate(args: argparse.Namespace) -> int:
    """Keyless. Reads the query file and the tokenizer file only, builds no embedder and
    writes nothing."""
    queries = pool_candidates.load_queries(Path(args.queries))
    if len(queries) != EXPECTED_QUERIES:
        raise SystemExit("batch-probe refused: query count")
    tokenizer = _load_tokenizer(Path(args.tokenizer_file))
    counts = [tokenizer.count(q["query"]) for q in queries]
    planned = [counts[i] for _, idx in plan_requests(len(queries)) for i in idx]
    estimate = embed_corpus.estimate_usd(planned)
    print(f"batch-probe estimate: planned_tokens={sum(planned)} "
          f"estimate_usd=${estimate:.6f} ceiling_usd=${CEILING_USD:.2f}")
    return 0


def _probe(args: argparse.Namespace) -> int:
    """The keyed run. The key is checked before the claim, so a missing key writes no
    record. Stage 2 is read and checked before the embedder is built, so any refusal sends
    nothing. A completed run exits 0 whatever it finds."""
    key = os.environ.get("VOYAGE_API_KEY", "").strip()
    if not key:
        raise SystemExit("batch-probe refused: VOYAGE_API_KEY is not set")
    claim = claim_step_record(args.run_id, STEP)
    reads: dict = {}
    record = {"outcome": None, "exception_type": None, "reads": reads, "checks_run": [],
              "queries": None, "requests": None, "planned_tokens": None,
              "estimate_usd": None, "ceiling_usd": None, "billed_tokens": None,
              "tokenizer_sha256": None, "matrices": None, "e_query_ids": None,
              "comparisons": None}
    embedder = None
    try:
        queries_path = Path(args.queries)
        reads["dev_queries"] = repo_relative(queries_path)
        queries = pool_candidates.load_queries(queries_path)
        if len(queries) != EXPECTED_QUERIES:
            raise _Refusal("refused: query count")
        record["checks_run"].append("query_count")
        record["queries"] = len(queries)
        reads["tokenizer_file"] = None
        tokenizer = _load_tokenizer(Path(args.tokenizer_file))
        record["tokenizer_sha256"] = getattr(tokenizer, "tokenizer_sha256", None)
        texts = [q["query"] for q in queries]
        counts = [tokenizer.count(text) for text in texts]
        plan = plan_requests(len(queries))
        record["requests"] = [len(idx) for _, idx in plan]
        planned = [counts[i] for _, idx in plan for i in idx]
        record["planned_tokens"] = sum(planned)
        record["estimate_usd"] = embed_corpus.estimate_usd(planned)
        record["ceiling_usd"] = CEILING_USD
        embed_corpus.preflight(record["estimate_usd"], CEILING_USD)
        record["checks_run"].append("preflight")
        stage2_ids, stage2_matrix = _load_stage2(Path(args.stage2_manifest), reads, record)
        embedder = _build_embedder(key)
        vectors = {}
        for label, idx in plan:
            billed = embed_corpus.billed_tokens(embedder)
            next_tokens = sum(counts[i] for i in idx)
            projected = embed_corpus.estimate_usd([billed, next_tokens])
            if projected > CEILING_USD:
                raise embed_corpus.EmbedBudgetExceeded(
                    f"the next request ({next_tokens:,} tokens) would take billed spend from "
                    f"${embed_corpus.estimate_usd([billed]):.4f} to ${projected:.4f}, past the "
                    f"${CEILING_USD:.2f} ceiling; run stopped")
            vectors[label] = embedder.embed([texts[i] for i in idx], kind="query",
                                            token_counts=[counts[i] for i in idx])
        record["comparisons"], record["e_query_ids"] = _compare(
            vectors, [q["query_id"] for q in queries], stage2_ids, stage2_matrix)
        record["outcome"] = "completed"
    except _Refusal as exc:
        record["outcome"] = str(exc)
        raise SystemExit(f"batch-probe {exc}") from None
    except BaseException as exc:
        if record["outcome"] is None:
            record["outcome"], record["exception_type"] = "failed", type(exc).__name__
        raise
    finally:
        if embedder is not None:
            record["billed_tokens"] = embed_corpus.billed_tokens(embedder)
        fill_step_record(claim, record)
    print(f"batch-probe: queries={record['queries']} requests={len(record['requests'])} "
          f"planned_tokens={record['planned_tokens']} "
          f"billed_tokens={record['billed_tokens']} "
          + " ".join(f"{name}_bytewise_identical={c['bytewise_identical']}"
                     for name, c in record["comparisons"].items()))
    return 0


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--queries", required=True)
    p.add_argument("--tokenizer-file", required=True)
    p.add_argument("--run-id")
    p.add_argument("--stage2-manifest")
    p.add_argument("--estimate-only", action="store_true")
    args = p.parse_args(argv)
    if args.estimate_only:
        return _estimate(args)
    missing = [option for option, value in (("--run-id", args.run_id),
                                            ("--stage2-manifest", args.stage2_manifest))
               if value is None]
    if missing:
        p.error(f"the following arguments are required: {', '.join(missing)}")
    return _probe(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
