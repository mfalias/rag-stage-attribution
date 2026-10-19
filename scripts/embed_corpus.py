#!/usr/bin/env python3
"""Embed the corpus and the queries, and pin both with a hash.

    embed_corpus.py run      embed and write the matrix + manifest
                             needs --queries <dev-only query file> --out-dir <new directory>
    embed_corpus.py verify   re-read the stored matrix and check its digest

`--mock` uses the offline deterministic embedder. It exists so the whole
pipeline can be built and tested without a key or a network, and so a test
suite never depends on a vendor being up. **A mock run is not a measurement**
and the manifest it writes records `mock-deterministic` as the model, so a
mock-built pool cannot be mistaken for a real one downstream.

Cost, stated before the run rather than after: the corpus is **32,021,422 tokens**,
measured 2026-08-26 with the model's own tokenizer over all 6,835 documents and
recorded per document in labels/doc-token-counts.csv (the earlier ~28.2M was a
words x 1.33 estimate, low by 13.6%; the real ratio is 1.510).

`voyage-4-lite` is covered by Voyage's 200M free-token allocation, confirmed
2026-08-26 at Used 0 / Remained 200,000,000. `--limit` embeds a prefix, for
smoke-testing the real path against a small subset before committing the whole
corpus to a single run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import embeddings  # noqa: E402
from pool_candidates import CORPUS_DIR, QUERIES_PATH, load_manifest, load_queries  # noqa: E402
from attribute import check_run_id  # noqa: E402


# The stage 2 ceiling, ruled by MF on 2026-10-05: $2.00 per keyed run, per run and not
# across runs. The price is `voyage-4-lite`'s paid rate from the vendor page checked
# 2026-08-13 (decisions/portfolio.md in the vault, 2026-08-13 entry). The paid rate is
# used even if the free allocation covers the run.
STAGE2_CEILING_USD = 2.00
VOYAGE_PRICE_PER_MTOK_USD = 0.02

# The stage 2 records, one per step and run id (decisions/portfolio.md in the vault,
# 2026-10-05 annotations to the stage 2 design entry). Looked up at call time.
STAGE2_RECORD_DIR = embeddings.REPO_ROOT / "docs" / "stage2"


class EmbedBudgetExceeded(SystemExit):
    """Raised to stop a run; a SystemExit so a run cannot catch it and carry on."""


def estimate_usd(token_counts: list[int]) -> float:
    """Price locally counted tokens at the recorded paid rate."""
    return sum(token_counts) * VOYAGE_PRICE_PER_MTOK_USD / 1_000_000


def preflight(estimate: float, ceiling_usd: float = STAGE2_CEILING_USD) -> None:
    """Refuse to start a run whose planned tokens would pass the ceiling."""
    if not ceiling_usd > 0:
        raise EmbedBudgetExceeded(f"the ceiling must be above $0; got ${ceiling_usd:.2f}")
    if estimate > ceiling_usd:
        raise EmbedBudgetExceeded(
            f"estimate ${estimate:.4f} for the planned tokens exceeds the "
            f"${ceiling_usd:.2f} ceiling; refusing to start"
        )


def billed_tokens(embedder: embeddings.Embedder) -> int:
    """Tokens the vendor has billed this embedder so far.

    Read from `tokens_used`, never defaulted. The mock is recognised explicitly as
    zero spend; any other embedder that cannot report billed tokens is refused.
    """
    if hasattr(embedder, "tokens_used"):
        return int(embedder.tokens_used)
    if isinstance(embedder, embeddings.MockEmbedder):
        return 0
    raise EmbedBudgetExceeded(
        f"{embedder.name} cannot report billed tokens, so the ceiling cannot be "
        "enforced; refusing to start"
    )


def embed_within_ceiling(
    embedder: embeddings.Embedder,
    texts: list[str],
    kind: str,
    token_counts: list[int],
    ceiling_usd: float = STAGE2_CEILING_USD,
    counter: list[int] | None = None,
) -> np.ndarray:
    """One `embed()` call per planned request, each checked against the ceiling first.

    The request loop lives inside `VoyageEmbedder.embed()`, so the check sits here
    instead: each slice from `plan_batches` fits both vendor caps and goes out as
    exactly one request. Billed spend is the embedder's own cumulative count, so the
    query phase is checked against what the document phase already billed.
    """
    if not texts:
        return embedder.embed(texts, kind=kind, token_counts=token_counts)
    parts = []
    for start, stop in embeddings.plan_batches(token_counts):
        billed = billed_tokens(embedder)
        next_tokens = sum(token_counts[start:stop])
        projected = estimate_usd([billed, next_tokens])
        if projected > ceiling_usd:
            raise EmbedBudgetExceeded(
                f"the next request ({next_tokens:,} tokens) would take billed spend from "
                f"${estimate_usd([billed]):.4f} to ${projected:.4f}, past the "
                f"${ceiling_usd:.2f} ceiling; run stopped"
            )
        parts.append(
            embedder.embed(texts[start:stop], kind=kind, token_counts=token_counts[start:stop])
        )
        if counter is not None:
            counter[0] += 1  # a request whose response came back
    return np.concatenate(parts)


# The three ways a run can end on EmbedBudgetExceeded, told apart by the phase it arose in.
_BUDGET_OUTCOMES = {
    "preflight": "refused by the preflight",
    "billed_tokens": "refused: embedder cannot report billed tokens",
    "embed": "stopped by the ceiling",
}


def _new_state() -> dict:
    """What the embed record needs, collected as the run goes. Inert without --run-id."""
    return {"phase": None, "outcome": None, "exception_type": None, "embedder": None,
            "planned_tokens": None, "requests_planned": None, "sent": [0], "reads": {},
            "matrices": {"documents": None, "queries": None}, "checks_run": [],
            "manifest_path": None}


def _repo_relative(path: Path) -> str | None:
    """The path relative to the repo root when it lies inside it, else None, so a record
    never holds an absolute path."""
    try:
        return path.resolve().relative_to(embeddings.REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return None


def _claim_record(run_id: str):
    """Claim `<STAGE2_RECORD_DIR>/<run-id>/embed.json` by exclusive create."""
    directory = STAGE2_RECORD_DIR / run_id
    directory.mkdir(parents=True, exist_ok=True)
    try:
        return (directory / "embed.json").open("x", encoding="ascii")
    except FileExistsError:
        raise SystemExit(
            f"the embed record for run {run_id!r} already exists; a record is never overwritten"
        ) from None


def _matrix_checks(manifest_path: Path) -> tuple[dict, list[str]]:
    """Read both written matrices back: the sha256 of the file bytes, and the size against
    rows x dimension x 4, with rows and dimension from the manifest this run wrote."""
    record = json.loads(manifest_path.read_text())
    dim = record["embedding_dimension"]
    rows = {"documents": record["n_rows"], "queries": len(record.get("query_ids") or [])}
    paths = {"documents": record["matrix_path"], "queries": record["query_matrix_path"]}
    matrices = {}
    for name in ("documents", "queries"):
        data = (embeddings.REPO_ROOT / paths[name]).read_bytes()
        matrices[name] = {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data),
                          "size_ok": len(data) == rows[name] * dim * 4}
    return matrices, ["file_sha256", "size_rows_x_dim_x_4"]


def _write_record(handle, run_id: str, state: dict) -> None:
    """Fill the claimed record: counts, names, hashes and the outcome only."""
    billed = None
    try:
        embedder = state["embedder"]
        if embedder is not None and hasattr(embedder, "tokens_used"):
            billed = int(embedder.tokens_used)
    except Exception:
        billed = None
    record = {
        "step": "embed",
        "run_id": run_id,
        "outcome": state["outcome"],
        "exception_type": state["exception_type"],
        "planned_tokens": state["planned_tokens"],
        "billed_tokens": billed,
        "requests_planned": state["requests_planned"],
        "requests_sent": state["sent"][0],
        "reads": state["reads"],
        "matrices": state["matrices"],
        "checks_run": state["checks_run"],
    }
    with handle:
        handle.write(json.dumps(record, sort_keys=True, indent=2, ensure_ascii=True) + "\n")


def _per_doc_counts(refs: list[embeddings.ChunkRef]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ref in refs:
        counts[ref.doc_id] = counts.get(ref.doc_id, 0) + 1
    return counts


def _embedder(args: argparse.Namespace) -> embeddings.Embedder:
    if args.mock:
        return embeddings.MockEmbedder(dimension=args.dimension or 64)
    return embeddings.VoyageEmbedder.from_env(model=args.model)


def _tokenizer(args: argparse.Namespace) -> embeddings.Tokenizer:
    """Mock embedder implies mock tokenizer, and the pairing is not optional.

    A real tokenizer with mock vectors would produce a manifest whose chunk plan
    is genuine and whose matrix is noise -- an artefact that verifies cleanly and
    means nothing. Keeping the two in step means a mock run is mock all the way
    through and is labelled as such in `embedding_model`.
    """
    return embeddings.MockTokenizer() if args.mock else embeddings.VoyageTokenizer(args.model)


def build_plan(
    doc_ids: list[str],
    texts: list[str],
    tokenizer: embeddings.Tokenizer,
    max_tokens: int,
    overlap: float,
) -> tuple[list[embeddings.ChunkRef], list[str]]:
    """Plan every document's chunks and cut the text to match.

    Returns the refs and the chunk texts in the same order, which is the order the
    matrix rows will be in. Documents at or under the window get exactly one chunk
    covering all of them, so short documents stay one vector each.
    """
    refs: list[embeddings.ChunkRef] = []
    chunk_texts: list[str] = []
    for doc_id, text in zip(doc_ids, texts, strict=True):
        n_tokens = tokenizer.count(text)
        for ref in embeddings.plan_chunks(doc_id, n_tokens, max_tokens, overlap):
            refs.append(ref)
            chunk_texts.append(tokenizer.slice(text, ref.start_token, ref.end_token))
    return refs, chunk_texts


def do_run(args: argparse.Namespace) -> int:
    # A bad run id is refused before anything else, and writes nothing.
    if args.run_id is not None:
        check_run_id(args.run_id)
    # Two refusals before anything is read, keyed or spent (MF's rulings of 2026-10-05).
    # A refused run writes nothing, so it needs no record.
    out_manifest = Path(args.out_manifest) if args.out_manifest else embeddings.EMBEDDING_MANIFEST
    if out_manifest.is_symlink() or out_manifest.exists():
        raise SystemExit(
            f"{out_manifest} already exists; a run never writes over a manifest. "
            "Pass a new --out-manifest."
        )
    if Path(args.queries).resolve() == QUERIES_PATH.resolve():
        raise SystemExit(
            f"--queries {args.queries} is suites/queries.jsonl, the full query file, "
            "holdout included; pass a dev-only file."
        )
    # A third, by MF's ruling of 2026-10-19: a run's matrices never land beside stage 1's.
    if Path(args.out_dir).resolve() == embeddings.EMBEDDING_DIR.resolve():
        raise SystemExit(
            "--out-dir resolves to the stage 1 embedding directory; a run never writes its "
            "matrices there. Pass a new --out-dir."
        )

    state = _new_state()
    if args.run_id is None:
        return _run(args, state)
    # The record is claimed after the refusals and before the first read, and filled in
    # the finally, whatever ends the run (MF's rulings of 2026-10-05).
    handle = _claim_record(args.run_id)
    try:
        result = _run(args, state)
        state["matrices"], state["checks_run"] = _matrix_checks(state["manifest_path"])
        state["outcome"] = "completed"
        return result
    except EmbedBudgetExceeded as exc:
        state["outcome"] = _BUDGET_OUTCOMES.get(state["phase"], "failed")
        if state["outcome"] == "failed":
            state["exception_type"] = type(exc).__name__
        raise
    except BaseException as exc:
        state["outcome"], state["exception_type"] = "failed", type(exc).__name__
        raise
    finally:
        _write_record(handle, args.run_id, state)


def _run(args: argparse.Namespace, state: dict) -> int:
    """The run, from the first read to the manifest write. `state` collects what the embed
    record needs; without --run-id nothing reads it."""
    state["reads"]["corpus_manifest"] = "manifests/corpus-manifest.json"
    manifest = load_manifest()
    state["reads"]["queries_file"] = _repo_relative(Path(args.queries))
    queries = load_queries(Path(args.queries))
    doc_ids = sorted(doc["id"] for doc in manifest["documents"])
    if args.limit:
        doc_ids = doc_ids[: args.limit]
        print(
            f"LIMIT: embedding {len(doc_ids)} of {len(manifest['documents'])} documents. "
            "This is a prefix, not the corpus -- the manifest it writes is a smoke "
            "test and must not be used to pool the real phase 2."
        )

    embedder = _embedder(args)
    state["embedder"] = embedder
    tokenizer = _tokenizer(args)
    corpus_dir = Path(args.corpus or CORPUS_DIR)
    state["reads"]["corpus_texts"] = _repo_relative(corpus_dir)
    texts = [(corpus_dir / f"{doc_id}.txt").read_text(errors="replace") for doc_id in doc_ids]

    print(f"Planning chunks: <={args.max_tokens} tokens, {args.overlap:.0%} overlap...")
    refs, chunk_texts = build_plan(doc_ids, texts, tokenizer, args.max_tokens, args.overlap)
    split = sum(1 for d, n in _per_doc_counts(refs).items() if n > 1)
    print(
        f"  {len(refs):,} chunks over {len(doc_ids):,} documents "
        f"({split:,} documents split, {len(refs) - len(doc_ids):,} extra rows)"
    )

    # The chunk plan is expressed in tokens, so the request sizes are already
    # known here and nothing needs re-counting. Checked 2026-08-27 over 37 chunks
    # from 6 of 6,835 documents, including the 30-chunk largest: the decoded
    # slice re-encodes to exactly `end_token - start_token`, drift 0 on every
    # one. The 10% cap margin covers far more than that sample bounds.
    doc_counts = [ref.end_token - ref.start_token for ref in refs]
    query_texts = [q["query"] for q in queries]
    query_counts = [tokenizer.count(text) for text in query_texts]
    doc_batches = embeddings.plan_batches(doc_counts)
    largest = max((sum(doc_counts[a:b]) for a, b in doc_batches), default=0)
    print(
        f"  {len(doc_batches)} requests, largest {largest:,} tokens "
        f"(cap {embeddings.VOYAGE_REQUEST_TOKEN_CAP:,}, "
        f"{embeddings.VOYAGE_MAX_INPUTS:,} inputs)"
    )

    estimate = estimate_usd(doc_counts + query_counts)
    print(
        f"  estimate ${estimate:.4f} at ${VOYAGE_PRICE_PER_MTOK_USD:.2f} per M tokens, "
        f"ceiling ${STAGE2_CEILING_USD:.2f} per run"
    )
    state["planned_tokens"] = sum(doc_counts) + sum(query_counts)
    state["requests_planned"] = len(doc_batches) + len(embeddings.plan_batches(query_counts))
    state["phase"] = "preflight"
    preflight(estimate, STAGE2_CEILING_USD)
    state["phase"] = "billed_tokens"
    billed_tokens(embedder)  # refuses, before any call, an embedder that cannot report spend
    state["phase"] = "embed"

    print(f"Embedding {len(chunk_texts):,} chunks with {embedder.name}...")
    doc_matrix = embed_within_ceiling(
        embedder, chunk_texts, "document", doc_counts, STAGE2_CEILING_USD, state["sent"]
    )
    print(f"Embedding {len(queries)} queries ({sum(query_counts):,} tokens)...")
    query_matrix = embed_within_ceiling(
        embedder, query_texts, "query", query_counts, STAGE2_CEILING_USD, state["sent"]
    )

    state["phase"] = "write"
    store = embeddings.EmbeddingStore(
        chunks=refs,
        matrix=doc_matrix,
        model=embedder.name,
        dimension=int(doc_matrix.shape[1]),
        version=embedder.version,
        corpus_sha256=manifest["corpus"]["corpus_sha256"],
        max_tokens=args.max_tokens,
        overlap_fraction=args.overlap,
        query_ids=[q["query_id"] for q in queries],
        query_matrix=query_matrix,
    )
    directory = Path(args.out_dir)
    manifest_path = Path(args.out_manifest) if args.out_manifest else embeddings.EMBEDDING_MANIFEST
    path = store.write(directory=directory, manifest=manifest_path)
    state["manifest_path"] = manifest_path

    print(f"\nWrote {path}  ({doc_matrix.shape[0]} x {doc_matrix.shape[1]}, float32)")
    print(f"  chunk_plan_sha256             {store.chunk_plan_sha256}")
    print(f"  embedding_matrix_sha256       {store.sha256}")
    print(f"  embedding_query_matrix_sha256 {store.query_sha256}")
    print(f"  manifest                      {manifest_path}")
    print(
        "\nThe matrix is gitignored; the manifest is the committed record, the same "
        "arrangement the corpus uses."
    )
    return 0


def do_verify(args: argparse.Namespace) -> int:
    """Re-read the matrix from disk and re-derive its digest.

    This is the check the embedding artefact gets, and it is deliberately the
    same shape as `fetch_corpus.py verify`: recompute from the bytes on disk,
    never from the manifest's own copy of what those bytes should say.
    """
    manifest_path = Path(args.out_manifest) if args.out_manifest else embeddings.EMBEDDING_MANIFEST
    try:
        store = embeddings.EmbeddingStore.read(manifest_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"FAILED -- {exc}", file=sys.stderr)
        return 1
    record = json.loads(manifest_path.read_text())
    print(f"Model      {store.model} ({store.dimension}d, {store.version})")
    print(f"Documents  {len(store.doc_ids)}  in {len(store.chunks)} chunks "
          f"(<={store.max_tokens} tokens, {store.overlap_fraction:.0%} overlap, "
          f"aggregation {store.aggregation})")
    print(f"chunk plan {store.chunk_plan_sha256}")
    print(f"Queries    {len(store.query_ids or [])}")
    print(f"digest OK  {store.sha256}")
    if store.corpus_sha256 != record["corpus_sha256"]:
        print("FAILED -- corpus digest drift", file=sys.stderr)
        return 1
    # Surface leftovers. A SIGKILL cannot run the writer's cleanup, so an
    # interrupted run leaves its temp file behind. It is inert -- dot-prefixed
    # and referenced by nothing -- but a 200MB inert file in a gitignored
    # directory is exactly the kind of thing nobody notices for months.
    recorded = Path(record["matrix_path"]).parent
    search = recorded if recorded.is_absolute() else embeddings.REPO_ROOT / recorded
    stale = sorted(search.glob(".*.partial")) if search.exists() else []
    if stale:
        total = sum(f.stat().st_size for f in stale)
        print(f"\n{len(stale)} leftover temp file(s) from an interrupted run, {total:,} bytes:")
        for f in stale:
            print(f"  {f}")
        print("  Nothing references them and they do not affect this verify. Safe to delete.")

    print("\nembedding artefact verified against the bytes on disk")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="embed the corpus and queries")
    run.add_argument("--mock", action="store_true", help="offline deterministic embedder")
    run.add_argument("--model", default=embeddings.VOYAGE_MODEL)
    run.add_argument("--dimension", type=int, default=None, help="mock only")
    run.add_argument("--limit", type=int, default=None, help="embed a prefix, for smoke tests")
    run.add_argument("--max-tokens", type=int, default=embeddings.CONTEXT_WINDOW)
    run.add_argument("--overlap", type=float, default=embeddings.CHUNK_OVERLAP_FRACTION)
    run.add_argument("--queries", required=True, help="a dev-only query file, never suites/queries.jsonl")
    run.add_argument("--corpus", default=None)
    run.add_argument("--out-dir", required=True, help="a new directory, never data/embeddings")
    run.add_argument("--out-manifest", default=None)
    run.add_argument("--run-id", default=None,
                     help="write the embed record to docs/stage2/<run-id>/embed.json")
    run.set_defaults(func=do_run)

    verify = sub.add_parser("verify", help="re-derive the stored matrix digest")
    verify.add_argument("--out-manifest", default=None)
    verify.set_defaults(func=do_verify)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
