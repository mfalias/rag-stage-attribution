#!/usr/bin/env python3
"""Embed the corpus and the queries, and pin both with a hash.

    embed_corpus.py run      embed and write the matrix + manifest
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
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import embeddings  # noqa: E402
from pool_candidates import CORPUS_DIR, QUERIES_PATH, load_manifest, load_queries  # noqa: E402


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
    manifest = load_manifest()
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
    tokenizer = _tokenizer(args)
    corpus_dir = Path(args.corpus or CORPUS_DIR)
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

    print(f"Embedding {len(chunk_texts):,} chunks with {embedder.name}...")
    doc_matrix = embedder.embed(chunk_texts, kind="document", token_counts=doc_counts)
    print(f"Embedding {len(queries)} queries ({sum(query_counts):,} tokens)...")
    query_matrix = embedder.embed(query_texts, kind="query", token_counts=query_counts)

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
    directory = Path(args.out_dir) if args.out_dir else embeddings.EMBEDDING_DIR
    manifest_path = Path(args.out_manifest) if args.out_manifest else embeddings.EMBEDDING_MANIFEST
    path = store.write(directory=directory, manifest=manifest_path)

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
    run.add_argument("--queries", default=str(QUERIES_PATH))
    run.add_argument("--corpus", default=None)
    run.add_argument("--out-dir", default=None)
    run.add_argument("--out-manifest", default=None)
    run.set_defaults(func=do_run)

    verify = sub.add_parser("verify", help="re-derive the stored matrix digest")
    verify.add_argument("--out-manifest", default=None)
    verify.set_defaults(func=do_verify)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
