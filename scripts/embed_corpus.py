#!/usr/bin/env python3
"""Embed the corpus and the queries, and pin both with a hash.

    embed_corpus.py run      embed and write the matrix + manifest
    embed_corpus.py verify   re-read the stored matrix and check its digest

`--mock` uses the offline deterministic embedder. It exists so the whole
pipeline can be built and tested without a key or a network, and so a test
suite never depends on a vendor being up. **A mock run is not a measurement**
and the manifest it writes records `mock-deterministic` as the model, so a
mock-built pool cannot be mistaken for a real one downstream.

Cost, stated before the run rather than after: the corpus is ~28.2M tokens
(21,203,291 words x 1.33, an estimate and not a tokeniser count), and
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


def _embedder(args: argparse.Namespace) -> embeddings.Embedder:
    if args.mock:
        return embeddings.MockEmbedder(dimension=args.dimension or 64)
    return embeddings.VoyageEmbedder.from_env(model=args.model)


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
    corpus_dir = Path(args.corpus or CORPUS_DIR)
    texts = [(corpus_dir / f"{doc_id}.txt").read_text(errors="replace") for doc_id in doc_ids]

    print(f"Embedding {len(texts)} documents with {embedder.name}...")
    doc_matrix = embedder.embed(texts, kind="document")
    print(f"Embedding {len(queries)} queries...")
    query_matrix = embedder.embed([q["query"] for q in queries], kind="query")

    store = embeddings.EmbeddingStore(
        doc_ids=doc_ids,
        matrix=doc_matrix,
        model=embedder.name,
        dimension=int(doc_matrix.shape[1]),
        version=embedder.version,
        corpus_sha256=manifest["corpus"]["corpus_sha256"],
        query_ids=[q["query_id"] for q in queries],
        query_matrix=query_matrix,
    )
    directory = Path(args.out_dir) if args.out_dir else embeddings.EMBEDDING_DIR
    manifest_path = Path(args.out_manifest) if args.out_manifest else embeddings.EMBEDDING_MANIFEST
    path = store.write(directory=directory, manifest=manifest_path)

    print(f"\nWrote {path}  ({doc_matrix.shape[0]} x {doc_matrix.shape[1]}, float32)")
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
    print(f"Documents  {len(store.doc_ids)}")
    print(f"Queries    {len(store.query_ids or [])}")
    print(f"digest OK  {store.sha256}")
    if store.corpus_sha256 != record["corpus_sha256"]:
        print("FAILED -- corpus digest drift", file=sys.stderr)
        return 1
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
