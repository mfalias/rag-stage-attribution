"""The endpoint's ranking layer (build step 5).

BM25 calls pool_candidates.score_corpus on each request over the mounted corpus tree; no
index is built (spec §3, annotation of 2026-12-04). Dense scores through DenseAdapter,
built from the two mounted matrices, the stage 2 manifest's chunk keys and its query_ids,
with chunk aggregation fixed to max in code (embeddings.CHUNK_AGGREGATION); no stage 2
manifest field is read (spec §3, annotation of 2026-12-05).

Every refusal from pool_candidates is re-raised as a Refusal under a fixed label, from
None, so no id, path, line number or query text reaches the message or the traceback.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embeddings  # noqa: E402,F401
import pool_candidates as pc  # noqa: E402,F401
from endpoint_guard import Refusal  # noqa: E402,F401

LABEL_MANIFEST = "corpus manifest could not be loaded"
LABEL_NO_TERMS = "query text contains no indexable terms"
LABEL_DEV_QUERIES = "dev queries file could not be loaded"
LABEL_DUPLICATE_IDS = "duplicate query ids in the dev queries file"
LABEL_UNKNOWN_QUERY = "unknown query id"
LABEL_DENSE_STORE = "dense store cannot score"
LABEL_MISSING_DOC_VECTORS = "documents with no stored vectors"

_REQUEST_ID = "request"


def repoint_corpus(corpus_tree: Path, corpus_manifest: Path) -> None:
    """Point pc.CORPUS_DIR and pc.MANIFEST_PATH at the mounted tree and manifest."""
    pc.CORPUS_DIR = Path(corpus_tree)
    pc.MANIFEST_PATH = Path(corpus_manifest)


def load_doc_ids() -> list[str]:
    """Document ids from the mounted manifest through pc.load_manifest, sorted."""
    try:
        manifest = pc.load_manifest()
    except Refusal:
        raise
    except SystemExit:
        raise Refusal(LABEL_MANIFEST) from None
    return sorted(doc["id"] for doc in manifest["documents"])


def bm25_ranking(text: str, doc_ids: Sequence[str]) -> list[tuple[str, float]]:
    """The full BM25 ranking for text as (doc_id, score), in pc.score_corpus's order."""
    try:
        ranked = pc.score_corpus([{"query_id": _REQUEST_ID, "query": text}], list(doc_ids))
    except Refusal:
        raise
    except SystemExit:  # score_corpus's only exit: no indexable terms, naming the id
        raise Refusal(LABEL_NO_TERMS) from None
    return [(doc_id, score) for score, doc_id in ranked[_REQUEST_ID]]


def top_k(ranking: Sequence[tuple[str, float]], k: int) -> list[tuple[str, float]]:
    """The first k entries of a full ranking."""
    return list(ranking[:k])


class DenseAdapter:
    """What pc.score_corpus_dense reads from a store: matrix, query_matrix, query_ids,
    aggregation and rows_for_doc(), all plain attributes as on embeddings.EmbeddingStore.
    Built from the two mounted matrices, one embeddings.ChunkRef per document-matrix row
    (the stage 2 manifest's chunk keys) and the query ids only; it takes no stage 2
    manifest object."""

    def __init__(
        self,
        matrix: np.ndarray,
        query_matrix: np.ndarray,
        chunks: Sequence[embeddings.ChunkRef],
        query_ids: Sequence[str],
    ) -> None:
        self.matrix = matrix
        self.query_matrix = query_matrix
        self.chunks = list(chunks)
        self.query_ids = list(query_ids)
        self.aggregation = embeddings.CHUNK_AGGREGATION

    def rows_for_doc(self) -> dict[str, list[int]]:
        """Matrix rows for each document, keyed by each ChunkRef's doc_id, as
        embeddings.EmbeddingStore.rows_for_doc does."""
        rows: dict[str, list[int]] = {}
        for i, chunk in enumerate(self.chunks):
            rows.setdefault(chunk.doc_id, []).append(i)
        return rows


def dense_ranking(
    adapter: DenseAdapter, query_id: str, doc_ids: Sequence[str]
) -> list[tuple[str, float]]:
    """The full dense ranking for a stored query id as (doc_id, score)."""
    if (
        adapter.query_matrix is None
        or adapter.query_ids is None
        or adapter.aggregation != embeddings.CHUNK_AGGREGATION
    ):
        raise Refusal(LABEL_DENSE_STORE) from None
    if query_id not in adapter.query_ids:
        raise Refusal(LABEL_UNKNOWN_QUERY) from None
    try:
        ranked = pc.score_corpus_dense(
            [{"query_id": query_id, "query": ""}], list(doc_ids), adapter
        )
    except pc.MissingDocumentVectors as exc:
        raise Refusal(LABEL_MISSING_DOC_VECTORS, exc.count) from None
    except Refusal:
        raise
    except SystemExit:  # unreachable after the checks above; kept so no id can escape
        raise Refusal(LABEL_DENSE_STORE) from None
    return [(doc_id, score) for score, doc_id in ranked[query_id]]


def load_dev_queries(path: Path) -> dict[str, str]:
    """Dev query texts keyed by query_id, read with pc.load_queries."""
    try:
        rows = pc.load_queries(Path(path))
    except pc.DuplicateQueryIds as exc:
        raise Refusal(LABEL_DUPLICATE_IDS, exc.count) from None
    except Refusal:
        raise
    except SystemExit:
        raise Refusal(LABEL_DEV_QUERIES) from None
    return {row["query_id"]: row["query"] for row in rows}
