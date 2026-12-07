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


def repoint_corpus(corpus_tree: Path, corpus_manifest: Path) -> None:
    """Point pc.CORPUS_DIR and pc.MANIFEST_PATH at the mounted tree and manifest."""
    raise NotImplementedError


def load_doc_ids() -> list[str]:
    """Document ids from the mounted manifest through pc.load_manifest, sorted."""
    raise NotImplementedError


def bm25_ranking(text: str, doc_ids: Sequence[str]) -> list[tuple[str, float]]:
    """The full BM25 ranking for text as (doc_id, score), in pc.score_corpus's order."""
    raise NotImplementedError


def top_k(ranking: Sequence[tuple[str, float]], k: int) -> list[tuple[str, float]]:
    """The first k entries of a full ranking."""
    raise NotImplementedError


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
        raise NotImplementedError

    def rows_for_doc(self) -> dict[str, list[int]]:
        """Matrix rows for each document, keyed by each ChunkRef's doc_id, as
        embeddings.EmbeddingStore.rows_for_doc does."""
        raise NotImplementedError


def dense_ranking(
    adapter: DenseAdapter, query_id: str, doc_ids: Sequence[str]
) -> list[tuple[str, float]]:
    """The full dense ranking for a stored query id as (doc_id, score)."""
    raise NotImplementedError


def load_dev_queries(path: Path) -> dict[str, str]:
    """Dev query texts keyed by query_id, read with pc.load_queries."""
    raise NotImplementedError
