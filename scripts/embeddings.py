#!/usr/bin/env python3
"""Corpus embeddings: produce them, store them, and pin them with a hash.

Phase 2 of pooling needs a dense retriever (`docs/labelling-protocol.md` §4).
The embedding model is `voyage-4-lite`, settled 2026-08-26.

Three things live here, and the split matters:

`Embedder`
    Turns text into vectors. `VoyageEmbedder` calls the vendor; `MockEmbedder`
    is deterministic and offline. Every test in this repo uses the mock, and no
    test may ever reach the network -- a suite whose result depends on a vendor
    being up is not a suite.

`EmbeddingStore`
    A matrix on disk plus a manifest beside it. The matrix lives under `data/`,
    which is gitignored, for the same reason the corpus does: it is large and
    reproducible. **The manifest is committed and is the record**, exactly as
    `manifests/corpus-manifest.json` stands in for the corpus.

Re-derivation, and why `verify` reads the matrix rather than the API
-------------------------------------------------------------------
`pool_candidates.py verify` re-derives the pool and compares digests. For BM25
that is exact: the scorer is local and deterministic, so the pool is a pure
function of corpus and queries. A vendor embedding API is **not** a pure
function -- nothing in the contract promises bit-identical floats across calls,
model revisions, or batching. Re-embedding at verify time would therefore test
the vendor's determinism and report the result as though it were a fact about
the pool.

So the embedding matrix is an *artefact*, hashed like the corpus, and verify
recomputes similarity from the stored matrix. What verify then checks is that
the pool follows from the matrix that produced it, and that the matrix is the
one the pool claims -- which is the property the criterion actually needs.

This is the same failure shape as the corpus-integrity caveat of 2026-08-21: a
check that re-derives a digest from something other than the bytes on disk
certifies a property nobody asked about. One more facet of it, not a new class.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
EMBEDDING_DIR = REPO_ROOT / "data" / "embeddings"
EMBEDDING_MANIFEST = REPO_ROOT / "manifests" / "embedding-manifest.json"

VOYAGE_MODEL = "voyage-4-lite"
VOYAGE_ENDPOINT = "https://api.voyageai.com/v1/embeddings"
VOYAGE_BATCH = 128

# Cosine over unit-normalised vectors is a dot product. Normalising once at
# write time keeps the scorer a single matrix multiply and makes the stored
# matrix self-describing: whatever reads it does not need to know whether
# normalisation happened.
DTYPE = np.float32


def _record_path(path: Path) -> str:
    """Repo-relative when it can be, absolute otherwise.

    Relative is what a committed manifest needs: an absolute path in a tracked
    artefact leaks a machine layout and fails the pre-flight. But tests and
    smoke runs write outside the repo, and a manifest that cannot describe them
    would push those runs back inside it.
    """
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


class Embedder:
    """Text in, unit-normalised vectors out."""

    name = "abstract"
    dimension = 0
    version = "unset"

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        raise NotImplementedError


class MockEmbedder(Embedder):
    """Deterministic, offline, and derived from the text itself.

    Vectors come from a SHA-256 seed of the text, so the same text always gives
    the same vector and different texts give unrelated ones. That is enough to
    exercise every code path -- batching, storage, hashing, scoring, tie-breaks
    -- without a key or a network. It is **not** a semantic model and must never
    stand in for one in a measurement.
    """

    name = "mock-deterministic"
    version = "mock-1"

    def __init__(self, dimension: int = 64) -> None:
        self.dimension = dimension

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=DTYPE)
        for i, text in enumerate(texts):
            seed = hashlib.sha256(f"{kind}\x00{text}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(seed[:8], "big"))
            out[i] = rng.standard_normal(self.dimension, dtype=np.float32)
        return _normalise(out)


@dataclass
class VoyageEmbedder(Embedder):
    """The real client. Never constructed by a test.

    The key is environment-only -- `VOYAGE_API_KEY`, from the shell or from
    `.env`, which is gitignored. It is never written to any artefact this
    module produces, and no artefact records anything about it.
    """

    api_key: str
    model: str = VOYAGE_MODEL
    dimension: int = 1024
    version: str = VOYAGE_MODEL

    @property
    def name(self) -> str:  # type: ignore[override]
        return self.model

    @classmethod
    def from_env(cls, model: str = VOYAGE_MODEL) -> VoyageEmbedder:
        key = os.environ.get("VOYAGE_API_KEY", "").strip()
        if not key:
            env_file = REPO_ROOT / ".env"
            if env_file.exists():
                for line in env_file.read_text().splitlines():
                    name, _, value = line.partition("=")
                    if name.strip() == "VOYAGE_API_KEY":
                        key = value.strip().strip("'\"")
                        break
        if not key:
            raise RuntimeError(
                "VOYAGE_API_KEY is not set. Put it in the environment or in .env "
                "(gitignored). Nothing in this repo commits a key."
            )
        return cls(api_key=key, model=model)

    def embed(self, texts: list[str], kind: str = "document") -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), VOYAGE_BATCH):
            batch = texts[start : start + VOYAGE_BATCH]
            payload = json.dumps(
                {"input": batch, "model": self.model, "input_type": kind}
            ).encode()
            request = urllib.request.Request(
                VOYAGE_ENDPOINT,
                data=payload,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    body = json.loads(response.read())
            except urllib.error.HTTPError as exc:  # pragma: no cover - network
                # The body can carry the key back in an echoed request. Never
                # propagate it: raise the status and nothing else.
                raise RuntimeError(f"Voyage API returned HTTP {exc.code}") from None
            vectors.extend(item["embedding"] for item in body["data"])
        return _normalise(np.asarray(vectors, dtype=DTYPE))


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(DTYPE)


def matrix_sha256(matrix: np.ndarray, doc_ids: list[str]) -> str:
    """Hash the bytes AND the row order.

    The matrix alone is not the artefact -- a matrix whose rows were permuted
    would hash differently but so would one whose *documents* changed, and the
    two are not the same failure. Binding the id order in makes the digest a
    statement about which document each row belongs to.
    """
    h = hashlib.sha256()
    h.update(struct.pack("<II", matrix.shape[0], matrix.shape[1]))
    h.update("\n".join(doc_ids).encode())
    h.update(np.ascontiguousarray(matrix, dtype=DTYPE).tobytes())
    return h.hexdigest()


@dataclass
class EmbeddingStore:
    """A matrix, its row order, and the provenance of both."""

    doc_ids: list[str]
    matrix: np.ndarray
    model: str
    dimension: int
    version: str
    corpus_sha256: str
    # Query vectors are stored too, for the same reason document vectors are:
    # `verify` must recompute similarity without calling the API, and a query
    # re-embedded at verify time is exactly as unreproducible as a document
    # re-embedded then. 50 rows is a rounding error next to 6,835.
    query_ids: list[str] | None = None
    query_matrix: np.ndarray | None = None

    @property
    def sha256(self) -> str:
        return matrix_sha256(self.matrix, self.doc_ids)

    @property
    def query_sha256(self) -> str | None:
        if self.query_matrix is None or self.query_ids is None:
            return None
        return matrix_sha256(self.query_matrix, self.query_ids)

    def index_of(self) -> dict[str, int]:
        return {doc_id: i for i, doc_id in enumerate(self.doc_ids)}

    def provenance(self) -> dict:
        """Exactly what a dense pool must record about where its scores came from."""
        return {
            "embedding_model": self.model,
            "embedding_dimension": self.dimension,
            "embedding_version": self.version,
            "embedding_matrix_sha256": self.sha256,
            "embedding_query_matrix_sha256": self.query_sha256,
            "similarity": "cosine (dot product over unit-normalised vectors)",
        }

    def write(self, directory: Path = EMBEDDING_DIR, manifest: Path = EMBEDDING_MANIFEST) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.model}-{self.dimension}.docs.f32"
        path.write_bytes(np.ascontiguousarray(self.matrix, dtype=DTYPE).tobytes())
        query_path = None
        if self.query_matrix is not None:
            query_path = directory / f"{self.model}-{self.dimension}.queries.f32"
            query_path.write_bytes(
                np.ascontiguousarray(self.query_matrix, dtype=DTYPE).tobytes()
            )
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            json.dumps(
                {
                    "schema": "embeddings/1",
                    "matrix_path": _record_path(path),
                    "query_matrix_path": _record_path(query_path) if query_path else None,
                    "query_ids": self.query_ids,
                    "n_documents": len(self.doc_ids),
                    "corpus_sha256": self.corpus_sha256,
                    "doc_ids_sha256": hashlib.sha256("\n".join(self.doc_ids).encode()).hexdigest(),
                    "doc_ids": self.doc_ids,
                    **self.provenance(),
                },
                indent=2,
            )
            + "\n"
        )
        return path

    @classmethod
    def read(cls, manifest: Path = EMBEDDING_MANIFEST, root: Path = REPO_ROOT) -> EmbeddingStore:
        if not manifest.exists():
            raise FileNotFoundError(
                f"embedding manifest not found: {manifest}\n"
                "Run scripts/embed_corpus.py first."
            )
        record = json.loads(manifest.read_text())
        path = root / record["matrix_path"]  # absolute paths absorb the root
        if not path.exists():
            raise FileNotFoundError(
                f"embedding matrix not found: {path}\n"
                "The matrix is gitignored; the manifest is the committed record. "
                "Re-run scripts/embed_corpus.py to rebuild it."
            )
        n, dim = record["n_documents"], record["embedding_dimension"]
        matrix = np.frombuffer(path.read_bytes(), dtype=DTYPE).reshape(n, dim)
        query_ids = record.get("query_ids")
        query_matrix = None
        if record.get("query_matrix_path"):
            query_path = root / record["query_matrix_path"]
            if not query_path.exists():
                raise FileNotFoundError(f"query embedding matrix not found: {query_path}")
            query_matrix = np.frombuffer(query_path.read_bytes(), dtype=DTYPE).reshape(
                len(query_ids or []), dim
            )
        store = cls(
            doc_ids=list(record["doc_ids"]),
            matrix=matrix,
            model=record["embedding_model"],
            dimension=dim,
            version=record["embedding_version"],
            corpus_sha256=record["corpus_sha256"],
            query_ids=list(query_ids) if query_ids else None,
            query_matrix=query_matrix,
        )
        if store.sha256 != record["embedding_matrix_sha256"]:
            raise ValueError(
                "embedding matrix does not match the manifest digest -- the matrix on "
                f"disk hashes to {store.sha256}, the manifest claims "
                f"{record['embedding_matrix_sha256']}. Re-embed rather than proceeding."
            )
        expected_queries = record.get("embedding_query_matrix_sha256")
        if expected_queries is not None and store.query_sha256 != expected_queries:
            raise ValueError(
                "query embedding matrix does not match the manifest digest -- on disk "
                f"{store.query_sha256}, manifest {expected_queries}. Re-embed."
            )
        return store
