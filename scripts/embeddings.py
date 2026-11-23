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
# Two vendor caps bound a single request, and both are the vendor's, checked
# 2026-08-27 against https://docs.voyageai.com/reference/embeddings-api:
# the `input` list may hold at most 1,000 texts, and the total tokens across
# that list may not exceed 1M for `voyage-4-lite`.
#
# **A count-only batch size cannot respect the token cap.** The previous
# constant here was 128, chosen in a653aeb when a row was a document and the
# median document is ~1,250 tokens -- about 160K per request, comfortable. When
# chunking landed in 218b5b5 a row became up to 32,000 tokens and the constant
# was not revisited: batching this corpus at 128 puts 2,993,329 tokens in the
# first request, three times the cap. Nothing in between fails quietly --
# `truncation=False` means the API refuses -- but the run dies on request 1.
#
# The margin is deliberate. The cap is enforced on the vendor's count and we
# batch on ours; the two agreed to within one token on the document that
# checked them (6,580 local against 6,579 billed, 2026-08-26), and 10% is far
# more room than that gap needs.
VOYAGE_MAX_INPUTS = 1_000
VOYAGE_REQUEST_TOKEN_CAP = 900_000

# The model's context window, and the chunk plan built around it. Settled
# 2026-08-26; see decisions/portfolio.md in the vault and docs/chunking-proposal.md.
#
# The window is the vendor's, verified: with truncation disabled the API refuses
# an over-long input with "does not fit into the model's context window of 32000
# tokens". 166 of 6,835 documents exceed it, and they carry 45.6% of the corpus
# by tokens -- so this is not a tail case.
CONTEXT_WINDOW = 32000
CHUNK_OVERLAP_FRACTION = 0.10
# max over a document's chunks, never mean and never capped. A false positive
# here costs one cheap "not relevant" label; a false negative permanently
# excludes a document from the step that exists to catch what BM25 missed.
CHUNK_AGGREGATION = "max"

# Cosine over unit-normalised vectors is a dot product. Normalising once at
# write time keeps the scorer a single matrix multiply and makes the stored
# matrix self-describing: whatever reads it does not need to know whether
# normalisation happened.
DTYPE = np.float32


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write via a sibling temp file, fsync, then `os.replace`.

    The temp file is a sibling so the rename stays inside one filesystem, which
    is what makes `os.replace` atomic. `fsync` before the rename means the bytes
    are durable before anything points at them -- without it a crash can leave
    the rename recorded and the contents not.
    """
    tmp = path.with_name(f".{path.name}.partial")
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        # Includes KeyboardInterrupt and SystemExit on purpose: an interrupted
        # run must not leave a `.partial` behind for the next one to trip over.
        tmp.unlink(missing_ok=True)
        raise
    # Durability of the rename itself lives in the directory entry.
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover - not supported on every filesystem
        pass
    finally:
        os.close(fd)


def _confirm_on_disk(path: Path, matrix: np.ndarray, row_keys: list[str]) -> None:
    """Re-read a matrix from disk and re-derive its digest before it is published."""
    on_disk = np.frombuffer(path.read_bytes(), dtype=DTYPE)
    if on_disk.size != matrix.size:
        raise OSError(
            f"{path}: wrote {matrix.size} floats, read back {on_disk.size}. "
            "The file on disk is not what was written; nothing has been committed."
        )
    actual = matrix_sha256(on_disk.reshape(matrix.shape), row_keys)
    expected = matrix_sha256(matrix, row_keys)
    if actual != expected:
        raise OSError(
            f"{path}: bytes on disk hash to {actual}, expected {expected}. "
            "Nothing has been committed; the previous manifest is untouched."
        )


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


@dataclass(frozen=True)
class ChunkRef:
    """One row of the embedding matrix, and where it came from.

    `start_token` and `end_token` are half-open token offsets into the document.
    They are part of the artefact's identity, not decoration: two chunk plans over
    the same corpus produce different rows, and a digest that binds only document
    ids would let a matrix chunked one way verify against a pool built another.
    """

    doc_id: str
    chunk_index: int
    start_token: int
    end_token: int

    @property
    def key(self) -> str:
        return f"{self.doc_id}\t{self.chunk_index}\t{self.start_token}\t{self.end_token}"

    def as_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "chunk_index": self.chunk_index,
            "start_token": self.start_token,
            "end_token": self.end_token,
        }

    @classmethod
    def from_dict(cls, record: dict) -> ChunkRef:
        return cls(
            str(record["doc_id"]),
            int(record["chunk_index"]),
            int(record["start_token"]),
            int(record["end_token"]),
        )


def plan_chunks(
    doc_id: str,
    n_tokens: int,
    max_tokens: int = CONTEXT_WINDOW,
    overlap_fraction: float = CHUNK_OVERLAP_FRACTION,
) -> list[ChunkRef]:
    """Split a document into <=`max_tokens` windows, overlapping by a fraction.

    Pure arithmetic on a token count, so it is testable without a tokenizer or a
    network. A document at or under the window gets exactly one chunk covering
    all of it -- 6,669 of 6,835 documents, which stay one vector each.

    Overlap is 10% by decision, not by tuning: a passage straddling a boundary is
    in neither chunk in full and loses coherence in both halves. It costs seven
    cents over this corpus, so it was not chosen on cost.
    """
    if n_tokens <= 0:
        raise ValueError(f"{doc_id}: refusing to plan chunks for {n_tokens} tokens")
    if not 0.0 <= overlap_fraction < 1.0:
        raise ValueError(f"overlap fraction must be in [0, 1), got {overlap_fraction}")
    if n_tokens <= max_tokens:
        return [ChunkRef(doc_id, 0, 0, n_tokens)]

    step = max(1, int(round(max_tokens * (1.0 - overlap_fraction))))
    refs: list[ChunkRef] = []
    start = 0
    while start < n_tokens:
        end = min(start + max_tokens, n_tokens)
        refs.append(ChunkRef(doc_id, len(refs), start, end))
        if end >= n_tokens:
            break
        start += step
    return refs


def chunk_plan_sha256(refs: "list[ChunkRef]") -> str:
    """Digest over the plan alone, independent of any vectors.

    Lets a pool state which plan produced it without carrying the plan inline,
    and lets two runs be compared for plan equality before anything is scored.
    """
    return sha256_text("\n".join(r.key for r in refs))


class Tokenizer:
    """The two operations chunking needs, and nothing else.

    Kept this narrow so the mock is honest: anything a test exercises through
    this interface, the real tokenizer does the same way.
    """

    name = "abstract"

    def count(self, text: str) -> int:
        raise NotImplementedError

    def slice(self, text: str, start: int, end: int) -> str:
        raise NotImplementedError


class MockTokenizer(Tokenizer):
    """Whitespace words as tokens. Offline, deterministic, and never a measurement.

    Chunk *arithmetic* is identical whatever a token is, which is what makes this
    a fair stand-in for planning and slicing. It is not a fair stand-in for token
    counts, and nothing here should be used to size a real run.
    """

    name = "mock-whitespace"

    def count(self, text: str) -> int:
        return len(text.split())

    def slice(self, text: str, start: int, end: int) -> str:
        return " ".join(text.split()[start:end])


class VoyageTokenizer(Tokenizer):
    """The model's own tokenizer, run client-side.

    `count_tokens` in the Voyage SDK resolves to `Tokenizer.from_pretrained` in
    the `tokenizers` package: the tokenizer file is fetched once from the
    HuggingFace Hub and every count after that is local. **No Voyage API call, no
    billing, no rate-limit exposure** -- verified 2026-08-26 by reading the SDK
    before running it, and by agreement with the meter: one document counted
    6,580 locally against 6,579 billed.
    """

    def __init__(self, model: str = VOYAGE_MODEL) -> None:
        try:
            from tokenizers import Tokenizer as HFTokenizer  # type: ignore
        except ImportError as exc:  # pragma: no cover - dependency, not logic
            raise ImportError(
                "chunking needs the `tokenizers` package for real token offsets. "
                "`pip install tokenizers`. Tests use MockTokenizer and need none of it."
            ) from exc
        self.name = model
        self._tok = HFTokenizer.from_pretrained(f"voyageai/{model}")
        self._tok.no_truncation()

    def count(self, text: str) -> int:
        return len(self._tok.encode(text).ids)

    def slice(self, text: str, start: int, end: int) -> str:
        return self._tok.decode(self._tok.encode(text).ids[start:end])


class LocalVoyageTokenizer(VoyageTokenizer):
    """`VoyageTokenizer` loaded from a file already on disk, never from the Hub.

    The parent's `from_pretrained` can fetch, so this class never calls the
    parent's `__init__`. An absent file is refused before anything is loaded.
    The file is read once: the bytes hashed are the bytes loaded, so
    `tokenizer_sha256` describes the tokenizer actually in use.

    `path` may be a symlink, as the Hub cache's snapshot entries are; it is
    resolved first and the target is read.
    """

    def __init__(self, path: Path | str, model: str = VOYAGE_MODEL) -> None:
        given = Path(path)
        resolved = given.resolve()
        # Refusals use fixed messages that name no path.
        if not resolved.is_file():
            if given.is_symlink() and not resolved.exists():
                raise FileNotFoundError(
                    "tokenizer file not found: the path is a dangling symlink; "
                    "refusing rather than fetching."
                )
            raise FileNotFoundError(
                "tokenizer file not found: no file at the given path; "
                "refusing rather than fetching."
            )
        from tokenizers import Tokenizer as HFTokenizer  # type: ignore

        unreadable = False
        try:
            raw = resolved.read_bytes()
        except PermissionError:
            unreadable = True
        if unreadable:
            # Raised outside the handler, so no __context__ keeps the OS error's path.
            raise PermissionError(
                "tokenizer file is not readable: permission denied; refusing to load it."
            )
        # `from_str` takes text. A strict decode keeps every byte or fails.
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        if text is None:
            # Raised outside the handler, so no __context__ keeps the file's bytes.
            raise ValueError("tokenizer file is not valid UTF-8; refusing to load it.")
        self.name = model
        self.tokenizer_sha256 = hashlib.sha256(raw).hexdigest()
        unparsable = False
        try:
            loaded = HFTokenizer.from_str(text)
        except Exception:  # `tokenizers` raises a bare Exception
            unparsable = True
        if unparsable:
            # Raised outside the handler, so no __context__ keeps the parser's message.
            raise ValueError("tokenizer file is not valid tokenizer JSON; refusing to load it.")
        self._tok = loaded
        self._tok.no_truncation()


def plan_batches(
    sizes: list[int],
    cap_tokens: int = VOYAGE_REQUEST_TOKEN_CAP,
    max_inputs: int = VOYAGE_MAX_INPUTS,
) -> list[tuple[int, int]]:
    """Group consecutive inputs into requests no larger than either vendor cap.

    Returns half-open `(start, end)` index pairs over `sizes`, in order. Pure
    arithmetic on token counts, like `plan_chunks`, so the batching rule is
    testable without a key or a network -- which is the point, because the
    version this replaces was never exercised at the sizes it would meet.

    Order is preserved and batches are contiguous. The matrix's row order is
    what `matrix_sha256` binds, so a batcher that reordered inputs to pack
    requests more tightly would change what the artefact is for a few fewer
    HTTP calls.

    An input larger than `cap_tokens` on its own is sent on its own rather than
    dropped or silently split. It will be refused, and a refusal naming the
    limit is the correct outcome: splitting here would re-implement chunking in
    the transport layer, where no digest binds the offsets.
    """
    if cap_tokens <= 0 or max_inputs <= 0:
        raise ValueError(f"caps must be positive, got {cap_tokens} tokens / {max_inputs} inputs")
    batches: list[tuple[int, int]] = []
    start = 0
    running = 0
    for i, size in enumerate(sizes):
        if size < 0:
            raise ValueError(f"input {i} has a negative token count ({size})")
        if i > start and (running + size > cap_tokens or i - start >= max_inputs):
            batches.append((start, i))
            start, running = i, 0
        running += size
    if start < len(sizes):
        batches.append((start, len(sizes)))
    return batches


class Embedder:
    """Text in, unit-normalised vectors out."""

    name = "abstract"
    dimension = 0
    version = "unset"

    def embed(
        self,
        texts: list[str],
        kind: str = "document",
        token_counts: list[int] | None = None,
    ) -> np.ndarray:
        """`token_counts` sizes the requests an implementation makes.

        Optional here because an offline embedder sends nothing and has no
        request to size. `VoyageEmbedder` requires it -- see the note there.
        """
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

    def embed(
        self,
        texts: list[str],
        kind: str = "document",
        token_counts: list[int] | None = None,
    ) -> np.ndarray:
        # `token_counts` is accepted and ignored: nothing here crosses a network,
        # so there is no request whose size it could bound.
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
    # Refuse rather than truncate. This is a default, not an option, and the
    # reason is recorded because a later reader will be tempted to flip it back
    # when a long document fails a run.
    #
    # Voyage truncates silently at a 32,000-token context window: HTTP 200, a
    # well-formed unit-norm vector, no warning. Verified 2026-08-26 -- the
    # corpus's 648,112-word document billed 31,993 tokens, exactly what a
    # 30,208-word document billed, and its vector came back bit-identical to the
    # vector of its own first 15% (cosine 1.000000). A truncated embedding has
    # the same shape and the same norm as a correct one and passes every digest
    # check here, because the artefact faithfully records the wrong answer.
    #
    # With truncation disabled the same input returns HTTP 400 naming the limit.
    # A loud refusal is the correct failure: it costs a run, where the default
    # costs a measurement nobody can see is wrong.
    truncation: bool = False
    # Tokens the vendor says it billed, accumulated across calls. Reported rather
    # than estimated. The corpus total is now measured (32,021,422 tokens, counted
    # client-side), but this is still the only number that comes from the meter,
    # and the two agreed to within one token on the document that checked them.
    tokens_used: int = 0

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

    def embed(
        self,
        texts: list[str],
        kind: str = "document",
        token_counts: list[int] | None = None,
    ) -> np.ndarray:
        """`token_counts` is required, and the refusal is the point.

        Both vendor caps on a request are counted in tokens or in inputs, and
        only the caller knows the first. Defaulting to *unknown* would put this
        client back to slicing by count -- the assumption that broke when a row
        stopped being a document. A client that cannot size its own request
        should say so rather than send it and find out.

        Costs nothing at the call site: `embed_corpus.py` already has exact
        counts for document chunks, because the chunk plan is expressed in
        tokens, and the tokenizer it built for planning counts the queries.
        """
        if token_counts is None:
            raise ValueError(
                "token_counts is required: a request is capped at "
                f"{VOYAGE_REQUEST_TOKEN_CAP:,} tokens and this client will not "
                "guess the size of what it is about to send."
            )
        if len(token_counts) != len(texts):
            raise ValueError(
                f"token_counts has {len(token_counts)} entries for {len(texts)} texts"
            )
        vectors: list[list[float]] = []
        for start, stop in plan_batches(token_counts):
            batch = texts[start:stop]
            payload = json.dumps(
                {
                    "input": batch,
                    "model": self.model,
                    "input_type": kind,
                    "truncation": self.truncation,
                }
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
                # The body can echo the request back, key included. Never
                # propagate it. 429 is the one status worth naming, because on
                # this account it means a rate cap rather than a spent balance:
                # without a payment method the free tier runs at 3 RPM / 10K TPM,
                # so any single input over ~10K tokens can never succeed.
                detail = ""
                if exc.code == 400:
                    # Almost always an input past the context window, which is
                    # what `truncation=False` exists to surface.
                    detail = (
                        " -- the request was refused, most likely because an input "
                        "exceeds the model's 32,000-token context window. This client "
                        "sets truncation=False deliberately: the alternative is a "
                        "silently truncated vector that looks correct. Chunk the "
                        "document rather than re-enabling truncation."
                    )
                if exc.code == 429:
                    detail = (
                        " -- rate limited. Without a payment method the free tier is "
                        "capped at 3 requests/min and 10,000 tokens/min, and a single "
                        "input above that cap cannot be embedded at all."
                    )
                raise RuntimeError(f"Voyage API returned HTTP {exc.code}{detail}") from None
            usage = body.get("usage") or {}
            self.tokens_used += int(usage.get("total_tokens", 0))
            vectors.extend(item["embedding"] for item in body["data"])
        return _normalise(np.asarray(vectors, dtype=DTYPE))


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(DTYPE)


def matrix_sha256(matrix: np.ndarray, row_keys: list[str]) -> str:
    """Hash the bytes, the shape, AND what each row is.

    `row_keys` are `ChunkRef.key` strings for a document matrix -- document id,
    chunk index, and the half-open token offsets -- or query ids for a query
    matrix.

    **Binding offsets rather than document ids is a decision, not a detail**
    (2026-08-26). With rows bound only by document id, two different chunk plans
    over the same corpus can produce matrices that verify against pools they did
    not produce: same documents, same order, different content per row. The plan
    is part of what the artefact is, so it belongs in what the artefact hashes.
    """
    h = hashlib.sha256()
    h.update(struct.pack("<II", matrix.shape[0], matrix.shape[1]))
    h.update("\n".join(row_keys).encode())
    h.update(np.ascontiguousarray(matrix, dtype=DTYPE).tobytes())
    return h.hexdigest()


@dataclass
class EmbeddingStore:
    """A matrix, its row order, and the provenance of both."""

    # One ChunkRef per matrix row. A document under the context window has exactly
    # one chunk covering all of it, so the short-document case is not special.
    chunks: list[ChunkRef]
    matrix: np.ndarray
    model: str
    dimension: int
    version: str
    corpus_sha256: str
    max_tokens: int = CONTEXT_WINDOW
    overlap_fraction: float = CHUNK_OVERLAP_FRACTION
    aggregation: str = CHUNK_AGGREGATION
    # Query vectors are stored too, for the same reason document vectors are:
    # `verify` must recompute similarity without calling the API, and a query
    # re-embedded at verify time is exactly as unreproducible as a document
    # re-embedded then. 50 rows is a rounding error next to 6,835.
    query_ids: list[str] | None = None
    query_matrix: np.ndarray | None = None

    @property
    def sha256(self) -> str:
        return matrix_sha256(self.matrix, [c.key for c in self.chunks])

    @property
    def chunk_plan_sha256(self) -> str:
        return chunk_plan_sha256(self.chunks)

    @property
    def doc_ids(self) -> list[str]:
        """Distinct documents, in first-appearance row order."""
        seen: dict[str, None] = {}
        for chunk in self.chunks:
            seen.setdefault(chunk.doc_id, None)
        return list(seen)

    @property
    def query_sha256(self) -> str | None:
        if self.query_matrix is None or self.query_ids is None:
            return None
        return matrix_sha256(self.query_matrix, self.query_ids)

    def rows_for_doc(self) -> dict[str, list[int]]:
        """Document id to the matrix rows that belong to it.

        The scorer reduces over these rows; it never assumes one row per document.
        """
        rows: dict[str, list[int]] = {}
        for i, chunk in enumerate(self.chunks):
            rows.setdefault(chunk.doc_id, []).append(i)
        return rows

    def provenance(self) -> dict:
        """Exactly what a dense pool must record about where its scores came from."""
        return {
            "embedding_model": self.model,
            "embedding_dimension": self.dimension,
            "embedding_version": self.version,
            "embedding_matrix_sha256": self.sha256,
            "embedding_query_matrix_sha256": self.query_sha256,
            "similarity": "cosine (dot product over unit-normalised vectors)",
            "chunking": {
                "max_tokens": self.max_tokens,
                "overlap_fraction": self.overlap_fraction,
                "boundary": "token-index",
                "aggregation": self.aggregation,
                "chunk_plan_sha256": self.chunk_plan_sha256,
                "n_chunks": len(self.chunks),
                "n_documents": len(self.doc_ids),
            },
        }

    def write(self, directory: Path = EMBEDDING_DIR, manifest: Path = EMBEDDING_MANIFEST) -> Path:
        """Publish the artefact atomically. The manifest move is the commit point.

        **The property this guarantees**: an interruption at any point leaves
        either the previous artefact completely intact, or the new one complete
        and self-consistent. Never a half-written state, and never a manifest
        describing bytes that are not there.

        Three things make that true, and all three are load-bearing:

        1. **Matrix filenames carry their own digest**, so a new matrix never
           overwrites an old one. The previous artefact is not touched at any
           point during the write -- there is nothing to destroy. (The previous
           `write` opened the final path with `wb`, which truncates: an
           interruption a second later had already destroyed the good matrix and
           left the old manifest pointing at the wreckage.)
        2. **Every file lands via temp + fsync + `os.replace`**, which is atomic
           within a filesystem. A reader sees the old bytes or the new bytes,
           never a prefix.
        3. **The manifest moves last, and only after every matrix has been read
           back off disk and re-hashed.** Until that move the old manifest is
           still in place and still correct; after it, every file it names is
           already present and already verified. There is no window where the
           manifest is ahead of its data.

        Unreferenced matrices from superseded runs stay on disk under `data/`,
        which is gitignored. That is deliberate: deleting the old matrix as part
        of publishing the new one would reintroduce exactly the window this
        removes. Prune them separately, when nothing is mid-run.
        """
        directory.mkdir(parents=True, exist_ok=True)
        manifest.parent.mkdir(parents=True, exist_ok=True)

        doc_digest = self.sha256
        path = directory / f"{self.model}-{self.dimension}-{doc_digest[:12]}.docs.f32"
        _atomic_write_bytes(path, np.ascontiguousarray(self.matrix, dtype=DTYPE).tobytes())

        query_path = None
        if self.query_matrix is not None:
            query_digest = self.query_sha256 or ""
            query_path = directory / f"{self.model}-{self.dimension}-{query_digest[:12]}.queries.f32"
            _atomic_write_bytes(
                query_path, np.ascontiguousarray(self.query_matrix, dtype=DTYPE).tobytes()
            )

        # Read back from disk before committing. Hashing the array we still hold
        # in memory would only prove memory is consistent with itself; the claim
        # the manifest makes is about the bytes on disk.
        _confirm_on_disk(path, self.matrix, [c.key for c in self.chunks])
        if query_path is not None and self.query_ids is not None:
            _confirm_on_disk(query_path, self.query_matrix, self.query_ids)

        payload = json.dumps(
            {
                "schema": "embeddings/1",
                "matrix_path": _record_path(path),
                "query_matrix_path": _record_path(query_path) if query_path else None,
                "query_ids": self.query_ids,
                "n_rows": len(self.chunks),
                "n_documents": len(self.doc_ids),
                "corpus_sha256": self.corpus_sha256,
                "doc_ids_sha256": hashlib.sha256("\n".join(self.doc_ids).encode()).hexdigest(),
                # The full plan, row by row. This is what makes the manifest a
                # record of the artefact rather than a summary of it: the
                # matrix cannot be re-attributed without the offsets changing.
                "chunks": [c.as_dict() for c in self.chunks],
                **self.provenance(),
            },
            indent=2,
        ) + "\n"
        _atomic_write_bytes(manifest, payload.encode())     # <- the commit point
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
        dim = record["embedding_dimension"]
        chunks = [ChunkRef.from_dict(c) for c in record["chunks"]]
        matrix = np.frombuffer(path.read_bytes(), dtype=DTYPE).reshape(len(chunks), dim)
        query_ids = record.get("query_ids")
        query_matrix = None
        if record.get("query_matrix_path"):
            query_path = root / record["query_matrix_path"]
            if not query_path.exists():
                raise FileNotFoundError(f"query embedding matrix not found: {query_path}")
            query_matrix = np.frombuffer(query_path.read_bytes(), dtype=DTYPE).reshape(
                len(query_ids or []), dim
            )
        chunking = record.get("chunking", {})
        store = cls(
            chunks=chunks,
            matrix=matrix,
            model=record["embedding_model"],
            dimension=dim,
            version=record["embedding_version"],
            corpus_sha256=record["corpus_sha256"],
            max_tokens=int(chunking.get("max_tokens", CONTEXT_WINDOW)),
            overlap_fraction=float(chunking.get("overlap_fraction", CHUNK_OVERLAP_FRACTION)),
            aggregation=str(chunking.get("aggregation", CHUNK_AGGREGATION)),
            query_ids=list(query_ids) if query_ids else None,
            query_matrix=query_matrix,
        )
        recorded_plan = chunking.get("chunk_plan_sha256")
        if recorded_plan is not None and store.chunk_plan_sha256 != recorded_plan:
            raise ValueError(
                "chunk plan does not match the manifest digest -- the plan on disk "
                f"hashes to {store.chunk_plan_sha256}, the manifest claims "
                f"{recorded_plan}. The matrix and the plan describing it disagree."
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
