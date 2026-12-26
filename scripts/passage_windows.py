#!/usr/bin/env python3
"""Passage windows, and the window each system picks: `docs/attribution-spec.md` §2.

Two subcommands:

    verify                        §2's checks over the real corpus, at $0.00
    select --system bm25 --out P  pick one window per retrieved document for a kept dev
                                  ranking run, and write the selections to P

The generator is shown one window per retrieved document, never the whole document (§2).
A window is WINDOW_WORDS words of the document's own text, cut at whitespace word
boundaries, and a new window starts every WINDOW_STRIDE words. A word is what
`fetch_corpus.py` counts for the manifest, `len(text.split())`, so window arithmetic and the
manifest's word counts cannot disagree; `verify` checks that they do not.

Why the 250-word overlap guarantees what §2 says it does: a span of at most
WINDOW_WORDS - WINDOW_STRIDE words that starts at word a lies wholly inside the window
starting at the last stride point at or before a, because that window runs at least
WINDOW_WORDS - (WINDOW_STRIDE - 1) words past it. Where that window would start past the
last one cut, the last window already runs to the end of the document. So no answering
passage of 250 words or fewer is split by where a boundary fell. `verify` checks the
recorded passages directly rather than relying on the argument.

Selection is by each system's own scorer (§2):

  BM25   `pool_candidates.py`'s BM25_K1, BM25_B and tokenizer, and the document-level IDF
         `score_corpus()` computes, with the length normalisation taken over windows: the
         average window length across every window of every corpus document.
  Dense  cosine between the pinned query vector and a window embedding. The window vectors
         come from the keyed store that build_windows.py builds, named by `--window-build`,
         and the query vectors from an embedding manifest named by `--query-manifest`. Each
         selected window's live text must equal its text in the store (the vault's
         `decisions/portfolio.md`, 2026-11-18 annotation on the window-store reads).

Ties go to the earliest window (§2). The window a system picks is part of its retrieval,
and every selection record carries its index and its word and character offsets.

The windowing and scoring functions are pure and make no network call, so generation can
import them later. The CLI is the $0.00 process (§7.1): `main()` installs
`score_retrieval.py`'s network guard before it does any work, refuses to start while a
provider key is reachable, and records the guard's attempt count. Nothing imported above
`main()` opens a connection at import time, and the recorded count would show it if
anything did during a run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Protocol

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import answering_passages  # noqa: E402
import pool_candidates as pc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# §2: 750 words is about 1,000 tokens at the corpus's 1.33 tokens per word. The 250-word
# overlap covers the longest recorded answering passage (201 words) with room to spare.
# Changing either constant changes every context the generator is shown.
WINDOW_WORDS = 750
WINDOW_STRIDE = 500

# The kept Now #2 dev runs whose rankings `select` reads by default. Reading the committed
# ranking, rather than re-ranking, keeps the documents a window is picked from identical
# to the ones Now #2 scored.
RANKING_RUNS = {"bm25": "2026-09-23-bm25-dev", "dense": "2026-09-23-dense-dev"}

# Dense selection (the vault's decisions/portfolio.md, 2026-11-18 annotation under the
# 2026-10-28 window-store reads entry). The base paths are looked up when a store is loaded,
# so tests can point them elsewhere.
WINDOWS_DATA_DIR = ROOT / "data" / "windows"
WINDOWS_RECORD_DIR = ROOT / "docs" / "windows"
DENSE_READ_LABELS = ("ranking_run", "queries_file", "build_record", "store_manifest",
                     "window_vectors", "window_texts", "query_manifest", "document_matrix",
                     "query_matrix", "corpus_texts")
# Fixed refusals: counts and type names only, never an id, a path or a digest.
DENSE_BUILD_ID_MESSAGE = "refused: the window-store build run id does not match the required pattern"
DENSE_RECORD_MESSAGE = "refused: the window-store build record is missing, unreadable or not completed"
DENSE_MANIFEST_DIGEST_MESSAGE = "refused: the store manifest differs from the build record's digest"
DENSE_MANIFEST_FIELDS_MESSAGE = "refused: the store manifest's fields are not the ones selection relies on"
DENSE_VECTORS_MESSAGE = "refused: the window vectors fail their size or digest check"
DENSE_TEXTS_DIGEST_MESSAGE = "refused: the window texts differ from the store manifest's digest"
DENSE_TEXTS_COUNT_MESSAGE = "refused: the window texts' line count differs from the store manifest's"
DENSE_TEXTS_ORDER_MESSAGE = "refused: the window texts are not in document and window order"
DENSE_STORE_LOAD_MESSAGE = "refused: the window store could not be loaded"
DENSE_QUERY_KEYS_MESSAGE = "refused: the query manifest lacks a required key"
DENSE_QUERY_SIZE_MESSAGE = "refused: the query matrix fails its size check"
DENSE_QUERY_LOAD_MESSAGE = "refused: the query vectors could not be loaded"
DENSE_QUERY_DIM_MESSAGE = "refused: the query dimension differs from the expected dimension"
DENSE_QUERY_MISSING = "ranked dev queries have no query vector"
DENSE_NEEDS_QUERY_MESSAGE = "refused: dense selection needs --query-manifest"
DENSE_NEEDS_BUILD_MESSAGE = "refused: dense selection needs --window-build"
BM25_QUERY_MESSAGE = "refused: --query-manifest is for dense selection only"
BM25_BUILD_MESSAGE = "refused: --window-build is for dense selection only"
OUT_EXISTS_MESSAGE = "refused: the output file already exists"
DENSE_TEXT_CHECK = "selected windows differ between the live corpus and the window texts"
DENSE_CORPUS_MESSAGE = "refused: a ranked document's text could not be read"
DENSE_FAILED_MESSAGE = "failed: an unexpected error"
DENSE_RUN_MESSAGE = "refused: the ranking run is not a dense dev run that ranks k documents for every query"
BM25_FAILED_MESSAGE = "failed: BM25 window selection hit an unexpected error"
VERIFY_FAILED_MESSAGE = "failed: window verification hit an unexpected error"
CORPUS_TEXT_MESSAGE = "refused: a corpus document's text could not be read"
PASSAGES_MESSAGE = "refused: the answering passages could not be checked"
CORPUS_MISSING = "retrieved documents are not in the corpus pass"

# Answering-passage rows ruled structurally unscoreable: composite passages whose
# segments can never share one window, so under one-window-per-document (§2) and §5.1's
# every-segment rule they can never count as present, whatever a system retrieves. Both
# are excluded from retrieval_miss scoring by MF's ruling of 2026-09-24 (the vault's
# `decisions/portfolio.md`, "2026-09-24 — Project 4: q033 / 2024-00476 and q035 /
# 2024-02805 are excluded from retrieval_miss scoring as structurally unscoreable").
# `verify` fails if an entry here stops being a grade-2 row or starts fitting one window,
# because either means the exclusion no longer describes the data it was ruled on.
UNSCOREABLE = frozenset({("q033", "2024-00476"), ("q035", "2024-02805")})

# The same definition of a word as `str.split()`: a maximal run of non-whitespace. Python's
# `\s` and `str.split()` share one whitespace test, and `verify` confirms the counts agree
# document by document.
_WORD = re.compile(r"\S+")


# --- windows -------------------------------------------------------------------------


def word_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the words `text.split()` would return, in order."""
    return [m.span() for m in _WORD.finditer(text)]


@dataclass(frozen=True)
class Window:
    """Words [start_word, end_word) of a document, as characters [start_char, end_char)."""

    index: int
    start_word: int
    end_word: int
    start_char: int
    end_char: int

    def text(self, doc: str) -> str:
        """The window's slice of the document's own text: its whitespace, its punctuation."""
        return doc[self.start_char:self.end_char]


def cut(text: str, size: int = WINDOW_WORDS, stride: int = WINDOW_STRIDE) -> list[Window]:
    """Cut a document into windows of `size` words, a new one every `stride` words.

    A document of `size` words or fewer is exactly one window, and so is an empty one.
    The last window runs to the end of the document and may be shorter than `size`.
    """
    if not 0 < stride <= size:
        raise ValueError(f"need 0 < stride <= size, got stride={stride}, size={size}")
    spans = word_spans(text)
    n = len(spans)
    if n == 0:
        return [Window(0, 0, 0, 0, 0)]
    windows: list[Window] = []
    start = 0
    while True:
        end = min(start + size, n)
        windows.append(Window(len(windows), start, end, spans[start][0], spans[end - 1][1]))
        if end == n:
            return windows
        start += stride


def pick(scores: list[float]) -> int:
    """The index of the highest score, the earliest on a tie (§2)."""
    best = 0
    for i, score in enumerate(scores):
        if score > scores[best]:
            best = i
    return best


def selection_record(query_id: str, system: str, rank: int, doc_id: str,
                     windows: list[Window], index: int, score: float) -> dict:
    """What a run records about one selection: which window, where it sits, and why."""
    w = windows[index]
    return {
        "query_id": query_id,
        "system": system,
        "rank": rank,
        "doc_id": doc_id,
        "window_index": w.index,
        "n_windows": len(windows),
        "start_word": w.start_word,
        "end_word": w.end_word,
        "start_char": w.start_char,
        "end_char": w.end_char,
        "score": score,
    }


# --- BM25 window selection -------------------------------------------------------------


def idf(n_docs: int, doc_freq: int) -> float:
    """`score_corpus()`'s IDF, written the same way, so the two cannot drift apart."""
    return math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))


@dataclass
class Bm25Windows:
    """Corpus statistics for BM25 over windows, plus the windows of the documents kept."""

    idf: dict[str, float]
    avg_window_length: float
    n_docs: int
    n_windows: int
    windows: dict[str, list[Window]]
    lengths: dict[str, list[int]]
    freqs: dict[str, list[dict[str, int]]]


def build_bm25_windows(docs: Iterable[tuple[str, str]], vocabulary: set[str], keep: set[str],
                       size: int = WINDOW_WORDS, stride: int = WINDOW_STRIDE) -> Bm25Windows:
    """One pass over the corpus.

    Document frequency is counted over whole documents, as `score_corpus()` counts it, so
    the IDF is the document-level one §2 names. Window lengths are counted over every
    window of every document, for the average. Term frequencies are kept only for the
    windows of documents in `keep`, the retrieved ones, and only for the query vocabulary.
    """
    doc_freq: Counter[str] = Counter()
    n_docs = 0
    n_windows = 0
    total_length = 0
    windows: dict[str, list[Window]] = {}
    lengths: dict[str, list[int]] = {}
    freqs: dict[str, list[dict[str, int]]] = {}
    for doc_id, text in docs:
        n_docs += 1
        counts = Counter(pc.tokenize(text))
        doc_freq.update(term for term in vocabulary if counts[term])
        doc_windows = cut(text, size, stride)
        doc_lengths: list[int] = []
        doc_freqs: list[dict[str, int]] = []
        for w in doc_windows:
            tokens = pc.tokenize(w.text(text))
            doc_lengths.append(len(tokens))
            if doc_id in keep:
                window_counts = Counter(tokens)
                doc_freqs.append({t: window_counts[t] for t in vocabulary if window_counts[t]})
        n_windows += len(doc_windows)
        total_length += sum(doc_lengths)
        if doc_id in keep:
            windows[doc_id] = doc_windows
            lengths[doc_id] = doc_lengths
            freqs[doc_id] = doc_freqs
    missing = len(keep - set(windows))
    if missing:
        raise SystemExit(f"refused: {missing} {CORPUS_MISSING}")
    return Bm25Windows(
        idf={term: idf(n_docs, doc_freq[term]) for term in sorted(vocabulary)},
        avg_window_length=total_length / n_windows if n_windows else 0.0,
        n_docs=n_docs,
        n_windows=n_windows,
        windows=windows,
        lengths=lengths,
        freqs=freqs,
    )


def bm25_window_scores(terms: list[str], freqs: list[dict[str, int]], lengths: list[int],
                       idf_by_term: dict[str, float], avg_length: float) -> list[float]:
    """BM25 for each window, in `score_corpus()`'s own arithmetic, term by term.

    `terms` keeps the query's repeated tokens, as `score_corpus()` does. Only the length
    and its average are window-level.
    """
    scores: list[float] = []
    for window_freqs, length in zip(freqs, lengths, strict=True):
        total = 0.0
        for term in terms:
            freq = window_freqs.get(term, 0)
            if not freq:
                continue
            denominator = freq + pc.BM25_K1 * (
                1.0 - pc.BM25_B + pc.BM25_B * (length / avg_length if avg_length else 0.0)
            )
            total += idf_by_term[term] * (freq * (pc.BM25_K1 + 1.0)) / denominator
        scores.append(total)
    return scores


def bm25_selections(queries: list[dict], rankings: dict[str, list[str]], k: int,
                    docs: Iterable[tuple[str, str]], size: int = WINDOW_WORDS,
                    stride: int = WINDOW_STRIDE) -> tuple[list[dict], dict]:
    """One window for each of each query's top-k documents, with the statistics used."""
    terms = {q["query_id"]: pc.tokenize(q["query"]) for q in queries}
    vocabulary = {t for ts in terms.values() for t in ts}
    keep = {doc_id for qid in terms for doc_id in rankings[qid][:k]}
    index = build_bm25_windows(docs, vocabulary, keep, size, stride)
    records: list[dict] = []
    for qid in sorted(terms):
        for rank, doc_id in enumerate(rankings[qid][:k], start=1):
            scores = bm25_window_scores(terms[qid], index.freqs[doc_id], index.lengths[doc_id],
                                        index.idf, index.avg_window_length)
            i = pick(scores)
            records.append(selection_record(qid, "bm25", rank, doc_id, index.windows[doc_id],
                                            i, scores[i]))
    stats = {
        "avg_window_length": index.avg_window_length,
        "n_docs": index.n_docs,
        "n_windows": index.n_windows,
    }
    return records, stats


# --- dense window selection --------------------------------------------------------------


class WindowVectors(Protocol):
    """What dense selection needs from a window store: one row per window, in index order."""

    def window_matrix(self, doc_id: str) -> np.ndarray: ...


def dense_window_scores(query_vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine between the query vector and each window's vector.

    Normalised here rather than assumed normalised in the store, so a store that stores raw
    vectors cannot silently turn cosine into a dot product.
    """
    q = np.asarray(query_vector, dtype=np.float64)
    m = np.asarray(matrix, dtype=np.float64)
    q_norm = np.linalg.norm(q)
    m_norms = np.linalg.norm(m, axis=1)
    if q_norm == 0.0 or (m_norms == 0.0).any():
        raise SystemExit("a zero vector has no cosine; the store or the query vector is corrupt")
    return (m @ q) / (m_norms * q_norm)


def select_dense(query_vector: np.ndarray, store: WindowVectors, doc_id: str,
                 windows: list[Window]) -> tuple[int, float]:
    """The window whose vector is closest to the query's, the earliest on a tie."""
    matrix = store.window_matrix(doc_id)
    if matrix.shape[0] != len(windows):
        raise SystemExit(f"the window store holds {matrix.shape[0]} vectors for this document "
                         f"and the document cuts into {len(windows)} windows; the store was "
                         f"built from different windows")
    scores = [float(s) for s in dense_window_scores(query_vector, matrix)]
    i = pick(scores)
    return i, scores[i]


class WindowStore:
    """The keyed window store: vector row i is windows.jsonl line i, and each document's rows
    are contiguous and in window order. Meets WindowVectors."""

    def __init__(self, build_run_id, store_manifest_sha256, model, input_type, dimension,
                 matrix, spans, texts):
        self.build_run_id = build_run_id
        self.store_manifest_sha256 = store_manifest_sha256
        self.model = model
        self.input_type = input_type
        self.dimension = dimension
        self._matrix = matrix
        self._spans = spans      # document -> (first row, number of rows)
        self._texts = texts      # row -> window text

    def window_matrix(self, doc_id: str) -> np.ndarray:
        first, count = self._spans.get(doc_id, (0, 0))
        return self._matrix[first:first + count]

    def window_text(self, doc_id: str, index: int) -> str:
        """Untested: the IndexError for an index outside the document's windows."""
        first, count = self._spans[doc_id]
        if not 0 <= index < count:
            raise IndexError("window index outside the document's windows")
        return self._texts[first + index]


def load_window_store(build_run_id: str) -> WindowStore:
    """Load and pin the keyed window store; any failure is a fixed refusal. Untested: the
    wrapper that turns any other exception into DENSE_STORE_LOAD_MESSAGE."""
    try:
        return _read_window_store(build_run_id)
    except SystemExit:
        raise
    except Exception as exc:
        raise SystemExit(f"{DENSE_STORE_LOAD_MESSAGE} ({type(exc).__name__})") from None


def _read_window_store(build_run_id):
    """In order: the run id, build.json completed, store-manifest.json's sha256 against the
    build record, six manifest fields, vectors.f32 through stage2_rebuild.check_matrix,
    windows.jsonl's sha256 and line count (split on newline only), then document and
    window order. Untested: the re-hash of the vector bytes actually loaded."""
    from build_windows import (BUILD_RUN_ID_PATTERN, ROW_ORDER_RULE, RUN_ID_PATTERN,
                               STORE_MANIFEST_NAME, VECTORS_NAME)
    from stage2_rebuild import check_matrix

    if not isinstance(build_run_id, str) or not BUILD_RUN_ID_PATTERN.fullmatch(build_run_id):
        raise SystemExit(DENSE_BUILD_ID_MESSAGE)
    try:
        record = json.loads((WINDOWS_RECORD_DIR / build_run_id / "build.json")
                            .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise SystemExit(DENSE_RECORD_MESSAGE) from None
    if (not isinstance(record, dict) or record.get("outcome") != "completed"
            or not isinstance(record.get("store_manifest_sha256"), str)):
        raise SystemExit(DENSE_RECORD_MESSAGE)
    store_dir = WINDOWS_DATA_DIR / build_run_id
    manifest_bytes = (store_dir / STORE_MANIFEST_NAME).read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_sha256 != record["store_manifest_sha256"]:
        raise SystemExit(DENSE_MANIFEST_DIGEST_MESSAGE)
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    shape, dimension = manifest.get("shape"), manifest.get("dimension")
    prep_run_id = manifest.get("prep_run_id")
    if not (manifest.get("dtype") == "float32"
            and isinstance(shape, list) and len(shape) == 2
            and all(type(n) is int and n >= 0 for n in shape)
            and type(dimension) is int and dimension == shape[1]
            and manifest.get("vectors_file") == VECTORS_NAME
            and manifest.get("row_order") == ROW_ORDER_RULE
            and isinstance(prep_run_id, str) and RUN_ID_PATTERN.fullmatch(prep_run_id)):
        raise SystemExit(DENSE_MANIFEST_FIELDS_MESSAGE)
    rows = shape[0]
    vectors_sha256 = manifest.get("vectors_sha256")
    if not isinstance(vectors_sha256, str):
        raise SystemExit(DENSE_VECTORS_MESSAGE)
    vectors_path = store_dir / VECTORS_NAME
    try:
        check_matrix(vectors_path, rows, dimension, expected_sha256=vectors_sha256)
    except (SystemExit, OSError):
        raise SystemExit(DENSE_VECTORS_MESSAGE) from None
    vector_bytes = vectors_path.read_bytes()
    if hashlib.sha256(vector_bytes).hexdigest() != vectors_sha256:  # the bytes actually loaded
        raise SystemExit(DENSE_VECTORS_MESSAGE)
    matrix = np.frombuffer(vector_bytes, dtype=np.float32).reshape(rows, dimension)
    windows_sha256 = manifest.get("windows_sha256")
    if not isinstance(windows_sha256, str):
        raise SystemExit(DENSE_TEXTS_DIGEST_MESSAGE)
    text_bytes = (WINDOWS_DATA_DIR / prep_run_id / "windows.jsonl").read_bytes()
    if hashlib.sha256(text_bytes).hexdigest() != windows_sha256:
        raise SystemExit(DENSE_TEXTS_DIGEST_MESSAGE)
    lines = text_bytes.split(b"\n")
    if lines[-1] != b"":
        raise SystemExit(DENSE_TEXTS_COUNT_MESSAGE)
    lines = lines[:-1]
    if (type(manifest.get("windows_lines")) is not int
            or len(lines) != manifest["windows_lines"] or len(lines) != rows):
        raise SystemExit(DENSE_TEXTS_COUNT_MESSAGE)
    spans, texts, current = {}, [], None
    for i, line in enumerate(lines):
        row = json.loads(line.decode("utf-8"))
        doc_id, index = row["doc_id"], row["index"]
        if doc_id != current:
            if doc_id in spans:
                raise SystemExit(DENSE_TEXTS_ORDER_MESSAGE)
            spans[doc_id], current = (i, 0), doc_id
        first, count = spans[doc_id]
        if type(index) is not int or index != count:
            raise SystemExit(DENSE_TEXTS_ORDER_MESSAGE)
        spans[doc_id] = (first, count + 1)
        texts.append(row["text"])
    return WindowStore(build_run_id, manifest_sha256, manifest.get("model"),
                       manifest.get("input_type"), dimension, matrix, spans, texts)


class QueryVectors:
    """Query vectors from an embedding manifest: row i is query_ids[i]."""

    def __init__(self, query_ids, matrix, dimension, bound_sha256, file_sha256):
        self.query_ids = list(query_ids)
        self.matrix = matrix
        self.dimension = dimension
        self.bound_sha256 = bound_sha256
        self.file_sha256 = file_sha256
        self._rows = {query_id: i for i, query_id in enumerate(self.query_ids)}

    def __contains__(self, query_id) -> bool:
        return query_id in self._rows

    def vector(self, query_id: str) -> np.ndarray:
        return self.matrix[self._rows[query_id]]


def load_query_vectors(manifest_path) -> QueryVectors:
    """In order: parse the manifest, its required keys (the two matrix keys not null), the
    dimension, the query matrix's size through stage2_rebuild.check_matrix, then
    EmbeddingStore.read, whose query digest check therefore always runs. Every failure is a
    fixed refusal by type."""
    import embeddings
    from stage2_rebuild import QUERY_DIMENSION, QUERY_REQUIRED_KEYS, check_matrix

    def failed(exc):
        return SystemExit(f"{DENSE_QUERY_LOAD_MESSAGE} ({type(exc).__name__})")

    try:
        record = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise failed(exc) from None
    if (not isinstance(record, dict) or any(key not in record for key in QUERY_REQUIRED_KEYS)
            or not isinstance(record["query_ids"], list)
            or record["query_matrix_path"] is None
            or record["embedding_query_matrix_sha256"] is None):
        raise SystemExit(DENSE_QUERY_KEYS_MESSAGE)
    dimension = record["embedding_dimension"]
    if type(dimension) is not int or dimension != QUERY_DIMENSION:
        raise SystemExit(DENSE_QUERY_DIM_MESSAGE)
    try:
        query_path = embeddings.REPO_ROOT / record["query_matrix_path"]
        size = check_matrix(query_path, len(record["query_ids"]), dimension)
    except SystemExit:
        raise SystemExit(DENSE_QUERY_SIZE_MESSAGE) from None
    except Exception as exc:
        raise failed(exc) from None
    try:
        store = embeddings.EmbeddingStore.read(Path(manifest_path))
    except Exception as exc:
        raise failed(exc) from None
    if store.query_matrix is None or store.query_ids is None:
        raise SystemExit(DENSE_QUERY_KEYS_MESSAGE)
    return QueryVectors(store.query_ids, store.query_matrix, dimension,
                        record["embedding_query_matrix_sha256"], size["sha256"])


def check_dense_inputs(query_vectors: QueryVectors, store: WindowStore,
                       ranked_query_ids) -> None:
    """Before any scoring: both dimensions are QUERY_DIMENSION, and every ranked dev query
    has a vector. Counts only."""
    from stage2_rebuild import QUERY_DIMENSION

    if query_vectors.dimension != QUERY_DIMENSION or store.dimension != query_vectors.dimension:
        raise SystemExit(DENSE_QUERY_DIM_MESSAGE)
    missing = sum(1 for query_id in set(ranked_query_ids) if query_id not in query_vectors)
    if missing:
        raise SystemExit(f"refused: {missing} {DENSE_QUERY_MISSING}")


# --- CLI -----------------------------------------------------------------------------------


def corpus_docs(doc_ids: Iterable[str]) -> Iterator[tuple[str, str]]:
    """Corpus text, read strictly as UTF-8 through the one reader attribution uses."""
    for doc_id in doc_ids:
        yield doc_id, answering_passages.doc_text(doc_id)


def readable_corpus_docs(doc_ids: Iterable[str]) -> Iterator[tuple[str, str]]:
    """`corpus_docs`, still one document at a time, with a failed read as a fixed refusal.
    Only the read is covered: an error in the code consuming the texts is not caught here."""
    try:
        yield from corpus_docs(doc_ids)
    except SystemExit:
        raise SystemExit(CORPUS_TEXT_MESSAGE) from None
    except Exception as exc:
        raise SystemExit(f"{CORPUS_TEXT_MESSAGE} ({type(exc).__name__})") from None


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                          check=True).stdout


def check_passages(passages: dict[tuple[str, str], dict], text_of,
                   excluded: frozenset = UNSCOREABLE, size: int = WINDOW_WORDS,
                   stride: int = WINDOW_STRIDE) -> dict:
    """Where each answering passage falls against its document's windows.

    `passages` is `answering_passages.load()`'s shape; `text_of` maps a doc id to its
    text. A row in `excluded` is reported, not counted as split, and is itself checked:
    one that is no longer a grade-2 row, or that now fits one window, is stale.
    """
    result = {"rows": len(passages), "each_inside": 0, "in_one": 0, "longest": 0,
              "split": [], "excluded": [], "excluded_fits": [],
              "excluded_absent": sorted(excluded - set(passages))}
    for key, p in sorted(passages.items()):
        text = text_of(key[1])
        texts = [w.text(text) for w in cut(text, size, stride)]
        segments = p["segments"]
        result["longest"] = max(result["longest"], sum(len(s.split()) for s in segments))
        if all(any(s in t for t in texts) for s in segments):
            result["each_inside"] += 1
        fits = any(all(s in t for s in segments) for t in texts)
        if key in excluded:
            result["excluded"].append(key)
            if fits:
                result["excluded_fits"].append(key)
        elif fits:
            result["in_one"] += 1
        else:
            result["split"].append(key)
    result["ok"] = not (result["split"] or result["excluded_fits"] or result["excluded_absent"]
                        or result["each_inside"] != result["rows"])
    return result


def do_verify(guard) -> int:
    """§2's checks. An unexpected error is a fixed failure; the manifest loader's own exit
    passes through."""
    try:
        return _run_verify(guard)
    except SystemExit:
        raise
    except Exception as exc:
        raise SystemExit(f"{VERIFY_FAILED_MESSAGE} ({type(exc).__name__})") from None


def _run_verify(guard) -> int:
    manifest = {d["id"]: d["words"] for d in pc.load_manifest()["documents"]}
    word_mismatch: list[str] = []
    structure_bad: list[str] = []
    short = short_bad = n_windows = 0
    for doc_id, text in readable_corpus_docs(sorted(manifest)):
        n = len(word_spans(text))
        if not n == len(text.split()) == manifest[doc_id]:
            word_mismatch.append(doc_id)
        windows = cut(text)
        n_windows += len(windows)
        expected = [(i * WINDOW_STRIDE, min(i * WINDOW_STRIDE + WINDOW_WORDS, n))
                    for i in range(len(windows))] if n else [(0, 0)]
        if [(w.start_word, w.end_word) for w in windows] != expected or windows[-1].end_word != n:
            structure_bad.append(doc_id)
        if n <= WINDOW_WORDS:
            short += 1
            if len(windows) != 1 or windows[0].start_word != 0 or windows[0].end_word != n:
                short_bad += 1

    print("Windows — attribution-spec §2")
    print(f"  documents                                  : {len(manifest)}")
    print(f"  word count == len(text.split()) == manifest: {len(manifest) - len(word_mismatch)}"
          f" of {len(manifest)}")
    for doc_id in word_mismatch[:10]:
        print(f"    MISMATCH  {doc_id}")
    print(f"  windows, {WINDOW_WORDS} words at stride {WINDOW_STRIDE}      : {n_windows}")
    print(f"  window layout as specified                 : {len(manifest) - len(structure_bad)}"
          f" of {len(manifest)}")
    for doc_id in structure_bad[:10]:
        print(f"    LAYOUT    {doc_id}")
    print(f"  documents of {WINDOW_WORDS} words or fewer         : {short}, "
          f"exactly one whole-document window: {short - short_bad} of {short}")

    try:
        r = check_passages(answering_passages.load(), answering_passages.doc_text)
    except SystemExit:
        raise SystemExit(PASSAGES_MESSAGE) from None
    except Exception as exc:
        raise SystemExit(f"{PASSAGES_MESSAGE} ({type(exc).__name__})") from None
    scoreable = r["rows"] - len(r["excluded"])
    print()
    print("Answering passages — grade-2 rows after overrides, segments and corrections")
    print(f"  rows                                        : {r['rows']}")
    print(f"  every segment inside some window            : {r['each_inside']} of {r['rows']}")
    print(f"  whole passage inside one window             : {r['in_one']} of {scoreable} scoreable")
    for qid, doc_id in r["split"]:
        print(f"    SPLIT     {qid}/{doc_id}")
    print(f"  excluded, structurally unscoreable          : {len(r['excluded'])} (ruled 2026-09-24)")
    for qid, doc_id in r["excluded"]:
        print(f"    EXCLUDED  {qid}/{doc_id}")
    for qid, doc_id in r["excluded_fits"]:
        print(f"    STALE     {qid}/{doc_id}  excluded, but now fits one window")
    for qid, doc_id in r["excluded_absent"]:
        print(f"    STALE     {qid}/{doc_id}  excluded, but not a grade-2 row")
    print(f"  longest passage, words                      : {r['longest']}")
    print()
    print(f"network attempts: {guard.NETWORK_ATTEMPTS}   model calls: 0")

    failed = word_mismatch or structure_bad or short_bad or not r["ok"]
    print("RESULT: " + ("FAILED" if failed else "passed"))
    return 1 if failed else 0


def do_select(args: argparse.Namespace, guard) -> int:
    """Window selection; dense has its own function. For BM25, the argument and out-file
    refusals come before any read, and an unexpected error after them is a fixed failure. The
    run-record, query and manifest loaders' own exits pass through."""
    if args.system == "dense":
        return do_select_dense(args, guard)
    if args.window_build is not None:
        raise SystemExit(BM25_BUILD_MESSAGE)
    if args.query_manifest is not None:
        raise SystemExit(BM25_QUERY_MESSAGE)
    if args.out.exists() or args.out.is_symlink():
        raise SystemExit(OUT_EXISTS_MESSAGE)
    try:
        return _run_bm25_selection(args, guard)
    except SystemExit:
        raise
    except Exception as exc:
        raise SystemExit(f"{BM25_FAILED_MESSAGE} ({type(exc).__name__})") from None


def _run_bm25_selection(args: argparse.Namespace, guard) -> int:
    run_id = args.run or RANKING_RUNS[args.system]
    record = guard.load_record(run_id)
    if record["system"] != args.system:
        raise SystemExit(f"{run_id} is a {record['system']} run, not {args.system}")
    if record["suite"]["name"] != "dev":
        raise SystemExit(f"{run_id} ranks the {record['suite']['name']} suite; window "
                         f"selection runs on dev only until a holdout-log entry names the "
                         f"pass (attribution-spec §8)")
    if not 0 < args.k <= len(next(iter(record["rankings"].values()))):
        raise SystemExit(f"k={args.k} is outside what {run_id} ranked")
    rankings = {qid: [doc_id for doc_id, _ in ranked] for qid, ranked in record["rankings"].items()}
    queries = [q for q in pc.load_queries(pc.QUERIES_PATH) if q["query_id"] in rankings]
    if sorted(q["query_id"] for q in queries) != sorted(rankings):
        raise SystemExit(f"{run_id} ranks queries that suites/queries.jsonl does not hold")
    doc_ids = sorted(d["id"] for d in pc.load_manifest()["documents"])

    selections, stats = bm25_selections(queries, rankings, args.k, readable_corpus_docs(doc_ids))
    run_path = guard.RUNS / run_id / "run.json"
    out = {
        "spec": "docs/attribution-spec.md §2",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": git("rev-parse", "HEAD").strip(),
        "code_dirty": bool(git("status", "--porcelain").strip()),
        "system": args.system,
        "ranking_run": run_id,
        "ranking_run_sha256": hashlib.sha256(run_path.read_bytes()).hexdigest(),
        "k": args.k,
        "params": {
            "window_words": WINDOW_WORDS,
            "window_stride": WINDOW_STRIDE,
            "BM25_K1": pc.BM25_K1,
            "BM25_B": pc.BM25_B,
            "idf": "document-level, as pool_candidates.score_corpus()",
            **stats,
        },
        "selections": selections,
        "cost": {"model_calls": 0, "network_attempts": guard.NETWORK_ATTEMPTS, "spend_usd": 0.0},
    }
    data = (json.dumps(out, indent=2) + "\n").encode("utf-8")
    try:
        with args.out.open("xb") as handle:
            handle.write(data)
    except FileExistsError:
        raise SystemExit(OUT_EXISTS_MESSAGE) from None
    print(f"{len(selections)} selections for {len(queries)} queries at k={args.k} "
          f"-> {args.out}")
    print(f"windows in corpus: {stats['n_windows']}, average window length "
          f"{stats['avg_window_length']:.4f} tokens")
    print(f"network attempts: {guard.NETWORK_ATTEMPTS}   model calls: 0")
    return 0


def do_select_dense(args: argparse.Namespace, guard) -> int:
    """Dense window selection (the vault's 2026-11-18 annotation). The argument and out-file
    refusals come before any read; every later failure is a fixed refusal. Untested: the
    symlink half of the out-file check, DENSE_RUN_MESSAGE, both DENSE_CORPUS_MESSAGE
    refusals (what doc_text can raise is in docs/attribution-spec.md §7), DENSE_FAILED_MESSAGE, and a
    FileExistsError race at the exclusive create."""
    if args.query_manifest is None:
        raise SystemExit(DENSE_NEEDS_QUERY_MESSAGE)
    if args.window_build is None:
        raise SystemExit(DENSE_NEEDS_BUILD_MESSAGE)
    if args.out.exists() or args.out.is_symlink():
        raise SystemExit(OUT_EXISTS_MESSAGE)
    try:
        return _run_dense_selection(args, guard)
    except SystemExit:
        raise
    except Exception as exc:
        raise SystemExit(f"{DENSE_FAILED_MESSAGE} ({type(exc).__name__})") from None


def _run_dense_selection(args: argparse.Namespace, guard) -> int:
    run_id = args.run or RANKING_RUNS["dense"]
    record = guard.load_record(run_id)
    if (record["system"] != "dense" or record["suite"]["name"] != "dev"
            or not 0 < args.k <= len(next(iter(record["rankings"].values())))):
        raise SystemExit(DENSE_RUN_MESSAGE)
    rankings = {qid: [doc_id for doc_id, _ in ranked] for qid, ranked in record["rankings"].items()}
    queries = [q for q in pc.load_queries(pc.QUERIES_PATH) if q["query_id"] in rankings]
    if sorted(q["query_id"] for q in queries) != sorted(rankings):
        raise SystemExit(DENSE_RUN_MESSAGE)

    store = load_window_store(args.window_build)
    query_vectors = load_query_vectors(args.query_manifest)
    query_ids = sorted(rankings)
    check_dense_inputs(query_vectors, store, query_ids)

    # The ranked documents' texts only, each read once, from the live corpus.
    top = {qid: rankings[qid][:args.k] for qid in query_ids}
    ranked_docs = sorted({doc_id for docs in top.values() for doc_id in docs})
    try:
        texts = dict(corpus_docs(ranked_docs))
    except SystemExit:
        raise SystemExit(DENSE_CORPUS_MESSAGE) from None
    except Exception as exc:
        raise SystemExit(f"{DENSE_CORPUS_MESSAGE} ({type(exc).__name__})") from None

    selections, mismatches = [], 0
    for qid in query_ids:
        vector = query_vectors.vector(qid)
        for rank, doc_id in enumerate(top[qid], start=1):
            text = texts[doc_id]
            windows = cut(text)
            i, score = select_dense(vector, store, doc_id, windows)
            # The selected window's live text must equal its text in the store.
            if windows[i].text(text) != store.window_text(doc_id, windows[i].index):
                mismatches += 1
            selections.append(selection_record(qid, "dense", rank, doc_id, windows, i, score))
    if mismatches:
        raise SystemExit(f"refused: {mismatches} {DENSE_TEXT_CHECK}")

    run_path = guard.RUNS / run_id / "run.json"
    out = {
        "spec": "docs/attribution-spec.md §2",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": git("rev-parse", "HEAD").strip(),
        "code_dirty": bool(git("status", "--porcelain").strip()),
        "system": "dense",
        "ranking_run": run_id,
        "ranking_run_sha256": hashlib.sha256(run_path.read_bytes()).hexdigest(),
        "k": args.k,
        "params": {"window_words": WINDOW_WORDS, "window_stride": WINDOW_STRIDE},
        "window_build_run_id": store.build_run_id,
        "store_manifest_sha256": store.store_manifest_sha256,
        "store_model": store.model,
        "store_input_type": store.input_type,
        "query_source": {"label": "query_manifest", "bound_sha256": query_vectors.bound_sha256,
                         "file_sha256": query_vectors.file_sha256},
        "ranked_texts_read": len(texts),
        "text_mismatches": mismatches,
        "reads": {label: None for label in DENSE_READ_LABELS},  # labels only, no paths
        "selections": selections,
        "cost": {"model_calls": 0, "network_attempts": guard.NETWORK_ATTEMPTS, "spend_usd": 0.0},
    }
    data = (json.dumps(out, indent=2) + "\n").encode("utf-8")
    try:
        with args.out.open("xb") as handle:
            handle.write(data)
    except FileExistsError:
        raise SystemExit(OUT_EXISTS_MESSAGE) from None
    print(f"{len(selections)} dense selections for {len(queries)} queries at k={args.k}")
    print(f"ranked documents read: {len(texts)}   text mismatches: {mismatches}")
    print(f"network attempts: {guard.NETWORK_ATTEMPTS}   model calls: 0")
    return 0


def main(argv: list[str] | None = None) -> int:
    # The guard first: importing score_retrieval replaces the socket layer (retrieval-eval
    # spec §6.1), and its attempt counter is what each run reports.
    import score_retrieval as guard

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="§2's checks over the real corpus")
    select = sub.add_parser("select", help="pick one window per retrieved document")
    select.add_argument("--system", choices=("bm25", "dense"), required=True)
    select.add_argument("--run", help="ranking run id (default: the kept dev run for the system)")
    select.add_argument("--k", type=int, default=10)
    select.add_argument("--out", type=Path, required=True)
    select.add_argument("--window-build", help="window-store build run id (dense only)")
    select.add_argument("--query-manifest", type=Path,
                        help="embedding manifest holding the query vectors (dense only)")
    args = parser.parse_args(argv)

    keys = guard.reachable_keys()
    if keys:
        raise SystemExit(f"refusing to start: provider key(s) reachable: {', '.join(keys)}. "
                         f"Window verification and selection are $0.00 processes "
                         f"(attribution-spec §7.1).")
    if args.command == "verify":
        return do_verify(guard)
    return do_select(args, guard)


if __name__ == "__main__":
    sys.exit(main())
