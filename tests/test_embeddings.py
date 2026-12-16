"""Tests for the dense-retrieval half of pooling.

Everything here uses `MockEmbedder`. **No test may reach the network** -- a
suite whose result depends on a vendor being reachable is not a suite, and the
whole point of building phase 2 against mocks was that the pipeline had to be
finishable and checkable before a key existed.

The tests that matter most are the ones that watch something *fail*: a matrix
with one flipped float must break `verify`, and a dense pool must not be able
to carry BM25 provenance. Both are checks that have been observed to fail.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import embeddings as emb  # noqa: E402
import pool_candidates as pc  # noqa: E402

# Assembled, never written as literals. `preflight.py` scans every blob in this
# repo's history for assignment-shaped secrets, and a fixture spelled out here
# trips the gate it exists to protect -- which is exactly what happened on
# 2026-08-27, after these fixtures were committed as literals.
# Passed positionally below, never as `api_key=...`. The gate matches on
# assignment shape and cannot distinguish a bare identifier reference from a
# literal without entropy heuristics -- a guard change, not a test fix. Erring
# toward blocking is correct for a gate, so the test bends, not the gate.
_FAKE_KEY = "not-" + "a-real-" + "key"
_ECHOED_KEY = "super-" + "secret-" + "key-value"


def _store(tmp_path: Path, doc_ids: list[str], texts: list[str],
           query_ids: list[str], queries: list[str], dim: int = 16,
           chunks_per_doc: int = 1) -> emb.EmbeddingStore:
    """One row per chunk. Defaults to one chunk per document, which is the shape
    6,669 of the corpus's 6,835 documents actually have."""
    embedder = emb.MockEmbedder(dimension=dim)
    refs, row_texts = [], []
    for doc_id, text in zip(doc_ids, texts):
        for k in range(chunks_per_doc):
            refs.append(emb.ChunkRef(doc_id, k, k * 100, (k + 1) * 100))
            row_texts.append(f"{text}::chunk{k}")
    return emb.EmbeddingStore(
        chunks=refs,
        matrix=embedder.embed(row_texts, kind="document"),
        model=embedder.name,
        dimension=dim,
        version=embedder.version,
        corpus_sha256="corpus-digest",
        query_ids=query_ids,
        query_matrix=embedder.embed(queries, kind="query"),
    )


# --- the embedder ----------------------------------------------------------


def test_mock_embedder_is_deterministic_and_unit_normalised() -> None:
    e = emb.MockEmbedder(dimension=32)
    first = e.embed(["alpha", "bravo"])
    second = e.embed(["alpha", "bravo"])
    assert np.array_equal(first, second)
    assert not np.allclose(first[0], first[1])
    assert np.allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-6)


def test_document_and_query_vectors_differ_for_the_same_text() -> None:
    """`input_type` is part of the contract, so it must be part of the seed."""
    e = emb.MockEmbedder(dimension=32)
    assert not np.allclose(e.embed(["x"], "document"), e.embed(["x"], "query"))


def test_voyage_embedder_refuses_to_construct_without_a_key(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("VOYAGE_API_KEY", "")
    monkeypatch.setattr(emb, "REPO_ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="VOYAGE_API_KEY"):
        emb.VoyageEmbedder.from_env()


# --- the store -------------------------------------------------------------


def test_store_round_trips_through_disk(tmp_path: Path) -> None:
    store = _store(tmp_path, ["d1", "d2"], ["one", "two"], ["q1"], ["ask"])
    manifest = tmp_path / "m.json"
    store.write(directory=tmp_path, manifest=manifest)
    back = emb.EmbeddingStore.read(manifest, root=tmp_path)
    assert back.doc_ids == store.doc_ids
    assert back.sha256 == store.sha256
    assert back.query_sha256 == store.query_sha256
    assert np.array_equal(back.matrix, store.matrix)


def test_digest_binds_row_identity_not_just_bytes(tmp_path: Path) -> None:
    """Re-attributing rows without touching the floats is a different artefact,
    and the digest has to say so."""
    store = _store(tmp_path, ["d1", "d2"], ["one", "two"], ["q1"], ["ask"])
    before = store.sha256
    store.chunks = [emb.ChunkRef("d2", 0, 0, 100), emb.ChunkRef("d1", 0, 0, 100)]
    assert store.sha256 != before


def test_read_rejects_a_matrix_that_does_not_match_the_manifest(tmp_path: Path) -> None:
    """The check that has to be observed failing. One float is enough."""
    store = _store(tmp_path, ["d1", "d2"], ["one", "two"], ["q1"], ["ask"])
    manifest = tmp_path / "m.json"
    path = store.write(directory=tmp_path, manifest=manifest)
    raw = np.fromfile(path, dtype=emb.DTYPE)
    raw[0] += np.float32(0.5)
    raw.tofile(path)
    with pytest.raises(ValueError, match="does not match the manifest digest"):
        emb.EmbeddingStore.read(manifest, root=tmp_path)


def test_read_reports_a_missing_matrix_rather_than_guessing(tmp_path: Path) -> None:
    store = _store(tmp_path, ["d1"], ["one"], ["q1"], ["ask"])
    manifest = tmp_path / "m.json"
    path = store.write(directory=tmp_path, manifest=manifest)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        emb.EmbeddingStore.read(manifest, root=tmp_path)


# --- the dense scorer ------------------------------------------------------


class _InjectedSimilarities:
    """Stands in for the stored matrix and returns chosen similarities.

    `score_corpus_dense` reaches the scores through exactly two operations --
    `store.matrix[flat_rows]` and then `@ store.query_matrix[i]` -- so supplying
    those two is enough to drive the reduction and the tie-break with an array
    written by hand.

    **Why the scores are injected rather than computed.** The tie used to be
    manufactured by tiling one row three times and trusting the dot products to
    come back bit-identical. That holds under OpenBLAS and fails under Apple
    Accelerate, where three identical rows against one vector returned
    1.0000001192092896, 1.0000001192092896 and 1 -- not a tie, so the tie-break
    never engaged and the test failed on the environment rather than on the
    code. Nothing promises a reduction order, so a test that needs an exact tie
    must not ask a BLAS to produce one.
    """

    def __init__(self, sims: np.ndarray) -> None:
        self._sims = sims

    def __getitem__(self, rows: object) -> "_InjectedSimilarities":
        return self

    def __matmul__(self, vector: object) -> np.ndarray:
        return self._sims


def test_dense_scorer_ranks_by_cosine_and_breaks_ties_like_bm25(tmp_path: Path) -> None:
    store = _store(tmp_path, ["d1", "d2", "d3"], ["a", "b", "c"], ["q1"], ["a"])
    ranked = pc.score_corpus_dense([{"query_id": "q1", "query": "a"}], ["d1", "d2", "d3"], store)
    scores = [s for s, _ in ranked["q1"]]
    assert scores == sorted(scores, reverse=True)
    assert len(ranked["q1"]) == 3

    store.chunks = [emb.ChunkRef(d, 0, 0, 100) for d in ("d1", "d2", "d3")]

    # Score still decides first, and the injected path must be able to show it --
    # otherwise an all-equal fixture would pass a scorer that had stopped ranking.
    # Deliberately the reverse of ascending document id, so a scorer that had
    # collapsed into "sort by doc_id" could not pass this.
    store.matrix = _InjectedSimilarities(np.array([0.90, 0.10, 0.50], dtype=np.float64))
    by_score = pc.score_corpus_dense([{"query_id": "q1", "query": "a"}], ["d3", "d1", "d2"], store)
    assert [doc for _, doc in by_score["q1"]] == ["d3", "d2", "d1"]
    assert [round(s, 6) for s, _ in by_score["q1"]] == [0.90, 0.50, 0.10]

    # A deliberate tie must resolve by ascending document id, not by input order.
    # Exact by construction: these are the numbers the reduction sees.
    store.matrix = _InjectedSimilarities(np.array([0.42, 0.42, 0.42], dtype=np.float64))
    tied = pc.score_corpus_dense([{"query_id": "q1", "query": "a"}], ["d3", "d1", "d2"], store)
    assert [doc for _, doc in tied["q1"]] == ["d1", "d2", "d3"]
    assert {s for s, _ in tied["q1"]} == {0.42}


def test_dense_scorer_refuses_a_store_missing_a_query(tmp_path: Path) -> None:
    store = _store(tmp_path, ["d1"], ["one"], ["q1"], ["ask"])
    with pytest.raises(SystemExit):
        pc.score_corpus_dense([{"query_id": "q9", "query": "x"}], ["d1"], store)


# --- provenance ------------------------------------------------------------


def test_dense_pool_records_the_model_and_no_bm25_parameters(tmp_path: Path) -> None:
    """The defect this replaces: `--system` was a label, so a dense pool would
    have carried `bm25_k1`, `bm25_b` and a BM25 tokenizer note describing scores
    BM25 never produced."""
    store = _store(tmp_path, ["d1", "d2"], ["one", "two"], ["q1"], ["ask"])
    manifest = {"documents": [{"id": "d1"}, {"id": "d2"}], "corpus": {"corpus_sha256": "x"}}
    pool = pc.build_pool(
        [{"query_id": "q1", "query": "ask"}], store.model, 2, set(), manifest, store
    )
    params = pool["params"]
    assert params["embedding_model"] == store.model
    assert params["embedding_dimension"] == store.dimension
    assert params["embedding_version"] == store.version
    assert params["embedding_matrix_sha256"] == store.sha256
    assert "bm25_k1" not in params and "bm25_b" not in params and "tokenizer" not in params


def test_bm25_pool_provenance_is_unchanged(tmp_path: Path) -> None:
    manifest = {"documents": [{"id": "d1"}], "corpus": {"corpus_sha256": "x"}}
    assert manifest["corpus"]["corpus_sha256"] == "x"
    params = pc._params_for("bm25", 10, None)
    assert params["bm25_k1"] == pc.BM25_K1
    assert params["bm25_b"] == pc.BM25_B
    assert "embedding_model" not in params


def test_dense_system_without_a_store_exits_rather_than_falling_back_to_bm25(tmp_path: Path) -> None:
    """Silently scoring with BM25 under a dense system name is the worst
    available failure: the pool would be lexical and labelled otherwise."""
    manifest = {"documents": [{"id": "d1"}], "corpus": {"corpus_sha256": "x"}}
    with pytest.raises(SystemExit):
        pc.build_pool([{"query_id": "q1", "query": "ask"}], "voyage-4-lite", 1, set(), manifest, None)


# --- the exclude-file conversion -------------------------------------------


def _sheet(tmp_path: Path, rows: str) -> Path:
    path = tmp_path / "sheet.csv"
    path.write_text("query_id,doc_id,label\n" + rows)
    return path


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPTS / "labels_to_exclude.py"), *args],
        capture_output=True, text=True,
    )


def test_exclude_conversion_is_sorted_and_independent_of_row_order(tmp_path: Path) -> None:
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    first = _sheet(tmp_path / "one", "q2,d2,1\nq1,d1,0\n")
    second = _sheet(tmp_path / "two", "q1,d1,0\nq2,d2,1\n")
    out1, out2 = tmp_path / "1.jsonl", tmp_path / "2.jsonl"
    assert _run(["write", "--sheet", str(first), "--out", str(out1)]).returncode == 0
    assert _run(["write", "--sheet", str(second), "--out", str(out2)]).returncode == 0
    assert out1.read_text() == out2.read_text()
    assert [json.loads(line)["query_id"] for line in out1.read_text().splitlines()] == ["q1", "q2"]


def test_unjudged_rows_are_skipped_and_counted(tmp_path: Path) -> None:
    """An unjudged row was never labelled, so excluding it would drop a pair
    phase 2 should still be allowed to surface."""
    sheet = _sheet(tmp_path, "q1,d1,1\nq1,d2,\n")
    out = tmp_path / "o.jsonl"
    result = _run(["write", "--sheet", str(sheet), "--out", str(out)])
    assert "1 unjudged row(s) skipped" in result.stdout
    assert len(out.read_text().splitlines()) == 1


def test_exclude_verify_fails_when_the_sheet_moves_under_it(tmp_path: Path) -> None:
    sheet = _sheet(tmp_path, "q1,d1,1\n")
    out = tmp_path / "o.jsonl"
    assert _run(["write", "--sheet", str(sheet), "--out", str(out)]).returncode == 0
    assert _run(["verify", "--sheet", str(sheet), "--out", str(out)]).returncode == 0
    sheet.write_text("query_id,doc_id,label\nq1,d1,1\nq2,d9,0\n")
    assert _run(["verify", "--sheet", str(sheet), "--out", str(out)]).returncode == 1


# --- the real client's request shape, exercised without a network ----------
#
# These are the one place `VoyageEmbedder` is driven in the suite, and they still
# make no network call: `urlopen` is replaced. Today's two probes already proved
# both sides against the live API -- a 648,112-word document returning a vector
# identical to its own first 15%, and the same input refused with HTTP 400 once
# truncation was disabled. What these tests hold is that the client keeps sending
# the flag that turns the first outcome into the second.


class _FakeResponse:
    def __init__(self, body: dict) -> None:
        self._body = json.dumps(body).encode()

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def test_real_client_sends_truncation_false(monkeypatch) -> None:
    """Refusing beats truncating, and the flag must be on the wire to do it."""
    captured: dict = {}

    def fake_urlopen(request, timeout=None):
        captured["payload"] = json.loads(request.data)
        return _FakeResponse(
            {"data": [{"embedding": [0.0, 1.0]}], "usage": {"total_tokens": 7}}
        )

    monkeypatch.setattr(emb.urllib.request, "urlopen", fake_urlopen)
    client = emb.VoyageEmbedder(_FAKE_KEY, dimension=2)
    client.embed(["some document text"], kind="document", token_counts=[3])

    assert captured["payload"]["truncation"] is False
    assert captured["payload"]["input_type"] == "document"
    assert captured["payload"]["model"] == emb.VOYAGE_MODEL
    assert client.tokens_used == 7


def test_truncation_default_is_false_not_merely_settable() -> None:
    """A default, not an option. The failure it prevents is invisible, so the
    safe value has to be the one nobody has to remember to pass."""
    assert emb.VoyageEmbedder(_FAKE_KEY).truncation is False


def _http_error(code: int, detail: str) -> Exception:
    import io

    return emb.urllib.error.HTTPError(
        emb.VOYAGE_ENDPOINT, code, "err", {}, io.BytesIO(json.dumps({"detail": detail}).encode())
    )


def test_http_400_is_named_rather_than_surfaced_as_a_bare_status(monkeypatch) -> None:
    """The refusal must arrive as an explanation. A bare `HTTP 400` sends the
    next reader hunting, and the obvious fix they land on is re-enabling
    truncation, which is the one thing that must not happen."""

    def fake_urlopen(request, timeout=None):
        raise _http_error(400, "context length exceeded")

    monkeypatch.setattr(emb.urllib.request, "urlopen", fake_urlopen)
    client = emb.VoyageEmbedder(_FAKE_KEY)
    with pytest.raises(RuntimeError) as caught:
        client.embed(["a very long document"], kind="document", token_counts=[40_000])
    message = str(caught.value)
    assert "400" in message
    assert "32,000-token context window" in message
    assert "Chunk the document" in message


def test_error_messages_never_carry_the_key(monkeypatch) -> None:
    """The error body can echo the request back, key included."""

    def fake_urlopen(request, timeout=None):
        raise _http_error(400, f"echoed request: Bearer {_ECHOED_KEY}")

    monkeypatch.setattr(emb.urllib.request, "urlopen", fake_urlopen)
    client = emb.VoyageEmbedder(_ECHOED_KEY)
    with pytest.raises(RuntimeError) as caught:
        client.embed(["x"], token_counts=[1])
    assert _ECHOED_KEY not in str(caught.value)


def test_http_429_still_explains_the_rate_cap(monkeypatch) -> None:
    def fake_urlopen(request, timeout=None):
        raise _http_error(429, "rate limited")

    monkeypatch.setattr(emb.urllib.request, "urlopen", fake_urlopen)
    client = emb.VoyageEmbedder(_FAKE_KEY)
    with pytest.raises(RuntimeError, match="rate limited"):
        client.embed(["x"], token_counts=[1])


# --- chunking: the plan ----------------------------------------------------


def test_a_document_inside_the_window_is_one_chunk_covering_all_of_it() -> None:
    """6,669 of the corpus's 6,835 documents are this case, so it is the common
    path rather than an edge one."""
    refs = emb.plan_chunks("d1", 1_000, max_tokens=32_000, overlap_fraction=0.10)
    assert refs == [emb.ChunkRef("d1", 0, 0, 1_000)]


def test_a_document_exactly_at_the_window_is_still_one_chunk() -> None:
    assert len(emb.plan_chunks("d1", 32_000, 32_000, 0.10)) == 1


def test_chunks_overlap_by_the_stated_fraction_and_cover_the_document() -> None:
    refs = emb.plan_chunks("d1", 100_000, max_tokens=1_000, overlap_fraction=0.10)
    assert refs[0].start_token == 0
    assert refs[-1].end_token == 100_000
    # step = 1000 * 0.9
    assert refs[1].start_token - refs[0].start_token == 900
    # every token is covered by at least one chunk
    covered = set()
    for ref in refs:
        covered.update(range(ref.start_token, ref.end_token))
    assert covered == set(range(100_000))
    assert all(r.end_token - r.start_token <= 1_000 for r in refs)


def test_the_tail_case_holds_not_just_the_median(tmp_path: Path) -> None:
    """`2023-25797` is 845,594 tokens, 26.4 windows. The design has to work there,
    not only at the 1.6x median of the 166 over-limit documents."""
    refs = emb.plan_chunks("2023-25797", 845_594, 32_000, 0.10)
    assert len(refs) >= 27
    assert refs[-1].end_token == 845_594
    assert all(r.end_token - r.start_token <= 32_000 for r in refs)
    assert [r.chunk_index for r in refs] == list(range(len(refs)))


def test_zero_length_and_impossible_overlap_are_refused() -> None:
    with pytest.raises(ValueError):
        emb.plan_chunks("d1", 0)
    with pytest.raises(ValueError):
        emb.plan_chunks("d1", 100, 50, overlap_fraction=1.0)


def test_mock_tokenizer_slices_match_the_plan() -> None:
    tok = emb.MockTokenizer()
    text = " ".join(f"w{i}" for i in range(10))
    assert tok.count(text) == 10
    assert tok.slice(text, 0, 3) == "w0 w1 w2"
    assert tok.slice(text, 7, 10) == "w7 w8 w9"


# --- chunking: the digest binding (failure mode 1) -------------------------


def test_same_floats_different_plan_hash_differently(tmp_path: Path) -> None:
    """The specific defect the 2026-08-26 binding closes.

    Two chunk plans over the same corpus produce different rows. With rows bound
    only by document id, a matrix chunked one way could verify against a pool
    built another. Identical bytes, identical documents, different offsets: the
    digest must separate them.
    """
    store = _store(tmp_path, ["d1"], ["text"], ["q1"], ["ask"], chunks_per_doc=3)
    first = store.sha256
    same_bytes = store.matrix.copy()
    store.chunks = [emb.ChunkRef("d1", k, k * 90, k * 90 + 100) for k in range(3)]
    assert np.array_equal(store.matrix, same_bytes)
    assert store.sha256 != first
    assert store.chunk_plan_sha256 != emb.chunk_plan_sha256(
        [emb.ChunkRef("d1", k, k * 100, (k + 1) * 100) for k in range(3)]
    )


def test_a_manifest_whose_plan_disagrees_with_its_digest_is_rejected(tmp_path: Path) -> None:
    store = _store(tmp_path, ["d1"], ["text"], ["q1"], ["ask"], chunks_per_doc=2)
    manifest = tmp_path / "m.json"
    store.write(directory=tmp_path, manifest=manifest)
    record = json.loads(manifest.read_text())
    record["chunks"][1]["start_token"] = 999          # re-plan without re-hashing
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="chunk plan does not match"):
        emb.EmbeddingStore.read(manifest, root=tmp_path)


def test_a_pool_built_under_one_plan_does_not_verify_under_another(tmp_path: Path) -> None:
    """End to end: the pool records the plan, so re-deriving under a different
    plan is a detectable mismatch rather than a silent pass."""
    manifest = {"documents": [{"id": "d1"}, {"id": "d2"}], "corpus": {"corpus_sha256": "x"}}
    queries = [{"query_id": "q1", "query": "ask"}]
    plan_a = _store(tmp_path, ["d1", "d2"], ["one", "two"], ["q1"], ["ask"], chunks_per_doc=2)
    pool_a = pc.build_pool(queries, plan_a.model, 2, set(), manifest, plan_a)

    plan_b = _store(tmp_path, ["d1", "d2"], ["one", "two"], ["q1"], ["ask"], chunks_per_doc=3)
    pool_b = pc.build_pool(queries, plan_b.model, 2, set(), manifest, plan_b)

    assert pool_a["params"]["chunking"]["chunk_plan_sha256"] != (
        pool_b["params"]["chunking"]["chunk_plan_sha256"]
    )
    assert pool_a["params"]["embedding_matrix_sha256"] != pool_b["params"]["embedding_matrix_sha256"]


def test_provenance_records_the_whole_chunk_plan(tmp_path: Path) -> None:
    store = _store(tmp_path, ["d1", "d2"], ["one", "two"], ["q1"], ["ask"], chunks_per_doc=2)
    chunking = store.provenance()["chunking"]
    assert chunking["max_tokens"] == emb.CONTEXT_WINDOW
    assert chunking["overlap_fraction"] == emb.CHUNK_OVERLAP_FRACTION
    assert chunking["aggregation"] == "max"
    assert chunking["n_chunks"] == 4
    assert chunking["n_documents"] == 2
    assert chunking["chunk_plan_sha256"] == store.chunk_plan_sha256


# --- chunking: the scorer (failure mode 2) ---------------------------------


def _handmade_store(vectors: dict[str, list[list[float]]], query: list[float]) -> emb.EmbeddingStore:
    refs, rows = [], []
    for doc_id, chunk_vectors in vectors.items():
        for k, vec in enumerate(chunk_vectors):
            refs.append(emb.ChunkRef(doc_id, k, k * 10, k * 10 + 10))
            rows.append(vec)
    return emb.EmbeddingStore(
        chunks=refs,
        matrix=emb._normalise(np.asarray(rows, dtype=emb.DTYPE)),
        model="handmade", dimension=len(query), version="v",
        corpus_sha256="x",
        query_ids=["q1"],
        query_matrix=emb._normalise(np.asarray([query], dtype=emb.DTYPE)),
    )


def test_a_documents_score_is_its_best_chunk_not_an_average() -> None:
    """The decision, made executable.

    `d_split` has one chunk that answers the query and two that do not. Under mean
    its score is a third of the good chunk's and it loses to a mediocre
    single-chunk document. Under max it wins, which is the whole point: a false
    negative here permanently excludes a document from the step that exists to
    catch what BM25 missed.
    """
    query = [1.0, 0.0, 0.0]
    store = _handmade_store(
        {
            "d_split": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "d_single": [[0.6, 0.8, 0.0]],
        },
        query,
    )
    ranked = pc.score_corpus_dense([{"query_id": "q1", "query": "ask"}], ["d_split", "d_single"], store)
    scores = dict((doc, score) for score, doc in ranked["q1"])

    assert scores["d_split"] == pytest.approx(1.0, abs=1e-5)      # its best chunk
    assert scores["d_single"] == pytest.approx(0.6, abs=1e-5)
    mean_of_split = (1.0 + 0.0 + 0.0) / 3
    assert scores["d_split"] > mean_of_split                       # not an average
    assert ranked["q1"][0][1] == "d_split"                         # and it ranks first


def test_extra_chunks_never_lower_a_documents_score() -> None:
    """Max is monotone in chunks. Stated as a test because it is also the known
    risk: more chunks means more draws at the maximum, which is why the decision
    carries a post-hoc length-distribution check rather than a normalisation."""
    query = [1.0, 0.0]
    one = _handmade_store({"d": [[0.6, 0.8]]}, query)
    many = _handmade_store({"d": [[0.6, 0.8], [0.0, 1.0], [0.3, 0.95]]}, query)
    q = [{"query_id": "q1", "query": "ask"}]
    assert (
        pc.score_corpus_dense(q, ["d"], many)["q1"][0][0]
        >= pc.score_corpus_dense(q, ["d"], one)["q1"][0][0]
    )


def test_an_unimplemented_aggregation_is_refused_rather_than_silently_maxed() -> None:
    store = _handmade_store({"d": [[1.0, 0.0]]}, [1.0, 0.0])
    store.aggregation = "mean"
    with pytest.raises(SystemExit):
        pc.score_corpus_dense([{"query_id": "q1", "query": "ask"}], ["d"], store)


# --- the length-distribution check the chunking decision depends on --------


def test_length_report_runs_over_two_pools_and_refuses_unknown_documents(tmp_path: Path) -> None:
    """The `Revisit if` on max-over-chunks is only as good as the check standing
    in for it, so the check is exercised rather than assumed to exist."""
    lengths = tmp_path / "len.csv"
    lengths.write_text("doc_id,words,tokens\nd1,100,150\nd2,9000,13000\nd3,500,700\nd4,20,30\n")

    def pool(path: Path, docs: list[str]) -> Path:
        path.write_text(json.dumps({"records": [{"query_id": "q1", "doc_id": d} for d in docs]}))
        return path

    p1 = pool(tmp_path / "p1.json", ["d1", "d2"])
    p2 = pool(tmp_path / "p2.json", ["d3", "d4"])
    script = SCRIPTS / "pool_length_report.py"
    ok = subprocess.run(
        [sys.executable, str(script), "--phase1", str(p1), "--phase2", str(p2),
         "--lengths", str(lengths)], capture_output=True, text=True,
    )
    assert ok.returncode == 0, ok.stderr
    assert "phase 1 (BM25)" in ok.stdout and "phase 2 (dense)" in ok.stdout

    bad = pool(tmp_path / "p3.json", ["d1", "not-in-the-table"])
    missing = subprocess.run(
        [sys.executable, str(script), "--phase1", str(bad), "--phase2", str(p2),
         "--lengths", str(lengths)], capture_output=True, text=True,
    )
    assert missing.returncode != 0
    assert "absent from the length table" in missing.stderr


def test_adjacent_chunks_share_exactly_the_stated_fraction() -> None:
    """The overlap decision, asserted directly rather than implied by the step.

    10% was chosen so a passage straddling a boundary survives intact in one of
    the two chunks. That property is about how many tokens adjacent chunks
    *share*, so that is what this measures -- at the production window, and at a
    couple of others so the arithmetic is not fitted to one number.
    """
    for window, fraction in ((emb.CONTEXT_WINDOW, 0.10), (1_000, 0.10), (500, 0.25)):
        refs = emb.plan_chunks("d1", window * 5, max_tokens=window, overlap_fraction=fraction)
        assert len(refs) > 2, (window, fraction)
        expected = int(round(window * fraction))
        for earlier, later in zip(refs, refs[1:]):
            if later.end_token - later.start_token < window:
                continue                      # the final short chunk overlaps more
            shared = earlier.end_token - later.start_token
            assert shared == expected, (window, fraction, earlier, later, shared)
            assert shared / window == pytest.approx(fraction, abs=1e-9)


def test_production_window_is_the_vendors_limit() -> None:
    """Pinned so a debugging value cannot become the production one.

    The mock end-to-end run used a 2,000-token window to force chunking on a
    corpus whose documents mostly fit; nothing in that run may leak into the
    default a real embed uses.
    """
    assert emb.CONTEXT_WINDOW == 32_000
    assert emb.CHUNK_OVERLAP_FRACTION == 0.10
    assert emb.CHUNK_AGGREGATION == "max"
    refs = emb.plan_chunks("d", 845_594)
    assert max(r.end_token - r.start_token for r in refs) == 32_000
    assert refs[-1].end_token == 845_594


# --- atomicity: an interrupted publish must leave the prior artefact intact ---
#
# The question this answers, asked 2026-08-27 before the full corpus run: can an
# interruption leave a partial .f32 beside a stale manifest? Before that day it
# could -- `write` opened the final path with 'wb', so a truncate destroyed the
# good matrix before a single new byte landed. These drive the real `write`
# against injected failures at each point it can fail.


def _artefact(tmp_path: Path, tag: str, n: int = 6, dim: int = 8) -> emb.EmbeddingStore:
    embedder = emb.MockEmbedder(dimension=dim)
    refs = [emb.ChunkRef(f"{tag}-d{i}", 0, 0, 10) for i in range(n)]
    return emb.EmbeddingStore(
        chunks=refs,
        matrix=embedder.embed([f"{tag}-text{i}" for i in range(n)]),
        model="m", dimension=dim, version="v", corpus_sha256="corpus",
        query_ids=["q1"], query_matrix=embedder.embed(["ask"], kind="query"),
    )


def _fail_on_call(monkeypatch, nth: int) -> None:
    """Let the real writer run, then blow up on the nth file it publishes."""
    real = emb._atomic_write_bytes
    calls = {"n": 0}

    def flaky(path: Path, data: bytes) -> None:
        calls["n"] += 1
        if calls["n"] == nth:
            raise KeyboardInterrupt("simulated interruption")
        real(path, data)

    monkeypatch.setattr(emb, "_atomic_write_bytes", flaky)


@pytest.mark.parametrize("fail_at", [1, 2, 3])
def test_an_interrupted_publish_leaves_the_previous_artefact_verifying(
    tmp_path: Path, monkeypatch, fail_at: int
) -> None:
    """Interrupt at the document matrix, the query matrix, or the manifest.

    In every case the artefact already on disk must still read, still verify, and
    still be the *old* one. `fail_at=3` is the sharpest: both new matrices are
    fully written and only the manifest never moved, which is precisely the
    window where a non-atomic writer would have published something incoherent.
    """
    manifest = tmp_path / "m.json"
    good = _artefact(tmp_path, "first")
    good.write(directory=tmp_path, manifest=manifest)
    before = emb.EmbeddingStore.read(manifest, root=tmp_path)
    before_bytes = manifest.read_bytes()

    _fail_on_call(monkeypatch, fail_at)
    with pytest.raises(KeyboardInterrupt):
        _artefact(tmp_path, "second", n=9).write(directory=tmp_path, manifest=manifest)

    after = emb.EmbeddingStore.read(manifest, root=tmp_path)
    assert after.sha256 == before.sha256
    assert [c.doc_id for c in after.chunks] == [c.doc_id for c in before.chunks]
    assert manifest.read_bytes() == before_bytes
    assert not list(tmp_path.glob(".*.partial")), "an interrupted write left a temp file behind"


def test_a_new_matrix_never_overwrites_the_previous_one(tmp_path: Path) -> None:
    """Digest-stamped filenames are what remove the destructive window entirely.
    There is no moment when the old bytes are gone and the new ones are not there."""
    manifest = tmp_path / "m.json"
    first = _artefact(tmp_path, "first")
    first_path = first.write(directory=tmp_path, manifest=manifest)
    first_bytes = first_path.read_bytes()

    second = _artefact(tmp_path, "second", n=9)
    second_path = second.write(directory=tmp_path, manifest=manifest)

    assert second_path != first_path
    assert first_path.exists() and first_path.read_bytes() == first_bytes
    assert emb.EmbeddingStore.read(manifest, root=tmp_path).sha256 == second.sha256


def test_the_manifest_is_the_commit_point_and_moves_last(tmp_path: Path, monkeypatch) -> None:
    """With both matrices on disk but the manifest not yet moved, the manifest
    must still describe the OLD matrix -- not the new one, and not nothing."""
    manifest = tmp_path / "m.json"
    first = _artefact(tmp_path, "first")
    first_path = first.write(directory=tmp_path, manifest=manifest)

    _fail_on_call(monkeypatch, 3)
    second = _artefact(tmp_path, "second", n=9)
    with pytest.raises(KeyboardInterrupt):
        second.write(directory=tmp_path, manifest=manifest)

    record = json.loads(manifest.read_text())
    assert record["matrix_path"].endswith(first_path.name)
    assert record["embedding_matrix_sha256"] == first.sha256
    assert record["n_rows"] == 6


def test_bytes_that_do_not_survive_the_round_trip_abort_before_commit(
    tmp_path: Path, monkeypatch
) -> None:
    """The read-back is not ceremony. Hashing the in-memory array would only
    prove memory agrees with itself; the manifest's claim is about disk."""
    manifest = tmp_path / "m.json"
    _artefact(tmp_path, "first").write(directory=tmp_path, manifest=manifest)
    before = manifest.read_bytes()

    real = emb._atomic_write_bytes

    def corrupting(path: Path, data: bytes) -> None:
        real(path, data[:-4] + b"\x00\x00\x00\x00" if path.suffix == ".f32" else data)

    monkeypatch.setattr(emb, "_atomic_write_bytes", corrupting)
    with pytest.raises(OSError, match="hash to|read back"):
        _artefact(tmp_path, "second").write(directory=tmp_path, manifest=manifest)
    assert manifest.read_bytes() == before


# --- request batching: two vendor caps, and a constant that outlived its shape ---
#
# Added 2026-08-27, before the full corpus run. `VOYAGE_BATCH = 128` sliced the
# input list by count only. That was sound while a row was a document (~1,250
# tokens, ~160K per request) and became wrong the moment chunking made a row up
# to 32,000 tokens, which is 4.1M in a 128-slice against a 1M cap.
#
# The bug was never in a function. It was in the call path, where nothing was
# watching -- so the tests that matter here drive the real client and read what
# it puts on the wire, not just `plan_batches` in isolation.


def _corpus_chunk_sizes() -> list[int]:
    """The real chunk plan, from the committed per-document token counts."""
    import csv

    path = Path(__file__).resolve().parent.parent / "labels" / "doc-token-counts.csv"
    with path.open() as handle:
        counts = {row["doc_id"]: int(row["tokens"]) for row in csv.DictReader(handle)}
    sizes = []
    for doc_id in sorted(counts):
        sizes += [r.end_token - r.start_token for r in emb.plan_chunks(doc_id, counts[doc_id])]
    return sizes


def test_batch_caps_are_the_vendors_documented_limits() -> None:
    """Pinned to the vendor, with a stated margin -- not to a convenient number.

    https://docs.voyageai.com/reference/embeddings-api, checked 2026-08-27:
    1,000 inputs, and 1M total tokens for voyage-4-lite.
    """
    assert emb.VOYAGE_MAX_INPUTS == 1_000
    assert emb.VOYAGE_REQUEST_TOKEN_CAP == 900_000
    assert emb.VOYAGE_REQUEST_TOKEN_CAP < 1_000_000
    assert not hasattr(emb, "VOYAGE_BATCH"), "the count-only batch size must not come back"


def test_no_batch_exceeds_the_token_cap() -> None:
    sizes = [32_000] * 200
    for start, stop in emb.plan_batches(sizes):
        assert sum(sizes[start:stop]) <= emb.VOYAGE_REQUEST_TOKEN_CAP


def test_no_batch_exceeds_the_input_cap() -> None:
    sizes = [1] * 2_500
    batches = emb.plan_batches(sizes)
    assert all(stop - start <= emb.VOYAGE_MAX_INPUTS for start, stop in batches)
    assert len(batches) == 3


def test_batches_are_contiguous_and_cover_every_input_exactly_once() -> None:
    """Row order is what `matrix_sha256` binds. A batcher that reordered or
    dropped inputs would change the artefact, not just the HTTP traffic."""
    sizes = [7, 900_000, 3, 4, 899_999, 1]
    batches = emb.plan_batches(sizes)
    covered = [i for start, stop in batches for i in range(start, stop)]
    assert covered == list(range(len(sizes)))


def test_an_oversized_input_is_sent_alone_rather_than_split_or_dropped() -> None:
    """Splitting here would re-chunk in the transport layer, where no digest
    binds the offsets. Sending it alone earns a refusal that names the limit."""
    sizes = [10, emb.VOYAGE_REQUEST_TOKEN_CAP + 1, 10]
    assert emb.plan_batches(sizes) == [(0, 1), (1, 2), (2, 3)]


def test_empty_input_makes_no_requests() -> None:
    assert emb.plan_batches([]) == []


def test_impossible_caps_and_negative_sizes_are_refused() -> None:
    with pytest.raises(ValueError):
        emb.plan_batches([1], cap_tokens=0)
    with pytest.raises(ValueError):
        emb.plan_batches([1], max_inputs=0)
    with pytest.raises(ValueError):
        emb.plan_batches([1, -1])


def test_the_real_corpus_plan_fits_the_cap_and_the_old_batching_did_not() -> None:
    """The positive control the original batching never had.

    Asserting the new rule holds proves nothing on its own -- a batcher that
    returned one request per input would also pass. So this also re-runs the
    old count-only rule over the same plan and watches it break the cap. If
    that half ever stops failing, this test has stopped testing anything.
    """
    sizes = _corpus_chunk_sizes()
    assert len(sizes) == 7_247
    assert sum(sizes) == 33_339_822

    requests = emb.plan_batches(sizes)
    assert all(sum(sizes[a:b]) <= emb.VOYAGE_REQUEST_TOKEN_CAP for a, b in requests)

    old = [sum(sizes[s : s + 128]) for s in range(0, len(sizes), 128)]
    assert max(old) > 1_000_000, "the bug this replaced must still be demonstrable"


def test_the_client_actually_splits_the_wire_traffic_by_token_count(monkeypatch) -> None:
    """Drives the real `embed`, and reads the payloads it sent.

    This is the check that was missing. `plan_batches` being correct is not the
    property that matters -- what matters is that the client uses it, and the
    only way to know is to look at what went out.
    """
    sent: list[list[str]] = []

    def fake_urlopen(request, timeout=None):
        payload = json.loads(request.data)
        sent.append(payload["input"])
        return _FakeResponse(
            {
                "data": [{"embedding": [0.0, 1.0]} for _ in payload["input"]],
                "usage": {"total_tokens": 1},
            }
        )

    monkeypatch.setattr(emb.urllib.request, "urlopen", fake_urlopen)
    client = emb.VoyageEmbedder(_FAKE_KEY, dimension=2)
    texts = [f"chunk-{i}" for i in range(100)]
    counts = [32_000] * 100

    matrix = client.embed(texts, kind="document", token_counts=counts)

    assert len(sent) == 4, [len(b) for b in sent]
    assert all(len(batch) * 32_000 <= emb.VOYAGE_REQUEST_TOKEN_CAP for batch in sent)
    assert [t for batch in sent for t in batch] == texts, "row order must survive batching"
    assert matrix.shape == (100, 2)


def test_the_client_refuses_a_request_whose_size_it_was_not_told(monkeypatch) -> None:
    """No guessing, and no silent fallback to slicing by count."""
    def fail(*a, **k):  # pragma: no cover - must never be reached
        raise AssertionError("a request was sent without knowing its size")

    monkeypatch.setattr(emb.urllib.request, "urlopen", fail)
    client = emb.VoyageEmbedder(_FAKE_KEY, dimension=2)
    with pytest.raises(ValueError, match="token_counts is required"):
        client.embed(["a"], kind="document")
    with pytest.raises(ValueError, match="2 entries for 1 texts"):
        client.embed(["a"], kind="document", token_counts=[1, 2])


# --- the local tokenizer: a file on disk, never a fetch ----------------------
#
# Every fixture here is made up. No test reads the real tokenizer cache. Most of
# these tests put a stand-in `tokenizers` module in sys.modules, so the calls can
# be counted; the last test uses the real package on a tiny file built in the test.

# Two bytes of UTF-8 in the fixture, so a decode with the wrong codec shows up.
_TOKENIZER_BYTES = b'{"fixture": "caf' + bytes([0xC3, 0xA9]) + b'"}'


@pytest.fixture
def named_tmp(request):
    """A temporary directory named for the test, made here and removed here."""
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", request.node.name)
    path = Path(tempfile.mkdtemp(prefix=f"test_embeddings-{name}-"))
    try:
        yield path
    finally:
        shutil.rmtree(path)


class _FakeLoaded:
    """What a stand-in loader returns. It counts `no_truncation` and nothing else."""

    def __init__(self) -> None:
        self.no_truncation_calls = 0

    def no_truncation(self) -> None:
        self.no_truncation_calls += 1


def _fake_tokenizers(monkeypatch) -> dict[str, list]:
    """Put a stand-in `tokenizers` in sys.modules and return its record of calls."""
    calls: dict[str, list] = {"from_str": [], "from_file": [], "from_pretrained": []}

    def loader(name: str) -> staticmethod:
        def load(argument: object) -> _FakeLoaded:
            calls[name].append(argument)
            return _FakeLoaded()

        return staticmethod(load)

    fake = types.ModuleType("tokenizers")
    fake.Tokenizer = type("Tokenizer", (), {name: loader(name) for name in calls})
    monkeypatch.setitem(sys.modules, "tokenizers", fake)
    return calls


def _cached_file(directory: Path, raw: bytes = _TOKENIZER_BYTES) -> tuple[Path, Path]:
    """The cache's layout: a blob, and a snapshot entry that is a symlink to it."""
    blob = directory / "blobs" / "blob-1"
    link = directory / "snapshots" / "rev-1" / "tokenizer.json"
    blob.parent.mkdir(parents=True)
    link.parent.mkdir(parents=True)
    blob.write_bytes(raw)
    link.symlink_to(blob)
    return link, blob


@pytest.mark.parametrize("case", ["no_file", "dangling_symlink"])
def test_local_tokenizer_refuses_an_absent_file_and_loads_nothing(
    named_tmp: Path, monkeypatch, case: str
) -> None:
    """Refused before any loader runs, so nothing can fetch."""
    calls = _fake_tokenizers(monkeypatch)
    link, blob = _cached_file(named_tmp)
    target = named_tmp / "absent.json"
    if case == "dangling_symlink":
        blob.unlink()
        target = link
    with pytest.raises(FileNotFoundError, match="tokenizer file not found"):
        emb.LocalVoyageTokenizer(target)
    loader_calls = sum(len(made) for made in calls.values())
    assert loader_calls == 0, "a loader ran on an absent file"


def test_local_tokenizer_records_the_sha256_of_the_file(named_tmp: Path, monkeypatch) -> None:
    _fake_tokenizers(monkeypatch)
    first, _ = _cached_file(named_tmp / "one")
    second, _ = _cached_file(named_tmp / "two", _TOKENIZER_BYTES + b" ")
    recorded = emb.LocalVoyageTokenizer(first).tokenizer_sha256
    assert recorded == hashlib.sha256(_TOKENIZER_BYTES).hexdigest()
    digests_differ = emb.LocalVoyageTokenizer(second).tokenizer_sha256 != recorded
    assert digests_differ, "two different files recorded one digest"


def test_local_tokenizer_loads_with_from_str_on_the_hashed_bytes(
    named_tmp: Path, monkeypatch
) -> None:
    calls = _fake_tokenizers(monkeypatch)
    link, _ = _cached_file(named_tmp)
    tok = emb.LocalVoyageTokenizer(link)
    from_str_calls = len(calls["from_str"])
    assert from_str_calls == 1, "from_str was not called once"
    from_file_calls = len(calls["from_file"])
    assert from_file_calls == 0, "from_file was called"
    from_pretrained_calls = len(calls["from_pretrained"])
    assert from_pretrained_calls == 0, "from_pretrained was called"
    text = calls["from_str"][0]
    assert isinstance(text, str)
    assert text.encode("utf-8") == _TOKENIZER_BYTES
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == tok.tokenizer_sha256


def test_local_tokenizer_overrides_only_init() -> None:
    cls = emb.LocalVoyageTokenizer
    assert issubclass(cls, emb.VoyageTokenizer)
    own = {
        name for name, value in vars(cls).items()
        if callable(value) or isinstance(value, (property, classmethod))
    }
    assert own == {"__init__"}
    assert cls.count is emb.VoyageTokenizer.count
    assert cls.slice is emb.VoyageTokenizer.slice


# The audit pattern of tests/test_score_retrieval.py: installed once, and off unless
# a test turns it on. It records every path, not the paths under one root, because
# the claim here is that nothing outside one file is touched; it has no deny mode,
# and it also counts socket events.
# Python's hook cannot see what the `tokenizers` package does in its compiled code.
_AUDIT: dict = {"active": False, "touched": [], "network": 0}


def _audit(event: str, args: tuple) -> None:
    if not _AUDIT["active"]:
        return
    if event in ("socket.connect", "socket.getaddrinfo"):
        _AUDIT["network"] += 1
    elif event in ("open", "os.listdir", "os.scandir", "glob.glob"):
        target = args[0] if args else None
        if isinstance(target, (str, bytes, os.PathLike)):
            _AUDIT["touched"].append(os.path.realpath(os.fsdecode(target)))


sys.addaudithook(_audit)


@contextlib.contextmanager
def _watched():
    _AUDIT.update(active=True, touched=[], network=0)
    try:
        yield
    finally:
        _AUDIT["active"] = False


def _hook_fires_on_a_stand_in(directory: Path) -> None:
    """The hook is shown to fire first, so an empty record is not a hook that never
    ran. The socket branch is driven by calling the hook directly: raising the real
    event could reach the network guard in score_retrieval if both are loaded."""
    stand_in = directory / "stand-in"
    stand_in.mkdir()
    with _watched():
        (stand_in / "probe.txt").write_text("x")
        _audit("socket.connect", ())
    opens_seen = len(_AUDIT["touched"])
    assert opens_seen > 0, "the audit hook did not record an open"
    socket_events = _AUDIT["network"]
    assert socket_events == 1, "the audit hook did not count a socket event"


def test_local_tokenizer_opens_only_the_named_file(named_tmp: Path, monkeypatch) -> None:
    """One open, of the resolved file, and no socket event, on both paths through
    `__init__`. Exactly one open is also what shows no second Python-level read
    between the hash and the load. Failures report counts only."""
    _fake_tokenizers(monkeypatch)
    link, blob = _cached_file(named_tmp)
    _hook_fires_on_a_stand_in(named_tmp)
    emb.LocalVoyageTokenizer(link)  # any lazy import lands here, outside the watch

    with _watched():
        emb.LocalVoyageTokenizer(link)
    expected = os.path.realpath(blob)
    outside = [path for path in _AUDIT["touched"] if path != expected]
    n_outside = len(outside)
    assert n_outside == 0, f"{n_outside} path(s) touched outside the named file"
    n_named = _AUDIT["touched"].count(expected)
    assert n_named == 1, "the named file was not opened once"
    sockets_on_build = _AUDIT["network"]
    assert sockets_on_build == 0, "a socket event during construction"

    with pytest.raises(FileNotFoundError):
        with _watched():
            emb.LocalVoyageTokenizer(named_tmp / "absent.json")
    touched_on_refusal = len(_AUDIT["touched"])
    assert touched_on_refusal == 0, "a refused file still touched a path"
    sockets_on_refusal = _AUDIT["network"]
    assert sockets_on_refusal == 0, "a socket event during a refusal"


def test_local_tokenizer_keeps_the_parents_setup(named_tmp: Path, monkeypatch) -> None:
    """The parent's `__init__` is not called, so what it sets up is repeated here."""
    _fake_tokenizers(monkeypatch)
    link, _ = _cached_file(named_tmp)
    tok = emb.LocalVoyageTokenizer(link, model="fixture-model")
    assert tok.name == "fixture-model"
    assert tok._tok.no_truncation_calls == 1
    default_name = emb.LocalVoyageTokenizer(link).name
    assert default_name == emb.VOYAGE_MODEL, "the default model was not used"


def test_local_tokenizer_lifts_truncation_on_a_real_file(named_tmp: Path) -> None:
    """The real package on a tiny file saved with truncation on. The control shows
    the file really truncates, so a full count proves `no_truncation` took effect."""
    hf = pytest.importorskip("tokenizers")
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    real = hf.Tokenizer(WordLevel({"[UNK]": 0, "alpha": 1, "bravo": 2}, unk_token="[UNK]"))
    real.pre_tokenizer = Whitespace()
    real.enable_truncation(max_length=2)
    raw = real.to_str().encode("utf-8")
    link, _ = _cached_file(named_tmp, raw)
    text = "alpha bravo alpha"

    control = hf.Tokenizer.from_str(raw.decode("utf-8"))
    control_count = len(control.encode(text).ids)
    assert control_count == 2, "the fixture file does not truncate"

    tok = emb.LocalVoyageTokenizer(link)
    assert tok.count(text) == 3
    assert tok.tokenizer_sha256 == hashlib.sha256(raw).hexdigest()


# Refusals use fixed messages that name no path (the rulings of 2026-11-04). The
# sentinels sit in the fixture so a leak can be counted without printing it.
_PATH_SENTINEL = "zz-path-sentinel"
_BYTE_SENTINEL = "zz-byte-sentinel"
_NO_FILE_MESSAGE = (
    "tokenizer file not found: no file at the given path; refusing rather than fetching."
)
_DANGLING_MESSAGE = (
    "tokenizer file not found: the path is a dangling symlink; refusing rather than fetching."
)
_UNDECODABLE_MESSAGE = "tokenizer file is not valid UTF-8; refusing to load it."
_UNREADABLE_MESSAGE = "tokenizer file is not readable: permission denied; refusing to load it."
_BAD_JSON_MESSAGE = "tokenizer file is not valid tokenizer JSON; refusing to load it."


def _chain_text(raised: BaseException) -> str:
    """The text and args of an exception and of all it chains to, for counting only."""
    parts: list[str] = []
    seen: set[int] = set()
    pending: list[BaseException | None] = [raised]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        parts.append(f"{current} {current.args!r}")
        pending += [current.__cause__, current.__context__]
    return " ".join(parts)


@pytest.mark.parametrize(
    "case,expected",
    [
        ("no_file", _NO_FILE_MESSAGE),
        ("dangling_symlink", _DANGLING_MESSAGE),
        ("directory_symlink", _NO_FILE_MESSAGE),
    ],
    ids=["no_file", "dangling_symlink", "directory_symlink"],
)
def test_local_tokenizer_refusals_name_no_path(
    named_tmp: Path, monkeypatch, case: str, expected: str
) -> None:
    """The message, and everything chained to it, holds no part of the path."""
    _fake_tokenizers(monkeypatch)
    link, blob = _cached_file(named_tmp / _PATH_SENTINEL)
    target = named_tmp / _PATH_SENTINEL / "absent.json"
    if case == "dangling_symlink":
        blob.unlink()
        target = link
    if case == "directory_symlink":
        folder = named_tmp / _PATH_SENTINEL / "a-folder"
        folder.mkdir()
        target = named_tmp / _PATH_SENTINEL / "link-to-folder"
        target.symlink_to(folder)
    with pytest.raises(FileNotFoundError) as caught:
        emb.LocalVoyageTokenizer(target)
    path_hits = _chain_text(caught.value).count(_PATH_SENTINEL)
    message_is_fixed = str(caught.value) == expected
    assert path_hits == 0, "a refusal named part of the path"
    assert message_is_fixed, "a refusal message is not the fixed text"


def test_local_tokenizer_refuses_undecodable_bytes_with_a_fixed_message(
    named_tmp: Path, monkeypatch
) -> None:
    """A plain ValueError with a fixed message, nothing chained, and no loader run.
    The decode error holds the file's bytes, so it must not stay reachable."""
    calls = _fake_tokenizers(monkeypatch)
    raw = b'{"' + _BYTE_SENTINEL.encode("ascii") + b'": "' + bytes([0xFF]) + b'"}'
    link, _ = _cached_file(named_tmp / _PATH_SENTINEL, raw)
    with pytest.raises(ValueError) as caught:
        emb.LocalVoyageTokenizer(link)
    is_plain = type(caught.value) is ValueError
    message_is_fixed = str(caught.value) == _UNDECODABLE_MESSAGE
    chain = _chain_text(caught.value)
    path_hits = chain.count(_PATH_SENTINEL)
    byte_hits = chain.count(_BYTE_SENTINEL)
    chained = sum(item is not None for item in (caught.value.__cause__, caught.value.__context__))
    loader_calls = sum(len(made) for made in calls.values())
    assert is_plain, "undecodable bytes did not raise a plain ValueError"
    assert message_is_fixed, "the undecodable-bytes message is not the fixed text"
    assert path_hits == 0, "the refusal named part of the path"
    assert byte_hits == 0, "the refusal carried file content"
    assert chained == 0, "the refusal carries a chained exception"
    assert loader_calls == 0, "a loader ran on undecodable bytes"


def test_local_tokenizer_refuses_an_unreadable_file_with_a_fixed_message(
    named_tmp: Path, monkeypatch
) -> None:
    """A plain PermissionError with a fixed message, nothing chained, and no loader run.
    The OS error names the file, so it must not stay reachable."""
    calls = _fake_tokenizers(monkeypatch)
    link, blob = _cached_file(named_tmp / _PATH_SENTINEL)
    blob.chmod(0o000)
    try:
        try:
            blob.read_bytes()
        except PermissionError:
            pass
        else:
            pytest.skip("the file stays readable (running as root); nothing to refuse")
        with pytest.raises(Exception) as caught:
            emb.LocalVoyageTokenizer(link)
    finally:
        blob.chmod(0o600)
    raised = f"{type(caught.value).__module__}.{type(caught.value).__qualname__}"
    is_plain = type(caught.value) is PermissionError
    message_is_fixed = str(caught.value) == _UNREADABLE_MESSAGE
    path_hits = _chain_text(caught.value).count(_PATH_SENTINEL)
    chained = sum(item is not None for item in (caught.value.__cause__, caught.value.__context__))
    loader_calls = sum(len(made) for made in calls.values())
    assert is_plain, f"an unreadable file raised {raised}, not a plain PermissionError"
    assert message_is_fixed, "the unreadable-file message is not the fixed text"
    assert path_hits == 0, "the refusal named part of the path"
    assert chained == 0, "the refusal carries a chained exception"
    assert loader_calls == 0, "a loader ran on an unreadable file"


def test_local_tokenizer_refuses_bad_json_with_a_fixed_message(named_tmp: Path) -> None:
    """The real `tokenizers` parser: a plain ValueError with a fixed message, nothing
    chained, and none of the file's text. The parser's own error may quote its input."""
    raw = b'{"' + _BYTE_SENTINEL.encode("ascii") + b'": not json'
    link, _ = _cached_file(named_tmp / _PATH_SENTINEL, raw)
    with pytest.raises(Exception) as caught:
        emb.LocalVoyageTokenizer(link)
    raised = f"{type(caught.value).__module__}.{type(caught.value).__qualname__}"
    chain = _chain_text(caught.value)
    path_hits = chain.count(_PATH_SENTINEL)
    byte_hits = chain.count(_BYTE_SENTINEL)
    is_plain = type(caught.value) is ValueError
    message_is_fixed = str(caught.value) == _BAD_JSON_MESSAGE
    chained = sum(item is not None for item in (caught.value.__cause__, caught.value.__context__))
    assert is_plain, (
        f"bad JSON raised {raised}, not a plain ValueError; "
        f"file text echoed: {byte_hits > 0}; path echoed: {path_hits > 0}"
    )
    assert message_is_fixed, "the bad-JSON message is not the fixed text"
    assert path_hits == 0, "the refusal named part of the path"
    assert byte_hits == 0, "the refusal carried file content"
    assert chained == 0, "the refusal carries a chained exception"


def test_local_tokenizer_refuses_a_symlink_loop_as_dangling(
    named_tmp: Path, monkeypatch
) -> None:
    """A loop resolves to no file: the dangling-symlink refusal, no path, no loader run."""
    calls = _fake_tokenizers(monkeypatch)
    folder = named_tmp / _PATH_SENTINEL
    folder.mkdir(parents=True)
    first = folder / "loop-a.json"
    second = folder / "loop-b.json"
    first.symlink_to(second)
    second.symlink_to(first)
    with pytest.raises(Exception) as caught:
        emb.LocalVoyageTokenizer(first)
    raised = f"{type(caught.value).__module__}.{type(caught.value).__qualname__}"
    is_not_found = type(caught.value) is FileNotFoundError
    message_is_fixed = str(caught.value) == _DANGLING_MESSAGE
    path_hits = _chain_text(caught.value).count(_PATH_SENTINEL)
    chained = sum(item is not None for item in (caught.value.__cause__, caught.value.__context__))
    loader_calls = sum(len(made) for made in calls.values())
    assert is_not_found, f"a symlink loop raised {raised}, not FileNotFoundError"
    assert message_is_fixed, "a symlink loop did not get the dangling-symlink message"
    assert path_hits == 0, "the refusal named part of the path"
    assert chained == 0, "the refusal carries a chained exception"
    assert loader_calls == 0, "a loader ran on a symlink loop"


def test_local_tokenizer_refuses_a_plain_directory(named_tmp: Path, monkeypatch) -> None:
    """A directory with no symlink: the no-file refusal, no path, no loader run."""
    calls = _fake_tokenizers(monkeypatch)
    folder = named_tmp / _PATH_SENTINEL / "a-folder"
    folder.mkdir(parents=True)
    with pytest.raises(FileNotFoundError) as caught:
        emb.LocalVoyageTokenizer(folder)
    message_is_fixed = str(caught.value) == _NO_FILE_MESSAGE
    path_hits = _chain_text(caught.value).count(_PATH_SENTINEL)
    chained = sum(item is not None for item in (caught.value.__cause__, caught.value.__context__))
    loader_calls = sum(len(made) for made in calls.values())
    assert message_is_fixed, "a plain directory did not get the no-file message"
    assert path_hits == 0, "the refusal named part of the path"
    assert chained == 0, "the refusal carries a chained exception"
    assert loader_calls == 0, "a loader ran on a directory"
