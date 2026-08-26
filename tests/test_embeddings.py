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

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import embeddings as emb  # noqa: E402
import pool_candidates as pc  # noqa: E402


def _store(tmp_path: Path, doc_ids: list[str], texts: list[str],
           query_ids: list[str], queries: list[str], dim: int = 16) -> emb.EmbeddingStore:
    embedder = emb.MockEmbedder(dimension=dim)
    return emb.EmbeddingStore(
        doc_ids=doc_ids,
        matrix=embedder.embed(texts, kind="document"),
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


def test_digest_binds_row_order_not_just_bytes(tmp_path: Path) -> None:
    """Permuting the ids without the rows is a different artefact, and the
    digest has to say so -- otherwise a matrix could be mis-attributed to the
    wrong documents and still verify."""
    store = _store(tmp_path, ["d1", "d2"], ["one", "two"], ["q1"], ["ask"])
    before = store.sha256
    store.doc_ids = ["d2", "d1"]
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


def test_dense_scorer_ranks_by_cosine_and_breaks_ties_like_bm25(tmp_path: Path) -> None:
    store = _store(tmp_path, ["d1", "d2", "d3"], ["a", "b", "c"], ["q1"], ["a"])
    ranked = pc.score_corpus_dense([{"query_id": "q1", "query": "a"}], ["d1", "d2", "d3"], store)
    scores = [s for s, _ in ranked["q1"]]
    assert scores == sorted(scores, reverse=True)
    assert len(ranked["q1"]) == 3

    # A deliberate tie must resolve by ascending document id, not by input order.
    store.matrix = np.tile(store.matrix[0], (3, 1))
    tied = pc.score_corpus_dense([{"query_id": "q1", "query": "a"}], ["d3", "d1", "d2"], store)
    assert [doc for _, doc in tied["q1"]] == ["d1", "d2", "d3"]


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
    assert [json.loads(l)["query_id"] for l in out1.read_text().splitlines()] == ["q1", "q2"]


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
