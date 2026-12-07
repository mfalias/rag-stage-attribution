"""Round 1: the endpoint's ranking layer (tests 17 to 31, with 22a, 22b and 27a).

Synthetic fixtures only: a corpus tree, a corpus manifest and dev-queries files under
tmp_path, and hand-built matrices. Ids are fixture labels, and texts use neutral
placeholder tokens (alpha, bravo, ...), as in test_pool_candidates.py, so no fixture
resembles a real query. Nothing under data/, runs/ or judging/ is read; test 18's spy
fails before any read under data/corpus.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import embeddings  # noqa: E402
import endpoint_ranking as er  # noqa: E402
import pool_candidates as pc  # noqa: E402
from endpoint_guard import Refusal  # noqa: E402

# Twelve documents that all score for "alpha", with distinct term counts at equal
# length, plus one that scores nothing.
DOCS = {f"doc-{i:02d}": " ".join(["alpha"] * i + ["kilo"] * (12 - i)) for i in range(1, 13)}
DOCS["doc-00"] = " ".join(["kilo"] * 12)

CHUNKS = [
    embeddings.ChunkRef("doc-a", 0, 0, 8),
    embeddings.ChunkRef("doc-a", 1, 8, 16),
    embeddings.ChunkRef("doc-b", 0, 0, 8),
    embeddings.ChunkRef("doc-c", 0, 0, 8),
    embeddings.ChunkRef("doc-c", 1, 8, 12),
    embeddings.ChunkRef("doc-d", 0, 0, 8),
]
MATRIX = np.array(
    [[1.0, 0.0], [0.0, 1.0], [0.75, 0.0], [0.5, 0.0], [0.25, 0.0], [0.75, 0.0]],
    dtype=embeddings.DTYPE,
)
QUERY_IDS = ["dq-1", "dq-2"]
QUERY_MATRIX = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=embeddings.DTYPE)
DENSE_DOC_IDS = ["doc-a", "doc-b", "doc-c", "doc-d"]


@pytest.fixture(autouse=True)
def keep_corpus_globals(monkeypatch):
    """Every test leaves pool_candidates' corpus globals as it found them."""
    monkeypatch.setattr(pc, "CORPUS_DIR", pc.CORPUS_DIR)
    monkeypatch.setattr(pc, "MANIFEST_PATH", pc.MANIFEST_PATH)


def make_corpus(root: Path, docs: dict[str, str]) -> tuple[Path, Path]:
    tree = root / "corpus"
    tree.mkdir()
    for doc_id, text in docs.items():
        (tree / f"{doc_id}.txt").write_text(text, encoding="utf-8")
    manifest = root / "corpus-manifest.json"
    entries = [
        {"id": d, "sha256": hashlib.sha256(t.encode("utf-8")).hexdigest()}
        for d, t in reversed(list(docs.items()))
    ]
    manifest.write_text(json.dumps({"documents": entries}), encoding="utf-8")
    return tree, manifest


def write_dev_queries(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def make_adapter() -> er.DenseAdapter:
    return er.DenseAdapter(MATRIX, QUERY_MATRIX, CHUNKS, QUERY_IDS)


# Triggers shared by tests 25 to 31.
def _trigger_manifest(tmp_path):
    tree, _ = make_corpus(tmp_path, DOCS)
    er.repoint_corpus(tree, tmp_path / "absent-manifest.json")
    er.load_doc_ids()


def _trigger_no_terms(tmp_path):
    tree, manifest = make_corpus(tmp_path, DOCS)
    er.repoint_corpus(tree, manifest)
    er.bm25_ranking("x y", sorted(DOCS))


def _trigger_dev_queries(tmp_path):
    er.load_dev_queries(write_dev_queries(tmp_path / "dev-queries.jsonl", [{"query_id": "dq-1"}]))


def _trigger_duplicates(tmp_path):
    rows = [{"query_id": q, "query": "alpha"} for q in ("dq-1", "dq-1", "dq-2", "dq-2", "dq-3")]
    er.load_dev_queries(write_dev_queries(tmp_path / "dev-queries.jsonl", rows))


def _trigger_dense_store(tmp_path):
    adapter = make_adapter()
    adapter.aggregation = "mean"
    er.dense_ranking(adapter, "dq-1", DENSE_DOC_IDS)


def _trigger_unknown_query(tmp_path):
    er.dense_ranking(make_adapter(), "dq-9", DENSE_DOC_IDS)


def _trigger_missing_doc_vectors(tmp_path):
    er.dense_ranking(make_adapter(), "dq-1", DENSE_DOC_IDS + ["doc-e"])


def test_17_repoint_sets_corpus_dir_and_manifest_path(tmp_path):
    tree, manifest = make_corpus(tmp_path, DOCS)
    er.repoint_corpus(tree, manifest)
    assert pc.CORPUS_DIR == tree
    assert pc.MANIFEST_PATH == manifest


def test_18_bm25_reads_only_under_the_mounted_tree(tmp_path, monkeypatch):
    tree, manifest = make_corpus(tmp_path, DOCS)
    er.repoint_corpus(tree, manifest)
    real_corpus = (pc.REPO_ROOT / "data" / "corpus").resolve()
    read: list[Path] = []
    real_read_text = Path.read_text

    def spy(self, *args, **kwargs):
        path = self.resolve()
        read.append(path)
        if path.is_relative_to(real_corpus):
            raise AssertionError("a read reached data/corpus")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", spy)
    er.bm25_ranking("alpha", er.load_doc_ids())
    assert read, "no file reads were recorded"
    assert all(p == manifest.resolve() or p.is_relative_to(tree.resolve()) for p in read)


def test_19_doc_ids_come_sorted_from_the_mounted_manifest(tmp_path, monkeypatch):
    tree, manifest = make_corpus(tmp_path, DOCS)
    er.repoint_corpus(tree, manifest)
    calls: list[int] = []
    real_load = pc.load_manifest
    monkeypatch.setattr(pc, "load_manifest", lambda: calls.append(1) or real_load())
    assert er.load_doc_ids() == sorted(DOCS)
    assert calls == [1]


def test_20_bm25_converts_score_doc_pairs_in_the_same_order(monkeypatch):
    pairs = [(3.5, "doc-b"), (2.0, "doc-a"), (2.0, "doc-c"), (0.5, "doc-z")]
    monkeypatch.setattr(
        pc, "score_corpus", lambda queries, doc_ids: {q["query_id"]: list(pairs) for q in queries}
    )
    ranking = er.bm25_ranking("alpha", ["doc-a", "doc-b", "doc-c", "doc-z"])
    assert ranking == [(d, s) for s, d in pairs]


@pytest.mark.parametrize("k", [5, 10])
def test_21_top_k_is_exactly_the_first_k_of_the_full_ranking(tmp_path, k):
    tree, manifest = make_corpus(tmp_path, DOCS)
    er.repoint_corpus(tree, manifest)
    full = er.bm25_ranking("alpha", er.load_doc_ids())
    assert len(full) >= 11
    assert er.top_k(full, k) == full[:k]


def test_22_adapter_is_built_from_matrices_chunks_and_query_ids():
    adapter = make_adapter()
    assert np.array_equal(adapter.matrix, MATRIX)
    assert np.array_equal(adapter.query_matrix, QUERY_MATRIX)
    assert list(adapter.query_ids) == QUERY_IDS
    assert adapter.rows_for_doc() == {"doc-a": [0, 1], "doc-b": [2], "doc-c": [3, 4], "doc-d": [5]}


def test_22a_adapter_aggregation_is_chunk_aggregation_and_that_is_max():
    assert make_adapter().aggregation == embeddings.CHUNK_AGGREGATION == "max"


def test_22b_adapter_takes_no_stage_2_manifest_object():
    params = list(inspect.signature(er.DenseAdapter.__init__).parameters)
    assert params == ["self", "matrix", "query_matrix", "chunks", "query_ids"]
    with pytest.raises(TypeError):
        er.DenseAdapter(MATRIX, QUERY_MATRIX, CHUNKS, QUERY_IDS, manifest={})


@pytest.mark.parametrize(
    "query_id, expected",
    [
        ("dq-1", [("doc-a", 1.0), ("doc-b", 0.75), ("doc-d", 0.75), ("doc-c", 0.5)]),
        ("dq-2", [("doc-a", 1.0), ("doc-b", 0.0), ("doc-c", 0.0), ("doc-d", 0.0)]),
    ],
)
def test_23_dense_ranking_equals_hand_computed_max_over_chunks(query_id, expected):
    assert er.dense_ranking(make_adapter(), query_id, DENSE_DOC_IDS) == expected


def test_24_no_stored_vector_gives_the_same_refusal_as_an_unknown_id():
    adapter = er.DenseAdapter(MATRIX, QUERY_MATRIX[:1], CHUNKS, ["dq-1"])
    with pytest.raises(Refusal) as no_vector:
        er.dense_ranking(adapter, "dq-2", DENSE_DOC_IDS)
    with pytest.raises(Refusal) as unknown:
        er.dense_ranking(adapter, "never-seen", DENSE_DOC_IDS)
    assert str(no_vector.value) == str(unknown.value) == er.LABEL_UNKNOWN_QUERY


def test_25_load_manifest_exit_becomes_a_fixed_label_with_no_path(tmp_path):
    with pytest.raises(Refusal) as exc:
        _trigger_manifest(tmp_path)
    assert str(exc.value) == er.LABEL_MANIFEST


def test_26_no_indexable_terms_becomes_a_fixed_label_with_no_text_or_id(tmp_path):
    with pytest.raises(Refusal) as exc:
        _trigger_no_terms(tmp_path)
    assert str(exc.value) == er.LABEL_NO_TERMS


@pytest.mark.parametrize(
    "content", ["{not json\n", '{"query_id": "dq-1"}\n', ""], ids=["bad-json", "missing-field", "empty"]
)
def test_27_dev_queries_load_exit_becomes_a_fixed_label(tmp_path, content):
    path = tmp_path / "dev-queries.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(Refusal) as exc:
        er.load_dev_queries(path)
    assert str(exc.value) == er.LABEL_DEV_QUERIES


def test_27a_dev_queries_load_through_load_queries_keyed_by_query_id(tmp_path, monkeypatch):
    path = write_dev_queries(
        tmp_path / "dev-queries.jsonl",
        [{"query_id": "dq-1", "query": "alpha bravo"}, {"query_id": "dq-2", "query": "charlie"}],
    )
    calls: list[Path] = []
    real_load = pc.load_queries
    monkeypatch.setattr(pc, "load_queries", lambda p: calls.append(p) or real_load(p))
    assert er.load_dev_queries(path) == {"dq-1": "alpha bravo", "dq-2": "charlie"}
    assert calls == [path]


def test_28_duplicate_query_ids_become_a_fixed_label_with_the_count_only(tmp_path):
    with pytest.raises(Refusal) as exc:
        _trigger_duplicates(tmp_path)
    assert str(exc.value) == f"{er.LABEL_DUPLICATE_IDS}: 2"


@pytest.mark.parametrize(
    "case, label",
    [("no-query-vectors", "store"), ("aggregation", "store"), ("missing-vector", "unknown")],
)
def test_29_score_corpus_dense_exits_become_fixed_labels_naming_no_id(case, label):
    adapter = make_adapter()
    query_id = "dq-1"
    if case == "no-query-vectors":
        adapter.query_matrix = None
    elif case == "aggregation":
        adapter.aggregation = "mean"
    else:
        query_id = "dq-9"
    with pytest.raises(Refusal) as exc:
        er.dense_ranking(adapter, query_id, DENSE_DOC_IDS)
    expected = er.LABEL_DENSE_STORE if label == "store" else er.LABEL_UNKNOWN_QUERY
    assert str(exc.value) == expected


def test_30_missing_document_vectors_become_a_fixed_label_with_the_count_only(tmp_path):
    with pytest.raises(Refusal) as exc:
        _trigger_missing_doc_vectors(tmp_path)
    assert str(exc.value) == f"{er.LABEL_MISSING_DOC_VECTORS}: 1"


@pytest.mark.parametrize(
    "trigger",
    [
        _trigger_manifest,
        _trigger_no_terms,
        _trigger_dev_queries,
        _trigger_duplicates,
        _trigger_dense_store,
        _trigger_unknown_query,
        _trigger_missing_doc_vectors,
    ],
    ids=lambda f: f.__name__,
)
def test_31_every_wrapped_refusal_is_raised_from_none(tmp_path, trigger):
    with pytest.raises(Refusal) as exc:
        trigger(tmp_path)
    assert exc.value.__cause__ is None
    assert exc.value.__suppress_context__ is True
