"""Tests for scripts/passage_windows.py: attribution-spec §2's windows and window selection.

The BM25 expected values are worked out by hand from the fixture below, not read back
from the scorer, and are compared against their closed forms. One test pins the window
arithmetic to `pool_candidates.score_corpus()` itself: on documents short enough to be one
window each, the average window length is the average document length, so the two
scorers must agree exactly. That is what makes "the same BM25" a checked claim rather
than a described one.

Hand-worked fixture (window size 4, stride 2, so the arithmetic stays small):

  doc A  "alpha beta gamma delta alpha alpha"   6 words -> windows [0,4) and [2,6)
           A0  alpha beta gamma delta            alpha 1, gamma 1, length 4
           A1  gamma delta alpha alpha           alpha 2, gamma 1, length 4
  doc B  "beta beta epsilon"                    3 words -> one window, length 3

  query "alpha gamma" -> terms [alpha, gamma]
  document frequency: alpha 1, gamma 1 (doc A only), N = 2
    idf = ln(1 + (2 - 1 + 0.5) / (1 + 0.5)) = ln 2 for both terms
  average window length = (4 + 4 + 3) / 3 = 11/3
  length-4 normalisation: 1 - 0.75 + 0.75 * 4 / (11/3) = 1/4 + 9/11 = 47/44
    K1 * that = 1.2 * 47/44 = 141/110
  tf 1: 1 * 2.2 / (1 + 141/110) = 2.2 / (251/110) = 242/251
  tf 2: 2 * 2.2 / (2 + 141/110) = 4.4 / (361/110) = 484/361
  A0 = ln2 * (242/251 + 242/251) = ln2 * 484/251                ~ 1.3365866
  A1 = ln2 * (484/361 + 242/251)                                ~ 1.5976097
  B0 = 0, no query term present
  -> doc A picks window 1; doc B picks window 0, the earliest of an all-zero tie.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import passage_windows as pw  # noqa: E402
import pool_candidates as pc  # noqa: E402
import embeddings  # noqa: E402

DOC_A = "alpha beta gamma delta alpha alpha"
DOC_B = "beta beta epsilon"
QUERY = {"query_id": "q1", "query": "alpha gamma"}
LN2 = math.log(2.0)

# Non-ASCII whitespace, built with chr() so no editor or hook can quietly turn it into
# an ASCII space: str.split() splits on all four, and a word must end at each.
NBSP, EM_SPACE, LINE_SEPARATOR, IDEOGRAPHIC_SPACE = chr(0xA0), chr(0x2003), chr(0x2028), chr(0x3000)


def words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


# --- the spec's constants ----------------------------------------------------------------


def test_constants_are_the_spec_values():
    assert pw.WINDOW_WORDS == 750
    assert pw.WINDOW_STRIDE == 500


# --- cutting ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 499, 500, 749, 750])
def test_a_document_of_750_words_or_fewer_is_exactly_one_window(n):
    text = words(n)
    windows = pw.cut(text)
    assert len(windows) == 1
    assert (windows[0].start_word, windows[0].end_word) == (0, n)
    assert windows[0].text(text) == text


def test_an_empty_document_is_one_empty_window():
    assert pw.cut("") == [pw.Window(0, 0, 0, 0, 0)]
    assert pw.cut("  \n\t ") == [pw.Window(0, 0, 0, 0, 0)]


@pytest.mark.parametrize("n, expected", [
    (751, [(0, 750), (500, 751)]),
    (1250, [(0, 750), (500, 1250)]),
    (1251, [(0, 750), (500, 1250), (1000, 1251)]),
    (1750, [(0, 750), (500, 1250), (1000, 1750)]),
    (1751, [(0, 750), (500, 1250), (1000, 1750), (1500, 1751)]),
])
def test_window_layout(n, expected):
    assert [(w.start_word, w.end_word) for w in pw.cut(words(n))] == expected


@pytest.mark.parametrize("n", [1, 250, 750, 751, 1000, 1250, 1251, 1749, 1750, 2600])
def test_every_span_of_250_words_or_fewer_lies_wholly_inside_one_window(n):
    """The guarantee §2's overlap is sized for, checked for every start position."""
    windows = pw.cut(words(n))
    for a in range(n):
        b = min(a + 250, n)
        assert any(w.start_word <= a and w.end_word >= b for w in windows), (n, a, b)


def test_a_window_is_the_documents_own_text_between_word_boundaries():
    """Whitespace inside a window is the document's own; whitespace at its edges is not."""
    text = "  One\ttwo\n\nthree  four" + NBSP + "five" + EM_SPACE + "six\x1cseven  "
    assert len(pw.word_spans(text)) == len(text.split()) == 7
    windows = pw.cut(text, size=4, stride=2)
    assert [w.text(text) for w in windows] == [
        "One\ttwo\n\nthree  four",
        "three  four" + NBSP + "five" + EM_SPACE + "six",
        "five" + EM_SPACE + "six\x1cseven",
    ]


def test_word_spans_match_str_split():
    text = "a  b\nc\td\r\ne\x0bf\x0cg" + LINE_SEPARATOR + "h" + IDEOGRAPHIC_SPACE + "i"
    spans = pw.word_spans(text)
    assert [text[s:e] for s, e in spans] == text.split()


def test_stride_must_not_exceed_size():
    with pytest.raises(ValueError):
        pw.cut("a b c", size=2, stride=3)
    with pytest.raises(ValueError):
        pw.cut("a b c", size=2, stride=0)


# --- BM25 selection, hand-worked -----------------------------------------------------------


def fixture_index(keep=("A", "B")):
    terms = pc.tokenize(QUERY["query"])
    index = pw.build_bm25_windows([("A", DOC_A), ("B", DOC_B)], set(terms), set(keep),
                                  size=4, stride=2)
    return terms, index


def test_bm25_corpus_statistics_by_hand():
    _, index = fixture_index()
    assert index.n_docs == 2
    assert index.n_windows == 3
    assert index.idf == {"alpha": LN2, "gamma": LN2}
    assert math.isclose(index.avg_window_length, 11 / 3, rel_tol=1e-15)
    assert index.lengths == {"A": [4, 4], "B": [3]}


def test_bm25_window_scores_by_hand():
    terms, index = fixture_index()
    a = pw.bm25_window_scores(terms, index.freqs["A"], index.lengths["A"], index.idf,
                              index.avg_window_length)
    b = pw.bm25_window_scores(terms, index.freqs["B"], index.lengths["B"], index.idf,
                              index.avg_window_length)
    assert math.isclose(a[0], LN2 * 484 / 251, rel_tol=1e-12)
    assert math.isclose(a[1], LN2 * (484 / 361 + 242 / 251), rel_tol=1e-12)
    assert b == [0.0]
    assert pw.pick(a) == 1
    assert pw.pick(b) == 0


def test_bm25_selection_records_the_window():
    records, stats = pw.bm25_selections([QUERY], {"q1": ["A", "B"]}, 2,
                                        [("A", DOC_A), ("B", DOC_B)], size=4, stride=2)
    assert stats == {"avg_window_length": 11 / 3, "n_docs": 2, "n_windows": 3}
    first, second = records
    assert first == {
        "query_id": "q1", "system": "bm25", "rank": 1, "doc_id": "A",
        "window_index": 1, "n_windows": 2, "start_word": 2, "end_word": 6,
        "start_char": DOC_A.index("gamma"), "end_char": len(DOC_A),
        "score": first["score"],
    }
    assert math.isclose(first["score"], LN2 * (484 / 361 + 242 / 251), rel_tol=1e-12)
    assert (second["doc_id"], second["rank"], second["window_index"], second["score"]) == \
        ("B", 2, 0, 0.0)


def test_bm25_ties_go_to_the_earliest_window():
    """Three windows with identical counts and lengths score identically; the first wins."""
    text = "alpha beta gamma delta alpha beta gamma delta"
    terms = pc.tokenize(QUERY["query"])
    index = pw.build_bm25_windows([("T", text)], set(terms), {"T"}, size=4, stride=2)
    scores = pw.bm25_window_scores(terms, index.freqs["T"], index.lengths["T"], index.idf,
                                   index.avg_window_length)
    assert len(scores) == 3 and scores[0] == scores[1] == scores[2] > 0.0
    assert pw.pick(scores) == 0


def test_bm25_refuses_a_retrieved_document_missing_from_the_corpus_pass():
    with pytest.raises(SystemExit, match="not in the corpus pass"):
        pw.build_bm25_windows([("A", DOC_A)], {"alpha"}, {"A", "Z"}, size=4, stride=2)


def test_bm25_over_one_window_documents_equals_score_corpus(tmp_path, monkeypatch):
    """Same K1, B, tokenizer and document-level IDF: identical to the float.

    Every document here is under 750 words, so each is one window and the average window
    length equals the average document length. Any difference is a difference in the BM25
    itself. The query repeats a term, which score_corpus counts twice.
    """
    docs = {
        "d1": "Water rights in the western states; water allocation and water law.",
        "d2": "The agency regulates drinking water standards under the Act.",
        "d3": "Rights of way for pipelines across federal land, and allocation rules.",
        "d4": "Nothing on point here at all.",
    }
    for doc_id, text in docs.items():
        (tmp_path / f"{doc_id}.txt").write_text(text, encoding="utf-8")
    monkeypatch.setattr(pc, "CORPUS_DIR", tmp_path)
    query = {"query_id": "q1", "query": "water water rights allocation"}
    ranked = pc.score_corpus([query], sorted(docs))["q1"]

    terms = pc.tokenize(query["query"])
    index = pw.build_bm25_windows(sorted(docs.items()), set(terms), set(docs))
    assert all(len(index.windows[d]) == 1 for d in docs)
    windowed = {}
    for doc_id in docs:
        [score] = pw.bm25_window_scores(terms, index.freqs[doc_id], index.lengths[doc_id],
                                        index.idf, index.avg_window_length)
        if score > 0.0:
            windowed[doc_id] = score
    assert {doc_id: score for score, doc_id in ranked} == windowed
    assert len(windowed) == 3


# --- dense selection, fixture store ----------------------------------------------------------


class FixtureStore:
    """Raw, unnormalised vectors, so the test also shows cosine is not a bare dot product."""

    def __init__(self, rows: dict[str, list[list[float]]]):
        self.rows = {k: np.asarray(v, dtype=np.float32) for k, v in rows.items()}

    def window_matrix(self, doc_id: str) -> np.ndarray:
        return self.rows[doc_id]


def test_dense_cosine_by_hand():
    # query (1, 0). Windows: (1, 1) -> 1/sqrt 2; (3, 0) -> 1; (2, 0) -> 1; (0, 5) -> 0.
    scores = pw.dense_window_scores(np.array([1.0, 0.0]),
                                    np.array([[1, 1], [3, 0], [2, 0], [0, 5]], dtype=float))
    assert np.allclose(scores, [1 / math.sqrt(2), 1.0, 1.0, 0.0], rtol=0, atol=1e-15)


def test_dense_selection_picks_the_closest_window_and_the_earliest_on_a_tie():
    text = words(1751)  # four windows
    windows = pw.cut(text)
    # Windows 1 and 2 both have cosine 1 with the query; the tie goes to window 1.
    store = FixtureStore({"D": [[1, 1], [3, 0], [2, 0], [0, 5]]})
    index, score = pw.select_dense(np.array([1.0, 0.0]), store, "D", windows)
    assert (index, score) == (1, 1.0)
    # Cosine, not a bare dot product: window 0 has the larger dot product (10 against 1)
    # and the smaller cosine (1/sqrt 2 against 1).
    store = FixtureStore({"D": [[10, 10], [1, 0], [0, 1], [0, 1]]})
    index, score = pw.select_dense(np.array([1.0, 0.0]), store, "D", windows)
    assert (index, score) == (1, 1.0)


def test_dense_refuses_a_store_built_from_different_windows():
    windows = pw.cut(words(1251))  # three windows
    store = FixtureStore({"D": [[1, 0], [0, 1]]})
    with pytest.raises(SystemExit, match="built from different windows"):
        pw.select_dense(np.array([1.0, 0.0]), store, "D", windows)


def test_dense_refuses_a_zero_vector():
    with pytest.raises(SystemExit, match="zero vector"):
        pw.dense_window_scores(np.array([1.0, 0.0]), np.array([[0.0, 0.0]]))


# --- the CLI's $0.00 refusals ------------------------------------------------------------


def test_cli_refuses_while_a_provider_key_is_reachable(monkeypatch, tmp_path):
    monkeypatch.setenv("VOYAGE_API_KEY", "not-a-real-key")
    with pytest.raises(SystemExit, match="refusing to start: provider key"):
        pw.main(["verify"])


def test_cli_refuses_a_holdout_ranking(monkeypatch, tmp_path):
    import score_retrieval as sr

    for name in ("VOYAGE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sr, "load_record", lambda run_id: {
        "system": "bm25", "suite": {"name": "holdout"}, "rankings": {"q1": [["A", 1.0]]}})
    with pytest.raises(SystemExit, match="dev only"):
        pw.main(["select", "--system", "bm25", "--out", str(tmp_path / "x.json")])


# --- answering passages against windows, and the 2026-09-24 exclusion ----------------------
#
# Doc X, "a b c d e f g h", cut at size 4, stride 2: windows a-d, c-f, e-h.
#   "b c"          fits window 0
#   "a b" + "g h"  each segment inside some window, never both in one: a split composite

X = "a b c d e f g h"
FITS = {"segments": ["b c"]}
SPLIT = {"segments": ["a b", "g h"]}


def check(rows, excluded):
    return pw.check_passages(rows, lambda doc_id: X, excluded=frozenset(excluded), size=4, stride=2)


def test_the_ruled_exclusion_is_exactly_the_two_rows():
    assert pw.UNSCOREABLE == {("q033", "2024-00476"), ("q035", "2024-02805")}


def test_an_excluded_split_row_is_reported_and_does_not_fail():
    r = check({("q1", "X"): FITS, ("q3", "X"): SPLIT}, {("q3", "X")})
    assert r["ok"] and r["in_one"] == 1 and r["each_inside"] == 2
    assert r["excluded"] == [("q3", "X")] and r["split"] == []


def test_a_split_row_that_is_not_excluded_fails():
    r = check({("q1", "X"): FITS, ("q2", "X"): SPLIT}, set())
    assert not r["ok"] and r["split"] == [("q2", "X")]


def test_an_excluded_row_that_now_fits_one_window_is_stale():
    r = check({("q4", "X"): FITS}, {("q4", "X")})
    assert not r["ok"] and r["excluded_fits"] == [("q4", "X")]


def test_an_excluded_row_that_is_no_longer_a_grade_2_row_is_stale():
    r = check({("q1", "X"): FITS}, {("q9", "X")})
    assert not r["ok"] and r["excluded_absent"] == [("q9", "X")]


def test_a_segment_outside_every_window_fails_even_when_excluded():
    r = check({("q3", "X"): {"segments": ["not in the document"]}}, {("q3", "X")})
    assert not r["ok"] and r["each_inside"] == 0


# --- dense window selection (vault decisions/portfolio.md, the 2026-11-18 annotation under the
# 2026-10-28 window-store reads entry): the store, the query vectors and the CLI. These tests make
# and remove their own named temp directories and never use tmp_path. Fixture ids are
# distinctive and match neither real id pattern.

FX_PREFIX = "pw-dense-test-"
FX_BUILD = "2000-01-01-windows-build"
FX_PREP = "2000-01-01-windows-prep"
FX_RUN = "fixture-dense-dev"
FX_DIM = 1024
FX_NEEDLE_DOC = "zzdocneedle"
FX_NONDEV_ID = "qnondevneedle"
FX_NONDEV_TEXT = "xyzzy plugh nondev phrase"
FX_QUERY_KEYS = ("query_ids", "embedding_dimension", "query_matrix_path",
                 "embedding_query_matrix_sha256")
FX_READ_LABELS = {"ranking_run", "queries_file", "build_record", "store_manifest",
                  "window_vectors", "window_texts", "query_manifest", "document_matrix",
                  "query_matrix", "corpus_texts"}
FX_SELECTION_KEYS = {"query_id", "system", "rank", "doc_id", "window_index", "n_windows",
                     "start_word", "end_word", "start_char", "end_char", "score"}
HEX64 = re.compile(r"[0-9a-f]{64}")

M_BUILD_ID = "refused: the window-store build run id does not match the required pattern"
M_RECORD = "refused: the window-store build record is missing, unreadable or not completed"
M_MANIFEST_DIGEST = "refused: the store manifest differs from the build record's digest"
M_MANIFEST_FIELDS = "refused: the store manifest's fields are not the ones selection relies on"
M_VECTORS = "refused: the window vectors fail their size or digest check"
M_TEXTS_DIGEST = "refused: the window texts differ from the store manifest's digest"
M_TEXTS_COUNT = "refused: the window texts' line count differs from the store manifest's"
M_TEXTS_ORDER = "refused: the window texts are not in document and window order"
M_QUERY_KEYS = "refused: the query manifest lacks a required key"
M_QUERY_SIZE = "refused: the query matrix fails its size check"
M_QUERY_LOAD = "refused: the query vectors could not be loaded"
M_QUERY_DIM = "refused: the query dimension differs from the expected dimension"
M_QUERY_MISSING = "ranked dev queries have no query vector"
M_NEEDS_QUERY = "refused: dense selection needs --query-manifest"
M_BM25_QUERY = "refused: --query-manifest is for dense selection only"
M_NEEDS_BUILD = "refused: dense selection needs --window-build"
M_BM25_BUILD = "refused: --window-build is for dense selection only"
M_OUT_EXISTS = "refused: the output file already exists"
M_TEXT_CHECK = "selected windows differ between the live corpus and the window texts"


def _fx_tmp():
    return Path(tempfile.mkdtemp(prefix=FX_PREFIX))


def _fx_sha(data):
    return hashlib.sha256(data).hexdigest()


def _fx_inside(base, *paths):
    """Every fixture write lands inside the test's own temp directory."""
    root = base.resolve()
    for path in paths:
        try:
            path.resolve().relative_to(root)
        except ValueError:
            raise AssertionError("a fixture write would land outside the test's temp directory")


def _fx_docs():
    """Three windows, one window, and one window whose text holds U+2028, which only a split
    on the newline character keeps inside one line."""
    return {"docalpha": words(1251), "docbeta": words(600),
            "docgamma": "alpha" + chr(0x2028) + "beta gamma delta"}


def _fx_vectors(rows, dim=FX_DIM, shift=0):
    """Unit rows, none zero: row i is the basis vector at (i + shift) mod dim."""
    matrix = np.zeros((rows, dim), dtype=np.float32)
    for i in range(rows):
        matrix[i, (i + shift) % dim] = 1.0
    return matrix


def _fx_rows(docs):
    """windows.jsonl's rows as build_windows._write_windows writes them."""
    rows = []
    for doc_id, text in docs.items():
        for w in pw.cut(text):
            rows.append({"doc_id": doc_id, "index": w.index, "start_word": w.start_word,
                         "end_word": w.end_word, "start_char": w.start_char,
                         "end_char": w.end_char, "text": w.text(text)})
    return rows


def _fx_store(base, docs=None, rows=None, vectors=None, dim=FX_DIM, manifest_changes=None,
              record_changes=None):
    """One window store under base in build_windows' form: data/windows/<prep>/windows.jsonl,
    data/windows/<build>/vectors.f32 and store-manifest.json, docs/windows/<build>/build.json.
    Each argument changes one thing; every digest is of the bytes actually written."""
    rows = _fx_rows(docs or _fx_docs()) if rows is None else rows
    data_dir, record_dir = base / "data" / "windows", base / "docs" / "windows"
    texts_path = data_dir / FX_PREP / "windows.jsonl"
    vectors_path = data_dir / FX_BUILD / "vectors.f32"
    manifest_path = data_dir / FX_BUILD / "store-manifest.json"
    record_path = record_dir / FX_BUILD / "build.json"
    _fx_inside(base, texts_path, vectors_path, manifest_path, record_path)
    texts = b"".join((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
                     .encode("utf-8") for r in rows)
    matrix = _fx_vectors(len(rows), dim) if vectors is None else vectors
    vector_bytes = np.ascontiguousarray(matrix, dtype=np.float32).tobytes()
    manifest = {"prep_run_id": FX_PREP, "windows_sha256": _fx_sha(texts),
                "windows_lines": len(rows),
                "window_plan": {"window_words": pw.WINDOW_WORDS,
                                "window_stride": pw.WINDOW_STRIDE},
                "empty_document_rule": "one-window", "model": "voyage-4-lite",
                "dimension": dim, "input_type": "document", "vectors_file": "vectors.f32",
                "dtype": "float32", "shape": [len(rows), dim],
                "vectors_sha256": _fx_sha(vector_bytes),
                "row_order": "vector row i is windows.jsonl line i"}
    manifest.update(manifest_changes or {})
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    record = {"run_id": FX_BUILD, "outcome": "completed", "exception_type": None,
              "reason": None, "store_manifest_sha256": _fx_sha(manifest_bytes)}
    record.update(record_changes or {})
    for path in (texts_path, vectors_path, record_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    texts_path.write_bytes(texts)
    vectors_path.write_bytes(vector_bytes)
    manifest_path.write_bytes(manifest_bytes)
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return {"rows": rows, "manifest_sha256": _fx_sha(manifest_bytes),
            "record_path": record_path}


def _fx_point_store(monkeypatch, base):
    """The two base paths the store class looks up at call time."""
    monkeypatch.setattr(pw, "WINDOWS_DATA_DIR", base / "data" / "windows")
    monkeypatch.setattr(pw, "WINDOWS_RECORD_DIR", base / "docs" / "windows")


def _fx_query_manifest(base, query_ids=("qalpha", "qbeta"), dim=FX_DIM):
    """A query-vector source in stage 2's form, built by EmbeddingStore.write with directory
    and manifest passed explicitly and checked first to lie inside base."""
    directory = base / "embeddings"
    manifest = base / "embedding-manifest.json"
    _fx_inside(base, directory, manifest)
    chunks = [embeddings.ChunkRef("docalpha", 0, 0, 12), embeddings.ChunkRef("docbeta", 0, 0, 9)]
    store = embeddings.EmbeddingStore(
        chunks=chunks, matrix=_fx_vectors(len(chunks), dim, shift=7), model="voyage-4-lite",
        dimension=dim, version="fixture", corpus_sha256="0" * 64,
        query_ids=list(query_ids), query_matrix=_fx_vectors(len(query_ids), dim))
    store.write(directory=directory, manifest=manifest)
    return manifest


def _fx_edit_json(path, change):
    record = json.loads(path.read_text(encoding="utf-8"))
    change(record)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _fx_no_reads(monkeypatch, base):
    """Any read reached before a CLI refusal fails the test by name; the store paths point at
    an empty directory, so no real store can be read either."""
    import score_retrieval as sr

    def read(*args, **kwargs):
        raise AssertionError("a read ran before the refusal")

    for name in ("VOYAGE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sr, "load_record", read)
    monkeypatch.setattr(pc, "load_queries", read)
    monkeypatch.setattr(pc, "load_manifest", read)
    monkeypatch.setattr(pw, "corpus_docs", read)
    monkeypatch.setattr(pw, "load_window_store", read, raising=False)
    monkeypatch.setattr(pw, "load_query_vectors", read, raising=False)
    monkeypatch.setattr(pw, "WINDOWS_DATA_DIR", base / "empty", raising=False)
    monkeypatch.setattr(pw, "WINDOWS_RECORD_DIR", base / "empty", raising=False)


def _fx_cli(monkeypatch, base, live=None, queries=None):
    """The file's own CLI setup for a dense run that completes."""
    import score_retrieval as sr

    _fx_point_store(monkeypatch, base)
    for name in ("VOYAGE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    docs = _fx_docs()
    rankings = {"qalpha": [["docalpha", 2.0], ["docbeta", 1.0]],
                "qbeta": [["docbeta", 2.0], ["docalpha", 1.0]]}
    run_file = base / "runs" / FX_RUN / "run.json"
    _fx_inside(base, run_file)
    run_file.parent.mkdir(parents=True)
    run_file.write_text(json.dumps({"system": "dense"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(sr, "RUNS", base / "runs")
    monkeypatch.setattr(sr, "load_record", lambda run_id: {
        "system": "dense", "suite": {"name": "dev"}, "rankings": rankings})
    rows = [{"query_id": "qalpha", "query": "alpha query words"},
            {"query_id": "qbeta", "query": "beta query words"}] + list(queries or [])
    monkeypatch.setattr(pc, "load_queries", lambda path: list(rows))

    def no_manifest(*args, **kwargs):
        raise AssertionError("dense selection read the corpus manifest")

    monkeypatch.setattr(pc, "load_manifest", no_manifest)
    requested = []
    texts = dict(docs, **(live or {}))

    def corpus(doc_ids):
        for doc_id in doc_ids:
            requested.append(doc_id)
            yield doc_id, texts[doc_id]

    monkeypatch.setattr(pw, "corpus_docs", corpus)
    store = _fx_store(base, docs=docs)
    manifest = _fx_query_manifest(base / "query")
    out = base / "selection.json"
    argv = ["select", "--system", "dense", "--run", FX_RUN, "--k", "2", "--out", str(out),
            "--window-build", FX_BUILD, "--query-manifest", str(manifest)]
    return {"argv": argv, "out": out, "requested": requested, "store": store,
            "manifest": manifest}


# 1
def test_dense_store_loads_each_documents_rows_in_window_order(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_point_store(monkeypatch, base)
        rows = _fx_store(base)["rows"]
        store = pw.load_window_store(FX_BUILD)
        every = _fx_vectors(len(rows))
        for doc_id in ("docalpha", "docbeta", "docgamma"):
            lines = [i for i, r in enumerate(rows) if r["doc_id"] == doc_id]
            assert np.array_equal(store.window_matrix(doc_id), every[lines])
        assert store.window_matrix("docalpha").shape == (3, FX_DIM)
    finally:
        shutil.rmtree(base)


# 2
def test_dense_store_returns_a_window_text_from_its_line(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_point_store(monkeypatch, base)
        rows = _fx_store(base)["rows"]
        store = pw.load_window_store(FX_BUILD)
        assert store.window_text("docalpha", 1) == rows[1]["text"]
        assert store.window_text("docgamma", 0) == "alpha" + chr(0x2028) + "beta gamma delta"
    finally:
        shutil.rmtree(base)


# 3
def test_dense_store_refuses_a_build_run_id_off_pattern_before_any_read(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_point_store(monkeypatch, base)  # empty: a read would refuse as a missing record
        for bad in (FX_PREP, "../" + FX_BUILD, FX_BUILD + "-x"):
            with pytest.raises(SystemExit, match=re.escape(M_BUILD_ID)):
                pw.load_window_store(bad)
    finally:
        shutil.rmtree(base)


# 4
def test_dense_store_refuses_a_build_record_missing_unreadable_or_not_completed(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_point_store(monkeypatch, base)
        path = _fx_store(base)["record_path"]
        _fx_edit_json(path, lambda r: r.update(outcome="failed"))
        with pytest.raises(SystemExit, match=re.escape(M_RECORD)):
            pw.load_window_store(FX_BUILD)
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(SystemExit, match=re.escape(M_RECORD)):
            pw.load_window_store(FX_BUILD)
        path.unlink()
        with pytest.raises(SystemExit, match=re.escape(M_RECORD)):
            pw.load_window_store(FX_BUILD)
    finally:
        shutil.rmtree(base)


# 5
def test_dense_store_refuses_a_manifest_that_differs_from_the_build_record(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_point_store(monkeypatch, base)
        _fx_store(base, record_changes={"store_manifest_sha256": "0" * 64})
        with pytest.raises(SystemExit, match=re.escape(M_MANIFEST_DIGEST)):
            pw.load_window_store(FX_BUILD)
    finally:
        shutil.rmtree(base)


# 6
def test_dense_store_refuses_a_manifest_field_selection_relies_on(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_point_store(monkeypatch, base)
        n = len(_fx_rows(_fx_docs()))
        for change in ({"dtype": "float64"}, {"shape": [n, FX_DIM // 2]},
                       {"dimension": FX_DIM // 2}, {"vectors_file": "other.f32"},
                       {"row_order": "rows in any order"},
                       {"prep_run_id": "../" + FX_PREP}):
            _fx_store(base, manifest_changes=change)
            with pytest.raises(SystemExit, match=re.escape(M_MANIFEST_FIELDS)):
                pw.load_window_store(FX_BUILD)
    finally:
        shutil.rmtree(base)


# 7
def test_dense_store_refuses_vectors_of_the_wrong_size_or_digest(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_point_store(monkeypatch, base)
        n = len(_fx_rows(_fx_docs()))
        _fx_store(base, vectors=_fx_vectors(n - 1))  # the file is one row short
        with pytest.raises(SystemExit, match=re.escape(M_VECTORS)):
            pw.load_window_store(FX_BUILD)
        _fx_store(base, manifest_changes={"vectors_sha256": "0" * 64})
        with pytest.raises(SystemExit, match=re.escape(M_VECTORS)):
            pw.load_window_store(FX_BUILD)
    finally:
        shutil.rmtree(base)


# 8
def test_dense_store_refuses_window_texts_that_differ_from_the_manifest(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_point_store(monkeypatch, base)
        _fx_store(base, manifest_changes={"windows_sha256": "0" * 64})
        with pytest.raises(SystemExit, match=re.escape(M_TEXTS_DIGEST)):
            pw.load_window_store(FX_BUILD)
    finally:
        shutil.rmtree(base)


# 9
def test_dense_store_refuses_a_window_text_line_count_off_the_manifest(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_point_store(monkeypatch, base)
        n = len(_fx_rows(_fx_docs()))
        _fx_store(base, manifest_changes={"windows_lines": n + 1})
        with pytest.raises(SystemExit, match=re.escape(M_TEXTS_COUNT)):
            pw.load_window_store(FX_BUILD)
    finally:
        shutil.rmtree(base)


# 10
def test_dense_store_refuses_window_texts_out_of_document_and_window_order(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_point_store(monkeypatch, base)
        rows = _fx_rows(_fx_docs())  # docalpha 0-2, docbeta 3, docgamma 4
        for reordered in ([rows[1], rows[0]] + rows[2:],
                          [rows[0], rows[3], rows[1], rows[2], rows[4]]):
            _fx_store(base, rows=reordered)
            with pytest.raises(SystemExit, match=re.escape(M_TEXTS_ORDER)):
                pw.load_window_store(FX_BUILD)
    finally:
        shutil.rmtree(base)


# 11
def test_dense_store_refusals_name_no_path_and_no_document(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_point_store(monkeypatch, base)
        rows = _fx_rows({FX_NEEDLE_DOC: words(1251), "docbeta": words(600)})
        messages = []
        for case in (dict(rows=[rows[1], rows[0]] + rows[2:]),
                     dict(rows=rows, record_changes={"store_manifest_sha256": "0" * 64}),
                     dict(rows=rows, vectors=_fx_vectors(len(rows) - 1)),
                     dict(rows=rows, manifest_changes={"windows_lines": len(rows) + 1})):
            _fx_store(base, **case)
            with pytest.raises(SystemExit) as caught:
                pw.load_window_store(FX_BUILD)
            messages.append(str(caught.value))
        (base / "docs" / "windows" / FX_BUILD / "build.json").unlink()
        with pytest.raises(SystemExit) as caught:
            pw.load_window_store(FX_BUILD)
        messages.append(str(caught.value))
        for message in messages:
            assert message.startswith("refused: ")
            assert FX_NEEDLE_DOC not in message
            assert str(base) not in message and str(base.resolve()) not in message
            assert not HEX64.search(message)
    finally:
        shutil.rmtree(base)


# 12
def test_dense_store_looks_up_its_base_paths_at_call_time(monkeypatch):
    base, empty = _fx_tmp(), _fx_tmp()
    try:
        _fx_store(base)
        _fx_point_store(monkeypatch, empty)
        with pytest.raises(SystemExit, match=re.escape(M_RECORD)):
            pw.load_window_store(FX_BUILD)
        _fx_point_store(monkeypatch, base)
        assert pw.load_window_store(FX_BUILD).window_matrix("docbeta").shape == (1, FX_DIM)
    finally:
        shutil.rmtree(base)
        shutil.rmtree(empty)


# 13
def test_dense_row_count_refusal_names_no_document():
    windows = pw.cut(words(1251))  # three windows
    store = FixtureStore({FX_NEEDLE_DOC: [[1, 0], [0, 1]]})
    with pytest.raises(SystemExit, match="built from different windows") as caught:
        pw.select_dense(np.array([1.0, 0.0]), store, FX_NEEDLE_DOC, windows)
    assert FX_NEEDLE_DOC not in str(caught.value)


# 14
def test_dense_refuses_a_zero_query_vector():
    with pytest.raises(SystemExit, match="zero vector"):
        pw.dense_window_scores(np.array([0.0, 0.0]), np.array([[1.0, 0.0], [0.0, 1.0]]))


# 15
def test_dense_query_manifest_refuses_a_missing_or_null_key():
    base = _fx_tmp()
    try:
        manifest = _fx_query_manifest(base)
        original = manifest.read_text(encoding="utf-8")
        changes = [lambda r, k=k: r.pop(k) for k in FX_QUERY_KEYS]
        changes += [lambda r: r.update(query_matrix_path=None),
                    lambda r: r.update(embedding_query_matrix_sha256=None)]
        for change in changes:
            manifest.write_text(original, encoding="utf-8")
            _fx_edit_json(manifest, change)
            with pytest.raises(SystemExit, match=re.escape(M_QUERY_KEYS)):
                pw.load_query_vectors(manifest)
    finally:
        shutil.rmtree(base)


# 16
def test_dense_query_matrix_of_the_wrong_size_is_refused_before_it_is_loaded():
    base = _fx_tmp()
    try:
        manifest = _fx_query_manifest(base)
        query_path = Path(json.loads(manifest.read_text(encoding="utf-8"))["query_matrix_path"])
        _fx_inside(base, query_path)
        with query_path.open("ab") as handle:
            handle.write(bytes(4))  # one float too many: EmbeddingStore.read would fail on reshape
        with pytest.raises(SystemExit, match=re.escape(M_QUERY_SIZE)):
            pw.load_query_vectors(manifest)
    finally:
        shutil.rmtree(base)


# 17
def test_dense_query_loading_turns_each_failure_into_a_fixed_refusal():
    base = _fx_tmp()
    try:
        manifest = _fx_query_manifest(base)
        record = json.loads(manifest.read_text(encoding="utf-8"))
        query_path, doc_path = Path(record["query_matrix_path"]), Path(record["matrix_path"])
        _fx_inside(base, query_path, doc_path)
        messages = []

        def attempt(path):
            with pytest.raises(SystemExit, match=re.escape(M_QUERY_LOAD)) as caught:
                pw.load_query_vectors(path)
            messages.append(str(caught.value))

        attempt(base / "absent-manifest.json")                        # no manifest
        original = query_path.read_bytes()
        flipped = bytearray(original)
        flipped[0:4] = np.float32(0.5).tobytes()
        query_path.write_bytes(bytes(flipped))
        attempt(manifest)                                             # query digest differs
        query_path.write_bytes(original)
        doc_path.unlink()
        attempt(manifest)                                             # document matrix missing
        manifest.write_text("{not json", encoding="utf-8")
        attempt(manifest)                                             # malformed manifest
        for message in messages:
            assert str(base) not in message and str(base.resolve()) not in message
            assert not HEX64.search(message)
    finally:
        shutil.rmtree(base)


# 18
def test_dense_refuses_a_query_dimension_that_is_not_the_stores(monkeypatch):
    base = _fx_tmp()
    try:
        with pytest.raises(SystemExit, match=re.escape(M_QUERY_DIM)):
            pw.load_query_vectors(_fx_query_manifest(base / "half", dim=FX_DIM // 2))
        _fx_point_store(monkeypatch, base)
        _fx_store(base, dim=FX_DIM // 2)
        store = pw.load_window_store(FX_BUILD)
        vectors = pw.load_query_vectors(_fx_query_manifest(base / "full"))
        with pytest.raises(SystemExit, match=re.escape(M_QUERY_DIM)):
            pw.check_dense_inputs(vectors, store, ["qalpha"])
    finally:
        shutil.rmtree(base)


# 19
def test_dense_refuses_ranked_dev_queries_with_no_query_vector(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_point_store(monkeypatch, base)
        _fx_store(base)
        store = pw.load_window_store(FX_BUILD)
        vectors = pw.load_query_vectors(_fx_query_manifest(base / "query"))
        with pytest.raises(SystemExit, match=re.escape("refused: 2 " + M_QUERY_MISSING)) as caught:
            pw.check_dense_inputs(vectors, store, ["qalpha", "qmissingone", "qmissingtwo"])
        assert "qmissing" not in str(caught.value)
    finally:
        shutil.rmtree(base)


# 20
def test_cli_dense_without_a_query_manifest_is_refused(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_no_reads(monkeypatch, base)
        with pytest.raises(SystemExit, match=re.escape(M_NEEDS_QUERY)):
            pw.main(["select", "--system", "dense", "--window-build", FX_BUILD,
                     "--out", str(base / "selection.json")])
        assert not (base / "selection.json").exists()
    finally:
        shutil.rmtree(base)


# 21
def test_cli_bm25_with_a_query_manifest_is_refused(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_no_reads(monkeypatch, base)
        with pytest.raises(SystemExit, match=re.escape(M_BM25_QUERY)):
            pw.main(["select", "--system", "bm25", "--query-manifest", str(base / "m.json"),
                     "--out", str(base / "selection.json")])
        assert not (base / "selection.json").exists()
    finally:
        shutil.rmtree(base)


# 22
def test_cli_dense_without_a_window_build_is_refused(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_no_reads(monkeypatch, base)
        with pytest.raises(SystemExit, match=re.escape(M_NEEDS_BUILD)):
            pw.main(["select", "--system", "dense", "--query-manifest", str(base / "m.json"),
                     "--out", str(base / "selection.json")])
        assert not (base / "selection.json").exists()
    finally:
        shutil.rmtree(base)


# 23
def test_cli_bm25_with_a_window_build_is_refused(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_no_reads(monkeypatch, base)
        with pytest.raises(SystemExit, match=re.escape(M_BM25_BUILD)):
            pw.main(["select", "--system", "bm25", "--window-build", FX_BUILD,
                     "--out", str(base / "selection.json")])
        assert not (base / "selection.json").exists()
    finally:
        shutil.rmtree(base)


# 28 (written here, between 23 and 24)
def test_cli_dense_refuses_an_existing_out_before_any_read(monkeypatch):
    base = _fx_tmp()
    try:
        _fx_no_reads(monkeypatch, base)
        out = base / "selection.json"
        out.write_bytes(b"kept")
        with pytest.raises(SystemExit, match=re.escape(M_OUT_EXISTS)) as caught:
            pw.main(["select", "--system", "dense", "--window-build", FX_BUILD,
                     "--query-manifest", str(base / "m.json"), "--out", str(out)])
        assert str(base) not in str(caught.value)
        assert str(base.resolve()) not in str(caught.value)
        assert out.read_bytes() == b"kept"
    finally:
        shutil.rmtree(base)


# 24
def test_cli_dense_counts_and_refuses_selected_windows_whose_live_text_differs(monkeypatch):
    base = _fx_tmp()
    try:
        cli = _fx_cli(monkeypatch, base, live={"docbeta": words(600) + " drift"})
        with pytest.raises(SystemExit, match=re.escape("refused: 2 " + M_TEXT_CHECK)):
            pw.main(cli["argv"])  # docbeta is in both queries' top 2, one window each
        assert not cli["out"].exists()
    finally:
        shutil.rmtree(base)


# 25
def test_cli_dense_reads_only_the_ranked_documents_texts(monkeypatch):
    base = _fx_tmp()
    try:
        cli = _fx_cli(monkeypatch, base)  # docgamma is in the store and in no ranking
        assert pw.main(cli["argv"]) == 0
        assert sorted(cli["requested"]) == ["docalpha", "docbeta"]
        record = json.loads(cli["out"].read_text(encoding="utf-8"))
        assert record["ranked_texts_read"] == 2
    finally:
        shutil.rmtree(base)


# 26
def test_cli_dense_writes_a_completed_record(monkeypatch):
    import score_retrieval as sr

    base = _fx_tmp()
    try:
        cli = _fx_cli(monkeypatch, base)
        manifest = json.loads(cli["manifest"].read_text(encoding="utf-8"))
        query_bytes = Path(manifest["query_matrix_path"]).read_bytes()
        before = sr.NETWORK_ATTEMPTS
        assert pw.main(cli["argv"]) == 0
        record = json.loads(cli["out"].read_text(encoding="utf-8"))
        assert record["system"] == "dense" and record["k"] == 2
        assert record["ranking_run"] == FX_RUN
        assert record["window_build_run_id"] == FX_BUILD
        assert record["store_manifest_sha256"] == cli["store"]["manifest_sha256"]
        assert record["store_model"] == "voyage-4-lite"
        assert record["store_input_type"] == "document"
        assert record["query_source"] == {
            "label": "query_manifest", "bound_sha256": manifest["embedding_query_matrix_sha256"],
            "file_sha256": _fx_sha(query_bytes)}
        assert record["text_mismatches"] == 0
        assert record["params"] == {"window_words": pw.WINDOW_WORDS,
                                    "window_stride": pw.WINDOW_STRIDE}
        assert set(record["reads"]) == FX_READ_LABELS
        assert record["cost"] == {"model_calls": 0, "network_attempts": before, "spend_usd": 0.0}
        selections = record["selections"]
        assert all(set(s) == FX_SELECTION_KEYS and s["system"] == "dense" for s in selections)
        assert [(s["query_id"], s["rank"], s["doc_id"]) for s in selections] == [
            ("qalpha", 1, "docalpha"), ("qalpha", 2, "docbeta"),
            ("qbeta", 1, "docbeta"), ("qbeta", 2, "docalpha")]
        # qalpha is basis vector 0 and qbeta basis vector 1; docalpha's windows are 0, 1 and 2.
        picked = {(s["query_id"], s["doc_id"]): (s["window_index"], s["score"]) for s in selections}
        assert picked[("qalpha", "docalpha")][0] == 0
        assert picked[("qalpha", "docalpha")][1] == pytest.approx(1.0)
        assert picked[("qbeta", "docalpha")][0] == 1
        assert picked[("qbeta", "docalpha")][1] == pytest.approx(1.0)
        assert picked[("qalpha", "docbeta")][0] == 0
    finally:
        shutil.rmtree(base)


# 27
def test_cli_dense_output_holds_no_non_dev_text(monkeypatch, capsys):
    base = _fx_tmp()
    try:
        cli = _fx_cli(monkeypatch, base,
                      queries=[{"query_id": FX_NONDEV_ID, "query": FX_NONDEV_TEXT}])
        assert pw.main(cli["argv"]) == 0
        captured = capsys.readouterr()
        record_text = cli["out"].read_text(encoding="utf-8")
        for text in (captured.out, captured.err, record_text):
            assert FX_NONDEV_ID not in text and FX_NONDEV_TEXT not in text
    finally:
        shutil.rmtree(base)


# 29 (group D item 75, ruled 2026-12-22)
@pytest.mark.parametrize("kind", ["file", "dangling_link"])
def test_cli_bm25_refuses_an_existing_out_before_any_read(monkeypatch, kind):
    base = _fx_tmp()
    try:
        _fx_no_reads(monkeypatch, base)
        out, absent = base / "selection.json", base / "absent.json"
        if kind == "file":
            out.write_bytes(b"kept")
        else:
            out.symlink_to(absent)
        with pytest.raises(SystemExit, match=re.escape(M_OUT_EXISTS)) as caught:
            pw.main(["select", "--system", "bm25", "--out", str(out)])
        assert str(base) not in str(caught.value)
        assert out.is_symlink() == (kind == "dangling_link") and not absent.exists()
        if kind == "file":
            assert out.read_bytes() == b"kept"
    finally:
        shutil.rmtree(base)


# 30 (group D item 75, ruled 2026-12-22)
def test_cli_bm25_never_writes_over_an_out_that_appears_during_the_run(monkeypatch):
    """A first run writes its record; in the second, the out file appears while the corpus is
    read, after the early check, so only the exclusive create can refuse it."""
    import score_retrieval as sr

    base = _fx_tmp()
    try:
        for name in sr.PROVIDER_KEYS:
            monkeypatch.delenv(name, raising=False)
        docs = {"docalpha": DOC_A, "docbeta": DOC_B}
        run_file = base / "runs" / FX_RUN / "run.json"
        _fx_inside(base, run_file)
        run_file.parent.mkdir(parents=True)
        run_file.write_text("{}\n", encoding="utf-8")
        monkeypatch.setattr(sr, "RUNS", base / "runs")
        monkeypatch.setattr(sr, "load_record", lambda run_id: {
            "system": "bm25", "suite": {"name": "dev"},
            "rankings": {"qalpha": [["docalpha", 2.0], ["docbeta", 1.0]]}})
        monkeypatch.setattr(pc, "load_queries",
                            lambda path: [{"query_id": "qalpha", "query": "alpha gamma"}])
        monkeypatch.setattr(pc, "load_manifest", lambda: {"documents": [{"id": d} for d in docs]})
        late: list[Path] = []

        def corpus(doc_ids):
            for path in late:
                path.write_bytes(b"kept")
            for doc_id in doc_ids:
                yield doc_id, docs[doc_id]

        monkeypatch.setattr(pw, "corpus_docs", corpus)
        argv = ["select", "--system", "bm25", "--run", FX_RUN, "--k", "2", "--out"]
        first, second = base / "first.json", base / "second.json"
        assert pw.main([*argv, str(first)]) == 0
        record = json.loads(first.read_text(encoding="utf-8"))
        assert record["system"] == "bm25" and len(record["selections"]) == 2
        late.append(second)
        with pytest.raises(SystemExit, match=re.escape(M_OUT_EXISTS)):
            pw.main([*argv, str(second)])
        assert second.read_bytes() == b"kept"
    finally:
        shutil.rmtree(base)


# --- fixed refusals on the BM25 and verify paths (item 76, ruled 2026-12-26) ---------------
#
# Every planted id and path below is invented. Each failure carries all of them, and the CLI
# must answer with exactly its fixed text, so none of them can reach the terminal.

M_BM25_FAILED = "failed: BM25 window selection hit an unexpected error"
M_VERIFY_FAILED = "failed: window verification hit an unexpected error"
M_CORPUS_TEXT = "refused: a corpus document's text could not be read"
M_PASSAGES = "refused: the answering passages could not be checked"
M_NOT_IN_PASS = "retrieved documents are not in the corpus pass"

FX_PLANTED = (FX_NEEDLE_DOC, "zzqueryneedle", "zz-invented/needle-path.txt")
FX_TEXTS = {"docalpha": DOC_A, "docbeta": DOC_B}
FX_FAILURES = [pytest.param(SystemExit, "", id="exit"),
               pytest.param(OSError, " (OSError)", id="oserror")]


def _fx_raiser(kind):
    def fail(*args, **kwargs):
        raise kind(" ".join(FX_PLANTED))

    return fail


def _fx_bm25(monkeypatch, base, missing=()):
    """A BM25 run over two documents, with any `missing` ones ranked but not in the corpus.
    The corpus is read through the real corpus_docs."""
    import score_retrieval as sr

    for name in sr.PROVIDER_KEYS:
        monkeypatch.delenv(name, raising=False)
    ranked = [[doc_id, 1.0] for doc_id in (*FX_TEXTS, *missing)]
    monkeypatch.setattr(sr, "RUNS", base / "runs")
    monkeypatch.setattr(sr, "load_record", lambda run_id: {
        "system": "bm25", "suite": {"name": "dev"}, "rankings": {"qalpha": ranked}})
    monkeypatch.setattr(pc, "load_queries",
                        lambda path: [{"query_id": "qalpha", "query": "alpha gamma"}])
    monkeypatch.setattr(pc, "load_manifest", lambda: {"documents": [{"id": d} for d in FX_TEXTS]})
    monkeypatch.setattr(pw.answering_passages, "doc_text", lambda doc_id: FX_TEXTS[doc_id])
    out = base / "selection.json"
    argv = ["select", "--system", "bm25", "--run", FX_RUN, "--k", str(len(ranked)),
            "--out", str(out)]
    return argv, out


def _fx_verify(monkeypatch, extra_words=0, rows=None, excluded=()):
    """A verify run over two documents and one passage that fits a window. `extra_words` is
    added to one manifest word count. The ruled exclusions are left out, because their rows
    are not in the fixture. `rows` replaces the one passage, and `excluded` names rows to
    exclude."""
    import score_retrieval as sr

    for name in sr.PROVIDER_KEYS:
        monkeypatch.delenv(name, raising=False)
    counts = {doc_id: len(text.split()) for doc_id, text in FX_TEXTS.items()}
    counts["docbeta"] += extra_words
    real = pw.check_passages
    monkeypatch.setattr(pc, "load_manifest", lambda: {
        "documents": [{"id": d, "words": n} for d, n in counts.items()]})
    monkeypatch.setattr(pw.answering_passages, "doc_text", lambda doc_id: FX_TEXTS[doc_id])
    if rows is None:
        rows = {("qalpha", "docalpha"): {"segments": ["alpha beta"]}}
    monkeypatch.setattr(pw.answering_passages, "load", lambda: rows)
    monkeypatch.setattr(pw, "check_passages", lambda passages, text_of: real(
        passages, text_of, excluded=frozenset(excluded)))


def _fx_refused(argv, expected, capsys):
    """The CLI must exit with exactly `expected`, and show nothing planted anywhere."""
    with pytest.raises(SystemExit) as caught:
        pw.main(argv)
    captured = capsys.readouterr()
    message = str(caught.value)
    assert message == expected
    for planted in FX_PLANTED:
        assert planted not in message + captured.out + captured.err


# 31
@pytest.mark.parametrize("loader", ["load_record", "load_queries", "load_manifest"])
def test_cli_bm25_turns_an_unexpected_load_error_into_a_fixed_failure(monkeypatch, capsys,
                                                                      loader):
    import score_retrieval as sr

    base = _fx_tmp()
    try:
        argv, out = _fx_bm25(monkeypatch, base)
        owner = sr if loader == "load_record" else pc
        monkeypatch.setattr(owner, loader, _fx_raiser(ValueError))
        _fx_refused(argv, M_BM25_FAILED + " (ValueError)", capsys)
        assert not out.exists()
    finally:
        shutil.rmtree(base)


# 32
@pytest.mark.parametrize("kind, suffix", FX_FAILURES)
def test_cli_bm25_turns_an_unreadable_corpus_text_into_a_fixed_refusal(monkeypatch, capsys,
                                                                       kind, suffix):
    base = _fx_tmp()
    try:
        argv, out = _fx_bm25(monkeypatch, base)
        monkeypatch.setattr(pw.answering_passages, "doc_text", _fx_raiser(kind))
        _fx_refused(argv, M_CORPUS_TEXT + suffix, capsys)
        assert not out.exists()
    finally:
        shutil.rmtree(base)


# 33
def test_cli_bm25_counts_retrieved_documents_missing_from_the_corpus_and_names_none(
        monkeypatch, capsys):
    """Raised while the corpus is being consumed, so it also shows that the corpus refusal
    covers the read alone and leaves this one its own text."""
    base = _fx_tmp()
    try:
        argv, out = _fx_bm25(monkeypatch, base, missing=(FX_NEEDLE_DOC, FX_NEEDLE_DOC + "two"))
        _fx_refused(argv, "refused: 2 " + M_NOT_IN_PASS, capsys)
        assert not out.exists()
    finally:
        shutil.rmtree(base)


# 34
def test_cli_verify_turns_an_unexpected_load_error_into_a_fixed_failure(monkeypatch, capsys):
    _fx_verify(monkeypatch)
    monkeypatch.setattr(pc, "load_manifest", _fx_raiser(ValueError))
    _fx_refused(["verify"], M_VERIFY_FAILED + " (ValueError)", capsys)


# 35
@pytest.mark.parametrize("kind, suffix", FX_FAILURES)
def test_cli_verify_turns_an_unreadable_corpus_text_into_a_fixed_refusal(monkeypatch, capsys,
                                                                         kind, suffix):
    _fx_verify(monkeypatch)
    monkeypatch.setattr(pw.answering_passages, "doc_text", _fx_raiser(kind))
    _fx_refused(["verify"], M_CORPUS_TEXT + suffix, capsys)


# 36
@pytest.mark.parametrize("stage", ["load", "text"])
@pytest.mark.parametrize("kind, suffix", FX_FAILURES)
def test_cli_verify_turns_a_passage_failure_into_a_fixed_refusal(monkeypatch, capsys, kind,
                                                                 suffix, stage):
    """`load` fails to load the passages. `text` loads them, then fails on a passage's
    document, which the corpus pass before it had read without trouble."""
    _fx_verify(monkeypatch)
    fail, load = _fx_raiser(kind), pw.answering_passages.load

    def load_then_break_the_text():
        monkeypatch.setattr(pw.answering_passages, "doc_text", fail)
        return load()

    monkeypatch.setattr(pw.answering_passages, "load",
                        fail if stage == "load" else load_then_break_the_text)
    _fx_refused(["verify"], M_PASSAGES + suffix, capsys)


# 37 (passes before the fix as well: the wrapper must not change what verify returns)
@pytest.mark.parametrize("extra_words, code, result", [(0, 0, "passed"), (1, 1, "FAILED")])
def test_cli_verify_still_reports_a_clean_corpus_and_a_word_mismatch(monkeypatch, capsys,
                                                                     extra_words, code, result):
    _fx_verify(monkeypatch, extra_words)
    assert pw.main(["verify"]) == code
    assert "RESULT: " + result in capsys.readouterr().out


# --- the verify report names no query and no document (ruled 2026-12-26) --------------------
#
# Three documents, the third cut into three windows. One passage fits a window. The other has
# a segment in the first window and one in the last, so no window holds both, and it is
# excluded unless a case says otherwise. Each failing case moves exactly one count.

FX_FIT_KEY, FX_SPLIT_KEY = ("qalpha", "docalpha"), ("qbeta", "doclong")
FX_GONE_KEY = ("qgone", "docgone")
FX_VERIFY_ROWS = {FX_FIT_KEY: {"segments": ["alpha beta"]},
                  FX_SPLIT_KEY: {"segments": ["w0 w1", "w1250"]}}
FX_VERIFY_IDS = ("qalpha", "qbeta", "qgone", "docalpha", "docbeta", "doclong", "docgone")
FX_VERIFY_OK = {"word count == len(text.split()) == manifest": "3 of 3",
                "window layout as specified": "3 of 3",
                "split across windows, not excluded": "0",
                "excluded, but now fits one window": "0",
                "excluded, but not a grade-2 row": "0"}


def _fx_verify_rows(monkeypatch, extra_words=0, excluded=(FX_SPLIT_KEY,)):
    monkeypatch.setitem(FX_TEXTS, "doclong", words(1251))
    _fx_verify(monkeypatch, extra_words, rows=FX_VERIFY_ROWS, excluded=excluded)


def _fx_verify_counts(capsys):
    """The report's counts for FX_VERIFY_OK's labels, once it is seen to hold no fixture id."""
    captured = capsys.readouterr()
    for fixture_id in FX_VERIFY_IDS:
        assert fixture_id not in captured.out + captured.err
    lines = [line.split(":", 1) for line in captured.out.splitlines() if ":" in line]
    counts = {label.strip(): value.strip() for label, value in lines}
    return {label: counts.get(label) for label in FX_VERIFY_OK}


# 38
def test_cli_verify_reports_a_passing_run_with_counts_and_no_ids(monkeypatch, capsys):
    _fx_verify_rows(monkeypatch)
    assert pw.main(["verify"]) == 0
    assert _fx_verify_counts(capsys) == FX_VERIFY_OK


# 39
@pytest.mark.parametrize("fault, label, count", [
    pytest.param("words", "word count == len(text.split()) == manifest", "2 of 3", id="words"),
    pytest.param("layout", "window layout as specified", "2 of 3", id="layout"),
    pytest.param("split", "split across windows, not excluded", "1", id="split"),
    pytest.param("fits", "excluded, but now fits one window", "1", id="fits"),
    pytest.param("absent", "excluded, but not a grade-2 row", "1", id="absent"),
])
def test_cli_verify_reports_a_failing_run_with_counts_and_no_ids(monkeypatch, capsys, fault,
                                                                 label, count):
    excluded = {"split": (), "fits": (FX_SPLIT_KEY, FX_FIT_KEY),
                "absent": (FX_SPLIT_KEY, FX_GONE_KEY)}.get(fault, (FX_SPLIT_KEY,))
    _fx_verify_rows(monkeypatch, extra_words=int(fault == "words"), excluded=excluded)
    if fault == "layout":
        cut = pw.cut
        monkeypatch.setattr(pw, "cut", lambda text, *args: cut(text, *args) * (
            2 if text == DOC_B else 1))  # one window too many for docbeta
    assert pw.main(["verify"]) == 1
    assert _fx_verify_counts(capsys) == {**FX_VERIFY_OK, label: count}
