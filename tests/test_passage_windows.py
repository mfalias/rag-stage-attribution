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

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import passage_windows as pw  # noqa: E402
import pool_candidates as pc  # noqa: E402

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


def test_cli_refuses_dense_selection_until_the_window_store_exists(monkeypatch, tmp_path):
    for name in ("VOYAGE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="window store, which is not built"):
        pw.main(["select", "--system", "dense", "--out", str(tmp_path / "x.json")])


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
