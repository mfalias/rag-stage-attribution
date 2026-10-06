"""Tests for the candidate pooling stage.

Fixtures use neutral placeholder tokens (`alpha`, `bravo`, ...) rather than
realistic queries, deliberately. Anything resembling a real query written here
would be a model-authored query sitting in the repository, which is the thing
the standing rule exists to prevent -- and it would anchor whoever writes the
real ones.

The last test is the one that matters most: it proves `verify` *fails* when the
committed pool and the corpus disagree. A check that has never been observed to
fail is not known to be a check.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import pool_candidates as pc  # noqa: E402


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """A four-document corpus with a known lexical structure."""
    documents = {
        "doc-a": "alpha alpha alpha bravo",
        "doc-b": "alpha bravo charlie",
        "doc-c": "charlie delta echo",
        "doc-d": "alpha bravo",  # identical query-term profile to doc-b's prefix
    }
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for doc_id, text in documents.items():
        (corpus_dir / f"{doc_id}.txt").write_text(text)
    monkeypatch.setattr(pc, "CORPUS_DIR", corpus_dir)

    # Key layout mirrors manifests/corpus-manifest.json: corpus_sha256 sits
    # under "corpus", not under "integrity". Asserted below, because the first
    # version of this fixture guessed the layout and the guess was wrong.
    manifest = {
        "corpus": {"corpus_sha256": "test-corpus-digest"},
        "documents": [
            {
                "id": doc_id,
                "agency": "TEST AGENCY",
                "type": "RULE",
                "issue": "2024-01-01",
                "subject": f"subject for {doc_id}",
            }
            for doc_id in sorted(documents)
        ],
    }
    return manifest


@pytest.fixture
def queries():
    return [
        {"query_id": "q001", "query": "alpha bravo"},
        {"query_id": "q002", "query": "charlie delta"},
    ]


# --- tokenizer --------------------------------------------------------------


def test_tokenize_lowercases_and_drops_single_characters():
    assert pc.tokenize("Alpha B c12 D-e") == ["alpha", "c12"]


def test_tokenize_drops_one_character_tokens():
    assert "a" not in pc.tokenize("a alpha")
    assert "alpha" in pc.tokenize("a alpha")


def test_tokenize_splits_on_punctuation():
    assert pc.tokenize("alpha, bravo; charlie.") == ["alpha", "bravo", "charlie"]


# --- pooling ----------------------------------------------------------------


def test_pool_respects_depth(corpus, queries):
    pool = pc.build_pool(queries, "bm25", depth=2, excluded=set(), manifest=corpus)
    per_query = {}
    for record in pool["records"]:
        per_query.setdefault(record["query_id"], []).append(record)
    for records in per_query.values():
        assert len(records) <= 2


def test_pool_excludes_documents_with_no_query_term(corpus, queries):
    """doc-c shares nothing with q001, so it must not be pooled for it."""
    pool = pc.build_pool(queries, "bm25", depth=10, excluded=set(), manifest=corpus)
    q001 = {r["doc_id"] for r in pool["records"] if r["query_id"] == "q001"}
    assert "doc-c" not in q001
    assert {"doc-a", "doc-b", "doc-d"} == q001


def test_ranks_are_contiguous_from_one(corpus, queries):
    pool = pc.build_pool(queries, "bm25", depth=10, excluded=set(), manifest=corpus)
    per_query = {}
    for record in pool["records"]:
        per_query.setdefault(record["query_id"], []).append(record["rank"])
    for ranks in per_query.values():
        assert ranks == list(range(1, len(ranks) + 1))


def test_scores_are_non_increasing_with_rank(corpus, queries):
    pool = pc.build_pool(queries, "bm25", depth=10, excluded=set(), manifest=corpus)
    per_query = {}
    for record in pool["records"]:
        per_query.setdefault(record["query_id"], []).append((record["rank"], record["score"]))
    for entries in per_query.values():
        scores = [score for _, score in sorted(entries)]
        assert scores == sorted(scores, reverse=True)


def test_pooling_is_deterministic(corpus, queries):
    first = pc.build_pool(queries, "bm25", depth=10, excluded=set(), manifest=corpus)
    second = pc.build_pool(queries, "bm25", depth=10, excluded=set(), manifest=corpus)
    assert first["pool_sha256"] == second["pool_sha256"]
    assert [(r["query_id"], r["doc_id"], r["rank"]) for r in first["records"]] == [
        (r["query_id"], r["doc_id"], r["rank"]) for r in second["records"]
    ]


def test_ties_break_by_ascending_document_id(corpus, monkeypatch):
    """Two documents with identical text must order by id, not by file order."""
    corpus["documents"] = [
        {"id": i, "agency": "A", "type": "RULE", "issue": "2024-01-01", "subject": "s"}
        for i in ("doc-b", "doc-d")
    ]
    identical = [{"query_id": "q001", "query": "alpha bravo"}]
    ranked = pc.score_corpus(identical, ["doc-d", "doc-b"])["q001"]
    tied = [doc_id for score, doc_id in ranked if abs(score - ranked[0][0]) < 1e-12]
    assert tied == sorted(tied)


def test_excluded_pairs_are_skipped(corpus, queries):
    pool = pc.build_pool(
        queries, "bm25", depth=10, excluded={("q001", "doc-a")}, manifest=corpus
    )
    q001 = {r["doc_id"] for r in pool["records"] if r["query_id"] == "q001"}
    assert "doc-a" not in q001
    assert pool["excluded_pairs"] == 1


def test_shortfalls_are_reported_not_silent(corpus, queries):
    pool = pc.build_pool(queries, "bm25", depth=10, excluded=set(), manifest=corpus)
    # q001 matches 3 documents and q002 matches 1, both below depth 10.
    assert len(pool["shortfalls"]) == 2


def test_pool_digest_is_order_independent(corpus, queries):
    records = [
        {"query_id": "q001", "doc_id": "doc-a"},
        {"query_id": "q001", "doc_id": "doc-b"},
    ]
    assert pc.pool_digest(records) == pc.pool_digest(list(reversed(records)))


def test_pool_digest_changes_with_membership():
    base = [{"query_id": "q001", "doc_id": "doc-a"}]
    widened = base + [{"query_id": "q001", "doc_id": "doc-b"}]
    assert pc.pool_digest(base) != pc.pool_digest(widened)


def test_pool_is_tied_to_the_corpus_digest(corpus, queries):
    pool = pc.build_pool(queries, "bm25", depth=10, excluded=set(), manifest=corpus)
    assert pool["corpus_sha256"] == "test-corpus-digest"


def test_fixture_manifest_layout_matches_the_real_manifest(corpus):
    """The fixture must not drift from the manifest it stands in for.

    The first version of the fixture put `corpus_sha256` under `integrity`,
    which is where it is *not*. Every test above passed against that guess and
    only a run against the real corpus caught it. This asserts the key paths the
    pooling code reads, so the fixture cannot be wrong in that way again.
    """
    real = pc.load_manifest()
    assert "corpus_sha256" in real["corpus"]
    assert "corpus_sha256" in corpus["corpus"]
    required_document_fields = {"id", "agency", "type", "issue", "subject"}
    assert required_document_fields <= set(real["documents"][0])
    assert required_document_fields <= set(corpus["documents"][0])


# --- query loading ----------------------------------------------------------


def test_duplicate_query_ids_are_rejected(tmp_path):
    path = tmp_path / "queries.jsonl"
    path.write_text(
        '{"query_id": "q001", "query": "alpha"}\n{"query_id": "q001", "query": "bravo"}\n'
    )
    with pytest.raises(SystemExit):
        pc.load_queries(path)


def test_empty_query_text_is_rejected(tmp_path):
    path = tmp_path / "queries.jsonl"
    path.write_text('{"query_id": "q001", "query": "   "}\n')
    with pytest.raises(SystemExit):
        pc.load_queries(path)


def test_comment_lines_are_ignored(tmp_path):
    path = tmp_path / "queries.jsonl"
    path.write_text('// a comment\n{"query_id": "q001", "query": "alpha bravo"}\n')
    assert [q["query_id"] for q in pc.load_queries(path)] == ["q001"]


NON_UTF8_LOCALE = "en_US.ISO8859-15"
_LOAD_IN_CHILD = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import pool_candidates as pc
with open(sys.argv[2]) as handle:
    encoding = handle.encoding
try:
    result = {"encoding": encoding,
              "queries": [q["query"] for q in pc.load_queries(Path(sys.argv[2]))]}
except UnicodeDecodeError:
    result = {"encoding": encoding, "error": "UnicodeDecodeError"}
except SystemExit:
    result = {"encoding": encoding, "error": "SystemExit"}
print(json.dumps(result))
'''


def _load_queries_under_a_non_utf8_locale(path):
    import codecs
    import os
    import subprocess

    env = dict(os.environ, LC_ALL=NON_UTF8_LOCALE, LANG=NON_UTF8_LOCALE,
               PYTHONUTF8="0", PYTHONCOERCECLOCALE="0", PYTHONDONTWRITEBYTECODE="1")
    scripts = str(Path(__file__).resolve().parent.parent / "scripts")
    done = subprocess.run([sys.executable, "-c", _LOAD_IN_CHILD, scripts, str(path)],
                          env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout.splitlines()[-1])
    assert codecs.lookup(result["encoding"]).name != "utf-8", (
        f"{NON_UTF8_LOCALE} did not take: the child's default encoding is "
        f"{result['encoding']}, so this test cannot show the bug")
    return result


def test_load_queries_reads_utf8_under_a_non_utf8_locale(tmp_path):
    path = tmp_path / "queries.jsonl"
    path.write_bytes(b'{"query_id": "x1", "query": "alpha \xc3\xa9 bravo"}\n')
    result = _load_queries_under_a_non_utf8_locale(path)
    assert result.get("queries") == ["alpha \u00e9 bravo"]


def test_load_queries_refuses_invalid_utf8_under_a_non_utf8_locale(tmp_path):
    path = tmp_path / "queries.jsonl"
    path.write_bytes(b'{"query_id": "x1", "query": "alpha \xff bravo"}\n')
    result = _load_queries_under_a_non_utf8_locale(path)
    assert result.get("error") == "UnicodeDecodeError"


# --- labelling sheet --------------------------------------------------------


def test_sheet_withholds_rank_and_score(corpus, queries, tmp_path):
    pool = pc.build_pool(queries, "bm25", depth=10, excluded=set(), manifest=corpus)
    sheet = tmp_path / "sheet.csv"
    pc.write_labelling_sheet(pool, queries, corpus, sheet)
    header = sheet.read_text().splitlines()[0].split(",")
    assert "rank" not in header
    assert "score" not in header
    assert "label" in header
    assert "answering_passage" in header


def test_sheet_covers_every_pooled_pair_exactly_once(corpus, queries, tmp_path):
    pool = pc.build_pool(queries, "bm25", depth=10, excluded=set(), manifest=corpus)
    sheet = tmp_path / "sheet.csv"
    pc.write_labelling_sheet(pool, queries, corpus, sheet)
    rows = sheet.read_text().splitlines()[1:]
    pairs = [(row.split(",")[0], row.split(",")[2]) for row in rows]
    assert sorted(pairs) == sorted((r["query_id"], r["doc_id"]) for r in pool["records"])
    assert len(pairs) == len(set(pairs))


def test_sheet_label_column_starts_empty(corpus, queries, tmp_path):
    pool = pc.build_pool(queries, "bm25", depth=10, excluded=set(), manifest=corpus)
    sheet = tmp_path / "sheet.csv"
    pc.write_labelling_sheet(pool, queries, corpus, sheet)
    import csv as _csv

    with sheet.open() as handle:
        for row in _csv.DictReader(handle):
            assert row["label"] == ""
            assert row["answering_passage"] == ""
            assert row["notes"] == ""


# --- the check must be able to fail ----------------------------------------


def test_verify_passes_on_an_unmutated_pool(corpus, queries, tmp_path, monkeypatch, capsys):
    pool = pc.build_pool(queries, "bm25", depth=10, excluded=set(), manifest=corpus)
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps(pool))
    queries_path = tmp_path / "queries.jsonl"
    queries_path.write_text("\n".join(json.dumps(q) for q in queries) + "\n")
    monkeypatch.setattr(pc, "load_manifest", lambda: corpus)

    args = pc.argparse.Namespace(
        queries=str(queries_path), pool=str(pool_path), exclude=None
    )
    assert pc.do_verify(args) == 0


@pytest.mark.parametrize(
    "mutation",
    ["drop_a_pair", "add_a_pair", "corrupt_digest", "change_a_query"],
    ids=["dropped pair", "added pair", "corrupted digest", "edited query"],
)
def test_verify_fails_on_drift(corpus, queries, tmp_path, monkeypatch, mutation):
    """Each mutation is a way the committed pool could stop describing reality."""
    pool = pc.build_pool(queries, "bm25", depth=10, excluded=set(), manifest=corpus)
    queries_path = tmp_path / "queries.jsonl"
    written_queries = queries

    if mutation == "drop_a_pair":
        pool["records"] = pool["records"][1:]
    elif mutation == "add_a_pair":
        pool["records"].append({"query_id": "q002", "doc_id": "doc-a", "rank": 99, "score": 0.1})
    elif mutation == "corrupt_digest":
        pool["pool_sha256"] = "0" * 64
    elif mutation == "change_a_query":
        written_queries = [dict(queries[0], query="alpha"), queries[1]]

    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps(pool))
    queries_path.write_text("\n".join(json.dumps(q) for q in written_queries) + "\n")
    monkeypatch.setattr(pc, "load_manifest", lambda: corpus)

    args = pc.argparse.Namespace(
        queries=str(queries_path), pool=str(pool_path), exclude=None
    )
    assert pc.do_verify(args) == 1
