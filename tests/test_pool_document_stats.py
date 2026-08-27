"""Tests for the pooled-document length and header table.

Two of these matter more than the rest:

* `test_summary_predicate_rejects_prose_lowercase` pins the predicate that the
  earlier ad-hoc check left unrecorded. The figure quoted in the plan and the
  protocol is only re-derivable if the matcher is fixed, and a case-insensitive
  matcher silently counts "provides summary descriptions" as a header.
* `test_verify_fails_when_committed_table_drifts` proves `verify` fails. A check
  never observed to fail is not known to be a check.

`test_manifest_records_carry_words` reads the real committed manifest rather
than the fixture, because a fixture that guesses the manifest's key layout is
exactly how the earlier `corpus_sha256` mistake passed 25 tests.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import pool_document_stats as pds  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """Four documents spanning both thresholds, with a fixed manifest layout.

    Word counts are what the manifest says, not what the text holds -- that is
    the real behaviour, since `build_rows` reads counts from the manifest and
    never recounts the text.
    """
    documents = {
        "doc-short-sum": "AGENCY: Test. SUMMARY: a short notice.",
        "doc-short-nosum": "AGENCY: Test. This one provides summary descriptions only.",
        "doc-long-sum": "AGENCY: Test. SUMMARY: a long rule.",
        "doc-long-nosum": "AGENCY: Test. No header marker here.",
    }
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    for doc_id, text in documents.items():
        (corpus_dir / f"{doc_id}.txt").write_text(text)
    monkeypatch.setattr(pds, "CORPUS_DIR", corpus_dir)

    # Key layout mirrors manifests/corpus-manifest.json: per-document word
    # counts live at documents[].words. Asserted against the real manifest in
    # test_manifest_records_carry_words below.
    words = {
        "doc-short-sum": 600,
        "doc-short-nosum": pds.LONG_DOC_WORDS,  # exactly at the threshold, not over
        "doc-long-sum": 232314,
        "doc-long-nosum": pds.LONG_DOC_WORDS + 1,  # one word over
    }
    manifest = {
        "corpus": {"corpus_sha256": "test-corpus-digest"},
        "documents": [
            {"id": doc_id, "words": words[doc_id]} for doc_id in sorted(documents)
        ],
    }
    return manifest


@pytest.fixture
def pool():
    """Seven judgements across the four documents."""
    records = [
        {"query_id": "q001", "doc_id": "doc-short-sum", "rank": 1, "score": 9.0},
        {"query_id": "q001", "doc_id": "doc-long-sum", "rank": 2, "score": 8.0},
        {"query_id": "q002", "doc_id": "doc-long-sum", "rank": 1, "score": 7.0},
        {"query_id": "q002", "doc_id": "doc-long-nosum", "rank": 2, "score": 6.0},
        {"query_id": "q003", "doc_id": "doc-short-nosum", "rank": 1, "score": 5.0},
        {"query_id": "q003", "doc_id": "doc-long-nosum", "rank": 2, "score": 4.0},
        {"query_id": "q003", "doc_id": "doc-long-sum", "rank": 3, "score": 3.0},
    ]
    return {"system": "bm25", "records": records}


# --- the SUMMARY predicate --------------------------------------------------


def test_summary_predicate_accepts_uppercase_header():
    assert pds.has_summary_header("AGENCY: Test. SUMMARY: the rule does X.")


def test_summary_predicate_rejects_prose_lowercase():
    """The case-insensitive matcher counts this as a header. It is not one."""
    text = "This agenda provides summary descriptions of regulations being developed."
    assert not pds.has_summary_header(text)


def test_summary_predicate_rejects_bare_word_without_colon():
    assert not pds.has_summary_header("SUMMARY OF CHANGES follows in the appendix.")


def test_summary_predicate_is_windowed():
    """Beyond the window it is no longer a header claim."""
    text = ("x" * (pds.HEADER_WINDOW_CHARS + 10)) + " SUMMARY: buried."
    assert not pds.has_summary_header(text)
    assert pds.SUMMARY_MARKER in text


def test_summary_predicate_survives_flowed_single_line_text():
    """Extraction emits one flowed line; a line-anchored matcher would score 0."""
    text = "DEPARTMENT OF DEFENSE 48 CFR Ch. 1 AGENCY: DoD. ACTION: Agenda. SUMMARY: This agenda."
    assert "\n" not in text
    assert pds.has_summary_header(text)


# --- the long-document threshold --------------------------------------------


def test_threshold_is_strictly_greater_than():
    assert not pds.is_long(pds.LONG_DOC_WORDS)
    assert pds.is_long(pds.LONG_DOC_WORDS + 1)


def test_rows_flag_long_documents_by_manifest_word_count(corpus, pool):
    rows = {r["doc_id"]: r for r in pds.build_rows([pool], corpus)}
    assert rows["doc-short-sum"]["over_5000_words"] == "no"
    assert rows["doc-short-nosum"]["over_5000_words"] == "no"  # exactly 5,000
    assert rows["doc-long-nosum"]["over_5000_words"] == "yes"  # 5,001
    assert rows["doc-long-sum"]["over_5000_words"] == "yes"


def test_rows_carry_summary_flag(corpus, pool):
    rows = {r["doc_id"]: r for r in pds.build_rows([pool], corpus)}
    assert rows["doc-long-sum"]["has_summary_header"] == "yes"
    assert rows["doc-long-nosum"]["has_summary_header"] == "no"


def test_the_table_stores_no_per_pool_count() -> None:
    """`judgements` was on this table until 2026-08-27 and was never a fact
    about the document -- it counts how often a *pool* drew it. Pinned so it
    cannot come back by habit."""
    assert pds.FIELDNAMES == ["doc_id", "words", "over_5000_words", "has_summary_header"]
    assert "judgements" not in pds.FIELDNAMES


def test_judgement_counts_are_derived_and_sum_across_pools(corpus, pool):
    counts = pds.judgement_counts([pool])
    assert counts["doc-long-sum"] == 3
    assert counts["doc-short-sum"] == 1
    assert sum(counts.values()) == len(pool["records"])

    # The same document drawn by two pools carries the sum. This is exactly why
    # the count cannot be stored: its value depends on which pools you ask about.
    doubled = pds.judgement_counts([pool, pool])
    assert doubled["doc-long-sum"] == 6
    assert sum(doubled.values()) == 2 * len(pool["records"])


def test_build_rows_covers_the_union_of_every_pool_given(corpus, pool):
    """The defect fixed 2026-08-27, as a test.

    build_rows over one pool rebuilt only that pool's documents, so `verify`
    against a table spanning two pools reported the other pool's 303 rows as
    "in committed table but not re-derived" -- a guard that failed on a table
    that was correct.
    """
    second = {"records": [{"query_id": "q9", "doc_id": "doc-short-nosum", "rank": 1}]}
    one = [r["doc_id"] for r in pds.build_rows([pool], corpus)]
    both = [r["doc_id"] for r in pds.build_rows([pool, second], corpus)]
    assert both == sorted(set(one) | {"doc-short-nosum"})
    assert both == sorted(set(both)), "one row per document, no duplicates"


def test_rows_are_one_per_distinct_document_sorted(corpus, pool):
    rows = pds.build_rows([pool], corpus)
    assert [r["doc_id"] for r in rows] == sorted({r["doc_id"] for r in pool["records"]})


def test_pooled_document_missing_from_manifest_is_fatal(corpus, pool):
    pool["records"].append(
        {"query_id": "q004", "doc_id": "doc-absent", "rank": 1, "score": 1.0}
    )
    with pytest.raises(SystemExit):
        pds.build_rows([pool], corpus)


# --- round-trip and drift ---------------------------------------------------


def test_write_then_read_round_trips(corpus, pool, tmp_path):
    out = tmp_path / "doc-lengths.csv"
    pds.write_rows(pds.build_rows([pool], corpus), out)
    with out.open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == pds.FIELDNAMES
        assert len(list(reader)) == 4


def test_verify_passes_on_a_freshly_written_table(
    corpus, pool, tmp_path, monkeypatch, capsys
):
    out = tmp_path / "doc-lengths.csv"
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps(pool))
    monkeypatch.setattr(pds, "load_manifest", lambda *a, **k: corpus)
    pds.write_rows(pds.build_rows([pool], corpus), out)

    args = pds.argparse.Namespace(pool=[str(pool_path)], out=str(out))
    assert pds.do_verify(args) == 0


def test_verify_fails_when_committed_table_drifts(
    corpus, pool, tmp_path, monkeypatch, capsys
):
    """The test that makes verify a check rather than a claim."""
    out = tmp_path / "doc-lengths.csv"
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps(pool))
    monkeypatch.setattr(pds, "load_manifest", lambda *a, **k: corpus)

    rows = pds.build_rows([pool], corpus)
    for row in rows:
        if row["doc_id"] == "doc-long-nosum":
            row["over_5000_words"] = "no"  # the flag the stopping rule keys on
    pds.write_rows(rows, out)

    args = pds.argparse.Namespace(pool=[str(pool_path)], out=str(out))
    assert pds.do_verify(args) == 1
    assert "over_5000_words" in capsys.readouterr().out


# --- the fixture cannot drift from the real manifest ------------------------


def test_manifest_records_carry_words():
    """Asserts the fixture's key layout against the committed manifest."""
    manifest = json.loads(
        (REPO_ROOT / "manifests" / "corpus-manifest.json").read_text()
    )
    record = manifest["documents"][0]
    assert "words" in record, "build_rows reads documents[].words"
    assert isinstance(record["words"], int)
    assert "id" in record
