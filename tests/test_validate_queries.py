"""Tests for the query validator.

The load-bearing test is `test_no_output_line_contains_query_text`. The whole
reason this validator exists in this shape is that its author can run it on
private drafts and paste the output to anyone -- including a model that is not
permitted to see the queries. If that property fails silently, the script is
worse than useless: it looks safe while leaking.

Fixtures use a distinctive sentinel token so a leak is detectable rather than
merely unlikely.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import validate_queries as vq  # noqa: E402

SENTINEL = "zzqsentinelzz"


def write_queries(tmp_path, records) -> Path:
    path = tmp_path / "queries.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


# --- the property the script exists for ------------------------------------


def test_no_output_line_contains_query_text(tmp_path, capsys, monkeypatch):
    records = [
        {"query_id": f"q{i:03d}", "query": f"what is the {SENTINEL} rule for filing"}
        for i in range(3)
    ]
    # A duplicate, a keyword-shaped one and an empty one, so the failure and
    # warning paths are all exercised while the sentinel is present throughout.
    records.append({"query_id": "q100", "query": f"what is the {SENTINEL} rule for filing"})
    records.append({"query_id": "q101", "query": f"{SENTINEL} filing"})
    path = write_queries(tmp_path, records)

    monkeypatch.setattr(sys, "argv", ["validate_queries.py", "--queries", str(path),
                                      "--skip-corpus-check"])
    vq.main()
    output = capsys.readouterr().out
    assert SENTINEL not in output, "query text leaked into validator output"
    assert "q101" in output, "expected findings to be reported by query_id"


def test_summary_lines_contain_no_query_text(tmp_path):
    queries = [
        {"query_id": "q001", "query": f"what is the {SENTINEL} requirement", "line": 1},
        {"query_id": "q002", "query": f"how does {SENTINEL} apply to filings", "line": 2},
    ]
    for line in vq.summarise(queries):
        assert SENTINEL not in line


def test_structural_findings_contain_no_query_text():
    queries = [
        {"query_id": "q001", "query": SENTINEL, "line": 1},
        {"query_id": "q002", "query": SENTINEL, "line": 2},
    ]
    failures, warnings = vq.check_structure(queries)
    for line in failures + warnings:
        assert SENTINEL not in line


def test_overlap_findings_contain_no_query_text(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "doc-a.txt").write_text(
        f"alpha bravo charlie delta echo foxtrot {SENTINEL} golf hotel"
    )
    queries = [
        {
            "query_id": "q001",
            "query": "alpha bravo charlie delta echo foxtrot",
            "line": 1,
        }
    ]
    findings = vq.check_corpus_overlap(queries, corpus, ngram=6)
    assert findings, "expected the verbatim overlap to be caught"
    for line in findings:
        assert SENTINEL not in line
        assert "alpha" not in line


# --- failures block, warnings do not ---------------------------------------


def test_duplicate_query_id_fails(tmp_path):
    path = write_queries(
        tmp_path,
        [{"query_id": "q001", "query": "what is the filing deadline for petitions"}] * 2,
    )
    _, errors = vq.read_queries(path)
    assert any("duplicate query_id" in e for e in errors)


def test_queries_identical_after_tokenization_fail():
    queries = [
        {"query_id": "q001", "query": "what is the filing deadline", "line": 1},
        {"query_id": "q002", "query": "What is the FILING deadline", "line": 2},
    ]
    failures, _ = vq.check_structure(queries)
    assert any("identical to q001 after tokenization" in f for f in failures)


def test_queries_differing_only_by_a_single_character_collide():
    """Single-character tokens are dropped, so these are the same query here.

    Not a quirk of the fixture -- it is why the check compares token sequences
    rather than strings, and it is a real constraint on how queries are written.
    """
    queries = [
        {"query_id": "q001", "query": "what is the deadline under section 5", "line": 1},
        {"query_id": "q002", "query": "what is the deadline under section 8", "line": 2},
    ]
    failures, _ = vq.check_structure(queries)
    assert any("identical to q001 after tokenization" in f for f in failures)


def test_multi_digit_numbers_survive_tokenization():
    """"section 50" keeps its number; only single characters are dropped."""
    assert vq.tokenize("section 50") == ["section", "50"]
    assert vq.tokenize("section 5") == ["section"]


def test_unexpected_field_fails(tmp_path):
    path = write_queries(
        tmp_path, [{"query_id": "q001", "query": "what is the deadline", "note": "x"}]
    )
    _, errors = vq.read_queries(path)
    assert any("unexpected field" in e for e in errors)


def test_malformed_json_fails_without_raising(tmp_path):
    path = tmp_path / "queries.jsonl"
    path.write_text('{"query_id": "q001", "query": "what is this"\n')
    queries, errors = vq.read_queries(path)
    assert queries == []
    assert any("not valid JSON" in e for e in errors)


def test_comment_and_blank_lines_are_skipped(tmp_path):
    path = tmp_path / "queries.jsonl"
    path.write_text(
        '// a comment\n\n{"query_id": "q001", "query": "what is the filing deadline"}\n'
    )
    queries, errors = vq.read_queries(path)
    assert [q["query_id"] for q in queries] == ["q001"]
    assert errors == []


def test_short_query_warns_but_does_not_fail():
    queries = [{"query_id": "q001", "query": "filing deadline", "line": 1}]
    failures, warnings = vq.check_structure(queries)
    assert failures == []
    assert any("under" in w for w in warnings)


def test_keyword_shaped_query_warns():
    queries = [{"query_id": "q001", "query": "petition filing deadline extension rule", "line": 1}]
    _, warnings = vq.check_structure(queries)
    assert any("no function words" in w for w in warnings)


def test_question_shaped_query_does_not_warn_on_function_words():
    queries = [
        {"query_id": "q001", "query": "what is the deadline for filing a petition", "line": 1}
    ]
    _, warnings = vq.check_structure(queries)
    assert not any("no function words" in w for w in warnings)


# --- the count bar ----------------------------------------------------------


def test_under_the_query_bar_fails(tmp_path, capsys, monkeypatch):
    path = write_queries(
        tmp_path, [{"query_id": "q001", "query": "what is the filing deadline for petitions"}]
    )
    monkeypatch.setattr(
        sys, "argv", ["validate_queries.py", "--queries", str(path), "--skip-corpus-check"]
    )
    assert vq.main() == 1
    assert "bar is 50" in capsys.readouterr().out


def test_at_the_query_bar_passes(tmp_path, capsys, monkeypatch):
    # Distinct after tokenization, which a trailing single digit would not be.
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet".split()
    records = [
        {
            "query_id": f"q{i:03d}",
            "query": f"what is the filing deadline for {words[i % 10]} petitions in {2000 + i}",
        }
        for i in range(vq.MIN_QUERIES)
    ]
    path = write_queries(tmp_path, records)
    monkeypatch.setattr(
        sys, "argv", ["validate_queries.py", "--queries", str(path), "--skip-corpus-check"]
    )
    assert vq.main() == 0
    assert "Ready to pool" in capsys.readouterr().out


# --- overlap check behaviour ------------------------------------------------


def test_overlap_ignores_runs_shorter_than_ngram(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "doc-a.txt").write_text("alpha bravo charlie delta")
    queries = [{"query_id": "q001", "query": "alpha bravo charlie delta", "line": 1}]
    assert vq.check_corpus_overlap(queries, corpus, ngram=6) == []


def test_overlap_is_clean_when_no_run_matches(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "doc-a.txt").write_text("alpha bravo charlie delta echo foxtrot golf")
    queries = [
        {"query_id": "q001", "query": "hotel india juliet kilo lima mike november", "line": 1}
    ]
    assert vq.check_corpus_overlap(queries, corpus, ngram=6) == []


def test_overlap_reports_the_occurrence_count(tmp_path):
    """The count must survive into the message -- it is what the reader judges on."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    run = "alpha bravo charlie delta echo foxtrot"
    (corpus / "doc-a.txt").write_text(f"{run} zulu {run}")
    queries = [{"query_id": "q001", "query": run, "line": 1}]
    findings = vq.check_corpus_overlap(queries, corpus, ngram=6)
    assert len(findings) == 1
    assert "2 times" in findings[0]


def test_tokenizer_is_shared_with_the_pooler():
    """A validator that tokenized differently would check a different thing."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import pool_candidates as pc

    sample = "What is the FILING deadline, in 2024?"
    assert vq.tokenize(sample) == pc.tokenize(sample)


@pytest.mark.parametrize("bad", ["[]", '"a string"', "42"])
def test_non_object_lines_fail(tmp_path, bad):
    path = tmp_path / "queries.jsonl"
    path.write_text(bad + "\n")
    queries, errors = vq.read_queries(path)
    assert queries == []
    assert errors


# --- occurrence count inverts the meaning of an overlap ---------------------


def _overlap_finding(tmp_path, repeats):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    run = "alpha bravo charlie delta echo foxtrot"
    (corpus / "doc-a.txt").write_text(" zulu ".join([run] * repeats))
    queries = [{"query_id": "q001", "query": run, "line": 1}]
    findings = vq.check_corpus_overlap(queries, corpus, ngram=6)
    assert len(findings) == 1
    return findings[0]


def test_rare_overlap_is_called_distinctive(tmp_path):
    assert "DISTINCTIVE" in _overlap_finding(tmp_path, 1)


def test_common_overlap_is_called_boilerplate(tmp_path):
    finding = _overlap_finding(tmp_path, vq.COMMON_OCCURRENCES + 5)
    assert "boilerplate" in finding
    assert "DISTINCTIVE" not in finding


def test_middling_overlap_is_neither(tmp_path):
    finding = _overlap_finding(tmp_path, vq.RARE_OCCURRENCES + 2)
    assert "uncommon" in finding
    assert "DISTINCTIVE" not in finding and "boilerplate" not in finding


def test_findings_are_sorted_rarest_first(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    rare = "alpha bravo charlie delta echo foxtrot"
    common = "golf hotel india juliet kilo lima"
    (corpus / "doc-a.txt").write_text(rare + " zulu " + " yankee ".join([common] * 40))
    queries = [
        {"query_id": "q_common", "query": common, "line": 1},
        {"query_id": "q_rare", "query": rare, "line": 2},
    ]
    findings = vq.check_corpus_overlap(queries, corpus, ngram=6)
    assert "q_rare" in findings[0], "rarest finding must sort first"
    assert "q_common" in findings[1]
