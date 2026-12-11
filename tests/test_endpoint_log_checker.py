"""Task 8 round 1: check_endpoint_log, the sample checker of spec §8.9 (tests 140 to 143).

Synthetic fixtures only: a four-record log and a dev suite written under tmp_path, with
fixture ids (dq-1, dq-2) that name nothing in the corpus. Nothing under data/, runs/,
judging/ or docs/endpoint/ is read, and every key-shaped or path-shaped string is a
fixture value. The checker is called in-process through main().
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import check_endpoint_log as ck  # noqa: E402
import endpoint_ranking as er  # noqa: E402

COMMIT = "f" * 40


def _common(seq: int, route: str, status: int, outcome: str) -> dict:
    return {"schema": 1, "ts": f"2026-12-11T03:00:0{seq}.000Z", "seq": seq,
            "side": "container", "code_commit": COMMIT, "route": route, "status": status,
            "outcome": outcome, "total_us": 100 * seq, "log_dropped": 0}


def _served(seq: int, system: str) -> dict:
    return {**_common(seq, "/rank", 200, "ok"), "system": system, "query_id_present": True,
            "query_id": "dq-1", "text_chars": 5, "text_sha256": "a" * 64, "free_text": False,
            "ids": {"5": {"n": 5, "sha256": "b" * 64}, "10": {"n": 10, "sha256": "c" * 64}},
            "stages": {"check_us": 1, "score_us": 50, "select_us": 2, "serialise_us": 3}}


def _records() -> list[dict]:
    refused = {**_common(3, "/rank", 400, er.LABEL_UNKNOWN_QUERY), "system": "bm25",
               "query_id_present": True, "query_id": None, "text_chars": None,
               "text_sha256": None, "free_text": False, "ids": None,
               "stages": {"check_us": 1, "score_us": None, "select_us": None,
                          "serialise_us": None}}
    return [_served(1, "bm25"), _served(2, "dense"), refused,
            _common(4, "/versions", 200, "ok")]


def _write(tmp_path: Path, records: list[dict]) -> tuple[Path, Path]:
    log = tmp_path / "request-log.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    suite = tmp_path / "dev.json"
    suite.write_text(json.dumps({"query_ids": ["dq-1", "dq-2"]}), encoding="utf-8")
    return log, suite


def _run(log: Path, suite: Path) -> int:
    return ck.main(["--log", str(log), "--dev-suite", str(suite)])


def test_140_the_four_request_sample_passes_and_prints_counts_only(tmp_path, capsys):
    log, suite = _write(tmp_path, _records())
    assert _run(log, suite) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "records 4"
    assert out.splitlines()[-1] == "result pass"


@pytest.mark.parametrize("case", ["extra_record", "missing_record", "wrong_status",
                                  "unknown_field", "query_id_outside_suite", "absolute_path",
                                  "key_marker", "non_hex_sha"])
def test_141_a_sample_that_breaks_a_rule_fails(tmp_path, capsys, case):
    records = _records()
    if case == "extra_record":
        records.append(_common(5, "/versions", 200, "ok"))
    elif case == "missing_record":
        records.pop()
    elif case == "wrong_status":
        records[3] = _common(4, "/versions", 500, "internal error")
    elif case == "unknown_field":
        records[3]["note"] = "kilo"
    elif case == "query_id_outside_suite":
        records[0]["query_id"] = records[1]["query_id"] = "dq-7"
    elif case == "absolute_path":
        records[3]["outcome"] = "/Users/fixture-user/fixture.log"
    elif case == "key_marker":
        records[3]["outcome"] = "sk-ant-fixture-not-a-key"
    else:
        records[0]["text_sha256"] = records[1]["text_sha256"] = "z" * 64
    log, suite = _write(tmp_path, records)
    assert _run(log, suite) == 1
    assert capsys.readouterr().out.splitlines()[-1] == "result fail"


@pytest.mark.parametrize("case", ["missing", "not_json_lines"])
def test_142_a_log_that_cannot_be_read_aborts(tmp_path, case):
    log, suite = _write(tmp_path, _records())
    if case == "missing":
        log.unlink()
    else:
        log.write_text("{kilo\n", encoding="utf-8")
    assert _run(log, suite) == 2


def test_143_the_output_names_no_query_id_no_path_and_no_value(tmp_path, capsys):
    records = _records()
    records[3]["outcome"] = "sk-ant-fixture-not-a-key"
    log, suite = _write(tmp_path, records)
    assert _run(log, suite) == 1
    out = capsys.readouterr().out
    assert "dq-" not in out and str(tmp_path) not in out and "fixture-not-a-key" not in out
