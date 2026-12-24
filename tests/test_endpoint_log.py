"""Task 8 round 1: endpoint_log, the request log of spec §8 (tests 127 to 139).

Synthetic fixtures only: log directories under tmp_path, records built here, and fixture
ids (dq-1, doc-a) that name nothing in the corpus. Nothing under data/, runs/ or judging/
is read, and every key-shaped or path-shaped string is a fixture value. Every call into
endpoint_log is made inside a test body, never in a fixture, so a stub failure is a test
failure.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import endpoint_app as ea  # noqa: E402
import endpoint_guard as eg  # noqa: E402
import endpoint_log as el  # noqa: E402
import endpoint_ranking as er  # noqa: E402
import endpoint_startup as es  # noqa: E402

NOW = datetime(2026, 12, 11, 3, 0, 0, tzinfo=timezone.utc)
TS = "2026-12-11T03:00:00.000Z"
DEV_IDS = ("dq-1", "dq-2")
VERSIONS_FIELDS = {"ts": TS, "route": "/versions", "status": 200, "outcome": "ok",
                   "total_us": 10}
RANK_FIELDS = {
    "ts": TS, "route": "/rank", "status": 200, "outcome": "ok", "total_us": 40,
    "system": "bm25", "query_id_present": True, "query_id": "dq-1", "text_chars": 5,
    "text_sha256": "a" * 64, "free_text": False,
    "ids": {"5": {"n": 5, "sha256": "b" * 64}, "10": {"n": 10, "sha256": "c" * 64}},
    "stages": {"check_us": 1, "score_us": 20, "select_us": 2, "serialise_us": 3},
}


def _log_dir(tmp_path: Path) -> Path:
    path = tmp_path / "logs"
    path.mkdir(exist_ok=True)
    return path


def _open(tmp_path: Path, side: str = "host") -> el.RequestLog:
    log = el.open_log({el.LOG_DIR_ENV: str(_log_dir(tmp_path))}, side, now=NOW)
    log.bind_dev_ids(DEV_IDS)
    return log


def _lines(log: el.RequestLog) -> list[dict]:
    return [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("environ, side", [
    ({"BASE_IMAGE_DIGEST": "python:3.13.9-slim@sha256:" + "d" * 64}, "container"),
    ({}, "host"),
])
def test_127_side_is_container_only_when_base_image_digest_is_set(environ, side):
    assert el.side_of(environ) == side


@pytest.mark.parametrize("value, expected", [
    ("e" * 40, "e" * 40),
    ("e" * 7, None),
    ("E" * 40, None),
    (None, None),
])
def test_128_code_commit_is_kept_only_as_40_lowercase_hex(value, expected):
    environ = {} if value is None else {"CODE_COMMIT": value}
    assert el.code_commit_of(environ) == expected


@pytest.mark.parametrize("case", ["unset", "relative", "a_file", "read_only_directory",
                                  "file_exists"])
def test_129_open_log_refuses_under_a_fixed_label_naming_no_path(tmp_path, case):
    if case == "read_only_directory" and os.geteuid() == 0:
        pytest.skip("root can write to a read-only directory")
    environ: dict[str, str] = {}
    if case == "relative":
        environ[el.LOG_DIR_ENV] = "relative/logs"
    elif case == "a_file":
        not_a_directory = tmp_path / "not-a-directory"
        not_a_directory.write_text("", encoding="utf-8")
        environ[el.LOG_DIR_ENV] = str(not_a_directory)
    elif case == "read_only_directory":
        read_only = _log_dir(tmp_path)
        read_only.chmod(0o500)
        environ[el.LOG_DIR_ENV] = str(read_only)
    elif case == "file_exists":
        log_dir = _log_dir(tmp_path)
        (log_dir / f"{NOW:%Y%m%dT%H%M%SZ}-host.jsonl").write_text("", encoding="utf-8")
        environ[el.LOG_DIR_ENV] = str(log_dir)
    label = {"unset": el.LABEL_LOG_DIR_UNSET, "relative": el.LABEL_LOG_DIR_RELATIVE,
             "a_file": el.LABEL_LOG_DIR_NOT_WRITABLE,
             "read_only_directory": el.LABEL_LOG_DIR_NOT_WRITABLE,
             "file_exists": el.LABEL_LOG_FILE_EXISTS}[case]
    try:
        with pytest.raises(eg.Refusal) as exc:
            el.open_log(environ, "host", now=NOW)
    finally:
        if case == "read_only_directory":
            _log_dir(tmp_path).chmod(0o700)
    assert str(exc.value) == label
    assert str(tmp_path) not in str(exc.value)


def test_130_open_log_creates_one_empty_file_named_for_its_start_and_side(tmp_path):
    log = el.open_log({el.LOG_DIR_ENV: str(_log_dir(tmp_path))}, "container", now=NOW)
    assert log.path == tmp_path / "logs" / "20261211T030000Z-container.jsonl"
    assert log.path.is_file() and log.path.read_bytes() == b""
    assert sorted(p.name for p in (tmp_path / "logs").iterdir()) == [log.path.name]


def test_131_each_record_is_one_flushed_json_line_with_the_common_fields(tmp_path):
    log = _open(tmp_path)
    log.write(VERSIONS_FIELDS)
    (record,) = _lines(log)  # read while the file is still open: the line was flushed
    assert set(record) == set(el.COMMON_FIELDS)
    assert (record["schema"], record["seq"], record["side"], record["log_dropped"]) == (
        el.SCHEMA, 1, "host", 0)
    assert log.path.read_bytes().endswith(b"\n")


@pytest.mark.parametrize("case", ["unknown_field", "query_id_outside_dev", "non_hex_sha",
                                  "negative_int", "absolute_path_string", "key_shaped_string"])
def test_132_a_record_that_fails_its_check_is_not_written_and_is_counted(tmp_path, case):
    fields = json.loads(json.dumps(RANK_FIELDS))
    if case == "unknown_field":
        fields["note"] = "kilo"
    elif case == "query_id_outside_dev":
        fields["query_id"] = "dq-9"
    elif case == "non_hex_sha":
        fields["text_sha256"] = "A" * 64
    elif case == "negative_int":
        fields["total_us"] = -1
    elif case == "absolute_path_string":
        fields["outcome"] = "/Users/fixture-user/fixture.log"
    else:
        fields["outcome"] = "sk-ant-fixture-not-a-key"
    log = _open(tmp_path)
    log.write(fields)
    assert log.path.read_bytes() == b""
    assert log.dropped == 1


def test_133_log_dropped_and_seq_show_a_dropped_record_on_the_next_one(tmp_path):
    log = _open(tmp_path)
    log.write({**VERSIONS_FIELDS, "note": "kilo"})
    log.write(RANK_FIELDS)
    (record,) = _lines(log)
    assert (record["seq"], record["log_dropped"]) == (2, 1)
    assert set(record) == set(el.COMMON_FIELDS) | set(el.RANK_FIELDS)


def test_134_a_record_past_the_cap_is_dropped_and_counted(tmp_path, monkeypatch):
    log = _open(tmp_path)
    log.write(VERSIONS_FIELDS)
    one = log.path.stat().st_size
    monkeypatch.setattr(el, "CAP_BYTES", 2 * one + one // 2)
    for _ in range(4):
        log.write(VERSIONS_FIELDS)
    assert log.path.stat().st_size <= el.CAP_BYTES
    assert len(_lines(log)) == 2
    assert log.dropped == 3


def test_135_a_failed_write_is_counted_and_never_raises(tmp_path):
    log = _open(tmp_path)

    class Failing:
        def write(self, data):
            raise OSError("a failure that names /Users/fixture-user")

        def flush(self):
            pass

    log._fh = Failing()
    log.write(VERSIONS_FIELDS)
    assert log.dropped == 1


def test_136_concurrent_writes_give_whole_lines_and_unique_seq(tmp_path):
    log = _open(tmp_path)

    def writer():
        for _ in range(50):
            log.write(VERSIONS_FIELDS)

    threads = [threading.Thread(target=writer) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    records = _lines(log)
    assert len(records) == 400
    assert sorted(r["seq"] for r in records) == list(range(1, 401))
    assert log.dropped == 0


def test_137_ids_are_logged_as_the_section_6_hash_and_a_count(tmp_path):
    ids = {"5": ["doc-b", "doc-a"], "10": ["doc-b", "doc-a", "doc-c"]}

    def section_6(values):
        payload = json.dumps(values, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    got = el.ids_field(ids)
    assert got == {k: {"n": len(v), "sha256": section_6(v)} for k, v in ids.items()}
    assert got["10"]["sha256"] == es._canonical_sha256(ids["10"])


def test_138_outcome_is_ok_a_known_label_or_unlisted():
    assert el.outcome_of(None) == el.OUTCOME_OK
    for label in el.APP_LABELS + el.RANKING_LABELS:
        assert el.outcome_of(label) == label
    assert el.outcome_of(f"{er.LABEL_MISSING_DOC_VECTORS} 3") == er.LABEL_MISSING_DOC_VECTORS
    assert el.outcome_of("a label no module defines") == el.OUTCOME_UNLISTED
    assert el.APP_LABELS == (ea.LABEL_TEXT_MISMATCH, ea.LABEL_DENSE_NEEDS_ID,
                             ea.LABEL_INVALID_REQUEST, ea.LABEL_BODY_TOO_LARGE,
                             ea.LABEL_INTERNAL)


def test_139_stage_timer_gives_whole_microseconds_or_none():
    timer = el.StageTimer()
    with timer.stage("check_us"):
        pass
    with timer.stage("score_us"):
        sum(range(1000))
    got = timer.as_dict()
    assert list(got) == list(el.STAGES)
    for name in ("check_us", "score_us"):
        assert isinstance(got[name], int) and not isinstance(got[name], bool)
        assert got[name] >= 0
    assert got["select_us"] is None and got["serialise_us"] is None
