#!/usr/bin/env python3
"""Structured request logging for the endpoint: `docs/endpoint-spec.md` §8 and its
annotations of 2026-12-11.

One JSON Lines record per request to POST /rank, GET /report and GET /versions, written to
a file in ENDPOINT_LOG_DIR that is opened once per process with mode "x". A record holds
labels, counts, hashes, timings and accepted dev query ids only: never query text, a
document id, a score, a path, a header, an exception message or an environment value
other than CODE_COMMIT and whether BASE_IMAGE_DIGEST is set.

STUB for task 8 round 1: the constants and RequestLog's and StageTimer's constructors are
real; every other body raises NotImplementedError until round 2. This module imports
nothing from fastapi, starlette or uvicorn, because endpoint_app imports it before the
guard is installed (test 46).
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import endpoint_guard as eg  # noqa: E402,F401  (eg.Refusal, from round 2)
import endpoint_ranking as er  # noqa: E402
import endpoint_startup as es  # noqa: E402,F401  (es._canonical_sha256, from round 2)

LOG_DIR_ENV = "ENDPOINT_LOG_DIR"
SCHEMA = 1
CAP_BYTES = 67_108_864  # 64 MiB (§8.7); read at each write, so a test may lower it

LABEL_LOG_DIR_UNSET = "refusing to start: ENDPOINT_LOG_DIR is not set"
LABEL_LOG_DIR_RELATIVE = "refusing to start: ENDPOINT_LOG_DIR is not an absolute path"
LABEL_LOG_DIR_NOT_WRITABLE = "refusing to start: the log directory is not writable"
LABEL_LOG_FILE_EXISTS = "refusing to start: the log file already exists"

ROUTES = ("/rank", "/report", "/versions")  # endpoint_app.ROUTES, copied (no import cycle)
SIDES = ("host", "container")
STATUSES = (200, 400, 422, 500)
SYSTEMS = ("bm25", "dense")
KS = ("5", "10")
COMMON_FIELDS = ("schema", "ts", "seq", "side", "code_commit", "route", "status", "outcome",
                 "total_us", "log_dropped")
RANK_FIELDS = ("system", "query_id_present", "query_id", "text_chars", "text_sha256",
               "free_text", "ids", "stages")
STAGES = ("check_us", "score_us", "select_us", "serialise_us")

OUTCOME_OK = "ok"
OUTCOME_UNLISTED = "unlisted"
# endpoint_app's /rank labels, copied because endpoint_app imports this module. Test 138
# pins each copy to endpoint_app's own constant.
APP_LABELS = (
    "query text does not match the stored text",
    "dense needs a dev query id",
    "request is not valid",
    "internal error",
)
RANKING_LABELS = (er.LABEL_MANIFEST, er.LABEL_NO_TERMS, er.LABEL_DEV_QUERIES,
                  er.LABEL_DUPLICATE_IDS, er.LABEL_UNKNOWN_QUERY, er.LABEL_DENSE_STORE,
                  er.LABEL_MISSING_DOC_VECTORS)
OUTCOMES = (OUTCOME_OK, *APP_LABELS, *RANKING_LABELS, OUTCOME_UNLISTED)


def _utcnow() -> datetime:
    """The clock open_log and the app's middleware read. Tests replace it."""
    return datetime.now(timezone.utc)


def side_of(environ: Mapping[str, str]) -> str:
    """"container" when BASE_IMAGE_DIGEST is set and non-empty, otherwise "host" (§8.3)."""
    raise NotImplementedError


def code_commit_of(environ: Mapping[str, str]) -> str | None:
    """CODE_COMMIT when it is 40 lowercase hex characters, otherwise None (§8.3)."""
    raise NotImplementedError


def outcome_of(error: str | None) -> str:
    """OUTCOME_OK for no error; otherwise the longest label in OUTCOMES that the error
    starts with, so a count after a label is not stored; otherwise OUTCOME_UNLISTED
    (§8.3 annotation of 2026-12-11)."""
    raise NotImplementedError


def ids_field(ids_by_k: Mapping[str, list[str]]) -> dict:
    """For each k in KS, {"n": the list's length, "sha256": the §6 hash of the ordered ids},
    the encoding of es._canonical_sha256 (§8.3)."""
    raise NotImplementedError


def check_record(record: Mapping, dev_ids: Iterable[str]) -> bool:
    """§8.4: True only when the record holds exactly COMMON_FIELDS, plus RANK_FIELDS for a
    /rank record whose status is not 422, and every value matches its field:

    schema SCHEMA; ts "YYYY-MM-DDTHH:MM:SS.mmmZ"; seq an integer from 1; side in SIDES;
    code_commit None or 40 lowercase hex; route in ROUTES; status in STATUSES; outcome in
    OUTCOMES; total_us and log_dropped non-negative integers; system in SYSTEMS;
    query_id_present and free_text booleans; query_id None or in dev_ids; text_chars None or
    a non-negative integer; text_sha256 None or 64 lowercase hex; ids None or exactly KS,
    each {"n": a non-negative integer, "sha256": 64 lowercase hex}; stages exactly STAGES,
    each None or a non-negative integer. A bool is never an integer here."""
    raise NotImplementedError


class StageTimer:
    """§8.5's optional timer for endpoint_app.rank: whole microseconds per stage from
    time.perf_counter_ns, and None for a stage the request did not reach."""

    def __init__(self) -> None:
        self._us: dict[str, int | None] = dict.fromkeys(STAGES)

    def stage(self, name: str):
        """A context manager timing its block as name, one of STAGES."""
        raise NotImplementedError

    def as_dict(self) -> dict[str, int | None]:
        """Every name in STAGES, with its microseconds or None."""
        raise NotImplementedError


class RequestLog:
    """One process's log file (§8.6, §8.7). write adds schema, seq, side, code_commit and
    log_dropped to the fields it is given, checks the record with check_record against the
    bound dev ids, and appends it as one flushed JSON line under a lock. A failed check, a
    record that would take the file past CAP_BYTES, or a failed write drops the record and
    counts it in dropped; write never raises. seq counts every attempt, so a dropped record
    leaves a gap."""

    def __init__(self, path: Path, fh, side: str, code_commit: str | None) -> None:
        self.path = Path(path)
        self._fh = fh
        self.side = side
        self.code_commit = code_commit
        self.dev_ids: frozenset[str] = frozenset()
        self.seq = 0
        self.dropped = 0
        self._lock = threading.Lock()

    def bind_dev_ids(self, dev_ids: Iterable[str]) -> None:
        """Set the dev query ids a record's query_id is checked against."""
        raise NotImplementedError

    def write(self, fields: Mapping) -> None:
        """Complete, check and append one record, as the class docstring says."""
        raise NotImplementedError


def open_log(environ: Mapping[str, str], side: str, now: datetime | None = None) -> RequestLog:
    """§8.6: refuse under a fixed label naming no path when LOG_DIR_ENV is unset, is not
    absolute, does not name a writable directory, or names a directory that already holds
    the file; otherwise open f"{now:%Y%m%dT%H%M%SZ}-{side}.jsonl" there with mode "x". now
    defaults to _utcnow(). Refusals raise eg.Refusal from None."""
    raise NotImplementedError
