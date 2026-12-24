#!/usr/bin/env python3
"""Structured request logging for the endpoint: `docs/endpoint-spec.md` §8 and its
annotations of 2026-12-11.

One JSON Lines record per request to POST /rank, GET /report and GET /versions, written to
a file in ENDPOINT_LOG_DIR that is opened once per process with mode "x". A record holds
labels, counts, hashes, timings and accepted dev query ids only: never query text, a
document id, a score, a path, a header, an exception message or an environment value
other than CODE_COMMIT and whether BASE_IMAGE_DIGEST is set.

LogMiddleware is a plain ASGI wrapper. This module imports nothing from fastapi, starlette
or uvicorn, because endpoint_app imports it before the guard is installed (test 46).
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import endpoint_guard as eg  # noqa: E402
import endpoint_ranking as er  # noqa: E402
import endpoint_startup as es  # noqa: E402

LOG_DIR_ENV = "ENDPOINT_LOG_DIR"
SCHEMA = 1
CAP_BYTES = 67_108_864  # 64 MiB (§8.7); read at each write, so a test may lower it

LABEL_LOG_DIR_UNSET = "refusing to start: ENDPOINT_LOG_DIR is not set"
LABEL_LOG_DIR_RELATIVE = "refusing to start: ENDPOINT_LOG_DIR is not an absolute path"
LABEL_LOG_DIR_NOT_WRITABLE = "refusing to start: the log directory is not writable"
LABEL_LOG_FILE_EXISTS = "refusing to start: the log file already exists"

ROUTES = ("/rank", "/report", "/versions")  # endpoint_app.ROUTES, copied (no import cycle)
SIDES = ("host", "container")
STATUSES = (200, 400, 413, 422, 500)
NOT_VALIDATED = (413, 422)  # a /rank record with one of these has COMMON_FIELDS only (§8.3)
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
    "request body is too large",
    "internal error",
)
RANKING_LABELS = (er.LABEL_MANIFEST, er.LABEL_NO_TERMS, er.LABEL_DEV_QUERIES,
                  er.LABEL_DUPLICATE_IDS, er.LABEL_UNKNOWN_QUERY, er.LABEL_DENSE_STORE,
                  er.LABEL_MISSING_DOC_VECTORS)
OUTCOMES = (OUTCOME_OK, *APP_LABELS, *RANKING_LABELS, OUTCOME_UNLISTED)

# The per-request dict LogMiddleware puts in the ASGI scope; the routes fill it (gap 1a).
SCOPE_KEY = "endpoint_log.fields"
LOGGED = frozenset({("POST", "/rank"), ("GET", "/report"), ("GET", "/versions")})

_TS = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")


def _utcnow() -> datetime:
    """The clock open_log and the app's middleware read. Tests replace it."""
    return datetime.now(timezone.utc)


def side_of(environ: Mapping[str, str]) -> str:
    """"container" when BASE_IMAGE_DIGEST is set and non-empty, otherwise "host" (§8.3)."""
    return "container" if environ.get("BASE_IMAGE_DIGEST") else "host"


def code_commit_of(environ: Mapping[str, str]) -> str | None:
    """CODE_COMMIT when it is 40 lowercase hex characters, otherwise None (§8.3)."""
    value = environ.get("CODE_COMMIT")
    return value if isinstance(value, str) and _HEX40.fullmatch(value) else None


def outcome_of(error: str | None) -> str:
    """OUTCOME_OK for no error; otherwise the longest label in OUTCOMES that the error
    starts with, so a count after a label is not stored; otherwise OUTCOME_UNLISTED
    (§8.3 annotation of 2026-12-11)."""
    if error is None:
        return OUTCOME_OK
    matches = [label for label in APP_LABELS + RANKING_LABELS if error.startswith(label)]
    return max(matches, key=len) if matches else OUTCOME_UNLISTED


def ids_field(ids_by_k: Mapping[str, list[str]]) -> dict:
    """For each k in KS, {"n": the list's length, "sha256": the §6 hash of the ordered ids},
    the encoding of es._canonical_sha256 (§8.3)."""
    return {k: {"n": len(ids_by_k[k]), "sha256": es._canonical_sha256(list(ids_by_k[k]))}
            for k in KS}


def _count(value) -> bool:
    return type(value) is int and value >= 0


def _hex64(value) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _one_of(value, allowed: tuple) -> bool:
    return isinstance(value, (str, int)) and not isinstance(value, bool) and value in allowed


def _ids_ok(value) -> bool:
    if value is None:
        return True
    if not isinstance(value, dict) or set(value) != set(KS):
        return False
    return all(isinstance(v, dict) and set(v) == {"n", "sha256"} and _count(v["n"])
               and _hex64(v["sha256"]) for v in value.values())


def _stages_ok(value) -> bool:
    return (isinstance(value, dict) and set(value) == set(STAGES)
            and all(v is None or _count(v) for v in value.values()))


def check_record(record: Mapping, dev_ids: Iterable[str]) -> bool:
    """§8.4: True only when the record holds exactly COMMON_FIELDS, plus RANK_FIELDS for a
    /rank record whose status is not in NOT_VALIDATED, and every value matches its field:

    schema SCHEMA; ts "YYYY-MM-DDTHH:MM:SS.mmmZ"; seq an integer from 1; side in SIDES;
    code_commit None or 40 lowercase hex; route in ROUTES; status in STATUSES; outcome in
    OUTCOMES; total_us and log_dropped non-negative integers; system in SYSTEMS;
    query_id_present and free_text booleans; query_id None or in dev_ids; text_chars None or
    a non-negative integer; text_sha256 None or 64 lowercase hex; ids None or exactly KS,
    each {"n": a non-negative integer, "sha256": 64 lowercase hex}; stages exactly STAGES,
    each None or a non-negative integer. A bool is never an integer here."""
    if not isinstance(record, Mapping):
        return False
    r = record
    is_rank = r.get("route") == "/rank" and r.get("status") not in NOT_VALIDATED
    if set(r) != set(COMMON_FIELDS) | (set(RANK_FIELDS) if is_rank else set()):
        return False
    common = (
        type(r["schema"]) is int and r["schema"] == SCHEMA
        and isinstance(r["ts"], str) and _TS.fullmatch(r["ts"]) is not None
        and _count(r["seq"]) and r["seq"] >= 1
        and _one_of(r["side"], SIDES)
        and (r["code_commit"] is None
             or (isinstance(r["code_commit"], str) and _HEX40.fullmatch(r["code_commit"])))
        and _one_of(r["route"], ROUTES)
        and type(r["status"]) is int and r["status"] in STATUSES
        and _one_of(r["outcome"], OUTCOMES)
        and _count(r["total_us"]) and _count(r["log_dropped"])
    )
    if not common:
        return False
    if not is_rank:
        return True
    dev = frozenset(dev_ids)
    return bool(
        _one_of(r["system"], SYSTEMS)
        and type(r["query_id_present"]) is bool and type(r["free_text"]) is bool
        and (r["query_id"] is None or (isinstance(r["query_id"], str) and r["query_id"] in dev))
        and (r["text_chars"] is None or _count(r["text_chars"]))
        and (r["text_sha256"] is None or _hex64(r["text_sha256"]))
        and _ids_ok(r["ids"])
        and _stages_ok(r["stages"])
    )


class StageTimer:
    """§8.5's optional timer for endpoint_app.rank: whole microseconds per stage from
    time.perf_counter_ns, and None for a stage the request did not reach."""

    def __init__(self) -> None:
        self._us: dict[str, int | None] = dict.fromkeys(STAGES)

    @contextmanager
    def stage(self, name: str):
        """A context manager timing its block as name, one of STAGES. The time is kept
        when the block raises, so a refused request still records the stage it reached."""
        if name not in STAGES:
            raise ValueError("unknown stage")
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            self._us[name] = (time.perf_counter_ns() - start) // 1000

    def as_dict(self) -> dict[str, int | None]:
        """Every name in STAGES, with its microseconds or None."""
        return dict(self._us)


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
        self._size = 0
        self._lock = threading.Lock()

    def bind_dev_ids(self, dev_ids: Iterable[str]) -> None:
        """Set the dev query ids a record's query_id is checked against."""
        self.dev_ids = frozenset(dev_ids)

    def write(self, fields: Mapping) -> None:
        """Complete, check and append one record, as the class docstring says."""
        with self._lock:
            self.seq += 1
            record = {name: fields.get(name) for name in COMMON_FIELDS}
            record.update(schema=SCHEMA, seq=self.seq, side=self.side,
                          code_commit=self.code_commit, log_dropped=self.dropped)
            rest = {k: v for k, v in fields.items() if k not in COMMON_FIELDS}
            for name in RANK_FIELDS:
                if name in rest:
                    record[name] = rest.pop(name)
            record.update(rest)  # anything else is unknown, and fails the check
            if not check_record(record, self.dev_ids):
                self.dropped += 1
                return
            line = (json.dumps(record, separators=(",", ":"), ensure_ascii=False)
                    + "\n").encode("utf-8")
            if self._size + len(line) > CAP_BYTES:
                self.dropped += 1
                return
            try:
                self._fh.write(line)
                self._fh.flush()
            except (OSError, ValueError):
                self.dropped += 1
                return
            self._size += len(line)

    def close(self) -> None:
        """Close the file; later writes fail and are counted."""
        with self._lock:
            try:
                self._fh.close()
            except OSError:
                pass


def open_log(environ: Mapping[str, str], side: str, now: datetime | None = None) -> RequestLog:
    """§8.6: refuse under a fixed label naming no path when LOG_DIR_ENV is unset, is not
    absolute, does not name a writable directory, or names a directory that already holds
    the file; otherwise open f"{now:%Y%m%dT%H%M%SZ}-{side}.jsonl" there with mode "x". now
    defaults to _utcnow(). Refusals raise eg.Refusal from None."""
    value = environ.get(LOG_DIR_ENV, "")
    if not value:
        raise eg.Refusal(LABEL_LOG_DIR_UNSET) from None
    directory = Path(value)
    if not directory.is_absolute():
        raise eg.Refusal(LABEL_LOG_DIR_RELATIVE) from None
    if not directory.is_dir() or not os.access(directory, os.W_OK | os.X_OK):
        raise eg.Refusal(LABEL_LOG_DIR_NOT_WRITABLE) from None
    stamp = (now if now is not None else _utcnow()).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"{stamp}-{side}.jsonl"
    try:
        fh = open(path, "xb")
    except FileExistsError:
        raise eg.Refusal(LABEL_LOG_FILE_EXISTS) from None
    except OSError:
        raise eg.Refusal(LABEL_LOG_DIR_NOT_WRITABLE) from None
    return RequestLog(path, fh, side, code_commit_of(environ))


class LogMiddleware:
    """§8.2 and §8.5: wraps the FastAPI app when a log is given (gap 2a). For POST /rank,
    GET /report and GET /versions only, it puts a dict under SCOPE_KEY in the scope for the
    routes to fill, and writes exactly one record when the response starts, with the route,
    the status, the outcome the route handed over and total_us from arrival to that start.
    Any other path or method passes through unlogged (§8.11). It catches nothing: an
    exception raised after the response started propagates unchanged, with no second
    record."""

    def __init__(self, app, log: RequestLog) -> None:
        self.app = app
        self.log = log

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or (scope.get("method"), scope.get("path")) not in LOGGED:
            await self.app(scope, receive, send)
            return
        arrived = _utcnow()
        start = time.perf_counter_ns()
        fields: dict = {}
        scope[SCOPE_KEY] = fields
        route = scope["path"]

        async def logging_send(message):
            if message.get("type") == "http.response.start":
                self._write(route, message.get("status"), arrived, start, fields)
            await send(message)

        await self.app(scope, receive, logging_send)

    def _write(self, route: str, status, arrived: datetime, start: int, fields: dict) -> None:
        total_us = (time.perf_counter_ns() - start) // 1000
        ts = f"{arrived:%Y-%m-%dT%H:%M:%S}.{arrived.microsecond // 1000:03d}Z"
        outcome = fields.get("outcome", OUTCOME_OK if status == 200 else OUTCOME_UNLISTED)
        record = {"ts": ts, "route": route, "status": status, "outcome": outcome,
                  "total_us": total_us}
        if route == "/rank" and status not in NOT_VALIDATED:
            record.update({name: fields.get(name) for name in RANK_FIELDS})
        self.log.write(record)
