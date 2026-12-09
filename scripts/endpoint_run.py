#!/usr/bin/env python3
"""The compare program for the endpoint transcript (build step 8): endpoint spec §4 to §6.

Round 1 stub: names, labels, types and signatures only. Every function raises
NotImplementedError. The writers (transcript.md, manifest.json) and the CLI come in round 2.

run(), in order: the provider-key refusal; the run id; the two ports; the client guard;
GET /report and GET /versions on both sides; the code commit gate; the §5.2 selection,
in-process on the host from the host config, with the host startup report, which is
cross-checked against the host's first /report; POST /rank for the selected queries only, to
both sides; GET /report on both sides again, for the guard counts; then the rows, one score
report per system and k, the two negative controls, the verdict and the writer.

Exit codes: 0 pass; 1 fail, files written; 2 abort, nothing written, the writer never
called. An abort prints its fixed label to stderr. stdout carries progress counts only.
Neither ever carries a document id, query id, query text, path or score.

httpx is imported inside HttpFetch on its first request, after run() has installed the client
guard. endpoint_app, endpoint_startup and endpoint_ranking are imported inside
host_selection_inputs. Nothing here imports attribute.py or score_retrieval.py: the run-id
rule is attribute.check_run_id's, copied, and test 89 pins it.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import endpoint_compare as ec  # noqa: E402
import endpoint_guard as eg  # noqa: E402

EXIT_PASS, EXIT_FAIL, EXIT_ABORT = 0, 1, 2
KS = (5, 10)
SYSTEMS = ("bm25", "dense")
SIDES = ("host", "container")
CONTROL_K = 10
LOOPBACK = "127.0.0.1"
TIMEOUT_SECONDS = 60.0  # MF's ruling of 2026-12-09 (problem 3); revisit after step 9's first run
RUN_ID_MAX = 100  # attribute.RUN_ID_MAX, copied
REPORT_UNCHECKED = ("guard_blocked",)
GUARD_COUNT_NAMES = ("compare", "host", "container")

LABEL_RUN_ID = "abort: the run id is refused"
LABEL_PORTS = "abort: the host and container ports must be two different integers from 1 to 65535"
LABEL_SIDE_DOWN = "abort: a request did not complete (connection error or timeout)"
LABEL_REPORT = "abort: GET /report did not answer 200"
LABEL_REPORT_SHAPE = "abort: GET /report is not in the expected shape"
LABEL_VERSIONS = "abort: GET /versions did not answer 200"
LABEL_CODE_COMMIT_NULL = "abort: a side's code_commit is null"
LABEL_CODE_COMMIT_DIFFER = "abort: the two sides' code_commit values differ"
LABEL_SELECTION = "abort: the host selection could not run"
LABEL_NO_SELECTED = "abort: no dev query was selected"
FETCH_ERROR_MESSAGE = "the request did not complete"


class Abort(Exception):
    """An abort under a fixed label: exit 2, nothing written. The message is the label alone."""


class FetchError(Exception):
    """A connection error or timeout, raised with FETCH_ERROR_MESSAGE only: no host, port,
    path or body."""


# fetch(side, method, path, body) -> (status, json); json is None when the body is not JSON.
Fetch = Callable[[str, str, str, object], tuple]
Rankings = dict  # {query_id: {system: [(doc_id, score), ...]}}, full depth


@dataclass(frozen=True)
class RankRequest:
    """One POST /rank, sent to both sides: a selected dev query and a system."""

    query_id: str
    system: str
    body: dict


@dataclass(frozen=True)
class Row:
    """One (query, system, k): the comparison, or None with the sides that refused."""

    query_id: str
    system: str
    k: int
    result: ec.CompareResult | None
    refused: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunRecord:
    """What the writers receive: counts, labels, hashes, flags and dev query ids. Never a
    document id, query text, path or score list."""

    run_id: str
    selection: ec.Selection
    versions: dict
    version_diff: dict
    reports: dict
    report_differences: list
    label_matches: dict
    startup_differences: list  # in-process host startup report against the host's first /report
    rows: list
    score_reports: dict
    control_query: str
    controls: dict | None
    guard_counts: dict
    verdict: int


def check_run_id(run_id: str) -> str:
    """attribute.check_run_id's rule, copied: ASCII letters, digits, '.', '_' and '-' only,
    starting with an ASCII letter or digit, no '..', at most RUN_ID_MAX characters. Refuses
    with Abort(LABEL_RUN_ID), repeating nothing of the id."""
    raise NotImplementedError


def check_ports(ports: Mapping[str, int]) -> dict[str, int]:
    """Exactly the two SIDES, each a non-bool int from 1 to 65535, and different from each
    other. Abort(LABEL_PORTS) otherwise."""
    raise NotImplementedError


class HttpFetch:
    """The fetch run() uses in a real run: one httpx.Client with trust_env=False,
    follow_redirects=False and timeout=TIMEOUT_SECONDS, sending to
    http://127.0.0.1:<port><path> for each side. httpx is imported on the first call to
    client(). Every httpx.TransportError becomes FetchError(FETCH_ERROR_MESSAGE), from None.
    transport is for tests (httpx.MockTransport)."""

    def __init__(self, ports: Mapping[str, int], *, timeout: float = TIMEOUT_SECONDS,
                 transport=None) -> None:
        raise NotImplementedError

    def client(self):
        """The httpx.Client, created on first use."""
        raise NotImplementedError

    def __call__(self, side: str, method: str, path: str,
                 body: dict | None = None) -> tuple[int, object]:
        """(status, parsed JSON or None). A redirect comes back as its own status."""
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


def check_report_shape(body: object) -> dict:
    """A /report body that answered 200: a dict whose guard_blocked is a non-bool int of 0 or
    more. Abort(LABEL_REPORT_SHAPE) otherwise."""
    raise NotImplementedError


def report_differences(host: Mapping, container: Mapping) -> list[str]:
    """The top-level /report fields that differ between the sides or are on one side only,
    sorted. guard_blocked is not compared."""
    raise NotImplementedError


def label_matches(host: Mapping, container: Mapping) -> dict[str, bool]:
    """A match flag per artefact and record label, keyed "artefacts.<label>" and
    "records.<label>". A label on one side only is False."""
    raise NotImplementedError


def check_code_commit(host: object, container: object) -> str:
    """The code commit gate. Abort(LABEL_CODE_COMMIT_NULL) when either record is not a dict
    or its code_commit is null; Abort(LABEL_CODE_COMMIT_DIFFER) when the two differ. Returns
    the commit. Every other version difference is only reported, by
    endpoint_versions.compare_versions."""
    raise NotImplementedError


def host_selection_inputs(config_path: Path) -> tuple[dict[str, str], Rankings, dict]:
    """In-process on the host, from the host config: endpoint_startup.run_startup_checks,
    endpoint_startup.load_config, endpoint_app.load_served, then the full-depth BM25 and
    dense rankings of every dev query with a stored query vector. Returns those queries'
    texts, their rankings, and the served startup report (endpoint_app.Served.report, the
    /report body without guard_blocked)."""
    raise NotImplementedError


def build_requests(selection: ec.Selection, dev_texts: Mapping[str, str]) -> list[RankRequest]:
    """One request per selected query and system, in sorted query order then SYSTEMS order,
    each body {"system", "text", "query_id"}."""
    raise NotImplementedError


def parse_rank(status: int, body: object) -> dict | None:
    """A /rank answer as {"ids": {k: [...]}, "scores": {k: [...]}} with int k, or None for a
    refused row: a status other than 200, or a body that is not exactly {"ids", "scores"},
    each keyed "5" and "10" only, ids str, scores finite non-bool numbers, and the two
    lists of equal length at each k."""
    raise NotImplementedError


def choose_control(selected: Sequence[str]) -> str:
    """The negative controls' query: the first selected id in sorted order, run at CONTROL_K."""
    raise NotImplementedError


def compare_rows(requests: Sequence[RankRequest], answers: Mapping) -> list[Row]:
    """One Row per request and k. answers maps (query_id, system, side) to parse_rank's
    result; a None on either side makes a refused Row."""
    raise NotImplementedError


def score_reports(requests: Sequence[RankRequest], answers: Mapping) -> dict:
    """One ec.score_report per (system, k), over the host and container score pairs, by rank,
    of every selected query answered on both sides; None for a key with no pairs. Spec §5.1,
    annotation of 2026-12-08."""
    raise NotImplementedError


def controls_for(control_query: str, answers: Mapping) -> dict | None:
    """ec.run_controls(host BM25, container dense, k=CONTROL_K) for the control query, from
    the answers already received; None when either list was refused."""
    raise NotImplementedError


def verdict(rows: Sequence[Row], controls: dict | None, differences: Sequence[str],
            guard_counts: Mapping[str, int]) -> int:
    """EXIT_PASS only when there are rows and none is refused, ec.check_passes holds over the
    rows and the controls, no /report field differs (host against container at both
    fetches, and the in-process startup report against the host's first /report) and every
    guard count is 0; EXIT_FAIL otherwise. run() passes the union of report_differences and
    startup_differences as differences."""
    raise NotImplementedError


def run(run_id: str, *, ports: Mapping[str, int], fetch: Fetch,
        select: Callable[[], tuple[dict[str, str], Rankings, dict]],
        write: Callable[[RunRecord], None], root: Path = eg.REPO_ROOT,
        environ: Mapping[str, str] | None = None,
        install_guard: Callable[[Iterable[int]], None] = eg.install_client,
        blocked_count: Callable[[], int] = eg.blocked_count) -> int:
    """One compare run, in the order of the module docstring. Returns the exit code."""
    raise NotImplementedError
