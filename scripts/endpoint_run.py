#!/usr/bin/env python3
"""The compare program for the endpoint transcript (build step 8): endpoint spec §4 to §6.

Round 1: every step of a run except the writers (transcript.md, manifest.json) and the CLI,
which come in round 2.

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

import json
import math
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import endpoint_compare as ec  # noqa: E402
import endpoint_guard as eg  # noqa: E402
import endpoint_versions as ev  # noqa: E402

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
LABEL_INTERNAL = "abort: the compare program failed"  # ruling 3c
_COMMIT = re.compile(r"[0-9a-f]{40}")  # endpoint_versions._COMMIT's pattern, copied (ruling 1a)
EXIT_PARTIAL = 3  # ruling 4b: files may be partly written; nothing is ever removed
CONFIG_ENV = "ENDPOINT_CONFIG"
TRANSCRIPT_NAME = "transcript.md"
MANIFEST_NAME = "manifest.json"
REPORT_FIELD_NAMES = ("artefacts", "records", "corpus", "rows")
# Copied from endpoint_startup, never imported at module level; test 110a pins them.
KNOWN_ARTEFACT_LABELS = frozenset({
    "dev_queries", "document_matrix", "dev_query_vectors", "window_store_manifest",
    "window_vectors", "window_texts", "document_bound_digest", "query_bound_digest"})
KNOWN_RECORD_LABELS = frozenset({
    "dev_queries_step_record", "compare_manifest_record", "compare_queries_record",
    "window_build_record", "stage1_embedding_manifest", "dense_selections_record",
    "corpus_manifest", "dev_suite", "stage2_manifest"})

LABEL_RUN_EXISTS = "abort: the run directory already exists"
LABEL_NOT_DEV = "abort: a query id to be printed is not in the dev suite"
LABEL_DEV_SUITE = "abort: the dev suite could not be read"
LABEL_WHITELIST = "abort: a transcript or manifest value is outside the whitelist"
LABEL_WRITE_PARTIAL = "write failed after the run directory was made; nothing was removed"
LABEL_RUN_DIR = "abort: the run directory could not be made"  # ruling 1a
LABEL_ARGS = "abort: the arguments are not valid"  # ruling 2b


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


def _json_form(value):
    """value as it would arrive over HTTP: tuples become lists, keys become strings."""
    return json.loads(json.dumps(value))


def _is_port(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and 1 <= value <= 65535


def _finite_number(value) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value))


def check_run_id(run_id: str) -> str:
    """attribute.check_run_id's rule, copied: ASCII letters, digits, '.', '_' and '-' only,
    starting with an ASCII letter or digit, no '..', at most RUN_ID_MAX characters. Refuses
    with Abort(LABEL_RUN_ID), repeating nothing of the id."""
    if (not isinstance(run_id, str) or not run_id or len(run_id) > RUN_ID_MAX
            or not (run_id[0].isascii() and run_id[0].isalnum())
            or any(not (c.isascii() and (c.isalnum() or c in "._-")) for c in run_id)
            or ".." in run_id):
        raise Abort(LABEL_RUN_ID)
    return run_id


def check_ports(ports: Mapping[str, int]) -> dict[str, int]:
    """Exactly the two SIDES, each a non-bool int from 1 to 65535, and different from each
    other. Abort(LABEL_PORTS) otherwise."""
    if not isinstance(ports, Mapping) or set(ports) != set(SIDES):
        raise Abort(LABEL_PORTS)
    checked = {side: ports[side] for side in SIDES}
    if not all(_is_port(p) for p in checked.values()) or checked["host"] == checked["container"]:
        raise Abort(LABEL_PORTS)
    return checked


class HttpFetch:
    """The fetch run() uses in a real run: one httpx.Client with trust_env=False,
    follow_redirects=False and timeout=TIMEOUT_SECONDS, sending to
    http://127.0.0.1:<port><path> for each side. httpx is imported on the first call to
    client(). Every httpx.TransportError becomes FetchError(FETCH_ERROR_MESSAGE), from None.
    transport is for tests (httpx.MockTransport)."""

    def __init__(self, ports: Mapping[str, int], *, timeout: float = TIMEOUT_SECONDS,
                 transport=None) -> None:
        self._ports = check_ports(ports)
        self._timeout = timeout
        self._transport = transport
        self._client = None
        self._httpx = None

    def client(self):
        """The httpx.Client, created on first use."""
        if self._client is None:
            import httpx  # after run() has installed the client guard

            self._httpx = httpx
            self._client = httpx.Client(trust_env=False, follow_redirects=False,
                                        timeout=self._timeout, transport=self._transport)
        return self._client

    def __call__(self, side: str, method: str, path: str,
                 body: dict | None = None) -> tuple[int, object]:
        """(status, parsed JSON or None). A redirect comes back as its own status."""
        client = self.client()
        url = f"http://{LOOPBACK}:{self._ports[side]}{path}"
        try:
            response = client.request(method, url, json=body)
        except self._httpx.TransportError:
            raise FetchError(FETCH_ERROR_MESSAGE) from None
        try:
            parsed = response.json()
        except ValueError:
            parsed = None
        return response.status_code, parsed

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


def check_report_shape(body: object) -> dict:
    """A /report body that answered 200: a dict whose guard_blocked is a non-bool int of 0 or
    more. Abort(LABEL_REPORT_SHAPE) otherwise."""
    if not isinstance(body, dict):
        raise Abort(LABEL_REPORT_SHAPE)
    blocked = body.get("guard_blocked")
    if isinstance(blocked, bool) or not isinstance(blocked, int) or blocked < 0:
        raise Abort(LABEL_REPORT_SHAPE)
    return body


def report_differences(host: Mapping, container: Mapping) -> list[str]:
    """The top-level /report fields that differ between the sides or are on one side only,
    sorted. guard_blocked is not compared."""
    h, c = _json_form(dict(host)), _json_form(dict(container))
    names = (set(h) | set(c)) - set(REPORT_UNCHECKED)
    return sorted(n for n in names if n not in h or n not in c or h[n] != c[n])


def label_matches(host: Mapping, container: Mapping) -> dict[str, bool]:
    """A match flag per artefact and record label, keyed "artefacts.<label>" and
    "records.<label>". A label on one side only is False."""
    flags = {}
    for field in ("artefacts", "records"):
        h = host.get(field) if isinstance(host.get(field), Mapping) else {}
        c = container.get(field) if isinstance(container.get(field), Mapping) else {}
        for label in set(h) | set(c):
            flags[f"{field}.{label}"] = label in h and label in c and h[label] == c[label]
    return dict(sorted(flags.items()))


def check_code_commit(host: object, container: object) -> str:
    """The code commit gate. Abort(LABEL_CODE_COMMIT_NULL) when either record is not a dict
    or its code_commit is null; Abort(LABEL_CODE_COMMIT_DIFFER) when the two differ. Returns
    the commit. Every other version difference is only reported, by
    endpoint_versions.compare_versions."""
    commits = []
    for record in (host, container):
        value = record.get("code_commit") if isinstance(record, dict) else None
        commits.append(value if isinstance(value, str) and _COMMIT.fullmatch(value) else None)
    if None in commits:
        raise Abort(LABEL_CODE_COMMIT_NULL)
    if commits[0] != commits[1]:
        raise Abort(LABEL_CODE_COMMIT_DIFFER)
    return commits[0]


def host_selection_inputs(config_path: Path) -> tuple[dict[str, str], Rankings, dict]:
    """In-process on the host, from the host config: endpoint_startup.run_startup_checks,
    endpoint_startup.load_config, endpoint_app.load_served, then the full-depth BM25 and
    dense rankings of every dev query with a stored query vector. Returns those queries'
    texts, their rankings, and the served startup report (endpoint_app.Served.report, the
    /report body without guard_blocked)."""
    import endpoint_app as ea
    import endpoint_ranking as er
    import endpoint_startup as es

    startup = es.run_startup_checks(config_path)
    config = es.load_config(config_path)
    served = ea.load_served(config, startup)
    query_ids = list(served.adapter.query_ids)
    texts = {qid: served.dev_texts[qid] for qid in query_ids}
    rankings = {qid: {"bm25": er.bm25_ranking(texts[qid], served.doc_ids),
                      "dense": er.dense_ranking(served.adapter, qid, served.doc_ids)}
                for qid in query_ids}
    return texts, rankings, served.report


def build_requests(selection: ec.Selection, dev_texts: Mapping[str, str]) -> list[RankRequest]:
    """One request per selected query and system, in sorted query order then SYSTEMS order,
    each body {"system", "text", "query_id"}."""
    return [RankRequest(qid, system, {"system": system, "text": dev_texts[qid], "query_id": qid})
            for qid in sorted(selection.selected) for system in SYSTEMS]


def parse_rank(status: int, body: object) -> dict | None:
    """A /rank answer as {"ids": {k: [...]}, "scores": {k: [...]}} with int k, or None for a
    refused row: a status other than 200, or a body that is not exactly {"ids", "scores"},
    each keyed "5" and "10" only, ids str, scores finite non-bool numbers, and the two
    lists of equal length at each k."""
    keys = {str(k) for k in KS}
    if status != 200 or not isinstance(body, dict) or set(body) != {"ids", "scores"}:
        return None
    ids, scores = body["ids"], body["scores"]
    if not (isinstance(ids, dict) and isinstance(scores, dict)
            and set(ids) == keys and set(scores) == keys):
        return None
    parsed: dict = {"ids": {}, "scores": {}}
    for k in KS:
        id_list, score_list = ids[str(k)], scores[str(k)]
        if (not isinstance(id_list, list) or not isinstance(score_list, list)
                or len(id_list) != len(score_list)
                or not all(isinstance(d, str) for d in id_list)
                or not all(_finite_number(s) for s in score_list)):
            return None
        parsed["ids"][k] = list(id_list)
        parsed["scores"][k] = [float(s) for s in score_list]
    return parsed


def choose_control(selected: Sequence[str]) -> str:
    """The negative controls' query: the first selected id in sorted order, run at CONTROL_K."""
    return sorted(selected)[0]


def compare_rows(requests: Sequence[RankRequest], answers: Mapping) -> list[Row]:
    """One Row per request and k. answers maps (query_id, system, side) to parse_rank's
    result; a None on either side makes a refused Row."""
    rows = []
    for request in requests:
        sides = {side: answers[(request.query_id, request.system, side)] for side in SIDES}
        refused = tuple(side for side in SIDES if sides[side] is None)
        for k in KS:
            result = None if refused else ec.compare_lists(
                sides["host"]["ids"][k], sides["container"]["ids"][k], k=k)
            rows.append(Row(request.query_id, request.system, k, result, refused))
    return rows


def score_reports(requests: Sequence[RankRequest], answers: Mapping) -> dict:
    """One ec.score_report per (system, k), over the host and container score pairs, by rank,
    of every selected query answered on both sides; None for a key with no pairs. Spec §5.1,
    annotation of 2026-12-08."""
    pairs: dict = {(system, k): [] for system in SYSTEMS for k in KS}
    for request in requests:
        host = answers[(request.query_id, request.system, "host")]
        container = answers[(request.query_id, request.system, "container")]
        if host is None or container is None:
            continue
        for k in KS:
            pairs[(request.system, k)].extend(zip(host["scores"][k], container["scores"][k]))
    return {key: ec.score_report(p, system=key[0]) if p else None for key, p in pairs.items()}


def controls_for(control_query: str, answers: Mapping) -> dict | None:
    """ec.run_controls(host BM25, container dense, k=CONTROL_K) for the control query, from
    the answers already received; None when either list was refused."""
    host = answers.get((control_query, "bm25", "host"))
    container = answers.get((control_query, "dense", "container"))
    if host is None or container is None:
        return None
    host_ids, container_ids = host["ids"][CONTROL_K], container["ids"][CONTROL_K]
    if len(host_ids) != CONTROL_K or len(container_ids) != CONTROL_K:  # ruling 5a
        return None
    return ec.run_controls(host_ids, container_ids, k=CONTROL_K)


def verdict(rows: Sequence[Row], controls: dict | None, differences: Sequence[str],
            guard_counts: Mapping[str, int]) -> int:
    """EXIT_PASS only when there are rows and none is refused, ec.check_passes holds over the
    rows and the controls, no /report field differs (host against container at both
    fetches, and the in-process startup report against the host's first /report) and every
    guard count is 0; EXIT_FAIL otherwise. run() passes the union of report_differences and
    startup_differences as differences."""
    if not rows or controls is None or any(r.result is None for r in rows):
        return EXIT_FAIL
    if differences or any(guard_counts.get(name, 1) != 0 for name in GUARD_COUNT_NAMES):
        return EXIT_FAIL
    return EXIT_PASS if ec.check_passes([r.result for r in rows], controls) else EXIT_FAIL


def _call(fetch: Fetch, side: str, method: str, path: str, body: dict | None = None):
    try:
        return fetch(side, method, path, body)
    except FetchError:
        raise Abort(LABEL_SIDE_DOWN) from None


def _get_report(fetch: Fetch, side: str) -> dict:
    status, body = _call(fetch, side, "GET", "/report")
    if status != 200:
        raise Abort(LABEL_REPORT)
    return check_report_shape(body)


def _get_versions(fetch: Fetch, side: str) -> object:
    status, body = _call(fetch, side, "GET", "/versions")
    if status != 200:
        raise Abort(LABEL_VERSIONS)
    return body


def _compare_run(run_id: str, fetch: Fetch, select, blocked_count) -> RunRecord:
    """Everything after the guard, in the module docstring's order. Raises Abort."""
    first = {side: _get_report(fetch, side) for side in SIDES}
    versions = {side: _get_versions(fetch, side) for side in SIDES}
    check_code_commit(versions["host"], versions["container"])
    version_diff = ev.compare_versions(versions["host"], versions["container"])

    try:
        dev_texts, rankings, startup = select()
        startup = _json_form(startup)
        selection = ec.select_queries(rankings, ks=KS)
        requests = build_requests(selection, dev_texts)
    except (Exception, SystemExit):
        raise Abort(LABEL_SELECTION) from None
    print(f"selection: {selection.considered} considered, {len(selection.selected)} selected, "
          f"{selection.total_excluded} excluded")
    if not selection.selected:
        raise Abort(LABEL_NO_SELECTED)

    answers = {}
    for request in requests:
        for side in SIDES:
            status, body = _call(fetch, side, "POST", "/rank", request.body)
            answers[(request.query_id, request.system, side)] = parse_rank(status, body)
    refused = sum(1 for answer in answers.values() if answer is None)
    print(f"rank requests: {len(requests)} sent to each side, {refused} refused")
    after = {side: _get_report(fetch, side) for side in SIDES}

    rows = compare_rows(requests, answers)
    control_query = choose_control(selection.selected)
    controls = controls_for(control_query, answers)
    differences = sorted(set(report_differences(first["host"], first["container"]))
                         | set(report_differences(after["host"], after["container"])))
    startup_differences = report_differences(startup, first["host"])
    guard_counts = {"compare": blocked_count(), "host": after["host"]["guard_blocked"],
                    "container": after["container"]["guard_blocked"]}
    code = verdict(rows, controls, differences + startup_differences, guard_counts)
    print(f"verdict: {'pass' if code == EXIT_PASS else 'fail'}")
    return RunRecord(
        run_id=run_id, selection=selection, versions=versions, version_diff=version_diff,
        reports={"before": first, "after": after},  # ruling 4a
        report_differences=differences,
        label_matches=label_matches(first["host"], first["container"]),
        startup_differences=startup_differences, rows=rows,
        score_reports=score_reports(requests, answers), control_query=control_query,
        controls=controls, guard_counts=guard_counts, verdict=code)


def run(run_id: str, *, ports: Mapping[str, int], fetch: Fetch,
        select: Callable[[], tuple[dict[str, str], Rankings, dict]],
        write: Callable[[RunRecord], None], root: Path = eg.REPO_ROOT,
        environ: Mapping[str, str] | None = None,
        install_guard: Callable[[Iterable[int]], None] = eg.install_client,
        blocked_count: Callable[[], int] = eg.blocked_count,
        preflight: Callable[[str], None] | None = None) -> int:
    """One compare run, in the order of the module docstring. Returns the exit code.

    preflight is accepted and not yet called: round 2 stub. The round 2 logic calls it
    straight after the run-id check (rulings 14a and 2c)."""
    try:
        eg.refuse_if_keys_reachable(root, environ)
        check_run_id(run_id)
        checked = check_ports(ports)
        install_guard([checked[side] for side in SIDES])
        record = _compare_run(run_id, fetch, select, blocked_count)
    except (Abort, eg.Refusal) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ABORT
    except (Exception, SystemExit) as exc:  # ruling 3c: label and type name only
        print(f"{LABEL_INTERNAL}: {type(exc).__name__}", file=sys.stderr)
        return EXIT_ABORT
    write(record)  # round 2 settles writer failures, with ruling 14a
    return record.verdict


# --- round 2: the writers and the CLI (stubs) ------------------------------------------

class WritePartial(Exception):
    """A write that failed after the run directory was made: exit EXIT_PARTIAL, nothing
    removed. The message is LABEL_WRITE_PARTIAL alone."""


def _write_new(path: Path, text: str) -> None:
    """Write text as UTF-8 to a file that must not exist (mode "x")."""
    raise NotImplementedError


def load_dev_ids(path: Path) -> frozenset[str]:
    """The dev suite's query_ids, read in-process as endpoint_startup.check_query_rows reads
    them: UTF-8 JSON, a dict whose query_ids is a list of str. Abort(LABEL_DEV_SUITE)
    otherwise, naming no path."""
    raise NotImplementedError


def check_dev_ids(record: RunRecord, dev_ids: frozenset[str]) -> None:
    """The 2026-09-28 rule: every query id the transcript would print (the rows, the control
    query and the selected ids) is in the dev suite, checked before anything is printed.
    Abort(LABEL_NOT_DEV) otherwise."""
    raise NotImplementedError


def render_transcript(record: RunRecord) -> str:
    """transcript.md from the field whitelist (spec §6 and the 2026-12-08 rulings), in this
    order and form:

    # Endpoint transcript
    ## Run: "- run id: R", "- n: N", "- verdict: pass|fail", "- exit code: 0|1"
    ## Versions: "- host code_commit: C", "- container code_commit: C",
      "- host base_image_digest: D|null", "- container base_image_digest: D|null",
      "- versions differ: a, b|none", "- versions null: a, b|none"
    ## Startup report: "| label | host sha256 | container sha256 | match|mismatch |" per
      artefact and record label; "- corpus host: checked N, missing N, mismatched N, extra N,
      digest H" and the same for container; "- rows host: rows N, dev ids N, matched N,
      missing N, extra N" and container; "- report differences: names|none";
      "- startup differences: names|none"; names outside REPORT_FIELD_NAMES counted as
      "other fields: N" (ruling 1a)
    ## Selection: "- selection: considered N, selected N, excluded N" and
      "- excluded <condition>: N" per condition
    ## Comparisons: "| query id | system | k | match|mismatch | host len | container len |
      host sha256 | container sha256 |", or "| q | s | k | refused (sides) | - | - | - | - |"
    ## Score reports: "| system | k | n | max abs diff | above threshold | p50 | p95 | p99 |",
      or "not computed" for a key with no pairs
    ## Negative controls: "- control query: Q, k 10", then "| name | match|mismatch | host len |
      container len | host sha256 | container sha256 |" per control, or "- controls: not run"
    ## Network guard: "- guard blocked: compare N, host N, container N"

    Never a document id, query text, path or score list. A label outside the known sets, or
    a sha256, commit, digest or version name of the wrong form, raises Abort(LABEL_WHITELIST)
    (ruling 5a)."""
    raise NotImplementedError


def render_manifest(record: RunRecord) -> str:
    """manifest.json: {"host": record, "container": record}, each the side's /versions record
    with exactly endpoint_versions.FIELDS as keys. Any other key raises
    Abort(LABEL_WHITELIST)."""
    raise NotImplementedError


class TranscriptWriter:
    """Writes docs/endpoint/<run-id>/transcript.md and manifest.json, never overwriting.

    check(run_id) is run()'s preflight (rulings 14a and 2c). __call__ renders both documents
    in memory and runs check_dev_ids against the dev suite check loaded, all before anything
    is created. It then creates the run directory exclusively (Abort(LABEL_RUN_EXISTS) if it
    appeared since the check) and writes transcript.md, then manifest.json, each with mode
    "x". A failure after the directory exists raises WritePartial."""

    def __init__(self, out_root: Path, config_path: Path) -> None:
        raise NotImplementedError

    def check(self, run_id: str) -> None:
        """Abort(LABEL_RUN_EXISTS) when out_root/run_id already exists. Then load the dev suite
        through the host config's dev_suite label with load_dev_ids, keeping the ids for
        __call__; Abort(LABEL_DEV_SUITE) when the config or the suite cannot be read. Creates
        nothing and makes no request."""
        raise NotImplementedError

    def __call__(self, record: RunRecord) -> None:
        """Uses the ids check loaded, or loads them the same way when check was not called.
        The id-membership check (check_dev_ids) runs here, before anything is created."""
        raise NotImplementedError


def parse_args(argv: Sequence[str]) -> tuple[str, dict[str, int]]:
    """--run-id, --host-port and --container-port, all required. A port that is not a
    decimal integer raises Abort(LABEL_PORTS); check_ports does the rest in run()."""
    raise NotImplementedError


def main(argv: Sequence[str] | None = None, *, environ: Mapping[str, str] | None = None,
         root: Path = eg.REPO_ROOT, fetch: Fetch | None = None, select=None,
         install_guard: Callable[[Iterable[int]], None] = eg.install_client,
         blocked_count: Callable[[], int] = eg.blocked_count) -> int:
    """The CLI. The provider-key refusal first, then the arguments, then ENDPOINT_CONFIG
    through endpoint_app.config_path (ruling 6a). It builds a TranscriptWriter over
    root/docs/endpoint and, unless given, an HttpFetch for the two ports and a select over
    host_selection_inputs. Then it calls run() with the writer as both write and preflight,
    closing an HttpFetch it made. fetch and select are for tests."""
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
