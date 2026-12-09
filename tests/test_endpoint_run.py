"""Step 8, round 1: the compare program (tests 78 to 109, with 91a, 93a, 93b, 99a, 99b,
99c, 101a, 103a, 103b, 104a, 105a, 106a, 106b and 106c).

The client guard, the run-id rule, the /report cross-check, the code commit gate, selection
to requests, the control choice, refusals, aborts and exit codes. The writers and the CLI
are round 2.

Synthetic fixtures only, with placeholder tokens (alpha, bravo, kilo): no real document id,
query id, query text, path, key or endpoint. run() gets an in-memory fetch, a spy writer, a
spy guard and a fixed blocked count. The tests that open a connection use loopback listeners
opened before the guard; none reaches a non-loopback address. The autouse fixture uninstalls
the guard and restores the socket module.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import endpoint_app as ea  # noqa: E402
import endpoint_compare as ec  # noqa: E402
import endpoint_guard as eg  # noqa: E402
import endpoint_ranking as erk  # noqa: E402
import endpoint_run as erun  # noqa: E402
import endpoint_startup as es  # noqa: E402

TEST_NET = "192.0.2.1"  # RFC 5737 TEST-NET-1, documentation only, never routed
FIXTURE_VALUE = "fixture-not-a-key"
TOKENS = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
          "india", "juliet", "kilo", "lima")
DOCS = [f"doc-{t}" for t in TOKENS]
TEXTS = {"q-alpha": "alpha bravo", "q-bravo": "charlie delta", "q-kilo": "kilo lima"}
SHA_A, SHA_B, SHA_C = "a" * 64, "b" * 64, "c" * 64
COMMIT = "d" * 40
DIGEST = "sha256:" + "e" * 64
RUN_ID = "2026-12-09-alpha"
PORTS = {"host": 18001, "container": 18002}


def _bm25():
    return [(d, float(12 - i)) for i, d in enumerate(DOCS)]  # 12.0 down to 1.0


def _dense():
    return [(d, round(0.9 - 0.05 * i, 4)) for i, d in enumerate(reversed(DOCS))]  # 0.9 to 0.35


# q-alpha and q-bravo pass §5.2; q-kilo's two systems share their top-k, so it is excluded.
RANKINGS = {"q-alpha": {"bm25": _bm25(), "dense": _dense()},
            "q-bravo": {"bm25": _bm25(), "dense": _dense()},
            "q-kilo": {"bm25": _bm25(), "dense": _bm25()}}
SAME_TOP_K = {q: {"bm25": _bm25(), "dense": _bm25()} for q in TEXTS}
REQUESTED = [("q-alpha", "bm25"), ("q-alpha", "dense"), ("q-bravo", "bm25"), ("q-bravo", "dense")]


def _report(**changes):
    body = {"artefacts": {"dev_queries": SHA_A, "document_matrix": SHA_B},
            "records": {"dev_suite": SHA_C},
            "corpus": {"checked": 12, "missing": 0, "mismatched": 0, "extra": 0, "digest": SHA_A},
            "rows": {"rows": 3, "dev_ids": 3, "matched": 3, "missing": 0, "extra": 0},
            "guard_blocked": 0}
    body.update(changes)
    return body


def _startup(**changes):
    """The in-process startup report: the /report body without guard_blocked."""
    body = {k: v for k, v in _report().items() if k != "guard_blocked"}
    body.update(changes)
    return body


def _versions(**changes):
    body = {"python": {"implementation": "CPython", "version": "3.13.9",
                       "build": ["main", "fixture"]},
            "platform": {"system": "Linux", "release": "fixture", "machine": "fixture"},
            "packages": {"numpy": "0.0.1"}, "blas": {"name": "fixture", "version": "1"},
            "lapack": {"name": "fixture", "version": "1"}, "requirements_sha256": SHA_A,
            "code_commit": COMMIT, "base_image_digest": None,
            "preferred_encoding": "utf-8", "utf8_mode": 1}
    body.update(changes)
    return body


def _rank_body(ranking):
    return {"ids": {str(k): [d for d, _ in ranking[:k]] for k in erun.KS},
            "scores": {str(k): [s for _, s in ranking[:k]] for k in erun.KS}}


class FakeSides:
    """Both endpoints in memory, answering as endpoint_app does. hook(side, method, path,
    body) may return (status, body) to override an answer, or raise FetchError."""

    def __init__(self, *, hook=None, versions=None, reports=None, rankings=RANKINGS):
        self.hook, self.rankings, self.log = hook, rankings, []
        self.versions = {"host": _versions(), "container": _versions(base_image_digest=DIGEST)}
        self.versions.update(versions or {})
        self.reports = {"host": _report(), "container": _report()}
        self.reports.update(reports or {})

    def __call__(self, side, method, path, body=None):
        entry = None if body is None else (body.get("query_id"), body.get("system"))
        self.log.append((side, method, path, entry))
        if self.hook is not None:
            answer = self.hook(side, method, path, body)
            if answer is not None:
                return answer
        if (method, path) == ("GET", "/report"):
            return 200, json.loads(json.dumps(self.reports[side]))
        if (method, path) == ("GET", "/versions"):
            return 200, json.loads(json.dumps(self.versions[side]))
        if (method, path) == ("POST", "/rank"):
            return 200, _rank_body(self.rankings[body["query_id"]][body["system"]])
        return 404, {"detail": "Not Found"}


def _on(side, path, *, nth=1, answer=None, query=None, system=None):
    """A fresh hook: side's nth matching call to path raises FetchError (answer None) or gets
    answer. Every other call is answered normally."""
    seen = [0]

    def hook(s, method, p, body):
        if s != side or p != path:
            return None
        if query is not None and (body["query_id"], body["system"]) != (query, system):
            return None
        seen[0] += 1
        if seen[0] != nth:
            return None
        if answer is None:
            raise erun.FetchError(erun.FETCH_ERROR_MESSAGE)
        return answer

    return hook


def _select(rankings=RANKINGS, startup=None):
    return lambda: (dict(TEXTS), rankings, _startup() if startup is None else startup)


def _refused_select():
    raise es.StartupRefusal("dev_suite", "fixture refusal")


def _run(tmp_path, *, run_id=RUN_ID, ports=PORTS, hook=None, versions=None, reports=None,
         select=None, environ=None, blocked=0):
    fake = FakeSides(hook=hook, versions=versions, reports=reports)
    written, guard_calls = [], []
    code = erun.run(run_id, ports=ports, fetch=fake, select=select or _select(),
                    write=written.append, root=tmp_path,
                    environ={} if environ is None else environ,
                    install_guard=lambda p: guard_calls.append(sorted(p)),
                    blocked_count=lambda: blocked)
    return code, fake, written, guard_calls


def _clean_env():
    return {"PATH": os.environ.get("PATH", ""), "PYTHONUTF8": "1"}


def _outside(ports):
    return next(p for p in range(20000, 65536) if p not in ports)


def _spy_base(monkeypatch, method):
    reached = []
    monkeypatch.setattr(socket.socket, method, lambda self, *a, **k: reached.append(a))
    return reached


@pytest.fixture(autouse=True)
def restore_socket_module():
    saved = (socket.socket, socket.create_connection, socket.getaddrinfo)
    yield
    eg.uninstall()
    socket.socket, socket.create_connection, socket.getaddrinfo = saved


@pytest.fixture
def two_ports():
    """Two loopback listeners opened before the guard; yields their ports."""
    servers = []
    for _ in range(2):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        servers.append(srv)
    try:
        yield [s.getsockname()[1] for s in servers]
    finally:
        for srv in servers:
            srv.close()


class _Ok(BaseHTTPRequestHandler):
    def do_GET(self):
        payload = b'{"ok": true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@pytest.fixture
def http_port():
    """A loopback HTTP server started before the guard; yields its port."""
    server = HTTPServer(("127.0.0.1", 0), _Ok)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


# --- the client guard -----------------------------------------------------------------

@pytest.mark.parametrize("call", ["connect", "create_connection"])
def test_78_install_client_lets_a_loopback_connect_through_on_each_allowed_port(two_ports, call):
    eg.install_client(two_ports)
    before = eg.blocked_count()
    for port in two_ports:
        if call == "create_connection":
            socket.create_connection(("127.0.0.1", port), timeout=2).close()
        else:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(2)
                s.connect(("127.0.0.1", port))
    assert eg.blocked_count() == before


@pytest.mark.parametrize("method", ["connect", "connect_ex"])
@pytest.mark.parametrize("where", ["loopback_other_port", "test_net_allowed_port"])
def test_79_install_client_blocks_and_counts_every_other_connect_before_any_syscall(
        two_ports, monkeypatch, method, where):
    reached = _spy_base(monkeypatch, method)
    eg.install_client(two_ports)
    before = eg.blocked_count()
    address = (("127.0.0.1", _outside(two_ports)) if where == "loopback_other_port"
               else (TEST_NET, two_ports[0]))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        with pytest.raises(eg.NetworkBlocked):
            getattr(s, method)(address)
    assert reached == []
    assert eg.blocked_count() == before + 1


@pytest.mark.parametrize("host, allowed", [
    ("127.0.0.1", True), ("::1", True), ("localhost", False), ("example.invalid", False),
    ("0.0.0.0", False)])
def test_80_install_client_allows_getaddrinfo_for_a_loopback_literal_only(two_ports, host, allowed):
    if host == "::1" and not socket.has_ipv6:
        pytest.skip("no IPv6 on this host")
    eg.install_client(two_ports)
    before = eg.blocked_count()
    if allowed:
        assert socket.getaddrinfo(host, two_ports[0], type=socket.SOCK_STREAM)
        assert eg.blocked_count() == before
    else:
        with pytest.raises(eg.NetworkBlocked):
            socket.getaddrinfo(host, two_ports[0])
        assert eg.blocked_count() == before + 1


@pytest.mark.parametrize("ports", [[], [0], [65536], [True], ["8000"], [None], [8000.0],
                                   [18001, -1]])
def test_81_install_client_refuses_an_empty_set_or_a_port_outside_1_to_65535(ports):
    with pytest.raises(eg.Refusal) as exc:
        eg.install_client(ports)
    assert str(exc.value) == eg.LABEL_PORT_INVALID


def test_82_uninstall_restores_the_original_socket_functions_after_install_client(two_ports):
    sock, create, gai = socket.socket, socket.create_connection, socket.getaddrinfo
    eg.install_client(two_ports)
    assert socket.socket is not sock
    assert socket.create_connection is not create
    assert socket.getaddrinfo is not gai
    eg.uninstall()
    assert socket.socket is sock
    assert socket.create_connection is create
    assert socket.getaddrinfo is gai


def test_83_http_fetch_reaches_an_allowed_port_under_the_guard_and_ignores_proxy_variables(
        http_port, monkeypatch):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "all_proxy"):
        monkeypatch.setenv(name, f"http://{TEST_NET}:9")
    other = _outside([http_port])
    eg.install_client([http_port, other])
    before = eg.blocked_count()
    fetch = erun.HttpFetch({"host": http_port, "container": other})
    try:
        assert fetch("host", "GET", "/report", None) == (200, {"ok": True})
    finally:
        fetch.close()
    assert eg.blocked_count() == before


# --- the HTTP client ------------------------------------------------------------------

def test_84_http_fetch_uses_no_environment_no_redirects_and_the_fixed_timeout():
    fetch = erun.HttpFetch(PORTS)
    try:
        client = fetch.client()
        assert client.trust_env is False
        assert client.follow_redirects is False
        assert client.timeout == httpx.Timeout(erun.TIMEOUT_SECONDS)
    finally:
        fetch.close()


def test_85_each_side_goes_to_its_loopback_port_and_a_redirect_is_not_followed():
    urls = []

    def handler(request):
        urls.append(str(request.url))
        return httpx.Response(307, headers={"Location": "http://127.0.0.1:1/kilo"},
                              json={"error": "moved"})

    fetch = erun.HttpFetch(PORTS, transport=httpx.MockTransport(handler))
    try:
        assert fetch("host", "GET", "/report", None)[0] == 307
        assert fetch("container", "GET", "/versions", None)[0] == 307
    finally:
        fetch.close()
    assert urls == [f"http://127.0.0.1:{PORTS['host']}/report",
                    f"http://127.0.0.1:{PORTS['container']}/versions"]


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout,
                                   httpx.RemoteProtocolError])
def test_86_a_transport_error_becomes_fetch_error_with_a_fixed_message(error):
    def handler(request):
        raise error(f"fixture failure at {TEST_NET}:4242", request=request)

    fetch = erun.HttpFetch(PORTS, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(erun.FetchError) as exc:
            fetch("container", "POST", "/rank",
                  {"system": "bm25", "text": "alpha bravo", "query_id": "q-alpha"})
    finally:
        fetch.close()
    assert str(exc.value) == erun.FETCH_ERROR_MESSAGE
    assert exc.value.__cause__ is None and exc.value.__suppress_context__


def test_87_a_body_that_is_not_json_comes_back_as_none():
    fetch = erun.HttpFetch(PORTS, transport=httpx.MockTransport(
        lambda request: httpx.Response(200, text="kilo")))
    try:
        assert fetch("host", "GET", "/versions", None) == (200, None)
    finally:
        fetch.close()


def test_88_importing_endpoint_run_imports_no_client_server_or_keyed_module():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import endpoint_run; "
            "print(sorted(m for m in ('httpx', 'fastapi', 'uvicorn', 'attribute', "
            "'score_retrieval', 'generate') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code, str(SCRIPTS)], capture_output=True,
                         text=True, check=True, env=_clean_env())
    assert out.stdout.strip() == "[]"


# --- the run-id rule ------------------------------------------------------------------

RUN_ID_CASES = ["", "a", "1", RUN_ID, "A.b_c-1", "-alpha", ".alpha", "_alpha",
                "alpha..bravo", "alpha/bravo", "alpha bravo", "alpha\\bravo", "alphä",
                "a" * 100, "a" * 101, "alpha\x00"]


def test_89_check_run_id_accepts_and_refuses_exactly_as_attribute_check_run_id(tmp_path):
    code = ("import json, sys\nsys.path.insert(0, sys.argv[1])\nimport attribute\nout = []\n"
            "for rid in json.loads(sys.argv[2]):\n"
            "    try:\n        attribute.check_run_id(rid)\n        out.append(True)\n"
            "    except SystemExit:\n        out.append(False)\n"
            "print(json.dumps(out))\n")
    proc = subprocess.run([sys.executable, "-c", code, str(SCRIPTS), json.dumps(RUN_ID_CASES)],
                          capture_output=True, text=True, check=True, env=_clean_env(),
                          cwd=tmp_path)
    theirs = json.loads(proc.stdout.strip().splitlines()[-1])
    ours = []
    for rid in RUN_ID_CASES:
        try:
            assert erun.check_run_id(rid) == rid
            ours.append(True)
        except erun.Abort:
            ours.append(False)
    assert ours == theirs
    assert theirs.count(True) >= 4 and theirs.count(False) >= 8


@pytest.mark.parametrize("run_id", ["", "alpha/bravo", "alpha..bravo", "kilo lima", "a" * 101])
def test_90_a_refused_run_id_aborts_under_one_fixed_label(run_id):
    with pytest.raises(erun.Abort) as exc:
        erun.check_run_id(run_id)
    assert str(exc.value) == erun.LABEL_RUN_ID


# --- the /report cross-check and the code commit gate ---------------------------------

@pytest.mark.parametrize("field, change", [
    ("artefacts", {"dev_queries": SHA_C, "document_matrix": SHA_B}),
    ("records", {"dev_suite": SHA_A}),
    ("corpus", {"checked": 12, "missing": 0, "mismatched": 0, "extra": 1, "digest": SHA_A}),
    ("rows", {"rows": 3, "dev_ids": 3, "matched": 2, "missing": 1, "extra": 0})])
def test_91_every_report_field_but_guard_blocked_is_cross_checked(field, change):
    assert erun.report_differences(_report(), _report(guard_blocked=7)) == []
    assert erun.report_differences(_report(), _report(**{field: change})) == [field]


def test_91a_a_field_on_one_side_only_is_a_difference():
    extra, missing = _report(), _report()
    extra["kilo"] = 1
    del missing["rows"]
    assert erun.report_differences(_report(), extra) == ["kilo"]
    assert erun.report_differences(missing, _report()) == ["rows"]


def test_92_each_artefact_and_record_label_gets_a_match_flag():
    container = _report(artefacts={"dev_queries": SHA_C, "document_matrix": SHA_B,
                                   "window_texts": SHA_A})
    assert erun.label_matches(_report(), container) == {
        "artefacts.dev_queries": False, "artefacts.document_matrix": True,
        "artefacts.window_texts": False, "records.dev_suite": True}


@pytest.mark.parametrize("host, container, label", [
    (_versions(code_commit=None), _versions(), "null"),
    (_versions(), _versions(code_commit=None), "null"),
    (_versions(code_commit=None), _versions(code_commit=None), "null"),
    ("kilo", _versions(), "null"),
    (_versions(), _versions(code_commit="e" * 40), "differ")])
def test_93_the_code_commit_gate_aborts_on_a_null_or_a_difference(host, container, label):
    expected = {"null": erun.LABEL_CODE_COMMIT_NULL, "differ": erun.LABEL_CODE_COMMIT_DIFFER}
    with pytest.raises(erun.Abort) as exc:
        erun.check_code_commit(host, container)
    assert str(exc.value) == expected[label]


def test_93a_equal_commits_pass_and_other_version_differences_do_not_abort():
    container = _versions(packages={"numpy": "0.0.2"}, utf8_mode=0, base_image_digest=DIGEST)
    assert erun.check_code_commit(_versions(), container) == COMMIT


@pytest.mark.parametrize("value", ["D" * 40, "g" * 40, "d" * 39, "d" * 41, 7, ""])
def test_93b_a_code_commit_that_is_not_40_lowercase_hex_counts_as_null(value):
    # Ruling 1a: the same invalid value on both sides is still null, not a match.
    with pytest.raises(erun.Abort) as exc:
        erun.check_code_commit(_versions(code_commit=value), _versions(code_commit=value))
    assert str(exc.value) == erun.LABEL_CODE_COMMIT_NULL


# --- selection to requests, and the control choice ------------------------------------

def test_94_one_request_per_selected_query_and_system_carrying_its_text_and_id():
    requests = erun.build_requests(ec.select_queries(RANKINGS, ks=erun.KS), TEXTS)
    assert [(r.query_id, r.system) for r in requests] == REQUESTED
    assert requests[0].body == {"system": "bm25", "text": "alpha bravo", "query_id": "q-alpha"}
    assert requests[3].body == {"system": "dense", "text": "charlie delta", "query_id": "q-bravo"}


def test_95_rank_requests_go_to_both_sides_for_the_selected_queries_only(tmp_path):
    code, fake, _, _ = _run(tmp_path)
    ranked = sorted((side, entry) for side, _, path, entry in fake.log if path == "/rank")
    assert ranked == sorted((side, entry) for side in erun.SIDES for entry in REQUESTED)
    assert code == erun.EXIT_PASS


def test_96_selection_inputs_come_from_the_host_config_checks_first_at_full_depth(
        monkeypatch, tmp_path):
    calls, config_path = [], tmp_path / "host-config.json"
    adapter = types.SimpleNamespace(query_ids=["q-bravo", "q-alpha"])
    served = ea.Served(doc_ids=list(DOCS), dev_texts=dict(TEXTS), adapter=adapter,
                       report=_startup())
    monkeypatch.setattr(es, "run_startup_checks",
                        lambda p: calls.append(("checks", p)) or "startup")
    monkeypatch.setattr(es, "load_config", lambda p: calls.append(("config", p)) or {})
    monkeypatch.setattr(ea, "load_served",
                        lambda config, startup: calls.append(("load", startup)) or served)
    monkeypatch.setattr(erk, "bm25_ranking",
                        lambda text, ids: calls.append(("bm25", text)) or _bm25())
    monkeypatch.setattr(erk, "dense_ranking",
                        lambda a, qid, ids: calls.append(("dense", qid)) or _dense())
    texts, rankings, startup = erun.host_selection_inputs(config_path)
    assert calls[:3] == [("checks", config_path), ("config", config_path), ("load", "startup")]
    assert sorted(calls[3:]) == [("bm25", "alpha bravo"), ("bm25", "charlie delta"),
                                 ("dense", "q-alpha"), ("dense", "q-bravo")]
    assert texts == {"q-alpha": "alpha bravo", "q-bravo": "charlie delta"}
    assert sorted(rankings) == ["q-alpha", "q-bravo"]
    assert all(len(rankings[q][s]) == len(DOCS) for q in rankings for s in erun.SYSTEMS)
    assert startup == _startup()


@pytest.mark.parametrize("selected, expected", [
    (["q-alpha", "q-bravo"], "q-alpha"), (["q-kilo", "q-bravo"], "q-bravo")])
def test_97_the_control_query_is_the_first_selected_id_in_sorted_order(selected, expected):
    assert erun.choose_control(selected) == expected
    assert erun.CONTROL_K == 10


def test_98_the_controls_pair_host_bm25_with_container_dense_for_the_control_query(tmp_path):
    code, _, written, _ = _run(tmp_path)
    record = written[0]
    host_bm25 = [d for d, _ in RANKINGS["q-alpha"]["bm25"][:10]]
    container_dense = [d for d, _ in RANKINGS["q-alpha"]["dense"][:10]]
    assert record.control_query == "q-alpha"
    assert record.controls == ec.run_controls(host_bm25, container_dense, k=10)
    assert not any(c.match for c in record.controls.values())
    assert code == erun.EXIT_PASS


# --- parsing /rank, and the score reports ---------------------------------------------

def _malformed(name):
    body = _rank_body(RANKINGS["q-alpha"]["bm25"])
    if name == "not_a_dict":
        return body["ids"]["5"]
    if name == "no_scores":
        del body["scores"]
    elif name == "extra_key":
        body["kilo"] = 1
    elif name == "extra_k":
        body["ids"]["20"], body["scores"]["20"] = body["ids"]["10"], body["scores"]["10"]
    elif name == "id_not_str":
        body["ids"]["5"][0] = 7
    elif name == "score_bool":
        body["scores"]["10"][0] = True
    elif name == "score_nan":
        body["scores"]["10"][0] = float("nan")
    elif name == "score_str":
        body["scores"]["5"][0] = "12.0"
    elif name == "lengths_differ":
        body["scores"]["10"].pop()
    return body


MALFORMED = ["not_a_dict", "no_scores", "extra_key", "extra_k", "id_not_str", "score_bool",
             "score_nan", "score_str", "lengths_differ"]


@pytest.mark.parametrize("name", MALFORMED)
def test_99_a_malformed_rank_answer_parses_to_none(name):
    assert erun.parse_rank(200, _malformed(name)) is None


@pytest.mark.parametrize("status", [400, 422, 500, 307])
def test_99a_a_non_200_rank_answer_parses_to_none(status):
    assert erun.parse_rank(status, _rank_body(RANKINGS["q-alpha"]["bm25"])) is None


def test_99b_a_well_formed_answer_parses_to_int_keyed_lists():
    parsed = erun.parse_rank(200, _rank_body(RANKINGS["q-alpha"]["bm25"]))
    assert parsed["ids"][10] == DOCS[:10]
    assert parsed["scores"][5] == [12.0, 11.0, 10.0, 9.0, 8.0]


def test_99c_a_list_longer_than_k_is_parsed_not_refused():
    # Ruling 2b: compare_lists, not parse_rank, turns a list longer than k into a mismatch.
    body = _rank_body(RANKINGS["q-alpha"]["bm25"])
    body["ids"]["5"], body["scores"]["5"] = body["ids"]["10"][:6], body["scores"]["10"][:6]
    parsed = erun.parse_rank(200, body)
    assert parsed is not None
    assert parsed["ids"][5] == DOCS[:6]


def test_100_one_score_report_per_system_and_k_keeps_ranks_6_to_10_out_of_top_5(tmp_path):
    def hook(side, method, path, body):
        if side == "container" and path == "/rank" and body["system"] == "bm25":
            answer = _rank_body(RANKINGS[body["query_id"]]["bm25"])
            answer["scores"]["10"][6] += 1e-6  # rank 7 only
            return 200, answer
        return None

    code, _, written, _ = _run(tmp_path, hook=hook)
    reports = written[0].score_reports
    assert set(reports) == {(s, k) for s in erun.SYSTEMS for k in erun.KS}
    assert (reports[("bm25", 5)].n, reports[("bm25", 5)].max_abs_diff) == (10, 0.0)
    assert (reports[("bm25", 10)].n, reports[("bm25", 10)].count_above) == (20, 2)
    assert reports[("dense", 10)].count_above == 0
    assert code == erun.EXIT_PASS  # scores do not gate (§5.1)


# --- aborts ---------------------------------------------------------------------------

ABORTS = [  # (name, kwargs, label, whether /rank calls may already have been made)
    ("run_id", dict(run_id="alpha/bravo"), erun.LABEL_RUN_ID, False),
    ("ports_equal", dict(ports={"host": 18001, "container": 18001}), erun.LABEL_PORTS, False),
    ("port_invalid", dict(ports={"host": 0, "container": 18002}), erun.LABEL_PORTS, False),
    ("host_down", dict(hook=lambda: _on("host", "/report")), erun.LABEL_SIDE_DOWN, False),
    ("container_down", dict(hook=lambda: _on("container", "/report")), erun.LABEL_SIDE_DOWN,
     False),
    ("host_report_500", dict(hook=lambda: _on("host", "/report", answer=(500, {"error": "x"}))),
     erun.LABEL_REPORT, False),
    ("container_report_503",
     dict(hook=lambda: _on("container", "/report", answer=(503, {"error": "x"}))),
     erun.LABEL_REPORT, False),
    ("host_versions_404",
     dict(hook=lambda: _on("host", "/versions", answer=(404, {"detail": "Not Found"}))),
     erun.LABEL_VERSIONS, False),
    ("container_versions_500",
     dict(hook=lambda: _on("container", "/versions", answer=(500, {"error": "x"}))),
     erun.LABEL_VERSIONS, False),
    ("report_not_a_dict", dict(hook=lambda: _on("container", "/report", answer=(200, ["kilo"]))),
     erun.LABEL_REPORT_SHAPE, False),
    ("report_guard_not_int",
     dict(hook=lambda: _on("host", "/report", answer=(200, _report(guard_blocked="0")))),
     erun.LABEL_REPORT_SHAPE, False),
    ("versions_not_json", dict(hook=lambda: _on("host", "/versions", answer=(200, None))),
     erun.LABEL_CODE_COMMIT_NULL, False),
    ("commit_null", dict(versions={"container": _versions(code_commit=None)}),
     erun.LABEL_CODE_COMMIT_NULL, False),
    ("commit_differ", dict(versions={"host": _versions(code_commit="e" * 40)}),
     erun.LABEL_CODE_COMMIT_DIFFER, False),
    ("selection_refused", dict(select=_refused_select), erun.LABEL_SELECTION, False),
    ("zero_selected", dict(select=_select(SAME_TOP_K)), erun.LABEL_NO_SELECTED, False),
    ("no_queries_considered", dict(select=_select({})), erun.LABEL_SELECTION, False),
    ("timeout_during_rank", dict(hook=lambda: _on("container", "/rank", nth=4)),
     erun.LABEL_SIDE_DOWN, True),
    ("down_after_run", dict(hook=lambda: _on("host", "/report", nth=2)),
     erun.LABEL_SIDE_DOWN, True),
    ("report_500_after_run",
     dict(hook=lambda: _on("container", "/report", nth=2, answer=(500, {"error": "x"}))),
     erun.LABEL_REPORT, True),
]


@pytest.mark.parametrize("name, kwargs, label, ranked", ABORTS, ids=[a[0] for a in ABORTS])
def test_101_every_abort_exits_2_writes_nothing_and_prints_its_label(
        tmp_path, capsys, name, kwargs, label, ranked):
    kwargs = {k: (v() if k == "hook" else v) for k, v in kwargs.items()}
    code, fake, written, _ = _run(tmp_path, **kwargs)
    assert code == erun.EXIT_ABORT
    assert written == []
    assert list(tmp_path.iterdir()) == []
    assert label in capsys.readouterr().err
    if not ranked:
        assert all(path != "/rank" for _, _, path, _ in fake.log)


class _FixtureFailure(Exception):
    """An exception no step of run() expects."""


UNEXPECTED = [("exception_at_versions", "host", "/versions", _FixtureFailure),
              ("system_exit_at_rank", "container", "/rank", SystemExit)]


@pytest.mark.parametrize("name, side, path, error", UNEXPECTED, ids=[u[0] for u in UNEXPECTED])
def test_101a_an_unexpected_exception_exits_2_printing_the_label_and_type_name_only(
        tmp_path, capsys, name, side, path, error):
    # Ruling 3c: stderr gets LABEL_INTERNAL and the type name, never the message or a traceback.
    message = "fixture message doc-alpha q-alpha"

    def hook(s, method, p, body):
        if s == side and p == path:
            raise error(message)
        return None

    code, _, written, _ = _run(tmp_path, hook=hook)
    out = capsys.readouterr()
    assert code == erun.EXIT_ABORT
    assert written == []
    assert list(tmp_path.iterdir()) == []
    assert erun.LABEL_INTERNAL in out.err
    assert error.__name__ in out.err
    for text in (message, "doc-alpha", "q-alpha", "Traceback"):
        assert text not in out.out + out.err


@pytest.mark.parametrize("where", ["environ", "env_file"])
def test_102_a_reachable_key_aborts_first_before_the_guard_or_any_request(tmp_path, capsys, where):
    environ = {"ANTHROPIC_API_KEY": FIXTURE_VALUE} if where == "environ" else {}
    if where == "env_file":
        (tmp_path / ".env").write_text(f"VOYAGE_API_KEY={FIXTURE_VALUE}\n", encoding="utf-8")
    code, fake, written, guard_calls = _run(tmp_path, environ=environ, run_id="alpha/bravo")
    err = capsys.readouterr().err
    assert code == erun.EXIT_ABORT
    assert fake.log == [] and guard_calls == [] and written == []
    assert eg.LABEL_KEY_REACHABLE in err
    assert erun.LABEL_RUN_ID not in err and FIXTURE_VALUE not in err


# --- refused rows and exit codes ------------------------------------------------------

REFUSALS = [("container_400", "container", (400, {"error": "unknown query id"})),
            ("host_500", "host", (500, {"error": "internal error"})),
            ("host_422", "host", (422, {"error": "request is not valid"})),
            ("container_malformed", "container", (200, {"ids": {}, "scores": {}})),
            ("host_not_json", "host", (200, None))]


@pytest.mark.parametrize("name, side, answer", REFUSALS, ids=[r[0] for r in REFUSALS])
def test_103_a_non_200_or_malformed_rank_answer_is_a_refused_row_and_fails_the_run(
        tmp_path, name, side, answer):
    hook = _on(side, "/rank", answer=answer, query="q-bravo", system="dense")
    code, fake, written, _ = _run(tmp_path, hook=hook)
    assert code == erun.EXIT_FAIL
    refused = [(r.query_id, r.system, r.k, r.refused) for r in written[0].rows if r.result is None]
    assert refused == [("q-bravo", "dense", 5, (side,)), ("q-bravo", "dense", 10, (side,))]
    assert sum(1 for _, _, path, _ in fake.log if path == "/rank") == 8


def test_103a_a_refused_control_list_leaves_the_controls_unrun_and_fails(tmp_path):
    hook = _on("host", "/rank", answer=(500, {"error": "internal error"}),
               query="q-alpha", system="bm25")
    code, _, written, _ = _run(tmp_path, hook=hook)
    assert code == erun.EXIT_FAIL
    assert written[0].controls is None


def _short_at_10(ranking):
    body = _rank_body(ranking)
    body["ids"]["10"].pop()
    body["scores"]["10"].pop()
    return body


@pytest.mark.parametrize("side, system", [("host", "bm25"), ("container", "dense")])
def test_103b_a_control_list_shorter_than_10_leaves_the_controls_unrun_and_fails(
        tmp_path, side, system):
    # Ruling 5a: answered 200 but too short to run the controls, as for a refused list.
    hook = _on(side, "/rank", answer=(200, _short_at_10(RANKINGS["q-alpha"][system])),
               query="q-alpha", system=system)
    code, _, written, _ = _run(tmp_path, hook=hook)
    assert code == erun.EXIT_FAIL
    assert written[0].controls is None
    assert all(r.result is not None for r in written[0].rows)


def test_104_a_clean_run_passes_with_exit_0_and_calls_the_writer_once(tmp_path):
    code, fake, written, guard_calls = _run(tmp_path)
    assert code == erun.EXIT_PASS
    assert guard_calls == [sorted(PORTS.values())]
    assert len(written) == 1
    record = written[0]
    assert record.verdict == erun.EXIT_PASS and record.run_id == RUN_ID
    assert record.selection.selected == ["q-alpha", "q-bravo"]
    assert len(record.rows) == 8 and all(r.result.match for r in record.rows)
    assert record.guard_counts == {"compare": 0, "host": 0, "container": 0}
    assert record.report_differences == []
    assert record.startup_differences == []
    assert record.version_diff == {"differ": [], "null": []}
    paths = [path for _, _, path, _ in fake.log]
    first_rank = paths.index("/rank")
    assert set(paths[:first_rank]) == {"/report", "/versions"}
    assert paths[first_rank:].count("/rank") == 8
    assert paths[-2:] == ["/report", "/report"]
    assert {side for side, _, _, _ in fake.log[-2:]} == set(erun.SIDES)


def test_104a_the_record_holds_both_report_fetches_before_and_after(tmp_path):
    # Ruling 4a: reports = {"before": {host, container}, "after": {host, container}}.
    hook = _on("container", "/report", nth=2, answer=(200, _report(guard_blocked=3)))
    code, _, written, _ = _run(tmp_path, hook=hook)
    reports = written[0].reports
    assert set(reports) == {"before", "after"}
    assert all(set(reports[when]) == set(erun.SIDES) for when in reports)
    assert reports["before"]["host"] == reports["after"]["host"] == _report()
    assert reports["before"]["container"]["guard_blocked"] == 0
    assert reports["after"]["container"]["guard_blocked"] == 3
    assert code == erun.EXIT_FAIL


def test_105_one_mismatched_list_fails_the_run_with_exit_1(tmp_path):
    body = _rank_body(RANKINGS["q-bravo"]["bm25"])
    ids = body["ids"]["10"]
    ids[5], ids[6] = ids[6], ids[5]
    hook = _on("container", "/rank", answer=(200, body), query="q-bravo", system="bm25")
    code, _, written, _ = _run(tmp_path, hook=hook)
    assert code == erun.EXIT_FAIL
    assert [(r.query_id, r.system, r.k) for r in written[0].rows if not r.result.match] == [
        ("q-bravo", "bm25", 10)]


def test_105a_a_list_longer_than_k_gives_a_mismatched_row_and_exit_1(tmp_path):
    # Ruling 2b: parsed, not refused, and compare_lists makes it a mismatch.
    body = _rank_body(RANKINGS["q-bravo"]["bm25"])
    body["ids"]["5"], body["scores"]["5"] = body["ids"]["10"][:6], body["scores"]["10"][:6]
    hook = _on("container", "/rank", answer=(200, body), query="q-bravo", system="bm25")
    code, _, written, _ = _run(tmp_path, hook=hook)
    rows = written[0].rows
    assert code == erun.EXIT_FAIL
    assert all(r.result is not None for r in rows)
    assert [(r.query_id, r.system, r.k, r.result.container_len)
            for r in rows if not r.result.match] == [("q-bravo", "bm25", 5, 6)]


def test_106_a_report_field_that_differs_fails_the_run_with_exit_1(tmp_path):
    rows = {"rows": 3, "dev_ids": 3, "matched": 2, "missing": 1, "extra": 0}
    code, _, written, _ = _run(tmp_path, reports={"container": _report(rows=rows)})
    assert code == erun.EXIT_FAIL
    assert written[0].report_differences == ["rows"]


def test_106a_a_report_field_that_differs_only_after_the_run_fails_it(tmp_path):
    rows = {"rows": 3, "dev_ids": 3, "matched": 2, "missing": 1, "extra": 0}
    hook = _on("container", "/report", nth=2, answer=(200, _report(rows=rows)))
    code, _, written, _ = _run(tmp_path, hook=hook)
    assert code == erun.EXIT_FAIL
    assert written[0].report_differences == ["rows"]


def test_106b_an_in_process_startup_report_that_differs_from_the_hosts_fails_the_run(tmp_path):
    corpus = {"checked": 12, "missing": 0, "mismatched": 0, "extra": 1, "digest": SHA_A}
    code, _, written, _ = _run(tmp_path, select=_select(startup=_startup(corpus=corpus)))
    assert code == erun.EXIT_FAIL
    assert written[0].startup_differences == ["corpus"]
    assert written[0].report_differences == []


def test_106c_the_in_process_startup_report_is_compared_in_its_json_form(tmp_path):
    # /report arrives as JSON: lists and string keys. The in-process report may hold a tuple
    # and an int key for the same values, which must not read as a difference.
    corpus = _report()["corpus"]
    served = _report(corpus={**corpus, "pairs": [SHA_A, SHA_B], "by_k": {"5": 1}})
    startup = _startup(corpus={**corpus, "pairs": (SHA_A, SHA_B), "by_k": {5: 1}})
    code, _, written, _ = _run(tmp_path, reports={"host": served, "container": served},
                               select=_select(startup=startup))
    assert code == erun.EXIT_PASS
    assert written[0].startup_differences == []


@pytest.mark.parametrize("where", ["compare", "host", "container"])
def test_107_any_guard_count_above_zero_after_the_run_fails_it(tmp_path, where):
    if where == "compare":
        code, _, written, _ = _run(tmp_path, blocked=1)
    else:
        hook = _on(where, "/report", nth=2, answer=(200, _report(guard_blocked=1)))
        code, _, written, _ = _run(tmp_path, hook=hook)
    assert code == erun.EXIT_FAIL
    assert written[0].guard_counts[where] == 1


MATCH = ec.compare_lists(DOCS[:5], DOCS[:5], k=5)
MISMATCH = ec.compare_lists(DOCS[:5], DOCS[1:6], k=5)
MATCH_10 = ec.compare_lists(DOCS[:10], DOCS[:10], k=10)
CONTROLS = ec.run_controls(DOCS[:10], DOCS[2:12], k=10)
ZERO = {"compare": 0, "host": 0, "container": 0}


def _row(result, refused=()):
    return erun.Row("q-alpha", "bm25", 5, result, refused)


VERDICTS = [
    ("clean", [_row(MATCH)], CONTROLS, [], ZERO, 0),
    ("mismatch", [_row(MATCH), _row(MISMATCH)], CONTROLS, [], ZERO, 1),
    ("refused", [_row(MATCH), _row(None, ("host",))], CONTROLS, [], ZERO, 1),
    ("no_rows", [], CONTROLS, [], ZERO, 1),
    ("control_matches", [_row(MATCH)], {**CONTROLS, "swapped_ranks": MATCH_10}, [], ZERO, 1),
    ("controls_not_run", [_row(MATCH)], None, [], ZERO, 1),
    ("report_differs", [_row(MATCH)], CONTROLS, ["corpus"], ZERO, 1),
    ("guard_blocked", [_row(MATCH)], CONTROLS, [], {**ZERO, "container": 2}, 1),
]


@pytest.mark.parametrize("name, rows, controls, differences, guard, expected", VERDICTS,
                         ids=[v[0] for v in VERDICTS])
def test_108_the_verdict_is_0_only_when_every_condition_of_a_pass_holds(
        name, rows, controls, differences, guard, expected):
    assert erun.verdict(rows, controls, differences, guard) == expected


def test_109_stdout_and_stderr_carry_counts_and_fixed_labels_only(tmp_path, capsys):
    _run(tmp_path)
    _run(tmp_path, hook=_on("container", "/rank", answer=(400, {"error": "unknown query id"}),
                            query="q-bravo", system="dense"))
    _run(tmp_path, hook=_on("container", "/rank", nth=2))
    out = capsys.readouterr()
    printed = out.out + out.err
    assert printed.strip()
    for token in [*DOCS, *TEXTS, *TEXTS.values(), str(tmp_path), "12.0", "0.9"]:
        assert token not in printed
