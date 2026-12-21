"""Round 2: the entry point, endpoint_app.main (tests 42 to 48, with 48a to 48i).

Tests of main replace endpoint_startup's two calls, load_served, build_app and make_server
with recording stand-ins, and no test starts uvicorn. Tests 48d and 48f to 48h build a small
synthetic fixture set in tmp_path (_load_fixture) to run load_served itself.
Test 46 runs main in a subprocess. No test reads the real .env or environment: main takes
environ and root, and every test passes a dict and tmp_path. The autouse fixture removes
the guard and restores the socket module after each test. Task 8 adds tests 158 to 160, on
the log directory at startup (spec §8.6).
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import endpoint_app as ea  # noqa: E402
import endpoint_guard as eg  # noqa: E402
import endpoint_log as el  # noqa: E402
import endpoint_ranking as er  # noqa: E402
import endpoint_startup as es  # noqa: E402
import pool_candidates as pc  # noqa: E402

FIXTURE_VALUE = "fixture-not-a-key"


@pytest.fixture(autouse=True)
def restore_socket_module():
    saved = (socket.socket, socket.create_connection, socket.getaddrinfo)
    yield
    eg.uninstall()
    socket.socket, socket.create_connection, socket.getaddrinfo = saved


@pytest.fixture
def port():
    """A free loopback port, found before any guard is installed."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def calls(monkeypatch, tmp_path):
    """Recording stand-ins for everything main calls after the ENDPOINT_CONFIG check."""
    seen: list[tuple] = []
    config = {"corpus_tree": tmp_path / "corpus",
              "corpus_manifest": tmp_path / "corpus-manifest.json"}

    class Server:
        def run(self):
            seen.append(("run",))

    monkeypatch.setattr(es, "run_startup_checks",
                        lambda path: seen.append(("checks", path)) or "startup")
    monkeypatch.setattr(es, "load_config", lambda path: seen.append(("config", path)) or config)
    monkeypatch.setattr(ea, "load_served",
                        lambda cfg, startup: seen.append(("served", startup)) or "served")
    monkeypatch.setattr(ea, "build_app",
                        lambda served, log=None: seen.append(("app", served)) or "app")
    monkeypatch.setattr(ea, "make_server",
                        lambda app, host, p: seen.append(("server", app, host, p)) or Server())
    return seen


def args(port, host="127.0.0.1"):
    return ["--host", host, "--port", str(port)]


def configured(tmp_path):
    """An environ naming an absolute config path; the file is never read in these tests."""
    return {ea.CONFIG_ENV: str(tmp_path / "endpoint-config.json")}


def _clean_env() -> dict[str, str]:
    return {"PATH": os.environ.get("PATH", ""), "PYTHONUTF8": "1"}


def log_dir(tmp_path: Path) -> str:
    """An existing directory under tmp_path for ENDPOINT_LOG_DIR (spec §8.6)."""
    path = tmp_path / "logs"
    path.mkdir(exist_ok=True)
    return str(path)


def with_log_dir(environ: dict[str, str], tmp_path: Path) -> dict[str, str]:
    """environ plus ENDPOINT_LOG_DIR, for a test that reaches past the key refusal."""
    return {**environ, el.LOG_DIR_ENV: log_dir(tmp_path)}


def test_42_endpoint_config_unset_refuses_before_any_check(tmp_path, port, calls):
    with pytest.raises(eg.Refusal) as exc:
        ea.main(args(port), environ=with_log_dir({}, tmp_path), root=tmp_path)
    assert str(exc.value) == ea.LABEL_CONFIG_UNSET
    assert calls == []


def test_43_a_relative_endpoint_config_refuses(tmp_path, port, calls):
    with pytest.raises(eg.Refusal) as exc:
        environ = with_log_dir({ea.CONFIG_ENV: "relative/endpoint-config.json"}, tmp_path)
        ea.main(args(port), environ=environ, root=tmp_path)
    assert str(exc.value) == ea.LABEL_CONFIG_RELATIVE
    assert calls == []


def test_44_startup_checks_run_once_with_the_path_before_the_app_is_built(tmp_path, port, calls):
    environ = with_log_dir(configured(tmp_path), tmp_path)
    assert ea.main(args(port), environ=environ, root=tmp_path) == 0
    assert [c for c in calls if c[0] == "checks"] == [("checks", tmp_path / "endpoint-config.json")]
    assert [c[0] for c in calls] == ["checks", "config", "served", "app", "server", "run"]
    assert ("server", "app", "127.0.0.1", port) in calls


def test_45_a_startup_refusal_stops_before_uvicorn_starts(tmp_path, port, calls, monkeypatch):
    def refuse(path):
        calls.append(("checks", path))
        raise es.StartupRefusal("corpus_tree", "documents missing or mismatched",
                                {"checked": 3, "missing": 1, "mismatched": 0, "extra": 0})

    monkeypatch.setattr(es, "run_startup_checks", refuse)
    with pytest.raises(SystemExit) as exc:
        ea.main(args(port), environ=with_log_dir(configured(tmp_path), tmp_path), root=tmp_path)
    assert [c[0] for c in calls] == ["checks"]
    assert str(exc.value).startswith("corpus_tree refused:")
    assert str(tmp_path) not in str(exc.value)
    assert exc.value.__suppress_context__ is True


SUBPROCESS_46 = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import endpoint_app as ea, endpoint_guard as eg, endpoint_startup as es
WATCH = ("fastapi", "starlette", "uvicorn")
seen = {"at_import": [m for m in WATCH if m in sys.modules]}
real_install = eg.install
def install(host, port):
    seen["at_install"] = [m for m in WATCH if m in sys.modules]
    real_install(host, port)
eg.install = install
es.run_startup_checks = lambda path: None
es.load_config = lambda path: {}
ea.load_served = lambda config, startup: ea.Served([], {}, None, {})
class Server:
    def run(self):
        pass
ea.make_server = lambda app, host, port: Server()
ea.main(["--host", "127.0.0.1", "--port", sys.argv[2]],
        environ={"ENDPOINT_CONFIG": sys.argv[3], "ENDPOINT_LOG_DIR": sys.argv[4]},
        root=Path(sys.argv[3]).parent)
seen["fastapi_after_main"] = "fastapi" in sys.modules
print(json.dumps(seen))
"""


def test_46_the_guard_is_installed_before_fastapi_or_uvicorn_is_imported(tmp_path, port):
    out = subprocess.run(
        [sys.executable, "-c", SUBPROCESS_46, str(SCRIPTS), str(port),
         str(tmp_path / "endpoint-config.json"), log_dir(tmp_path)],
        capture_output=True, text=True, check=True, env=_clean_env(), cwd=tmp_path)
    seen = json.loads(out.stdout.strip().splitlines()[-1])
    assert seen == {"at_import": [], "at_install": [], "fastapi_after_main": True}


@pytest.mark.parametrize("where", ["environ", "env_file"])
def test_47_a_reachable_provider_key_refuses_startup(tmp_path, port, calls, where):
    environ = configured(tmp_path)
    if where == "environ":
        environ["ANTHROPIC_API_KEY"] = FIXTURE_VALUE
    else:
        (tmp_path / ".env").write_text(f"VOYAGE_API_KEY={FIXTURE_VALUE}\n", encoding="utf-8")
    with pytest.raises(eg.Refusal) as exc:
        ea.main(args(port), environ=environ, root=tmp_path)
    assert str(exc.value) == eg.LABEL_KEY_REACHABLE
    assert FIXTURE_VALUE not in str(exc.value)
    assert calls == []


class Stop(Exception):
    pass


def test_48_load_served_repoints_the_corpus_paths_from_the_config_first(tmp_path, monkeypatch):
    seen = []

    def repoint(tree, manifest):
        seen.append((tree, manifest))
        raise Stop

    monkeypatch.setattr(er, "repoint_corpus", repoint)
    config = {"corpus_tree": tmp_path / "corpus",
              "corpus_manifest": tmp_path / "corpus-manifest.json"}
    with pytest.raises(Stop):
        ea.load_served(config, None)
    assert seen == [(config["corpus_tree"], config["corpus_manifest"])]


@pytest.mark.parametrize("host", ["localhost", "example.invalid"])
def test_48a_host_must_be_a_literal_ip(tmp_path, port, calls, host):
    with pytest.raises(eg.Refusal) as exc:
        ea.main(args(port, host), environ=configured(tmp_path), root=tmp_path)
    assert str(exc.value) == eg.LABEL_BIND_NOT_LITERAL
    assert calls == []


@pytest.mark.parametrize("bad", ["abc", "", "8000.0", "0", "65536", "-1"])
def test_48b_port_must_be_an_integer_from_1_to_65535(tmp_path, calls, bad):
    with pytest.raises(eg.Refusal) as exc:
        ea.main(["--host", "127.0.0.1", "--port", bad], environ=configured(tmp_path),
                root=tmp_path)
    assert str(exc.value) == eg.LABEL_PORT_INVALID
    assert calls == []


def test_48c_the_guards_allowed_port_is_the_port_value(tmp_path, port, calls, monkeypatch):
    installed = []
    real_install = eg.install
    monkeypatch.setattr(eg, "install",
                        lambda host, p: installed.append((host, p)) or real_install(host, p))
    ea.main(args(port), environ=with_log_dir(configured(tmp_path), tmp_path), root=tmp_path)
    assert installed == [("127.0.0.1", port)]
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        with pytest.raises(eg.NetworkBlocked):
            s.connect(("127.0.0.1", port + 1 if port < 65535 else port - 1))


DIM = es.QUERY_DIMENSION
# Chunk rows out of document order and query ids out of sorted order, so a load that sorts,
# drops or shifts any of them changes the rankings test 48d pins.
LOAD_CHUNKS = [("doc-c", 0, 0, 8), ("doc-a", 0, 0, 8), ("doc-b", 0, 0, 8), ("doc-a", 1, 8, 12)]
LOAD_ROWS = [(0.2, 0.9), (0.9, 0.0), (0.5, 0.1), (0.1, 0.8)]  # (dim 0, dim 1) per chunk row
LOAD_QUERY_IDS = ["dq-2", "dq-1"]
LOAD_QUERY_ROWS = [(0.0, 1.0), (1.0, 0.0)]  # dq-2 on dim 1, dq-1 on dim 0
LOAD_TEXTS = {"doc-a": "alpha bravo", "doc-b": "charlie", "doc-c": "delta echo"}
LOAD_DEV = {"dq-1": "alpha", "dq-2": "charlie delta"}


def _wide(rows) -> np.ndarray:
    m = np.zeros((len(rows), DIM), dtype=np.float32)
    for i, (a, b) in enumerate(rows):
        m[i, 0], m[i, 1] = a, b
    return m


def _load_fixture(tmp_path: Path) -> dict[str, Path]:
    tree = tmp_path / "corpus"
    tree.mkdir()
    for doc_id, text in LOAD_TEXTS.items():
        (tree / f"{doc_id}.txt").write_text(text, encoding="utf-8")
    manifest = tmp_path / "corpus-manifest.json"
    manifest.write_text(json.dumps({"documents": [
        {"id": d, "sha256": hashlib.sha256(t.encode("utf-8")).hexdigest()}
        for d, t in reversed(list(LOAD_TEXTS.items()))]}), encoding="utf-8")
    dev = tmp_path / "dev-queries.jsonl"
    dev.write_text("".join(json.dumps({"query_id": q, "query": t}) + "\n"
                           for q, t in LOAD_DEV.items()), encoding="utf-8")
    doc_matrix = tmp_path / "document-matrix.f32"
    doc_matrix.write_bytes(_wide(LOAD_ROWS).tobytes())
    query_vectors = tmp_path / "dev-query-vectors.f32"
    query_vectors.write_bytes(_wide(LOAD_QUERY_ROWS).tobytes())
    stage2 = tmp_path / "stage2-manifest.json"
    stage2.write_text(json.dumps({
        "embedding_dimension": DIM, "query_ids": LOAD_QUERY_IDS,
        "chunks": [{"doc_id": d, "chunk_index": i, "start_token": s, "end_token": e}
                   for d, i, s, e in LOAD_CHUNKS]}), encoding="utf-8")
    return {"corpus_tree": tree, "corpus_manifest": manifest, "dev_queries": dev,
            "document_matrix": doc_matrix, "dev_query_vectors": query_vectors,
            "stage2_manifest": stage2}


def test_48d_load_served_aligns_doc_ids_dev_texts_and_dense_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "CORPUS_DIR", pc.CORPUS_DIR)
    monkeypatch.setattr(pc, "MANIFEST_PATH", pc.MANIFEST_PATH)
    startup = es.StartupReport(
        artefacts=[], record_hashes={},
        corpus=es.TreeReport(checked=3, missing=0, mismatched=0, extra=0, digest="c3" * 32),
        rows=es.RowsReport(rows=2, dev_ids=2, matched=2, missing=0, extra=0))
    served = ea.load_served(_load_fixture(tmp_path), startup)
    assert served.doc_ids == ["doc-a", "doc-b", "doc-c"]
    assert served.dev_texts == LOAD_DEV
    # dq-1 (dim 0): doc-a max(0.9, 0.1), doc-b 0.5, doc-c 0.2.
    # dq-2 (dim 1): doc-c 0.9, doc-a max(0.0, 0.8), doc-b 0.1.
    for query_id, ids, scores in [("dq-1", ["doc-a", "doc-b", "doc-c"], [0.9, 0.5, 0.2]),
                                  ("dq-2", ["doc-c", "doc-a", "doc-b"], [0.9, 0.8, 0.1])]:
        ranking = er.dense_ranking(served.adapter, query_id, served.doc_ids)
        assert [d for d, _ in ranking] == ids
        assert [s for _, s in ranking] == pytest.approx(scores, abs=1e-6)


@pytest.mark.parametrize("case", ["missing", "not_json", "json_list", "chunks_not_a_list",
                                  "chunk_missing_a_field"])
def test_48e_an_unreadable_or_malformed_stage2_manifest_refuses_with_a_fixed_label(tmp_path, case):
    path = tmp_path / "stage2-manifest.json"
    chunk = dict(zip(("doc_id", "chunk_index", "start_token", "end_token"), LOAD_CHUNKS[0]))
    body = {"not_json": "{not json\n", "json_list": "[]",
            "chunks_not_a_list": json.dumps({"chunks": {}}),
            "chunk_missing_a_field": json.dumps(
                {"chunks": [{k: v for k, v in chunk.items() if k != "end_token"}]})}
    if case != "missing":
        path.write_text(body[case], encoding="utf-8")
    with pytest.raises(eg.Refusal) as exc:
        ea.stage2_chunks(path)
    assert str(exc.value) == ea.LABEL_STAGE2_MANIFEST
    assert exc.value.__cause__ is None
    assert exc.value.__suppress_context__ is True


@pytest.mark.parametrize("case", ["altered", "reordered"])
def test_48f_chunk_keys_that_disagree_with_stage2_rows_refuse(tmp_path, monkeypatch, case):
    monkeypatch.setattr(pc, "CORPUS_DIR", pc.CORPUS_DIR)
    monkeypatch.setattr(pc, "MANIFEST_PATH", pc.MANIFEST_PATH)
    config = _load_fixture(tmp_path)
    real_rows = es.stage2_rows

    def rows(path):
        keys, query_ids = real_rows(path)
        changed = ["altered", *keys[1:]] if case == "altered" else list(reversed(keys))
        assert changed != list(keys)
        return changed, query_ids

    monkeypatch.setattr(es, "stage2_rows", rows)
    with pytest.raises(eg.Refusal) as exc:
        ea.load_served(config, None)
    assert str(exc.value) == ea.LABEL_STAGE2_MANIFEST


def _damage(path: Path, case: str) -> None:
    """Remove the file, or cut its last byte, so its size no longer matches its rows."""
    if case == "missing":
        path.unlink()
    else:
        path.write_bytes(path.read_bytes()[:-1])


@pytest.mark.parametrize("case", ["missing", "short"])
def test_48g_a_missing_or_short_document_matrix_refuses(tmp_path, monkeypatch, case):
    monkeypatch.setattr(pc, "CORPUS_DIR", pc.CORPUS_DIR)
    monkeypatch.setattr(pc, "MANIFEST_PATH", pc.MANIFEST_PATH)
    config = _load_fixture(tmp_path)
    _damage(config["document_matrix"], case)
    with pytest.raises(eg.Refusal) as exc:
        ea.load_served(config, None)
    assert str(exc.value) == ea.LABEL_DOCUMENT_MATRIX


@pytest.mark.parametrize("case", ["missing", "short"])
def test_48h_missing_or_short_dev_query_vectors_refuse(tmp_path, monkeypatch, case):
    monkeypatch.setattr(pc, "CORPUS_DIR", pc.CORPUS_DIR)
    monkeypatch.setattr(pc, "MANIFEST_PATH", pc.MANIFEST_PATH)
    config = _load_fixture(tmp_path)
    _damage(config["dev_query_vectors"], case)
    with pytest.raises(eg.Refusal) as exc:
        ea.load_served(config, None)
    assert str(exc.value) == ea.LABEL_QUERY_VECTORS


def test_48i_any_other_load_failure_becomes_the_startup_failed_label(tmp_path, port, calls, monkeypatch):
    def fail(config, startup):
        calls.append(("served", startup))
        raise RuntimeError("fixture")

    monkeypatch.setattr(ea, "load_served", fail)
    with pytest.raises(SystemExit) as exc:
        ea.main(args(port), environ=with_log_dir(configured(tmp_path), tmp_path), root=tmp_path)
    assert [c[0] for c in calls] == ["checks", "config", "served"]
    assert str(exc.value) == ea.LABEL_STARTUP_FAILED
    assert exc.value.__suppress_context__ is True


# --- task 8: the log directory at startup (spec §8.6; tests 158 to 160) --------------------

LOG_NOW = datetime(2026, 12, 11, 3, 0, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("case", ["unset", "relative", "not_a_directory", "file_exists"])
def test_158_the_log_directory_is_checked_before_endpoint_config(tmp_path, port, calls,
                                                                 monkeypatch, case):
    monkeypatch.setattr(el, "_utcnow", lambda: LOG_NOW)
    environ = configured(tmp_path)
    if case == "relative":
        environ[el.LOG_DIR_ENV] = "relative/logs"
    elif case == "not_a_directory":
        not_a_directory = tmp_path / "not-a-directory"
        not_a_directory.write_text("", encoding="utf-8")
        environ[el.LOG_DIR_ENV] = str(not_a_directory)
    elif case == "file_exists":
        environ = with_log_dir(environ, tmp_path)
        (tmp_path / "logs" / f"{LOG_NOW:%Y%m%dT%H%M%SZ}-host.jsonl").write_text(
            "", encoding="utf-8")
    label = {"unset": el.LABEL_LOG_DIR_UNSET, "relative": el.LABEL_LOG_DIR_RELATIVE,
             "not_a_directory": el.LABEL_LOG_DIR_NOT_WRITABLE,
             "file_exists": el.LABEL_LOG_FILE_EXISTS}[case]
    with pytest.raises(eg.Refusal) as exc:
        ea.main(args(port), environ=environ, root=tmp_path)
    assert str(exc.value) == label
    assert str(tmp_path) not in str(exc.value)
    assert calls == []


def test_159_a_reachable_key_still_refuses_before_the_log_directory(tmp_path, port, calls):
    environ = configured(tmp_path)
    environ["ANTHROPIC_API_KEY"] = FIXTURE_VALUE
    with pytest.raises(eg.Refusal) as exc:
        ea.main(args(port), environ=environ, root=tmp_path)
    assert str(exc.value) == eg.LABEL_KEY_REACHABLE
    assert calls == []


def test_160_main_passes_the_opened_log_to_build_app(tmp_path, port, calls, monkeypatch):
    seen = []
    monkeypatch.setattr(ea, "build_app", lambda served, log=None: seen.append(log) or "app")
    environ = with_log_dir(configured(tmp_path), tmp_path)
    assert ea.main(args(port), environ=environ, root=tmp_path) == 0
    assert len(seen) == 1 and isinstance(seen[0], el.RequestLog)
    assert seen[0].path.parent == tmp_path / "logs"
