"""Round 2: uvicorn under the endpoint guard (tests 49 and 50), and the body cap (test 186).

make_server's uvicorn serves build_app's app from a thread in this process, so the guard
count is read directly. The served state is empty, and the only requests are GET
/report and test 186's oversized POST /rank, which is refused;
nothing is ranked and no fixture file is written. The blocked attempts go to a TEST-NET
literal and to the name localhost, and are refused before any syscall.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import endpoint_app as ea  # noqa: E402
import endpoint_guard as eg  # noqa: E402

TEST_NET = "192.0.2.1"  # RFC 5737 TEST-NET-1, documentation only, never routed


@pytest.fixture(autouse=True)
def restore_socket_module():
    saved = (socket.socket, socket.create_connection, socket.getaddrinfo)
    yield
    eg.uninstall()
    socket.socket, socket.create_connection, socket.getaddrinfo = saved


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def serving():
    """Install the guard, serve on 127.0.0.1 at a free port, yield the port."""
    port = _free_port()
    eg.install("127.0.0.1", port)
    server = ea.make_server(ea.build_app(ea.Served([], {}, None, {})), "127.0.0.1", port)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            if time.monotonic() > deadline or not thread.is_alive():
                raise AssertionError("uvicorn did not start")
            time.sleep(0.05)
        yield port
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def _get_report(port: int) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/report")
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def test_49_uvicorn_serves_on_the_port_under_the_guard_and_the_count_stays_0():
    before = eg.blocked_count()
    with serving() as port:
        status, body = _get_report(port)
    assert status == 200
    assert body["guard_blocked"] == before
    assert eg.blocked_count() == before


def test_50_while_serving_non_loopback_and_localhost_are_blocked_and_counted():
    with serving() as port:
        before = eg.blocked_count()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            with pytest.raises(eg.NetworkBlocked):
                s.connect((TEST_NET, 80))
        with pytest.raises(eg.NetworkBlocked):
            socket.getaddrinfo("localhost", port)
        assert eg.blocked_count() == before + 2
        status, body = _get_report(port)
    assert status == 200
    assert body["guard_blocked"] == before + 2


def test_186_uvicorn_refuses_an_oversized_chunked_body():
    chunks = [b" " * 16_384] * 4 + [b" "]  # 65,537 bytes, sent with no Content-Length
    with serving() as port:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("POST", "/rank", body=iter(chunks),
                         headers={"content-type": "application/json"})
            resp = conn.getresponse()
            assert resp.status == 413
            assert json.loads(resp.read()) == {"error": "request body is too large"}
        finally:
            conn.close()
