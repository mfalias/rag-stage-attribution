"""Round 1: the endpoint's network guard and provider-key refusal (tests 1 to 16, with 15a).

Synthetic fixtures only. No test reads the real .env or a real key: key fixtures live
under tmp_path and in dicts passed as environ. No test reaches a non-loopback address.
The autouse fixture restores the socket module itself, so a failing uninstall cannot
carry a guard into the next test.
"""

from __future__ import annotations

import ast
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import endpoint_guard as eg  # noqa: E402

TEST_NET = "192.0.2.1"  # RFC 5737 TEST-NET-1, documentation only, never routed
FIXTURE_VALUE = "fixture-not-a-key"


def _score_retrieval_provider_keys() -> tuple[str, ...]:
    """score_retrieval.PROVIDER_KEYS, read from its source by ast, never imported."""
    tree = ast.parse((SCRIPTS / "score_retrieval.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "PROVIDER_KEYS" for t in node.targets
        ):
            return tuple(ast.literal_eval(node.value))
    raise AssertionError("PROVIDER_KEYS not found in score_retrieval.py")


SR_PROVIDER_KEYS = _score_retrieval_provider_keys()


def _clean_env() -> dict[str, str]:
    """A subprocess environment with no provider key in it."""
    return {"PATH": os.environ.get("PATH", ""), "PYTHONUTF8": "1"}


def _other(port: int) -> int:
    return port + 1 if port < 65535 else port - 1


@pytest.fixture(autouse=True)
def restore_socket_module():
    saved = (socket.socket, socket.create_connection, socket.getaddrinfo)
    yield
    socket.socket, socket.create_connection, socket.getaddrinfo = saved


@pytest.fixture
def port():
    """A loopback listener opened before the guard is installed; yields its port."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    try:
        yield srv.getsockname()[1]
    finally:
        srv.close()


def _spy_base(monkeypatch, method: str) -> list:
    """Record any call that reaches socket.socket's own method, the path to the syscall."""
    reached: list = []
    monkeypatch.setattr(socket.socket, method, lambda self, *a, **k: reached.append(a))
    return reached


@pytest.mark.parametrize(
    "call, host",
    [("connect", "127.0.0.1"), ("connect", "::1"), ("create_connection", "127.0.0.1")],
)
def test_01_loopback_connect_on_the_entry_port_goes_through(port, call, host):
    if host == "::1" and not socket.has_ipv6:
        pytest.skip("no IPv6 on this host")
    eg.install("127.0.0.1", port)
    before = eg.blocked_count()
    if call == "create_connection":
        socket.create_connection((host, port), timeout=2).close()
    else:
        family = socket.AF_INET6 if host == "::1" else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.settimeout(2)
            try:
                s.connect((host, port))
            except ConnectionRefusedError:
                # The listener is IPv4 only, so ::1 may be refused. A refusal from the
                # peer is not a block: NetworkBlocked is not an OSError and is not caught.
                if host != "::1":
                    raise
    assert eg.blocked_count() == before


def test_02_loopback_connect_on_another_port_is_blocked_and_counted(port):
    eg.install("127.0.0.1", port)
    before = eg.blocked_count()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        with pytest.raises(eg.NetworkBlocked):
            s.connect(("127.0.0.1", _other(port)))
    assert eg.blocked_count() == before + 1


def test_03_non_loopback_connect_is_blocked_before_any_syscall_and_counted(port, monkeypatch):
    reached = _spy_base(monkeypatch, "connect")
    eg.install("127.0.0.1", port)
    before = eg.blocked_count()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        with pytest.raises(eg.NetworkBlocked):
            s.connect((TEST_NET, 80))
    assert reached == []
    assert eg.blocked_count() == before + 1


def test_04_connect_ex_is_blocked_and_counted_the_same_way(port, monkeypatch):
    reached = _spy_base(monkeypatch, "connect_ex")
    eg.install("127.0.0.1", port)
    before = eg.blocked_count()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        with pytest.raises(eg.NetworkBlocked):
            s.connect_ex((TEST_NET, 80))
    assert reached == []
    assert eg.blocked_count() == before + 1


def test_05_create_connection_to_a_host_name_is_blocked_and_counted(port):
    eg.install("127.0.0.1", port)
    before = eg.blocked_count()
    with pytest.raises(eg.NetworkBlocked):
        socket.create_connection(("example.invalid", port), timeout=1)
    assert eg.blocked_count() == before + 1


@pytest.mark.parametrize(
    "bind, host",
    [("127.0.0.1", "127.0.0.1"), ("127.0.0.1", "::1"), ("0.0.0.0", "0.0.0.0")],
)
def test_06_getaddrinfo_is_allowed_for_loopback_and_the_bind_literal(port, bind, host):
    if host == "::1" and not socket.has_ipv6:
        pytest.skip("no IPv6 on this host")
    eg.install(bind, port)
    before = eg.blocked_count()
    assert socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    assert eg.blocked_count() == before


def test_07_getaddrinfo_localhost_is_blocked_as_a_name(port):
    eg.install("127.0.0.1", port)
    before = eg.blocked_count()
    with pytest.raises(eg.NetworkBlocked):
        socket.getaddrinfo("localhost", port)
    assert eg.blocked_count() == before + 1


def test_08_getaddrinfo_on_any_other_name_is_blocked_and_counted(port):
    eg.install("127.0.0.1", port)
    before = eg.blocked_count()
    with pytest.raises(eg.NetworkBlocked):
        socket.getaddrinfo("example.invalid", port)
    assert eg.blocked_count() == before + 1


@pytest.mark.parametrize("bind", ["localhost", "example.invalid", ""])
def test_09_install_refuses_a_bind_address_that_is_not_a_literal_ip(port, bind):
    with pytest.raises(eg.Refusal) as exc:
        eg.install(bind, port)
    assert str(exc.value) == eg.LABEL_BIND_NOT_LITERAL


@pytest.mark.parametrize("bad", [0, 65536, -1, "8000", 8000.0, None, True])
def test_10_install_refuses_a_port_outside_1_to_65535(bad):
    with pytest.raises(eg.Refusal) as exc:
        eg.install("127.0.0.1", bad)
    assert str(exc.value) == eg.LABEL_PORT_INVALID


def test_11_uninstall_restores_the_original_socket_functions(port):
    sock, create, gai = socket.socket, socket.create_connection, socket.getaddrinfo
    eg.install("127.0.0.1", port)
    assert socket.socket is not sock
    assert socket.create_connection is not create
    assert socket.getaddrinfo is not gai
    eg.uninstall()
    assert socket.socket is sock
    assert socket.create_connection is create
    assert socket.getaddrinfo is gai


@pytest.mark.parametrize("attempt", ["connect", "getaddrinfo"])
def test_12_a_blocked_message_is_fixed_and_names_no_host_or_port(port, attempt):
    eg.install("127.0.0.1", port)
    with pytest.raises(eg.NetworkBlocked) as exc:
        if attempt == "connect":
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(2)
                s.connect((TEST_NET, 4242))
        else:
            socket.getaddrinfo("example.invalid", 4242)
    message = str(exc.value)
    assert message == eg.BLOCKED_MESSAGE
    assert TEST_NET not in message
    assert "example.invalid" not in message
    assert "4242" not in message


@pytest.mark.parametrize(
    "family, host", [(socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")]
)
def test_13_sockets_created_after_install_are_guarded(port, family, host):
    if family == socket.AF_INET6 and not socket.has_ipv6:
        pytest.skip("no IPv6 on this host")
    eg.install("127.0.0.1", port)
    before = eg.blocked_count()
    with socket.socket(family, socket.SOCK_STREAM) as s:
        with pytest.raises(eg.NetworkBlocked):
            s.connect((host, _other(port)))
    assert eg.blocked_count() == before + 1


def test_14_importing_the_endpoint_modules_never_imports_score_retrieval():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import endpoint_guard, endpoint_ranking; "
        "print('score_retrieval' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPTS)],
        capture_output=True, text=True, check=True, env=_clean_env(),
    )
    assert out.stdout.strip() == "False"


def test_15_provider_keys_equal_score_retrievals_read_by_ast():
    assert tuple(eg.PROVIDER_KEYS) == SR_PROVIDER_KEYS


KEY_CASES = [
    ({"ANTHROPIC_API_KEY": FIXTURE_VALUE}, None),
    ({"VOYAGE_API_KEY": "   "}, None),
    ({"UNRELATED": FIXTURE_VALUE}, None),
    ({}, f"OPENAI_API_KEY={FIXTURE_VALUE}\n"),
    ({}, f"export VOYAGE_API_KEY='{FIXTURE_VALUE}'\n"),
    ({}, 'ANTHROPIC_API_KEY=""\n'),
    ({}, f"# ANTHROPIC_API_KEY={FIXTURE_VALUE}\nUNRELATED={FIXTURE_VALUE}\n"),
    ({"OPENAI_API_KEY": FIXTURE_VALUE}, f"VOYAGE_API_KEY={FIXTURE_VALUE}\n"),
    ({"ANTHROPIC_AUTH_TOKEN": FIXTURE_VALUE}, None),
]


@pytest.mark.parametrize("environ, env_file", KEY_CASES)
def test_15a_reachable_keys_match_score_retrievals_on_fixtures(tmp_path, environ, env_file):
    if env_file is not None:
        (tmp_path / ".env").write_text(env_file, encoding="utf-8")
    code = (
        "import json, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
        "import score_retrieval as sr; "
        "print(json.dumps(sr.reachable_keys(Path(sys.argv[2]), json.loads(sys.argv[3]))))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPTS), str(tmp_path), json.dumps(environ)],
        capture_output=True, text=True, check=True, env=_clean_env(), cwd=tmp_path,
    )
    theirs = json.loads(out.stdout.strip().splitlines()[-1])
    assert eg.reachable_keys(tmp_path, environ) == theirs


def test_15b_an_anthropic_auth_token_is_a_provider_key(tmp_path):
    assert "ANTHROPIC_AUTH_TOKEN" in eg.PROVIDER_KEYS
    assert "ANTHROPIC_AUTH_TOKEN" in SR_PROVIDER_KEYS
    with pytest.raises(eg.Refusal) as exc:
        eg.refuse_if_keys_reachable(tmp_path, {"ANTHROPIC_AUTH_TOKEN": FIXTURE_VALUE})
    assert str(exc.value) == eg.LABEL_KEY_REACHABLE
    assert FIXTURE_VALUE not in str(exc.value)


@pytest.mark.parametrize("where", ["environ", "env_file"])
@pytest.mark.parametrize("name", SR_PROVIDER_KEYS)
def test_16_a_reachable_key_refuses_under_a_fixed_label(tmp_path, name, where):
    environ = {name: FIXTURE_VALUE} if where == "environ" else {}
    if where == "env_file":
        (tmp_path / ".env").write_text(f"{name}={FIXTURE_VALUE}\n", encoding="utf-8")
    with pytest.raises(eg.Refusal) as exc:
        eg.refuse_if_keys_reachable(tmp_path, environ)
    assert str(exc.value) == eg.LABEL_KEY_REACHABLE
    assert FIXTURE_VALUE not in str(exc.value)


def test_16_no_key_passes(tmp_path):
    assert eg.refuse_if_keys_reachable(tmp_path, {}) is None
