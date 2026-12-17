"""The endpoint's network guard and provider-key refusal (build step 5).

Endpoint spec §5.3, annotation of 2026-12-05: the guard allows a connect only to a literal
loopback address, 127.0.0.1 or ::1, on the port given at the entry point, and getaddrinfo
only for a literal loopback address and the literal bind address. A host name, localhost
included, is refused. Every other connect, connect_ex, create_connection and getaddrinfo
is blocked before it reaches the network and counted.

The entry point installs it before fastapi and uvicorn are imported. This module never
imports scripts/score_retrieval.py, whose guard blocks every connection.

Until the generation addendum, the entry point refuses to start when a provider key is
reachable in the environment or in .env (spec §2 and §5.3 annotations). PROVIDER_KEYS and
reachable_keys are this module's own copy of score_retrieval's, pinned by tests 15 and 15a.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket as _socket
from collections.abc import Iterable, Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

LABEL_BIND_NOT_LITERAL = "refusing to start: the bind address is not a literal IP"
LABEL_PORT_INVALID = "refusing to start: the port is not an integer from 1 to 65535"
LABEL_KEY_REACHABLE = "refusing to start: a provider key is reachable"
BLOCKED_MESSAGE = "network call blocked by the endpoint guard"

# Copied from scripts/score_retrieval.py, never imported from it; test 15 compares the two by ast.
PROVIDER_KEYS = ("VOYAGE_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY")

_LOOPBACK = ("127.0.0.1", "::1")
_state: dict = {"originals": None, "socket_class": None, "port": None, "bind": None, "blocked": 0}


class Refusal(SystemExit):
    """A refusal under a fixed label.

    The message is the label alone, or "<label>: <count>" when a count is given. It never
    carries an id, a path, a line number, query text or a key value.
    """

    def __init__(self, label: str, count: int | None = None) -> None:
        super().__init__(label if count is None else f"{label}: {count}")
        self.label = label
        self.count = count


class NetworkBlocked(RuntimeError):
    """A connect, connect_ex, create_connection or getaddrinfo the guard refused.

    Raised with BLOCKED_MESSAGE only, never a host or a port.
    """


def _block() -> None:
    _state["blocked"] += 1
    raise NetworkBlocked(BLOCKED_MESSAGE)


def _connect_allowed(address) -> bool:
    """A literal loopback address on the entry point's port, and nothing else."""
    return (
        isinstance(address, tuple)
        and len(address) >= 2
        and address[0] in _LOOPBACK
        and address[1] == _state["port"]
    )


def _getaddrinfo_allowed(host) -> bool:
    """A literal loopback address or the literal bind address. Names, localhost included, are not."""
    return isinstance(host, str) and host in (*_LOOPBACK, _state["bind"])


def _is_literal_ip(host) -> bool:
    if not isinstance(host, str) or not host:
        return False
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def install(bind_host: str, port: int) -> None:
    """Install the guard for a server bound to bind_host on port.

    Refuses under LABEL_BIND_NOT_LITERAL when bind_host is not a literal IP, and under
    LABEL_PORT_INVALID when port is a bool, or is not an int from 1 to 65535. The bool
    check comes first, because bool is a subclass of int.
    """
    if not _is_literal_ip(bind_host):
        raise Refusal(LABEL_BIND_NOT_LITERAL) from None
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise Refusal(LABEL_PORT_INVALID) from None

    # A second install while guarded keeps the true originals rather than wrapping the guard.
    if _state["socket_class"] is not None and _socket.socket is _state["socket_class"]:
        base_socket, base_create, base_gai = _state["originals"]
    else:
        base_socket, base_create, base_gai = (
            _socket.socket, _socket.create_connection, _socket.getaddrinfo
        )

    class GuardedSocket(base_socket):
        # Allowed connects go through the base class's own method, so a refusal never reaches it.
        def connect(self, address):
            if not _connect_allowed(address):
                _block()
            return super().connect(address)

        def connect_ex(self, address):
            if not _connect_allowed(address):
                _block()
            return super().connect_ex(address)

    def guarded_create_connection(address, *args, **kwargs):
        if not _connect_allowed(address):
            _block()
        return base_create(address, *args, **kwargs)

    def guarded_getaddrinfo(host, *args, **kwargs):
        if not _getaddrinfo_allowed(host):
            _block()
        return base_gai(host, *args, **kwargs)

    _state.update(
        originals=(base_socket, base_create, base_gai),
        socket_class=GuardedSocket, port=port, bind=bind_host,
    )
    _socket.socket = GuardedSocket
    _socket.create_connection = guarded_create_connection
    _socket.getaddrinfo = guarded_getaddrinfo


def uninstall() -> None:
    """Restore the socket functions install replaced."""
    originals = _state["originals"]
    if originals is None:
        return
    _socket.socket, _socket.create_connection, _socket.getaddrinfo = originals
    _state.update(originals=None, socket_class=None, port=None, bind=None)


def blocked_count() -> int:
    """How many attempts the guard has blocked in this process."""
    return _state["blocked"]


def reachable_keys(root: Path = REPO_ROOT, environ: Mapping[str, str] | None = None) -> list[str]:
    """Names of provider keys reachable in environ or in root/.env, sorted. Names only."""
    environ = os.environ if environ is None else environ
    found = {name for name in PROVIDER_KEYS if environ.get(name, "").strip()}
    env_file = root / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.partition("=")
            name = re.sub(r"^\s*export\s+", "", name).strip()
            if sep and name in PROVIDER_KEYS and value.strip().strip("'\""):
                found.add(name)
    return sorted(found)


def refuse_if_keys_reachable(
    root: Path = REPO_ROOT, environ: Mapping[str, str] | None = None
) -> None:
    """Raise Refusal(LABEL_KEY_REACHABLE) when any provider key is reachable."""
    if reachable_keys(root, environ):
        raise Refusal(LABEL_KEY_REACHABLE) from None


def install_client(ports: Iterable[int]) -> None:
    """Install the guard for the compare program's process (build step 8, ruling of 2026-12-08).

    Allows a connect, connect_ex or create_connection only to a literal loopback address,
    127.0.0.1 or ::1, on one of ports, and getaddrinfo only for a literal loopback address.
    A host name, localhost included, is refused. Every other attempt is blocked before it
    reaches the network and counted in blocked_count(). Refuses under LABEL_PORT_INVALID when
    ports is empty, or any port is a bool or not an int from 1 to 65535. uninstall() restores
    the originals. install() is unchanged.
    """
    ports = list(ports)
    if not ports or any(isinstance(p, bool) or not isinstance(p, int) or not 1 <= p <= 65535
                        for p in ports):
        raise Refusal(LABEL_PORT_INVALID) from None
    allowed = frozenset(ports)

    # A second install while guarded keeps the true originals rather than wrapping the guard.
    if _state["socket_class"] is not None and _socket.socket is _state["socket_class"]:
        base_socket, base_create, base_gai = _state["originals"]
    else:
        base_socket, base_create, base_gai = (
            _socket.socket, _socket.create_connection, _socket.getaddrinfo
        )

    def connect_allowed(address) -> bool:
        """A literal loopback address on one of the allowed ports, and nothing else."""
        return (
            isinstance(address, tuple)
            and len(address) >= 2
            and address[0] in _LOOPBACK
            and isinstance(address[1], int)
            and not isinstance(address[1], bool)
            and address[1] in allowed
        )

    class GuardedSocket(base_socket):
        # Allowed connects go through the base class's own method, so a refusal never reaches it.
        def connect(self, address):
            if not connect_allowed(address):
                _block()
            return super().connect(address)

        def connect_ex(self, address):
            if not connect_allowed(address):
                _block()
            return super().connect_ex(address)

    def guarded_create_connection(address, *args, **kwargs):
        if not connect_allowed(address):
            _block()
        return base_create(address, *args, **kwargs)

    def guarded_getaddrinfo(host, *args, **kwargs):
        # A literal loopback address only: no bind address on the client side, no name.
        if not (isinstance(host, str) and host in _LOOPBACK):
            _block()
        return base_gai(host, *args, **kwargs)

    _state.update(
        originals=(base_socket, base_create, base_gai),
        socket_class=GuardedSocket, port=None, bind=None,
    )
    _socket.socket = GuardedSocket
    _socket.create_connection = guarded_create_connection
    _socket.getaddrinfo = guarded_getaddrinfo


LABEL_PROVIDER_HOST_INVALID = "refusing to start: the provider host is not a host name"


def install_generation_client(ports: Iterable[int], provider_host: str) -> None:
    """Install the guard for the generation client's process (endpoint spec §10.5).

    Plan ruling 4a, and the §10.5 annotation of 2026-12-10. Allows a connect or connect_ex
    only to a literal loopback address, 127.0.0.1 or ::1, on one of ports, and to an address
    getaddrinfo returned for provider_host, on port 443; getaddrinfo only for a literal
    loopback address and provider_host. A create_connection proceeds when its target is a
    literal loopback address on one of ports, or provider_host on port 443, and its own
    lookup and connects then meet the rules above. Every other attempt is blocked before it
    reaches the network and counted in blocked_count(). Refuses under LABEL_PORT_INVALID as
    install_client does, and under LABEL_PROVIDER_HOST_INVALID when provider_host is empty,
    a literal IP or localhost. uninstall() restores the originals. install() and
    install_client() are unchanged.
    """
    ports = list(ports)
    if not ports or any(isinstance(p, bool) or not isinstance(p, int) or not 1 <= p <= 65535
                        for p in ports):
        raise Refusal(LABEL_PORT_INVALID) from None
    if (not isinstance(provider_host, str) or not provider_host
            or _is_literal_ip(provider_host) or provider_host.lower() == "localhost"):
        raise Refusal(LABEL_PROVIDER_HOST_INVALID) from None
    allowed = frozenset(ports)
    resolved: set[str] = set()

    # A second install while guarded keeps the true originals rather than wrapping the guard.
    if _state["socket_class"] is not None and _socket.socket is _state["socket_class"]:
        base_socket, base_create, base_gai = _state["originals"]
    else:
        base_socket, base_create, base_gai = (
            _socket.socket, _socket.create_connection, _socket.getaddrinfo
        )

    def loopback_allowed(address) -> bool:
        """A literal loopback address on one of the allowed ports, as install_client."""
        return (
            isinstance(address, tuple)
            and len(address) >= 2
            and address[0] in _LOOPBACK
            and isinstance(address[1], int)
            and not isinstance(address[1], bool)
            and address[1] in allowed
        )

    def connect_allowed(address) -> bool:
        """loopback_allowed, or an address getaddrinfo returned for provider_host, on 443."""
        return loopback_allowed(address) or (
            isinstance(address, tuple)
            and len(address) >= 2
            and address[0] in resolved
            and not isinstance(address[1], bool)
            and address[1] == 443
        )

    class GuardedSocket(base_socket):
        # Allowed connects go through the base class's own method, so a refusal never reaches it.
        def connect(self, address):
            if not connect_allowed(address):
                _block()
            return super().connect(address)

        def connect_ex(self, address):
            if not connect_allowed(address):
                _block()
            return super().connect_ex(address)

    def guarded_create_connection(address, *args, **kwargs):
        # The provider host by name on 443 proceeds (spec §10.5 annotations of 2026-12-10); its
        # own lookup and connects then pass guarded_getaddrinfo and GuardedSocket below.
        by_name = (isinstance(address, tuple) and len(address) >= 2
                   and address[0] == provider_host and not isinstance(address[1], bool)
                   and address[1] == 443)
        if not (loopback_allowed(address) or by_name):
            _block()
        return base_create(address, *args, **kwargs)

    def guarded_getaddrinfo(host, *args, **kwargs):
        # A literal loopback address, or provider_host, whose addresses are recorded.
        if isinstance(host, str) and host in _LOOPBACK:
            return base_gai(host, *args, **kwargs)
        if isinstance(host, str) and host == provider_host:
            results = base_gai(host, *args, **kwargs)
            for result in results:
                resolved.add(result[4][0])
            return results
        _block()

    _state.update(
        originals=(base_socket, base_create, base_gai),
        socket_class=GuardedSocket, port=None, bind=None,
    )
    _socket.socket = GuardedSocket
    _socket.create_connection = guarded_create_connection
    _socket.getaddrinfo = guarded_getaddrinfo
