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

from collections.abc import Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

LABEL_BIND_NOT_LITERAL = "refusing to start: the bind address is not a literal IP"
LABEL_PORT_INVALID = "refusing to start: the port is not an integer from 1 to 65535"
LABEL_KEY_REACHABLE = "refusing to start: a provider key is reachable"
BLOCKED_MESSAGE = "network call blocked by the endpoint guard"

PROVIDER_KEYS: tuple[str, ...]  # given its value in round 1's logic commit; test 15 pins it


class Refusal(SystemExit):
    """A refusal under a fixed label.

    The message is the label alone, or "<label>: <count>" when a count is given. It never
    carries an id, a path, a line number, query text or a key value.
    """

    def __init__(self, label: str, count: int | None = None) -> None:
        raise NotImplementedError


class NetworkBlocked(RuntimeError):
    """A connect, connect_ex, create_connection or getaddrinfo the guard refused.

    Raised with BLOCKED_MESSAGE only, never a host or a port.
    """


def install(bind_host: str, port: int) -> None:
    """Install the guard for a server bound to bind_host on port.

    Refuses under LABEL_BIND_NOT_LITERAL when bind_host is not a literal IP, and under
    LABEL_PORT_INVALID when port is a bool, or is not an int from 1 to 65535. The bool
    check comes first, because bool is a subclass of int.
    """
    raise NotImplementedError


def uninstall() -> None:
    """Restore the socket functions install replaced."""
    raise NotImplementedError


def blocked_count() -> int:
    """How many attempts the guard has blocked in this process."""
    raise NotImplementedError


def reachable_keys(root: Path = REPO_ROOT, environ: Mapping[str, str] | None = None) -> list[str]:
    """Names of provider keys reachable in environ or in root/.env, sorted. Names only."""
    raise NotImplementedError


def refuse_if_keys_reachable(
    root: Path = REPO_ROOT, environ: Mapping[str, str] | None = None
) -> None:
    """Raise Refusal(LABEL_KEY_REACHABLE) when any provider key is reachable."""
    raise NotImplementedError
