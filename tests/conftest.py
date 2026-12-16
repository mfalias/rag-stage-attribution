"""Test setup shared by every file in tests/.

scripts/score_retrieval.py replaces socket.socket, socket.create_connection and
socket.getaddrinfo when it is imported (spec section 6.1) and never puts them back. pytest
imports every test file before it runs any test, so from the first test on the whole
process sits behind that guard. The endpoint tests need the real functions: they
install their own guard on top and let loopback traffic through.

This file is loaded before any test module, so it holds the real functions.
"""

import socket

import pytest

_REAL = (socket.socket, socket.create_connection, socket.getaddrinfo)


@pytest.fixture(autouse=True)
def _real_sockets_for_endpoint_tests(request, monkeypatch):
    """Put the real socket functions back for test_endpoint_* files; the guard returns after."""
    if request.module.__name__.startswith("test_endpoint_"):
        monkeypatch.setattr(socket, "socket", _REAL[0])
        monkeypatch.setattr(socket, "create_connection", _REAL[1])
        monkeypatch.setattr(socket, "getaddrinfo", _REAL[2])
