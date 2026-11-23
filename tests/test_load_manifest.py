"""Pins for the two load_manifest copies' errors other than SystemExit (item 14).

Each test builds its own manifest under tmp_path; the real corpus manifest is never read.
The exceptions pinned are the current ones: no logic change goes with these tests.
"""

from __future__ import annotations

import json
import locale
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import pool_candidates as pc  # noqa: E402
import pool_document_stats as pds  # noqa: E402


def _call_candidates(path: Path, monkeypatch) -> dict:
    monkeypatch.setattr(pc, "MANIFEST_PATH", path)
    assert pc.MANIFEST_PATH == path, "the real manifest path is still in place"
    return pc.load_manifest()


def _call_document_stats(path: Path, monkeypatch) -> dict:
    return pds.load_manifest(path)


COPIES = pytest.mark.parametrize(
    "load",
    [_call_candidates, _call_document_stats],
    ids=["pool_candidates", "pool_document_stats"],
)


def _raised(load, path: Path, tmp_path: Path, monkeypatch) -> str:
    assert tmp_path in path.parents, "the manifest under test is not under tmp_path"
    with pytest.raises(BaseException) as caught:
        load(path, monkeypatch)
    return f"{type(caught.value).__module__}.{type(caught.value).__qualname__}"


class _ExistsButAbsent(type(Path())):
    """A path whose exists() says yes, for a file removed before it is read."""

    def exists(self, *args, **kwargs) -> bool:
        return True


@COPIES
def test_bad_json_raises_json_decode_error(load, tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "manifest.json"
    path.write_bytes(b"{not json")
    assert _raised(load, path, tmp_path, monkeypatch) == "json.decoder.JSONDecodeError"


@COPIES
def test_unreadable_file_raises_permission_error(load, tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "manifest.json"
    path.write_bytes(b"{}")
    path.chmod(0o000)
    try:
        try:
            path.read_bytes()
        except PermissionError:
            pass
        else:
            pytest.skip("the file stays readable (running as root); nothing to pin")
        raised = _raised(load, path, tmp_path, monkeypatch)
    finally:
        path.chmod(0o600)
    assert raised == "builtins.PermissionError"


@COPIES
def test_directory_raises_is_a_directory_error(load, tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "manifest.json"
    path.mkdir()
    assert _raised(load, path, tmp_path, monkeypatch) == "builtins.IsADirectoryError"


@COPIES
def test_undecodable_bytes_raise_unicode_decode_error(
    load, tmp_path: Path, monkeypatch
) -> None:
    """read_text() has no encoding=, so the locale decides; pinned for UTF-8 only."""
    if locale.getpreferredencoding(False).lower().replace("-", "") != "utf8":
        pytest.skip("the locale's preferred encoding is not UTF-8")
    path = tmp_path / "manifest.json"
    path.write_bytes(b'{"a": "\xff"}')
    assert _raised(load, path, tmp_path, monkeypatch) == "builtins.UnicodeDecodeError"


@COPIES
def test_file_gone_after_exists_raises_file_not_found(
    load, tmp_path: Path, monkeypatch
) -> None:
    path = _ExistsButAbsent(tmp_path / "manifest.json")
    assert _raised(load, path, tmp_path, monkeypatch) == "builtins.FileNotFoundError"


@COPIES
def test_symlink_loop_exits(load, tmp_path: Path, monkeypatch) -> None:
    """Current behaviour, unverified before the first run: exists() is false on a loop."""
    path = tmp_path / "manifest.json"
    other = tmp_path / "other.json"
    path.symlink_to(other)
    other.symlink_to(path)
    assert _raised(load, path, tmp_path, monkeypatch) == "builtins.SystemExit"
