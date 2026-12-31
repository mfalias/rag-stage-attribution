"""Step 6: the version report (tests 57 to 67, with 59a, 59b and 60a).

Synthetic fixtures only: a requirements file under tmp_path with placeholder distribution
names, environ dicts, and a fake numpy build config that carries directory strings. No test
reads the real environment, the repo's requirements.txt, or anything under data/, runs/ or
judging/. Test 60a calls numpy's own build config directly, settling which keys it reports.
"""

from __future__ import annotations

import hashlib
import json
import locale
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import endpoint_app as ea  # noqa: E402
import endpoint_versions as ev  # noqa: E402

COMMIT = "0123456789abcdef" * 2 + "01234567"
DIGEST = "sha256:" + "ab" * 32
FIXTURE_DIR = "/opt/fixture"


def _backend(name: str, version: str) -> dict:
    return {"name": name, "found": True, "version": version, "detection method": "pkgconfig",
            "include directory": f"{FIXTURE_DIR}/include", "lib directory": f"{FIXTURE_DIR}/lib",
            "openblas configuration": "fixture", "pc file directory": f"{FIXTURE_DIR}/pkgconfig"}


FAKE_NUMPY = {"Build Dependencies": {"blas": _backend("fixture-blas", "1.2.3"),
                                     "lapack": _backend("fixture-lapack", "4.5.6")}}
REQUIREMENTS = ("# fixture requirements\nalpha-dist==1.0.0\nbravo_dist==2.0\n\n"
                "charlie==3.1.4  # trailing\n")
INSTALLED = {"alpha-dist": "1.0.0", "bravo_dist": "2.0", "charlie": "3.1.4"}
# The shape pip-compile --generate-hashes writes: continuations, hash lines, via comments.
HASHED = ("# compiled fixture\n"
          "alpha-dist==1.0.0 \\\n"
          "    --hash=sha256:" + "ab" * 32 + " \\\n"
          "    --hash=sha256:" + "cd" * 32 + "\n"
          "    # via -r requirements.in\n"
          "charlie==3.1.4 ; python_version >= \"3\" \\\n"
          "    --hash=sha256:" + "ef" * 32 + "\n"
          "    # via\n"
          "    #   -r requirements.in\n"
          "    #   alpha-dist\n")


def make_record(tmp_path, monkeypatch, *, environ=None, installed=INSTALLED,
                requirements=REQUIREMENTS, numpy_config=FAKE_NUMPY) -> dict:
    """version_record on fixtures; ev's metadata lookup is replaced, nothing else is."""
    def version(name):
        if name in installed:
            return installed[name]
        raise ev.metadata.PackageNotFoundError(name)

    real = ev.metadata
    monkeypatch.setattr(ev, "metadata", SimpleNamespace(
        version=version, PackageNotFoundError=real.PackageNotFoundError))
    path = tmp_path / "requirements.txt"
    if requirements is not None:
        path.write_text(requirements, encoding="utf-8")
    return ev.version_record(path, environ or {}, numpy_config)


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)


def test_57_python_fields_come_from_platform(tmp_path, monkeypatch):
    assert make_record(tmp_path, monkeypatch)["python"] == {
        "implementation": platform.python_implementation(),
        "version": platform.python_version(),
        "build": list(platform.python_build())}


def test_58_platform_fields_come_from_platform(tmp_path, monkeypatch):
    assert make_record(tmp_path, monkeypatch)["platform"] == {
        "system": platform.system(), "release": platform.release(),
        "machine": platform.machine()}


def test_59_packages_follow_the_requirements_file_in_order(tmp_path, monkeypatch):
    record = make_record(tmp_path, monkeypatch)
    assert ev.requirement_names(tmp_path / "requirements.txt") == [
        "alpha-dist", "bravo_dist", "charlie"]
    assert list(record["packages"].items()) == [
        ("alpha-dist", "1.0.0"), ("bravo_dist", "2.0"), ("charlie", "3.1.4")]


def test_59a_a_missing_distribution_is_null(tmp_path, monkeypatch):
    installed = {k: v for k, v in INSTALLED.items() if k != "charlie"}
    assert make_record(tmp_path, monkeypatch, installed=installed)["packages"]["charlie"] is None


def test_59b_hash_lines_and_via_comments_add_no_names(tmp_path, monkeypatch):
    record = make_record(tmp_path, monkeypatch, requirements=HASHED)
    assert ev.requirement_names(tmp_path / "requirements.txt") == ["alpha-dist", "charlie"]
    assert list(record["packages"].items()) == [("alpha-dist", "1.0.0"), ("charlie", "3.1.4")]


def test_60_only_the_backend_name_and_version_are_kept(tmp_path, monkeypatch):
    record = make_record(tmp_path, monkeypatch)
    assert record["blas"] == {"name": "fixture-blas", "version": "1.2.3"}
    assert record["lapack"] == {"name": "fixture-lapack", "version": "4.5.6"}


def test_60a_numpy_reports_blas_and_lapack_name_and_version():
    deps = np.show_config(mode="dicts")["Build Dependencies"]
    for backend in ("blas", "lapack"):
        assert isinstance(deps[backend]["name"], str)
        assert isinstance(deps[backend]["version"], str)


@pytest.mark.parametrize("present", [True, False], ids=["present", "missing"])
def test_61_requirements_sha256_is_over_the_file_bytes(tmp_path, monkeypatch, present):
    record = make_record(tmp_path, monkeypatch, requirements=REQUIREMENTS if present else None)
    expected = hashlib.sha256(REQUIREMENTS.encode("utf-8")).hexdigest() if present else None
    assert record["requirements_sha256"] == expected


@pytest.mark.parametrize("value, expected", [
    (COMMIT, COMMIT), ("abc123", None), (COMMIT.upper(), None), (None, None)],
    ids=["valid", "short", "uppercase", "absent"])
def test_62_code_commit_comes_from_the_environment_shape_checked(
        tmp_path, monkeypatch, value, expected):
    environ = {} if value is None else {ev.CODE_COMMIT_ENV: value}
    assert make_record(tmp_path, monkeypatch, environ=environ)["code_commit"] == expected


@pytest.mark.parametrize("value, expected", [
    (DIGEST, DIGEST), (f"python:3.13-slim@{DIGEST}", DIGEST), ("sha256:xyz", None),
    (None, None)], ids=["digest", "reference", "malformed", "absent"])
def test_63_base_image_digest_comes_from_the_environment_shape_checked(
        tmp_path, monkeypatch, value, expected):
    environ = {} if value is None else {ev.BASE_IMAGE_DIGEST_ENV: value}
    assert make_record(tmp_path, monkeypatch, environ=environ)["base_image_digest"] == expected


def test_64_encoding_fields(tmp_path, monkeypatch):
    record = make_record(tmp_path, monkeypatch)
    assert record["preferred_encoding"] == locale.getpreferredencoding(False)
    assert record["utf8_mode"] == sys.flags.utf8_mode


def test_65_the_record_holds_exactly_the_fields_and_no_path(tmp_path, monkeypatch):
    record = make_record(tmp_path, monkeypatch, environ={ev.CODE_COMMIT_ENV: COMMIT})
    assert set(record) == set(ev.FIELDS)
    text = json.dumps(record)
    assert FIXTURE_DIR not in text and str(tmp_path) not in text
    assert not any("/" in s for s in _strings(record))


def test_66_get_versions_serves_the_record_built_once(monkeypatch):
    record = {"code_commit": COMMIT}
    calls = []
    monkeypatch.setattr(ev, "version_record",
                        lambda path, environ: calls.append(path) or record)
    assert "/versions" in ea.ROUTES
    c = TestClient(ea.build_app(ea.Served([], {}, None, {})))
    first, second = c.get("/versions"), c.get("/versions")
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json() == record
    assert calls == [ea.REQUIREMENTS_PATH]


@pytest.mark.parametrize("error", [OSError, SystemExit], ids=["oserror", "systemexit"])
def test_66a_a_failing_version_record_returns_the_fixed_500(monkeypatch, error):
    def boom(path, environ):
        raise error(f"{FIXTURE_DIR}/requirements.txt")

    monkeypatch.setattr(ev, "version_record", boom)
    r = TestClient(ea.build_app(ea.Served([], {}, None, {}))).get("/versions")
    assert r.status_code == ea.STATUS_INTERNAL
    assert r.json() == {"error": ea.LABEL_INTERNAL}


def _full(**changes) -> dict:
    record = {"python": {"implementation": "CPython", "version": "3.13.5",
                         "build": ["main", "fixture-date"]},
              "platform": {"system": "Linux", "release": "fixture-release", "machine": "arm64"},
              "packages": {"alpha-dist": "1.0.0", "bravo_dist": "2.0"},
              "blas": {"name": "fixture-blas", "version": "1.2.3"},
              "lapack": {"name": "fixture-lapack", "version": "4.5.6"},
              "requirements_sha256": "cd" * 32, "code_commit": COMMIT,
              "base_image_digest": DIGEST, "preferred_encoding": "UTF-8", "utf8_mode": 1}
    record.update(changes)
    return record


HOST = _full(base_image_digest=None)
CASES_67 = [
    ("identical", HOST, _full(), [], []),
    ("package-differs", HOST, _full(packages={"alpha-dist": "1.0.1", "bravo_dist": "2.0"}),
     ["packages.alpha-dist"], []),
    ("null-on-both", _full(base_image_digest=None, code_commit=None), _full(code_commit=None),
     [], ["container.code_commit", "host.code_commit"]),
    ("container-digest-null", HOST, _full(base_image_digest=None),
     [], ["container.base_image_digest"]),
    ("malformed", HOST, {}, None, None),
    ("package-null-on-both",
     _full(base_image_digest=None, packages={"alpha-dist": None, "bravo_dist": "2.0"}),
     _full(packages={"alpha-dist": None, "bravo_dist": "2.0"}),
     [], ["container.packages.alpha-dist", "host.packages.alpha-dist"]),
]


@pytest.mark.parametrize("case, host, container, differ, null", CASES_67,
                         ids=[c[0] for c in CASES_67])
def test_67_compare_names_differences_and_nulls_and_never_raises(
        case, host, container, differ, null):
    result = ev.compare_versions(host, container)
    assert set(result) == {"differ", "null"}
    if case == "malformed":
        assert {f"container.{f}" for f in ev.FIELDS} <= set(result["null"])
        assert "host.base_image_digest" not in result["null"]
    else:
        assert result == {"differ": differ, "null": null}
