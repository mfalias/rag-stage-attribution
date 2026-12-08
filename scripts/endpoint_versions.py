"""The endpoint's version report (build step 6): endpoint spec §3, annotations 6a and 19a.

version_record() collects one side's record in-process: the interpreter, the platform, the
version of every distribution requirements.txt names, numpy's BLAS and LAPACK name and
version, the sha256 of requirements.txt, the commit and base image digest from the
environment, and the locale's encoding. Every value is whitelisted and shape-checked, so no
library path, document id or query id enters it; a value that cannot be read is null.

compare_versions() names the fields that differ between host and container, and the fields
null on either side, the host's base_image_digest exempt. It never raises: a difference is
reported, never refused (§3).
"""

import hashlib
import locale
import platform
import re
import sys
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path

import numpy as np

CODE_COMMIT_ENV = "CODE_COMMIT"
BASE_IMAGE_DIGEST_ENV = "BASE_IMAGE_DIGEST"
FIELDS = ("python", "platform", "packages", "blas", "lapack", "requirements_sha256",
          "code_commit", "base_image_digest", "preferred_encoding", "utf8_mode")
# Host-only null, and never compared: the host runs from no image (D3).
NOT_COMPARED = ("base_image_digest",)
BACKENDS = ("blas", "lapack")
BACKEND_KEYS = ("name", "version")

_COMMIT = re.compile(r"[0-9a-f]{40}")
_DIGEST = re.compile(r"(?:[^@\s]+@)?(sha256:[0-9a-f]{64})")


def requirement_names(path: Path) -> list[str]:
    """Distribution names from name==version lines, in file order; comments, blank lines
    and lines without == are skipped."""
    names = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" not in line:
            continue
        name = line.split("==", 1)[0].strip()
        if name:
            names.append(name)
    return names


def _packages(path: Path) -> dict[str, str | None] | None:
    """Installed version per named distribution, null when not installed; null as a whole
    when requirements.txt cannot be read. `metadata` is looked up at call time."""
    try:
        names = requirement_names(path)
    except (OSError, UnicodeDecodeError):
        return None
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _file_sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _plain(value) -> str | None:
    """A string kept only when it cannot be a path."""
    if isinstance(value, str) and "/" not in value and "\\" not in value:
        return value
    return None


def _backends(numpy_config: Mapping | None) -> dict[str, dict[str, str | None]]:
    """Each backend's name and version from numpy's build config, and nothing else: the
    config also carries include, lib and pkg-config directories."""
    if numpy_config is None:
        try:
            numpy_config = np.show_config(mode="dicts")
        except Exception:
            numpy_config = None
    deps = numpy_config.get("Build Dependencies") if isinstance(numpy_config, Mapping) else None
    out = {}
    for backend in BACKENDS:
        entry = deps.get(backend) if isinstance(deps, Mapping) else None
        out[backend] = {key: _plain(entry.get(key)) if isinstance(entry, Mapping) else None
                        for key in BACKEND_KEYS}
    return out


def _env_match(environ: Mapping[str, str], name: str, pattern: re.Pattern, group: int) -> str | None:
    value = environ.get(name)
    match = pattern.fullmatch(value) if isinstance(value, str) else None
    return match.group(group) if match else None


def version_record(requirements_path: Path, environ: Mapping[str, str],
                   numpy_config: Mapping | None = None) -> dict:
    """One side's record with exactly FIELDS. numpy_config defaults to
    numpy.show_config(mode="dicts"); only each backend's name and version are kept."""
    backends = _backends(numpy_config)
    return {
        "python": {"implementation": platform.python_implementation(),
                   "version": platform.python_version(),
                   "build": list(platform.python_build())},
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine()},
        "packages": _packages(requirements_path),
        "blas": backends["blas"],
        "lapack": backends["lapack"],
        "requirements_sha256": _file_sha256(requirements_path),
        "code_commit": _env_match(environ, CODE_COMMIT_ENV, _COMMIT, 0),
        "base_image_digest": _env_match(environ, BASE_IMAGE_DIGEST_ENV, _DIGEST, 1),
        "preferred_encoding": locale.getpreferredencoding(False),
        "utf8_mode": sys.flags.utf8_mode,
    }


def _leaves(field: str, value):
    """(name, value) one level down for a dict field, else the field itself."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield f"{field}.{key}", item
    else:
        yield field, value


def compare_versions(host: Mapping, container: Mapping) -> dict[str, list[str]]:
    """{"differ": [...], "null": [...]}, each sorted. Dict fields compare key by key
    ("packages.numpy"); null names carry the side ("host.code_commit"). base_image_digest
    is not compared, and is exempt from the null list on the host side. Never raises."""
    differ: set[str] = set()
    null: set[str] = set()
    try:
        sides = {"host": host if isinstance(host, Mapping) else {},
                 "container": container if isinstance(container, Mapping) else {}}
        for side, record in sides.items():
            for field in FIELDS:
                if side == "host" and field in NOT_COMPARED:
                    continue
                for name, value in _leaves(field, record.get(field)):
                    if value is None:
                        null.add(f"{side}.{name}")
        for field in FIELDS:
            if field in NOT_COMPARED:
                continue
            h, c = sides["host"].get(field), sides["container"].get(field)
            if isinstance(h, Mapping) and isinstance(c, Mapping):
                for key in set(h) | set(c):
                    if h.get(key) != c.get(key):
                        differ.add(f"{field}.{key}")
            elif h != c:
                differ.add(field)
    except Exception:
        # Never raises (§3), and never reads as clean after a fault: whatever was named
        # before it is returned, with compare_failed in the null list.
        null.add("compare_failed")
    return {"differ": sorted(differ), "null": sorted(null)}
