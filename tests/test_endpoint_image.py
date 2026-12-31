"""Step 7: the image definition (tests 68 to 77, with 68a, 71a and 74a to 74c).

These read the Dockerfile, .dockerignore and the requirements files as text, and the running
interpreter's installed distribution metadata. Test 71 imports endpoint_app in a
subprocess to list the scripts it loads; test 71a parses only the scripts the Dockerfile
copies. No test builds or runs an image, and nothing under data/, runs/ or judging/ is read.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"
DOCKERFILE = REPO / "Dockerfile"
DOCKERIGNORE = REPO / ".dockerignore"
REQUIREMENTS = REPO / "requirements.txt"  # the compiled lock
REQUIREMENTS_IN = REPO / "requirements.in"
REQUIREMENTS_TEST = REPO / "requirements-test.txt"
sys.path.insert(0, str(SCRIPTS))
import endpoint_guard as eg  # noqa: E402

BASE_IMAGE = ("python:3.14.11-slim@sha256:"
              "6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0")
ENTRYPOINT = ["python", "/app/scripts/endpoint_app.py", "--host", "0.0.0.0", "--port", "8000"]
INSTALL_FLAGS = "--require-hashes --no-deps --only-binary=:all:"
_HASH = re.compile(r"sha256:[0-9a-f]{64}")


def _instructions() -> list[tuple[str, str]]:
    """(KEYWORD, rest) per logical Dockerfile line; comments and blanks skipped,
    backslash continuations joined."""
    logical, buf = [], ""
    for raw in DOCKERFILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not buf and (not line or line.startswith("#")):
            continue
        if line.endswith("\\"):
            buf += line[:-1].strip() + " "
            continue
        logical.append(buf + line)
        buf = ""
    if buf:
        logical.append(buf.strip())
    out = []
    for item in logical:
        keyword, _, rest = item.partition(" ")
        out.append((keyword.upper(), rest.strip()))
    return out


def _copied_scripts() -> list[str]:
    """Filenames the Dockerfile copies from scripts/, in COPY order."""
    names = []
    for keyword, rest in _instructions():
        if keyword == "COPY":
            for source in rest.split()[:-1]:
                if source.startswith("scripts/"):
                    names.append(Path(source).name)
    return names


def _env() -> dict[str, str]:
    env = {}
    for keyword, rest in _instructions():
        if keyword == "ENV":
            for pair in rest.split():
                key, _, value = pair.partition("=")
                env[key] = value
    return env


def _clean_env() -> dict[str, str]:
    return {"PATH": os.environ.get("PATH", ""), "PYTHONUTF8": "1"}


def test_68_the_base_image_is_pinned_by_digest_and_redeclared_after_from():
    ins = _instructions()
    assert ins[0] == ("ARG", f"BASE_IMAGE={BASE_IMAGE}")
    froms = [i for i, (k, _) in enumerate(ins) if k == "FROM"]
    assert len(froms) == 1 and ins[froms[0]][1] == "${BASE_IMAGE}"
    assert ("ARG", "BASE_IMAGE") in ins[froms[0] + 1:]


def test_68a_the_running_python_and_the_base_image_share_major_and_minor():
    tag = _instructions()[0][1].removeprefix("BASE_IMAGE=python:")
    assert tag.split(".")[:2] == [str(part) for part in sys.version_info[:2]]


def test_69_env_records_the_base_image_and_commit_and_sets_utf8_mode():
    ins = _instructions()
    after_from = ins[[k for k, _ in ins].index("FROM") + 1:]
    assert ("ARG", "CODE_COMMIT") in after_from
    env = _env()
    assert env["BASE_IMAGE_DIGEST"] == "${BASE_IMAGE}"
    assert env["CODE_COMMIT"] == "${CODE_COMMIT}"
    assert env["PYTHONUTF8"] == "1"


def test_70_requirements_are_copied_to_app_and_installed_no_deps_then_checked():
    ins = _instructions()
    copy = ins.index(("COPY", "requirements.txt /app/requirements.txt"))
    runs = [i for i, (k, r) in enumerate(ins)
            if k == "RUN" and f"pip install {INSTALL_FLAGS} -r /app/requirements.txt" in r]
    assert len(runs) == 1 and runs[0] > copy
    assert "pip check" in ins[runs[0]][1]


CLOSURE = """
import json, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import endpoint_app
names = sorted(Path(m.__file__).name for m in list(sys.modules.values())
               if getattr(m, "__file__", None) and Path(m.__file__).resolve().parent == root)
print(json.dumps(names))
"""


def test_71_the_copy_list_equals_the_scripts_endpoint_app_loads(tmp_path):
    out = subprocess.run([sys.executable, "-c", CLOSURE, str(SCRIPTS)],
                         capture_output=True, text=True, check=True, env=_clean_env(),
                         cwd=tmp_path)
    loaded = json.loads(out.stdout.strip().splitlines()[-1])
    assert sorted(_copied_scripts()) == loaded


def test_71a_every_script_a_copied_script_imports_is_copied():
    copied = set(_copied_scripts())
    script_names = {p.name for p in SCRIPTS.glob("*.py")}  # filenames only; nothing is read
    missing = set()
    for name in sorted(copied):
        tree = ast.parse((SCRIPTS / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules = [node.module]
            else:
                continue
            for module in modules:
                filename = module.split(".")[0] + ".py"
                if filename in script_names and filename not in copied:
                    missing.add(filename)
    assert sorted(missing) == []


def test_72_no_provider_key_or_env_file_in_any_layer():
    banned = (*eg.PROVIDER_KEYS, "API_KEY", ".env")
    for keyword, rest in _instructions():
        if keyword in ("ARG", "ENV", "COPY", "ADD", "RUN"):
            for word in banned:
                assert word not in rest


def test_73_dockerignore_excludes_everything_then_admits_only_what_is_copied():
    patterns = [line.strip() for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.strip().startswith("#")]
    assert patterns[0] == "*"
    assert all(p.startswith("!") for p in patterns[1:])
    admitted = {p[1:] for p in patterns[1:]}
    assert admitted == {"requirements.txt"} | {f"scripts/{n}" for n in _copied_scripts()}


def _entries(path: Path) -> dict[str, tuple[str, str, list[str]]]:
    """{canonical name: (name, version, hashes)} per requirement; comments and blanks
    skipped, backslash continuations joined."""
    entries, buf = {}, ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line.endswith("\\"):
            buf += line[:-1].strip() + " "
            continue
        logical, buf = (buf + line).strip(), ""
        if not logical:
            continue
        text, *hashes = re.split(r"\s+--hash=", logical)
        requirement = Requirement(text)
        specs = list(requirement.specifier)
        assert len(specs) == 1 and specs[0].operator == "==" and "*" not in specs[0].version, (
            "every requirement is an exact == pin")
        canonical = canonicalize_name(requirement.name)
        assert canonical not in entries, "every distribution is pinned once"
        entries[canonical] = (requirement.name, specs[0].version, hashes)
    assert not buf, "the file ends inside a continuation"
    return entries


def _pins(path: Path = REQUIREMENTS) -> dict[str, tuple[str, str]]:
    return {canonical: (name, version)
            for canonical, (name, version, _) in _entries(path).items()}


def test_74_pins_match_installed_versions_and_close_over_their_requirements():
    pins = _pins()
    wrong, unpinned = [], set()
    for canonical, (name, version) in sorted(pins.items()):
        dist = metadata.distribution(name)
        if dist.version != version:
            wrong.append(canonical)
        for spec in dist.requires or []:
            requirement = Requirement(spec)
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
            if canonicalize_name(requirement.name) not in pins:
                unpinned.add(canonicalize_name(requirement.name))
    assert wrong == []
    assert sorted(unpinned) == []


def test_74a_every_pin_in_the_lock_has_a_sha256_hash():
    entries = _entries(REQUIREMENTS)
    assert entries
    bare = [canonical for canonical, (_, _, hashes) in sorted(entries.items())
            if not hashes or not all(_HASH.fullmatch(h) for h in hashes)]
    assert bare == []


def test_74b_the_direct_pins_match_the_lock():
    direct, lock = _pins(REQUIREMENTS_IN), _pins()
    assert direct
    differ = [canonical for canonical, (_, version) in sorted(direct.items())
              if canonical not in lock or lock[canonical][1] != version]
    assert differ == []


def test_74c_the_test_pins_are_installed_complete_and_separate_from_the_lock():
    # Exact pins are asserted in _entries. Complete: every requirement is pinned here or in the lock.
    pins, lock = _pins(REQUIREMENTS_TEST), _pins()
    assert "pytest" in pins
    assert sorted(set(pins) & set(lock)) == []
    wrong, unpinned = [], set()
    for canonical, (name, version) in sorted(pins.items()):
        dist = metadata.distribution(name)
        if dist.version != version:
            wrong.append(canonical)
        for spec in dist.requires or []:
            requirement = Requirement(spec)
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
            required = canonicalize_name(requirement.name)
            if required not in pins and required not in lock:
                unpinned.add(required)
    assert wrong == []
    assert sorted(unpinned) == []


def test_75_the_entrypoint_serves_on_all_interfaces_at_8000_in_exec_form():
    ins = _instructions()
    entry = [rest for keyword, rest in ins if keyword == "ENTRYPOINT"]
    assert len(entry) == 1 and json.loads(entry[0]) == ENTRYPOINT
    assert ("EXPOSE", "8000") in ins


def test_76_the_build_imports_endpoint_app_after_the_scripts_are_copied():
    ins = _instructions()
    copies = [i for i, (k, r) in enumerate(ins) if k == "COPY" and "scripts/" in r]
    checks = [i for i, (k, r) in enumerate(ins) if k == "RUN" and "import endpoint_app" in r]
    assert copies and checks and min(checks) > max(copies)


def test_77_the_image_runs_as_a_non_root_user():
    users = [rest for keyword, rest in _instructions() if keyword == "USER"]
    assert users and users[-1] == "65534:65534"
