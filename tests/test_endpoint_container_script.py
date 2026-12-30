"""Task 11: scripts/endpoint_container.py, the committed build and run of the endpoint image.

Every check uses the script's pure functions or its source text, with git and docker stood in.
No test builds or runs an image, and every host config is synthetic, under tmp_path.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"
SCRIPT = SCRIPTS / "endpoint_container.py"
sys.path.insert(0, str(SCRIPTS))
import endpoint_app as ea  # noqa: E402
import endpoint_container as ec  # noqa: E402
import endpoint_guard as eg  # noqa: E402
import endpoint_log as el  # noqa: E402
import preflight as pf  # noqa: E402

HEAD = "c" * 40
TAG = "rag-endpoint:fixture"


class Runner:
    """Stands in for ec.run_command: records every argv and answers the three git calls."""

    def __init__(self, porcelain: str = "", head: str = HEAD) -> None:
        self.calls: list[list[str]] = []
        self.porcelain, self.head = porcelain, head

    def __call__(self, argv, capture=False):
        argv = list(argv)
        self.calls.append(argv)
        out = ""
        if argv[:2] == ["git", "status"]:
            out = self.porcelain
        elif argv[:3] == ["git", "rev-parse", "--short=7"]:
            out = self.head[:7] + "\n"
        elif argv[:2] == ["git", "rev-parse"]:
            out = self.head + "\n"
        return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")

    def docker(self) -> list[list[str]]:
        return [c for c in self.calls if c[0] == "docker"]


def _host_config(tmp_path: Path) -> Path:
    """Two invented artefacts under tmp_path: a file named relatively, a folder named absolutely."""
    (tmp_path / "alpha.bin").write_bytes(b"\0")
    (tmp_path / "bravo").mkdir()
    path = tmp_path / "host-config.json"
    path.write_text(json.dumps({"alpha_file": "alpha.bin", "bravo_tree": str(tmp_path / "bravo")}),
                    encoding="utf-8")
    return path


def _run_argv(tmp_path: Path, with_log: bool) -> list[str]:
    log_dir = None
    if with_log:
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
    host_paths = ec.resolve_host_paths(_host_config(tmp_path))
    return ec.run_argv(host_paths, tmp_path / "container-config.json", TAG, "fixture", 8123, log_dir)


def _after(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == flag]


def test_161_the_script_carries_no_secret_shaped_line_and_no_absolute_path():
    lines = SCRIPT.read_text(encoding="utf-8", errors="replace").splitlines()
    assert [n for n, line in enumerate(lines, 1)
            if pf.SECRET_SHAPED.search(line) and not pf._is_placeholder(line)] == []
    assert [n for n, line in enumerate(lines, 1) if pf.ABSOLUTE_PATH.search(line)] == []


def test_162_the_script_names_no_provider_key_and_no_env_file():
    text = SCRIPT.read_text(encoding="utf-8")
    assert [name for name in eg.PROVIDER_KEYS if name in text] == []
    assert "--env-file" not in text


def test_163_the_variable_names_are_the_endpoints_own():
    assert ec.CONFIG_VAR == ea.CONFIG_ENV
    assert ec.LOG_DIR_VAR == el.LOG_DIR_ENV


@pytest.mark.parametrize("with_log", [False, True])
def test_164_the_only_environment_passed_is_the_config_and_the_log_directory(tmp_path, with_log):
    argv = _run_argv(tmp_path, with_log)
    expected = [f"{ea.CONFIG_ENV}=/config/endpoint-config.json"]
    if with_log:
        expected.append(f"{el.LOG_DIR_ENV}=/logs")
    assert _after(argv, "-e") == expected
    assert not any(a.startswith("--env") for a in argv)


@pytest.mark.parametrize("with_log", [False, True])
def test_165_every_artefact_mount_is_read_only_and_only_logs_is_writable(tmp_path, with_log):
    argv = _run_argv(tmp_path, with_log)
    mounts = _after(argv, "-v")
    read_only = [m for m in mounts if m.endswith(":ro")]
    assert sorted(m.rsplit(":", 2)[1] for m in read_only) == [
        "/config/endpoint-config.json", "/mnt/alpha_file", "/mnt/bravo_tree"]
    writable = [m for m in mounts if not m.endswith(":ro")]
    assert writable == ([f"{tmp_path / 'logs'}:/logs"] if with_log else [])
    assert not any(a in ("--mount", "--volume") for a in argv)


def test_166_the_container_publishes_on_loopback_only_and_runs_read_only(tmp_path):
    argv = _run_argv(tmp_path, False)
    assert _after(argv, "-p") == ["127.0.0.1:8123:8000"]
    assert argv[:3] == ["docker", "run", "-d"] and "--read-only" in argv
    assert _after(argv, "--tmpfs") == ["/tmp"]
    assert argv[-1] == TAG


def test_167_the_container_config_maps_every_host_key_to_mnt_and_is_overwritten(tmp_path):
    host = _host_config(tmp_path)
    (tmp_path / "container-config.json").write_text("stale", encoding="utf-8")
    written = ec.write_container_config(host, ec.resolve_host_paths(host))
    assert written.resolve() == (tmp_path / "container-config.json").resolve()
    assert json.loads(written.read_text(encoding="utf-8")) == {
        "alpha_file": "/mnt/alpha_file", "bravo_tree": "/mnt/bravo_tree"}


@pytest.mark.parametrize("case", ["unreadable", "not_an_object", "bad_name", "missing_path", "own_name"])
def test_168_a_bad_host_config_refuses_and_names_no_path(tmp_path, case):
    path = tmp_path / ("container-config.json" if case == "own_name" else "host-config.json")
    body = {"not_an_object": "[]", "bad_name": json.dumps({"a/b": "alpha.bin"}),
            "missing_path": json.dumps({"alpha_file": "absent.bin"}), "own_name": "{}"}
    if case != "unreadable":
        path.write_text(body[case], encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        ec.resolve_host_paths(path)
    assert str(exc.value).startswith("refused:")
    assert str(tmp_path) not in str(exc.value)


def test_169_build_refuses_on_a_dirty_tree_and_starts_no_docker():
    runner = Runner(porcelain=" M scripts/fixture.py\n")
    with pytest.raises(SystemExit) as exc:
        ec.main(["build"], runner)
    assert str(exc.value).startswith("refused:")
    assert runner.docker() == []


def test_170_build_passes_the_full_head_and_tags_the_short_one():
    runner = Runner()
    assert ec.main(["build"], runner) == 0
    assert runner.docker() == [["docker", "build", "--build-arg", f"CODE_COMMIT={HEAD}",
                                "--tag", f"rag-endpoint:{HEAD[:7]}", "."]]


def test_171_run_through_main_writes_the_config_and_uses_the_computed_tag(tmp_path):
    host = _host_config(tmp_path)
    runner = Runner()
    assert ec.main(["run", "--host-config", str(host), "--log-dir", str(tmp_path),
                    "--name", "fixture"], runner) == 0
    (docker,) = runner.docker()
    assert docker[:2] == ["docker", "run"] and docker[-1] == f"rag-endpoint:{HEAD[:7]}"
    assert _after(docker, "-p") == ["127.0.0.1:8000:8000"]
    assert (tmp_path / "container-config.json").is_file()


def test_172_the_run_container_name_defaults_to_rag_endpoint(tmp_path):
    args = ec.parse_args(["run", "--host-config", str(tmp_path / "host-config.json")])
    assert args.name == "rag-endpoint"


@pytest.mark.parametrize("port", ["0", "65536"])
def test_173_run_refuses_a_port_outside_1_to_65535(tmp_path, port):
    runner = Runner()
    with pytest.raises(SystemExit):
        ec.main(["run", "--host-config", str(_host_config(tmp_path)), "--name", "fixture",
                 "--log-dir", str(tmp_path), "--port", port], runner)
    assert runner.docker() == []


def _docker_option(argv: list[str], flag: str) -> list[str]:
    """flag's values among docker's own options, which end at the image tag. A copy after the
    tag, or one written flag=value, fails here."""
    options = argv[:argv.index(TAG)]
    assert [a for a in argv if a.split("=", 1)[0] == flag] == [flag] * options.count(flag)
    return _after(options, flag)


@pytest.mark.parametrize("with_log", [False, True])
def test_190_the_container_drops_every_capability_and_adds_none(tmp_path, with_log):
    argv = _run_argv(tmp_path, with_log)
    assert _docker_option(argv, "--cap-drop") == ["ALL"]
    assert not any(a.split("=", 1)[0] in ("--cap-add", "--privileged") for a in argv)


@pytest.mark.parametrize("with_log", [False, True])
def test_191_the_container_cannot_gain_new_privileges(tmp_path, with_log):
    argv = _run_argv(tmp_path, with_log)
    assert _docker_option(argv, "--security-opt") == ["no-new-privileges"]


@pytest.mark.parametrize("with_log", [False, True])
def test_192_the_process_count_is_limited_to_256(tmp_path, with_log):
    argv = _run_argv(tmp_path, with_log)
    assert _docker_option(argv, "--pids-limit") == ["256"]


@pytest.mark.parametrize("with_log", [False, True])
def test_193_memory_is_limited_to_3072m_with_no_swap(tmp_path, with_log):
    argv = _run_argv(tmp_path, with_log)
    assert _docker_option(argv, "--memory") == ["3072m"]
    assert _docker_option(argv, "--memory-swap") == ["3072m"]


def test_194_run_refuses_without_a_log_directory_and_writes_nothing(tmp_path):
    runner = Runner()
    with pytest.raises(SystemExit) as exc:
        ec.main(["run", "--host-config", str(_host_config(tmp_path)), "--name", "fixture"], runner)
    assert str(exc.value).startswith("refused:") and "--log-dir" in str(exc.value)
    assert runner.docker() == []
    assert not (tmp_path / "container-config.json").exists()
