#!/usr/bin/env python3
"""Build and run the containerised endpoint (docs/endpoint-spec.md §3; task 11).

build refuses unless the working tree is clean, then builds the image from the repo root with
the full HEAD as CODE_COMMIT, tagged rag-endpoint:<7-character HEAD>. BASE_IMAGE keeps the
Dockerfile's pinned default, which the image records as BASE_IMAGE_DIGEST.

run reads --host-config, a JSON object of artefact name to host path kept untracked, writes
container-config.json beside it mapping each name to /mnt/<name>, and starts the container
detached and read-only, with every artefact and that config mounted read-only. --log-dir
is required, and adds the one writable mount, at /logs. Every run has the same limits, fixed
in this file: no capabilities, no new privileges, at most 256 processes, and 3072 MiB of
memory, no swap.

No provider key is passed in any form: the endpoint refuses to start when one is reachable.
This file holds no artefact path, and no refusal names a path.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE = "rag-endpoint"
DEFAULT_NAME = "rag-endpoint"
CONTAINER_PORT = 8000
MOUNT_ROOT = "/mnt"
CONFIG_TARGET = "/config/endpoint-config.json"
LOG_TARGET = "/logs"
CONFIG_VAR = "ENDPOINT_CONFIG"  # endpoint_app.CONFIG_ENV, pinned by the test
LOG_DIR_VAR = "ENDPOINT_LOG_DIR"  # endpoint_log.LOG_DIR_ENV, pinned by the test
CONTAINER_CONFIG_NAME = "container-config.json"
# Passed on every run, with no option to change them. The two memory values are equal, so
# the container gets no swap.
LIMITS = ("--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "256",
          "--memory", "3072m", "--memory-swap", "3072m")

Runner = Callable[[Sequence[str], bool], subprocess.CompletedProcess]


def run_command(argv: Sequence[str], capture: bool = False) -> subprocess.CompletedProcess:
    """The one place a process starts, from the repo root; the tests stand it in."""
    return subprocess.run(list(argv), cwd=ROOT, capture_output=capture, text=True, check=False)


def _git(runner: Runner, *args: str) -> str:
    done = runner(["git", *args], True)
    if done.returncode != 0:
        raise SystemExit(f"refused: git {args[0]} failed")
    return done.stdout.strip()


def default_tag(runner: Runner) -> str:
    return f"{IMAGE}:{_git(runner, 'rev-parse', '--short=7', 'HEAD')}"


def build_argv(commit: str, tag: str) -> list[str]:
    """docker build of the repo root; BASE_IMAGE is left to the Dockerfile's pinned default."""
    return ["docker", "build", "--build-arg", f"CODE_COMMIT={commit}", "--tag", tag, "."]


def read_host_config(path: Path) -> dict[str, str]:
    """The untracked host config: a non-empty JSON object of artefact name to host path."""
    if path.name == CONTAINER_CONFIG_NAME:
        raise SystemExit(f"refused: the host config cannot be named {CONTAINER_CONFIG_NAME}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise SystemExit("refused: the host config could not be read") from None
    if not isinstance(data, dict) or not data or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
        raise SystemExit("refused: the host config is not an object of names to paths")
    bad = sum(1 for k in data if not k or k in (".", "..") or any(c in k for c in "/:,"))
    if bad:
        raise SystemExit(f"refused: {bad} artefact name(s) cannot name a mount")
    return data


def resolve_host_paths(path: Path) -> dict[str, Path]:
    """Each host path made absolute at run time, a relative one against the host config's folder."""
    base = path.expanduser().resolve().parent
    paths = {}
    for name, value in read_host_config(path).items():
        p = Path(value).expanduser()
        paths[name] = (p if p.is_absolute() else base / p).resolve()
    missing = sum(1 for p in paths.values() if not p.exists())
    if missing:
        raise SystemExit(f"refused: {missing} artefact path(s) do not exist")
    if any(":" in str(p) for p in paths.values()):
        raise SystemExit("refused: an artefact path holds a colon, which a bind mount cannot carry")
    return paths


def container_config(names) -> dict[str, str]:
    return {name: f"{MOUNT_ROOT}/{name}" for name in names}


def write_container_config(host_config: Path, names) -> Path:
    """container-config.json beside the host config, overwritten on every run: a detached
    container keeps it bind-mounted, so it must stay on disk."""
    out = host_config.expanduser().resolve().parent / CONTAINER_CONFIG_NAME
    out.write_text(json.dumps(container_config(names), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def run_argv(host_paths: dict[str, Path], config_file: Path, tag: str, name: str, port: int,
             log_dir: Path | None = None) -> list[str]:
    """docker run, detached and read-only: loopback publish only, every artefact and the
    container config mounted read-only, /logs the one writable mount when log_dir is given,
    and LIMITS always passed."""
    argv = ["docker", "run", "-d", "--name", name, "--read-only", "--tmpfs", "/tmp", *LIMITS,
            "-p", f"127.0.0.1:{port}:{CONTAINER_PORT}", "-e", f"{CONFIG_VAR}={CONFIG_TARGET}"]
    if log_dir is not None:
        argv += ["-e", f"{LOG_DIR_VAR}={LOG_TARGET}"]
    for key, path in host_paths.items():
        argv += ["-v", f"{path}:{MOUNT_ROOT}/{key}:ro"]
    argv += ["-v", f"{config_file}:{CONFIG_TARGET}:ro"]
    if log_dir is not None:
        argv += ["-v", f"{log_dir}:{LOG_TARGET}"]
    return argv + [tag]


def cmd_build(runner: Runner) -> int:
    if _git(runner, "status", "--porcelain"):
        raise SystemExit("refused: the working tree is not clean; build only from a clean tree")
    commit = _git(runner, "rev-parse", "HEAD")
    return runner(build_argv(commit, default_tag(runner)), False).returncode


def cmd_run(args: argparse.Namespace, runner: Runner) -> int:
    if not 1 <= args.port <= 65535:
        raise SystemExit("refused: --port must be an integer from 1 to 65535")
    if args.log_dir is None:
        raise SystemExit("refused: --log-dir is required; the endpoint does not start without one")
    host_paths = resolve_host_paths(args.host_config)
    log_dir = args.log_dir.expanduser().resolve()
    if not log_dir.is_dir():
        raise SystemExit("refused: --log-dir is not a directory")
    config_file = write_container_config(args.host_config, host_paths)
    tag = args.tag or default_tag(runner)
    return runner(run_argv(host_paths, config_file, tag, args.name, args.port, log_dir), False).returncode


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build or run the containerised endpoint (endpoint-spec §3).")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="build the image from a clean tree")
    r = sub.add_parser("run", help="start the endpoint container, detached")
    r.add_argument("--host-config", type=Path, required=True,
                   help="untracked JSON object of artefact name to host path")
    r.add_argument("--tag", default=None, help="image tag; default rag-endpoint:<7-character HEAD>")
    r.add_argument("--name", default=DEFAULT_NAME, help="container name")
    r.add_argument("--port", type=int, default=CONTAINER_PORT, help="loopback port to publish on")
    r.add_argument("--log-dir", type=Path, default=None,
                   help="required: host log directory, mounted writable at /logs")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None, runner: Runner = run_command) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "build":
        return cmd_build(runner)
    return cmd_run(args, runner)


if __name__ == "__main__":
    sys.exit(main())
