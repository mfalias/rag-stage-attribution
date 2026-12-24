#!/usr/bin/env python3
"""Leak pre-flight over the whole history. Exit non-zero naming the offender.

Ship criterion 3 requires this run **twice**: as a gate at the shipping commit
immediately before the visibility flip, and as a confirmation against the
anonymous clone immediately afterwards. Both runs are the same code over a
different `--root`, which is why the root is an argument rather than a constant.
A gate and a confirmation that share no implementation are two claims, not one
checked twice.

**Derived from `mimic-iv-omop-etl/scripts/preflight.py` as corrected 2026-08-26,
never from the version before it.** That version handed a Python `re.VERBOSE`
pattern to `git grep -E`. POSIX ERE cannot parse `(?ix)`, embedded whitespace or
`#` comments, so `git grep` exited 128, the caller ignored the return code, read
an empty stdout, and reported clean. The secret check could not fire under any
input for the whole life of that repository, including at its own public flip.
Matching here happens in Python for exactly that reason: there is no second regex
dialect to translate into, so there is nothing to mistranslate.

The other half of that lesson is in this file's tests. Testing the pattern is not
testing the path that carries it, and this repo already wrote the rule down:

    A check that has never been observed to fail is not known to be a check.

Four checks, all over **every blob reachable from every ref** rather than the
working tree, because history is what a clone receives:

1. No corpus path was ever tracked. The corpus is fetched by script and pinned by
   `manifests/corpus-manifest.json`; tracking it would store hundreds of MB to say
   what a checksum says, and text-only extraction is what keeps the public-domain
   claim true of what this repo holds.
2. No absolute home-directory path in any blob. It leaks a machine layout and
   breaks reproduction for a stranger.
3. No secret-shaped string. From 2026-08-26 this repo has a credential for the
   first time: pooling phase 2 embeds the corpus, and the key is environment-only.
4. `data/`, `.env`, `.env.*` and `*.key` are gitignored **right now**, so the next
   commit cannot introduce what checks 1-3 look for retrospectively.

Run: `python3 scripts/preflight.py` (add `--root PATH` for the clone).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# `manifests/corpus-manifest.json` is REQUIRED to be tracked -- it is the record
# that stands in for the corpus -- so this must not match it. What is forbidden is
# corpus *content*: anything under `data/`, any archive, and any path carrying a
# Federal Register document id (`2024-02175`), which is what a stray extracted
# document looks like if one ever lands outside `data/`.
FORBIDDEN_PATHS = re.compile(r"^data/|\.(zip|tar|tgz|gz)$|\b\d{4}-\d{5}\b")

# Assembled, not written literally. This scanner reads every blob in history
# including its own source, so a literal home-directory prefix here would make
# the gate fail on itself. Excusing the scanner from its own scan is how a guard
# stops guarding.
# 2026-12-16: ALLOWED below is the one narrow excuse for a whole blob. It names each
# blob by its exact sha, with an expected hit count and a reason, and excuses no other.
_S = "/"
ABSOLUTE_PATH = re.compile(rf"{_S}Users{_S}|{_S}home{_S}[a-z]")

# Assignment-shaped only, and the value must look like a literal. A bare word
# like "password" is prose and appears legitimately in documentation about not
# committing one. The bare alternative refuses a value followed by `(`, so a
# reference such as `key = load_key()` is correct handling rather than a leak.
SECRET_SHAPED = re.compile(
    r"""(?ix)
    (password|passwd|secret|api[_-]?key|access[_-]?token)\s*[:=]\s*
        (   ['"][A-Za-z0-9_\-+=/.]{6,}['"]
        |   [A-Za-z0-9_\-+=/]{6,}(?![A-Za-z0-9_\-+=/(])
        )
    | AKIA[0-9A-Z]{16}
    | -----BEGIN\s+(RSA|OPENSSH|DSA|EC|PGP)\s+PRIVATE\s+KEY-----
    """
)

# Documentation stand-ins, filtered at match time because a line already in
# history cannot be edited out of it. Shape-based on purpose: an all-caps token
# built from the words a manual uses for "put yours here", which is not what a
# real key looks like.
PLACEHOLDER_VALUE = re.compile(
    r"^(YOUR|MY|THE|A|SOME|CHANGE|CHANGEME|REPLACE|EXAMPLE|SAMPLE|TEST|DUMMY|FAKE"
    r"|PLACEHOLDER|TODO|FIXME|XXX+)[_A-Z0-9]*$"
)

MUST_BE_IGNORED = ("data/", ".env", ".env.local", "anything.key")

# Scan label -> blob sha (40 lowercase hex) -> (expected hits, reason). Empty until a
# reviewed data commit adds entries; main() is the only caller that passes it.
AllowEntry = tuple[int, str]
ALLOWED: dict[str, dict[str, AllowEntry]] = {
    "absolute path in history": {
        "309431fc9ab6ce351263adb6fca0c2ae3f7b697f":
            (1, "prefix list literal in the endpoint log checker"),
        "dff0942daae71bfc921d516635d6fb0c77f631cc":
            (1, "the same prefix list literal, earlier version of the checker"),
        "3d8fddeb02d824b523ac77d70108a2f00a426f27": (2, "test fixtures with a made-up user name"),
        "00ff3b64d07b78fef9a00b69c87587074410ce29": (2, "later version of the test file: the same made-up user name"),
        "8373ed3563bdb854f1022a1bb913c19cb688d850": (1, "test fixture with a made-up user name"),
    },
    "secret-shaped string in history": {
        "ddd0680f5a9942c3c75471d663cb0cb3aec433da": (5, "test fixtures: a dummy environment value"),
        "59b9f6cc8b1bf5140126dde96f2da3fa96c66806":
            (2, "the same dummy value, earlier version of the test file"),
        "2c3e7399d9ea7947499fe319ecc86e300df7f820":
            (1, "the same dummy value, earlier version of the test file"),
        "b88bd39df6751d9b7b5ba7e206bb6e60f65d399e": (
            1,
            "public meeting-notice text quoted in the k10 dev run record, not a credential of ours",
        ),
        "9a9444804e9392d977d3e64e702842e06507d5c0": (
            1,
            "public meeting-notice text quoted in the k5 dev run record, not a credential of ours",
        ),
        "9bcbbcae63f69c2347f73057ee2ae2f1792303e6":
            (5, "later version of the test file: the same dummy environment value"),
    },
}
_SHA40 = re.compile(r"[0-9a-f]{40}")


def _is_placeholder(line: str) -> bool:
    """True when the only secret-shaped thing on the line is a manual's stand-in."""
    m = SECRET_SHAPED.search(line)
    if m is None:
        return False
    value = (m.group(2) or "").strip("'\"")
    return bool(value) and bool(PLACEHOLDER_VALUE.match(value))


def git(root: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if r.returncode != 0 and not r.stdout:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def iter_blobs(root: Path) -> list[tuple[str, str]]:
    """Every (sha, path) blob reachable from every ref."""
    candidates: list[tuple[str, str]] = []
    for line in git(root, "rev-list", "--objects", "--all").splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2 and parts[1].strip():
            candidates.append((parts[0], parts[1]))
    if not candidates:
        return []
    checked = subprocess.run(
        ["git", "cat-file", "--batch-check"],
        cwd=root,
        capture_output=True,
        text=True,
        input="\n".join(sha for sha, _ in candidates),
    ).stdout.splitlines()
    # strict: a short reply means blobs went unscanned, and a guard that quietly
    # scans fewer objects than it was given is the failure this file exists to
    # avoid inheriting. Raise rather than truncate.
    return [
        (sha, path)
        for (sha, path), meta in zip(candidates, checked, strict=True)
        if " blob " in meta
    ]


def scan_blobs(
    root: Path,
    pattern: re.Pattern[str],
    label: str,
    ignore: Callable[[str], bool] | None = None,
    allowed: Mapping[str, AllowEntry] | None = None,
    tally: dict[str, int] | None = None,
) -> list[str]:
    """Match a pattern against every blob in every reachable commit, in Python.

    A blob in ``allowed`` fails only when its full hit count differs from its entry;
    its hits are counted, not listed, so the cap of 20 applies to unallowed hits
    alone. An entry under a malformed key, or for a blob not scanned, fails.
    """
    entries: dict[str, AllowEntry] = {}
    problems: list[str] = []
    for key, entry in (allowed or {}).items():
        if _SHA40.fullmatch(key):
            entries[key] = entry
        else:
            problems.append(f"{label}: malformed allow-list key {key!r}")
    blobs = iter_blobs(root)
    scanned = {sha for sha, _ in blobs}
    found = dict.fromkeys(entries, 0)
    hits: list[str] = []
    for sha, path in blobs:
        if len(hits) >= 20 and sha not in entries:
            if not entries:
                break
            continue
        raw = subprocess.run(
            ["git", "cat-file", "blob", sha], cwd=root, capture_output=True
        ).stdout
        if b"\0" in raw[:8000]:
            continue
        for lineno, line in enumerate(raw.decode("utf-8", "replace").splitlines(), 1):
            if not pattern.search(line):
                continue
            if ignore is not None and ignore(line):
                continue
            if sha in entries:
                found[sha] += 1
            elif len(hits) < 20:
                hits.append(f"{label}: {sha[:8]}:{path}:{lineno}: {line.strip()[:110]}")
    passed_hits = passed_blobs = 0
    for sha, (expected, _reason) in sorted(entries.items()):
        if sha not in scanned:
            problems.append(
                f"{label}: allow-list entry {sha} is for a blob not in scanned history"
            )
        elif found[sha] != expected:
            problems.append(
                f"{label}: allow-list entry {sha} expected {expected}, found {found[sha]}"
            )
        else:
            passed_hits += found[sha]
            passed_blobs += 1
    if tally is not None:
        tally["allowed_hits"] = tally.get("allowed_hits", 0) + passed_hits
        tally["allowed_blobs"] = tally.get("allowed_blobs", 0) + passed_blobs
    return hits + problems


def check_paths_never_tracked(root: Path) -> list[str]:
    seen = {p for p in git(root, "log", "--all", "--pretty=format:", "--name-only").splitlines() if p}
    return [
        f"corpus-shaped path was tracked at some point in history: {p}"
        for p in sorted(seen)
        if FORBIDDEN_PATHS.search(p)
    ]


def check_no_absolute_paths(
    root: Path,
    allowed: Mapping[str, AllowEntry] | None = None,
    tally: dict[str, int] | None = None,
) -> list[str]:
    return scan_blobs(root, ABSOLUTE_PATH, "absolute path in history", None, allowed, tally)


def check_no_secrets(
    root: Path,
    allowed: Mapping[str, AllowEntry] | None = None,
    tally: dict[str, int] | None = None,
) -> list[str]:
    return scan_blobs(
        root, SECRET_SHAPED, "secret-shaped string in history", _is_placeholder, allowed, tally
    )


def check_ignore_rules_present(root: Path) -> list[str]:
    failures = []
    for entry in MUST_BE_IGNORED:
        probe = entry + "probe" if entry.endswith("/") else entry
        r = subprocess.run(
            ["git", "check-ignore", "-q", probe], cwd=root, capture_output=True
        )
        if r.returncode != 0:
            failures.append(f"{entry} is not gitignored — the next commit could track it")
    return failures


def run(root: Path, allowed: Mapping[str, Mapping[str, AllowEntry]] | None = None) -> int:
    allowed = {} if allowed is None else allowed
    tally = {"allowed_hits": 0, "allowed_blobs": 0}
    abs_list = allowed.get("absolute path in history")
    sec_list = allowed.get("secret-shaped string in history")
    checks = [
        ("no corpus path ever tracked", check_paths_never_tracked),
        ("no absolute paths in history", lambda r: check_no_absolute_paths(r, abs_list, tally)),
        ("no secret-shaped strings in history", lambda r: check_no_secrets(r, sec_list, tally)),
        ("ignore rules in place", check_ignore_rules_present),
    ]
    failures: list[str] = []
    blobs = len(iter_blobs(root))
    for name, fn in checks:
        found = fn(root)
        print(f"{'FAIL' if found else 'ok  '}  {name}")
        failures.extend(found)
    summary = f"allowed hits {tally['allowed_hits']} in {tally['allowed_blobs']} blobs"

    if failures:
        print("\nPRE-FLIGHT FAILED — nothing should be pushed or flipped.\n", file=sys.stderr)
        print(summary, file=sys.stderr)
        for f in failures:
            print(f"  {f}", file=sys.stderr)
        return 1
    # The blob count is printed because a silent clean and a clean over nothing
    # read identically otherwise, which is precisely how the inherited version
    # hid for its whole life.
    print(f"\npre-flight clean across all history ({blobs} blobs scanned); {summary}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Leak pre-flight over the whole history.")
    p.add_argument(
        "--root",
        default=str(ROOT),
        help="repository to scan; point it at the anonymous clone for criterion 3(b)",
    )
    return run(Path(p.parse_args().root), allowed=ALLOWED)


if __name__ == "__main__":
    raise SystemExit(main())
