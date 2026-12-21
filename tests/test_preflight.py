"""The pre-flight's four checks must each be observed to fail.

This repo already states the rule the file exists under:

    A check that has never been observed to fail is not known to be a check.

`scripts/preflight.py` is derived from `mimic-iv-omop-etl`'s **as corrected on
2026-08-26**, and the correction is the reason this file is shaped the way it is.
That version's secret check could not fire under any input for the whole life of
the repository, because a Python `re.VERBOSE` pattern was handed to `git grep -E`,
which cannot parse it; `git grep` exited 128 and the caller read empty stdout as
clean. Its tests asserted the *pattern* in Python, where the regex was correct,
and its docstring claimed the traversal was "exercised every time make preflight
runs". **Testing the pattern is not testing the path that carries it.**

So every test here drives `scan_blobs` or a check function against a real
throwaway repository with a real planted defect, and every check is exercised in
both directions. Secret-shaped fixtures are assembled at runtime rather than
written as literals, because `preflight.py` scans every blob in this repo's own
history and a literal here would trip the gate it exists to test.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import preflight as pf  # noqa: E402


def _repo(tmp_path: Path, files: dict[str, str], delete: str | None = None,
          gitignore: str = "data/\n.env\n.env.*\n*.key\n") -> Path:
    (tmp_path / ".gitignore").write_text(gitignore)
    subprocess.run(["git", "init", "-q", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=tmp_path, check=True)
    for name, body in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    subprocess.run(["git", "add", "-A", "-f"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "first"], cwd=tmp_path, check=True)
    if delete is not None:
        subprocess.run(["git", "rm", "-q", delete], cwd=tmp_path, check=True)
        subprocess.run(["git", "commit", "-qm", "second"], cwd=tmp_path, check=True)
    return tmp_path


# --- check 3, the one that was dead in the inherited version ---------------


def test_secret_is_found_after_being_deleted_from_the_working_tree(tmp_path: Path) -> None:
    """The regression test for the defect this file inherits a fix for.

    A key removed in a later commit is still in every clone, so the scan must read
    history rather than the checkout. Driving `check_no_secrets` rather than the
    regex is the point: this fails if the pattern is ever handed to an engine that
    cannot parse it.
    """
    key = "api" + "_key"
    repo = _repo(tmp_path, {"conf.yml": f"{key}: pa-NOTAREALKEY_00000000000000000000\n"},
                 delete="conf.yml")
    assert not (repo / "conf.yml").exists()
    hits = pf.check_no_secrets(repo)
    assert len(hits) == 1, hits
    assert "conf.yml" in hits[0]


def test_secret_check_is_quiet_on_correct_handling(tmp_path: Path) -> None:
    key = "api" + "_key"
    repo = _repo(tmp_path, {
        "client.py": f"{key} = os.environ['VOYAGE_API' + '_KEY']\n",
        "README.md": f"The {key} is environment-only and never committed.\n",
    })
    assert pf.check_no_secrets(repo) == []


def test_secret_check_skips_documentation_placeholders(tmp_path: Path) -> None:
    key = "api" + "key"
    repo = _repo(tmp_path, {"docs.md": f"export VOYAGE_{key.upper()}=YOUR_KEY\n"})
    assert pf.scan_blobs(repo, pf.SECRET_SHAPED, "s") != []
    assert pf.check_no_secrets(repo) == []


def test_placeholder_filter_does_not_swallow_a_real_key() -> None:
    key = "api" + "_key"
    assert not pf._is_placeholder(f"{key}=pa-NOTAREALKEY_00000000000000000000")
    assert pf._is_placeholder(f"{key}=CHANGEME")


def test_build_windows_tests_carry_no_secret_shaped_line() -> None:
    """A tracked test file's current text gives no secret-shaped hit, so edits stop adding allow-list entries."""
    path = pf.ROOT / "tests" / "test_build_windows.py"
    text = path.read_text(encoding="utf-8", errors="replace")
    hits = [n for n, line in enumerate(text.splitlines(), 1)
            if pf.SECRET_SHAPED.search(line) and not pf._is_placeholder(line)]
    assert hits == [], f"secret-shaped lines at {hits}"


# --- check 1, corpus paths --------------------------------------------------


def test_corpus_path_tracked_anywhere_in_history_fails(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"data/federal-register/2024-02175.txt": "text\n"},
                 delete="data/federal-register/2024-02175.txt")
    assert pf.check_paths_never_tracked(repo) != []


def test_the_manifest_itself_is_allowed(tmp_path: Path) -> None:
    """The manifest is REQUIRED to be tracked. A guard that forbids it is worse
    than no guard, because it makes the correct state unshippable."""
    repo = _repo(tmp_path, {"manifests/corpus-manifest.json": '{"documents": []}\n'})
    assert pf.check_paths_never_tracked(repo) == []


# --- check 2, absolute paths ------------------------------------------------


def test_absolute_home_path_in_a_blob_fails(tmp_path: Path) -> None:
    home = "/Us" + "ers/someone/rag/data"
    repo = _repo(tmp_path, {"notes.md": f"corpus lives at {home}\n"})
    assert pf.check_no_absolute_paths(repo) != []


def test_relative_paths_are_fine(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"notes.md": "corpus lives at data/federal-register\n"})
    assert pf.check_no_absolute_paths(repo) == []


# --- check 4, ignore rules --------------------------------------------------


def test_missing_ignore_rules_fail(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"README.md": "x\n"}, gitignore="# nothing ignored\n")
    failures = pf.check_ignore_rules_present(repo)
    assert len(failures) == len(pf.MUST_BE_IGNORED), failures


def test_present_ignore_rules_pass(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"README.md": "x\n"})
    assert pf.check_ignore_rules_present(repo) == []


# --- the whole gate, both directions ---------------------------------------


def test_run_exits_1_on_a_planted_leak(tmp_path: Path) -> None:
    key = "access" + "_token"
    repo = _repo(tmp_path, {"conf.yml": f"{key}: ghp_NOTAREALTOKEN000000\n"}, delete="conf.yml")
    assert pf.run(repo) == 1


def test_run_exits_0_on_a_clean_repo(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"README.md": "clean\n", "manifests/corpus-manifest.json": "{}\n"})
    assert pf.run(repo) == 0


# --- the allow-list (criterion 3), added 2026-12-16 -------------------------
#
# Every test below except the reasons test passes its own allowed mapping, so the
# real entries (a later data commit) cannot change what they test. Fixture shas are
# computed with git in the temporary repository; no sha from this repository's
# history is written here.

ABS_LABEL = "absolute path in history"
SEC_LABEL = "secret-shaped string in history"


def _home_line(tail: str = "rag/data") -> str:
    return "corpus lives at " + "/Us" + "ers/someone/" + tail + "\n"


def _key_line() -> str:
    key = "api" + "_key"
    return f"{key}: pa-NOTAREALKEY_00000000000000000000\n"


def _blob(repo: Path, path: str) -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD:" + path], cwd=repo,
                       capture_output=True, text=True, check=True)
    return r.stdout.strip()


def _absent_sha(repo: Path) -> str:
    """A well-formed blob sha for content that was never committed."""
    r = subprocess.run(["git", "hash-object", "--stdin"], cwd=repo, input="never committed\n",
                       capture_output=True, text=True, check=True)
    return r.stdout.strip()


def test_allowed_absolute_path_blob_does_not_fail(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"notes.md": _home_line()})
    sha = _blob(repo, "notes.md")
    assert pf.check_no_absolute_paths(repo) != []
    allowed = {sha: (1, "fixture: a planted home path")}
    assert pf.check_no_absolute_paths(repo, allowed=allowed) == []


def test_allowed_secret_blob_does_not_fail(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"conf.yml": _key_line()})
    sha = _blob(repo, "conf.yml")
    assert pf.check_no_secrets(repo) != []
    allowed = {sha: (1, "fixture: a planted key-shaped line")}
    assert pf.check_no_secrets(repo, allowed=allowed) == []


def test_unlisted_hit_still_fails_beside_an_allowed_one(tmp_path: Path) -> None:
    """The list narrows the check; it does not switch it off."""
    repo = _repo(tmp_path, {"a.md": _home_line("one"), "b.md": _home_line("two")})
    assert len(pf.check_no_absolute_paths(repo)) == 2
    allowed = {_blob(repo, "a.md"): (1, "fixture: allowed")}
    hits = pf.check_no_absolute_paths(repo, allowed=allowed)
    assert len(hits) == 1, hits
    assert "b.md" in hits[0]
    assert "a.md" not in hits[0]


def test_allow_entry_does_not_cross_checks(tmp_path: Path, capsys) -> None:
    """An entry under one check's label excuses nothing in another check."""
    repo = _repo(tmp_path, {"both.md": _home_line() + _key_line()})
    sha = _blob(repo, "both.md")
    allowed = {ABS_LABEL: {sha: (1, "fixture: allowed for the path check only")}}
    assert pf.run(repo, allowed=allowed) == 1
    captured = capsys.readouterr()
    assert "ok    no absolute paths in history" in captured.out
    assert "FAIL  no secret-shaped strings in history" in captured.out
    assert SEC_LABEL + ":" in captured.err
    assert ABS_LABEL + ":" not in captured.err


def test_stale_entry_fails(tmp_path: Path) -> None:
    """An entry whose blob is not in the scanned history is a claim nobody checks."""
    repo = _repo(tmp_path, {"notes.md": "clean\n"})
    stale = _absent_sha(repo)
    failures = pf.check_no_absolute_paths(repo, allowed={stale: (1, "fixture: stale")})
    assert len(failures) == 1, failures
    assert stale in failures[0]
    assert "not in scanned history" in failures[0]


def test_hit_count_mismatch_fails(tmp_path: Path) -> None:
    """A blob cannot change, so a changed count means the pattern did: re-review."""
    repo = _repo(tmp_path, {"notes.md": _home_line("one") + _home_line("two")})
    sha = _blob(repo, "notes.md")
    failures = pf.check_no_absolute_paths(repo, allowed={sha: (1, "fixture: one hit expected")})
    assert len(failures) == 1, failures
    assert sha in failures[0]
    assert "expected 1, found 2" in failures[0]


def test_malformed_sha_key_fails(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"notes.md": "clean\n"})
    for key in ("a" * 39, "A" * 40):
        failures = pf.check_no_absolute_paths(repo, allowed={key: (1, "fixture: malformed")})
        assert len(failures) == 1, failures
        assert "malformed" in failures[0]


def test_clean_run_prints_allowed_counts(tmp_path: Path, capsys) -> None:
    repo = _repo(tmp_path, {"notes.md": _home_line(), "README.md": "clean\n"})
    allowed = {ABS_LABEL: {_blob(repo, "notes.md"): (1, "fixture: allowed")}}
    assert pf.run(repo, allowed=allowed) == 0
    out = capsys.readouterr().out
    assert "pre-flight clean across all history" in out
    assert "allowed hits 1 in 1 blobs" in out


def test_gate_and_clone_agree(tmp_path: Path, capsys) -> None:
    """Criterion 3 runs the same code at the gate and on the clone. With an allowed
    hit, both runs must reach the same verdict and print the same lines."""
    src = tmp_path / "src"
    src.mkdir()
    repo = _repo(src, {"notes.md": _home_line(), "README.md": "clean\n"})
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", "--no-local", str(repo), str(clone)], check=True)
    allowed = {ABS_LABEL: {_blob(repo, "notes.md"): (1, "fixture: allowed")}}
    assert pf.run(repo, allowed=allowed) == 0
    gate_out = capsys.readouterr().out
    assert pf.run(clone, allowed=allowed) == 0
    clone_out = capsys.readouterr().out
    assert gate_out == clone_out


def test_allowlist_reasons_trip_no_pattern() -> None:
    """preflight.py scans its own blob, so no reason may match either pattern."""
    assert set(pf.ALLOWED) <= {ABS_LABEL, SEC_LABEL}
    for entries in pf.ALLOWED.values():
        for _count, reason in entries.values():
            assert not pf.ABSOLUTE_PATH.search(reason), reason
            assert not pf.SECRET_SHAPED.search(reason), reason


def test_allowed_hits_do_not_use_up_the_hit_cap(tmp_path: Path) -> None:
    """Allowed hits are counted, not collected, so 21 of them leave the 20-hit cap alone."""
    repo = _repo(tmp_path, {"notes.md": "".join(_home_line(f"n{i}") for i in range(21))})
    sha = _blob(repo, "notes.md")
    assert len(pf.check_no_absolute_paths(repo)) == 20
    tally: dict[str, int] = {}
    allowed = {sha: (21, "fixture: more hits than the cap")}
    assert pf.check_no_absolute_paths(repo, allowed=allowed, tally=tally) == []
    assert tally["allowed_hits"] == 21


# --- the allow-list data guard, added 2026-12-16 ---


def test_allowlist_entries_have_a_count_and_a_reason() -> None:
    """Every ALLOWED entry names a full blob sha and carries a positive count and a reason."""
    for label, entries in pf.ALLOWED.items():
        for sha, (count, reason) in entries.items():
            assert pf._SHA40.fullmatch(sha), (label, sha)
            assert isinstance(count, int) and count >= 1, (label, sha)
            assert isinstance(reason, str) and reason.strip(), (label, sha)
