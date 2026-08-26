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
