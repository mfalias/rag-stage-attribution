"""Tests for `scripts/count_holdout_positions.py`, the holdout-position count.

Design: decisions/portfolio.md in the vault, the 2026-10-28 entry on the holdout-position
count program (amended 2026-10-29), with the field definitions and test rulings of
2026-11-03. Every id here is a synthetic sentinel in neither real id format. Named
temporary roots only (mkdtemp, removed afterwards): no key and no network. A deny gate,
active for every test that uses the fixture root, raises on any open or listing under the
real runs/, suites/, labels/, judging/, data/, manifests/ and docs/ directories and the
repo-root .env, and the fixture's teardown fails the test if it fired. The tests print
nothing; runs pass --show-capture=no.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

RUN_ID = "2026-11-03-holdout-positions"
PLACEHOLDER = "[redacted: holdout-only]"
TOP_KEYS = ("run_id", "spec", "created_utc", "code_commit", "code_dirty", "system", "params",
            "suite", "labels", "k_values", "cost", "rankings", "metrics")
COUNT_FIELDS = ("dev_queries", "topk_positions", "positions_holdout_only", "queries_with_any",
                "queries_shorter_than_k")

DEV = ["SENTQ-DEV-A", "SENTQ-DEV-B", "SENTQ-DEV-C"]
NON_DEV = ["SENTQ-OUT-X", "SENTQ-OUT-Y"]
OVERRIDE_Q, OVERRIDE_D = "SENTQ-OUT-Z", "SENTD-099"
MESSAGE_SENTINEL = "SENTMSG-NOT-FOR-OUTPUT"
KEY_VALUE_SENTINEL = "sentinel-not-a-key"


def _d(n: int) -> str:
    return f"SENTD-{n:03d}"


# (query, doc, grade). Holdout-only: doc 1 (outside only) and doc 2 (outside only, grade 0).
# Not holdout-only: doc 3 (outside and inside), docs 4 and 5 (inside only).
FROZEN = [(NON_DEV[0], _d(1), 2), (NON_DEV[1], _d(2), 0), (NON_DEV[0], _d(3), 1),
          (DEV[0], _d(3), 2), (DEV[1], _d(4), 1), (DEV[2], _d(5), 0)]


def _r(*ns: int) -> list:
    return [[_d(n), round(1.0 - i * 0.05, 2)] for i, n in enumerate(ns)]


RANKINGS = {
    "bm25": {DEV[0]: _r(1, 3, 4, 6, 7, 8, 9, 10, 11, 2),
             DEV[1]: _r(4, 6, 2, 7, 8, 9, 10, 11, 12, 13),
             DEV[2]: _r(5, 6, 7, 8, 9, 10, 1)},              # seven entries: shorter than 10
    "dense": {DEV[0]: _r(6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
              DEV[1]: _r(2, 1, 6, 7, 8, 9, 10, 11, 12, 13),
              DEV[2]: _r(6, 7, 8, 9, 10, 11, 12, 13, 14, 15)},
}


def _c(*values: int) -> dict:
    return dict(zip(COUNT_FIELDS, values))


# Hand-computed from the field definitions ruled 2026-11-03.
EXPECTED = {"bm25": {"5": _c(3, 15, 2, 2, 0), "10": _c(3, 27, 4, 3, 1)},
            "dense": {"5": _c(3, 15, 2, 1, 0), "10": _c(3, 30, 2, 1, 0)}}


# The audit pattern of tests/test_stage2_rebuild.py, record only: one gated hook.
_AUDIT: dict = {"active": False, "root": None, "touched": []}


def _audit(event: str, args: tuple) -> None:
    if not _AUDIT["active"] or event not in ("open", "os.listdir", "os.scandir", "glob.glob"):
        return
    target = args[0] if args else None
    if isinstance(target, (str, bytes, os.PathLike)):
        path = os.path.realpath(os.fsdecode(target))
        root = os.path.realpath(_AUDIT["root"])
        if path == root or path.startswith(root + os.sep):
            _AUDIT["touched"].append(path)


sys.addaudithook(_audit)


# The deny gate (desktop 35): separate state from _AUDIT. It raises on any open or listing
# under the real repo's data directories and .env, with a fixed message carrying no path.
DENY_MESSAGE = "deny gate: an open or listing under a protected repo path"
_PROTECTED = tuple(os.path.realpath(REPO_ROOT / name) for name in
                   ("runs", "suites", "labels", "judging", "data", "manifests", "docs", ".env"))
_DENY: dict = {"active": False, "fired": 0}


def _deny(event: str, args: tuple) -> None:
    if not _DENY["active"] or event not in ("open", "os.listdir", "os.scandir", "glob.glob"):
        return
    target = args[0] if args else None
    if isinstance(target, (str, bytes, os.PathLike)):
        path = os.path.realpath(os.fsdecode(target))
        if any(path == p or path.startswith(p + os.sep) for p in _PROTECTED):
            _DENY["fired"] += 1
            raise PermissionError(DENY_MESSAGE)


sys.addaudithook(_deny)


@pytest.fixture
def mods():
    """The module under test first, so until it exists every test errors at setup with the
    same ModuleNotFoundError and no other scripts/ module is imported by this file."""
    import count_holdout_positions as chp
    import freeze_suites
    import label_overrides
    import passage_windows
    import score_retrieval
    return SimpleNamespace(chp=chp, sr=score_retrieval, fs=freeze_suites,
                           lo=label_overrides, pw=passage_windows)


def _record(system: str, run_id: str, dev_hash: str) -> dict:
    return {"run_id": run_id, "spec": "docs/retrieval-eval-spec.md",
            "created_utc": "2026-09-23T00:00:00+00:00", "code_commit": "0" * 40,
            "code_dirty": False, "system": system, "params": {},
            "suite": {"content_hash": dev_hash, "n_queries": len(DEV), "name": "dev"},
            "labels": {"frozen_sha256": "f", "overrides_sha256": "o"}, "k_values": [10, 5],
            "cost": {"model_calls": 0, "network_attempts": 0, "spend_usd": 0.0},
            "rankings": RANKINGS[system], "metrics": {}}


@pytest.fixture
def fx(mods, monkeypatch):
    """A named temporary repo root with both ranking records, both suite files, the frozen
    labels and an empty override file, every path constant patched into it and every
    provider key cleared, with the deny gate active for the test body. mkdtemp made the
    root, so it is removed afterwards; a gate that fired fails the test at teardown."""
    m = mods
    _DENY.update(active=False, fired=0)
    root = Path(tempfile.mkdtemp(prefix="test-count-holdout-positions-"))
    try:
        suites, labels, runs = root / "suites", root / "labels", root / "runs"
        suites.mkdir()
        labels.mkdir()
        dev_hash = m.fs.suite_hash(DEV)
        (suites / "dev.json").write_text(json.dumps(
            {"suite": "dev", "query_ids": DEV, "content_hash": dev_hash}))
        (suites / "holdout.json").write_text(json.dumps(
            {"suite": "holdout", "query_ids": NON_DEV, "content_hash": m.fs.suite_hash(NON_DEV)}))
        frozen = labels / "relevance-labels.jsonl"
        frozen.write_text("".join(json.dumps({"query_id": q, "doc_id": d, "label": g}) + "\n"
                                  for q, d, g in FROZEN))
        overrides = labels / "label-corrections-post-freeze.jsonl"
        overrides.write_text("")
        for system, run_id in m.pw.RANKING_RUNS.items():
            (runs / run_id).mkdir(parents=True)
            (runs / run_id / "run.json").write_text(
                json.dumps(_record(system, run_id, dev_hash), indent=2) + "\n")
        (root / "docs" / "windows").mkdir(parents=True)
        monkeypatch.setattr(m.chp, "ROOT", root)
        monkeypatch.setattr(m.sr, "ROOT", root)
        monkeypatch.setattr(m.sr, "RUNS", runs)
        monkeypatch.setattr(m.sr, "NETWORK_ATTEMPTS", 0)
        monkeypatch.setattr(m.fs, "DEV_OUT", suites / "dev.json")
        monkeypatch.setattr(m.fs, "HOLDOUT_OUT", suites / "holdout.json")
        monkeypatch.setattr(m.fs, "LABELS_OUT", frozen)
        monkeypatch.setattr(m.fs, "LABELS_SHA256", hashlib.sha256(frozen.read_bytes()).hexdigest())
        monkeypatch.setattr(m.lo, "OVERRIDES", overrides)
        for name in m.sr.PROVIDER_KEYS:
            monkeypatch.delenv(name, raising=False)
        _DENY.update(active=True, fired=0)
        yield SimpleNamespace(root=root, runs=runs, frozen=frozen, overrides=overrides,
                              dev=suites / "dev.json", m=m)
    finally:
        _DENY["active"] = False
        fired = _DENY["fired"]
        shutil.rmtree(root)
    assert fired == 0, f"deny gate fired {fired} time(s)"


# --- helpers ---------------------------------------------------------------------------

def _run(fx, run_id: str = RUN_ID) -> int:
    return fx.m.chp.main(["--run-id", run_id])


def _record_path(fx, run_id: str = RUN_ID) -> Path:
    return fx.root / "docs" / "windows" / run_id / "count.json"


def _read_record(fx, run_id: str = RUN_ID) -> dict:
    return json.loads(_record_path(fx, run_id).read_text())


def _files(root: Path) -> dict:
    if not root.exists():
        return {}
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _edit(fx, system: str, change) -> None:
    path = fx.runs / fx.m.pw.RANKING_RUNS[system] / "run.json"
    record = json.loads(path.read_text())
    change(record)
    path.write_text(json.dumps(record, indent=2) + "\n")


def _key_line(fx, i: int = 0) -> str:
    return f"{fx.m.sr.PROVIDER_KEYS[i]}={KEY_VALUE_SENTINEL}\n"


def _sentinels() -> list:
    ids = set(DEV) | set(NON_DEV) | {OVERRIDE_Q, OVERRIDE_D} | {d for _, d, _ in FROZEN}
    ids |= {e[0] for runs in RANKINGS.values() for r in runs.values() for e in r}
    return sorted(ids)


def _hits(texts, needles) -> int:
    return sum(t.count(n) for t in texts for n in needles)


def _assert_no_leaks(fx, texts) -> None:
    n = _hits(texts, _sentinels() + [MESSAGE_SENTINEL, KEY_VALUE_SENTINEL])
    assert n == 0, f"{n} fixture id occurrence(s) in output or record"
    p = _hits(texts, [str(fx.root), os.path.realpath(fx.root)])
    assert p == 0, f"{p} fixture path occurrence(s) in output or record"


def _assert_no_unscoreable(fx, texts) -> None:
    # Read at run time; never written here. Only a count reaches the assertion.
    ids = {x for pair in fx.m.pw.UNSCOREABLE for x in pair}
    n = _hits(texts, ids)
    assert n == 0, f"{n} constant id occurrence(s) in output or record"


def _refuse(fx, capsys, run_id: str = RUN_ID) -> list:
    with pytest.raises(SystemExit) as exc:
        _run(fx, run_id)
    out, err = capsys.readouterr()
    return [str(exc.value.code), out, err]


def _failure(fx, run_id: str = RUN_ID) -> dict:
    record = _read_record(fx, run_id)
    assert set(record) == {"error_type", "reason"}
    assert isinstance(record["reason"], str) and record["reason"]
    return record


# --- counts ----------------------------------------------------------------------------

def test_counts_at_both_k(fx):
    assert _run(fx) == 0
    assert _read_record(fx)["counts"] == EXPECTED


def test_k_list_is_sorted_k_values(fx):
    assert _run(fx) == 0
    record = _read_record(fx)
    assert record["k_values"] == [5, 10]
    assert set(record["k_values"]) == set(fx.m.sr.K_VALUES)
    assert [list(record["counts"][s]) for s in ("bm25", "dense")] == [["5", "10"], ["5", "10"]]


def test_inside_and_outside_or_inside_only_is_not_holdout_only(fx):
    for system in ("bm25", "dense"):
        _edit(fx, system, lambda r: r["rankings"].update(
            {q: _r(3, 4, 5, 6, 7, 8, 9, 10, 11, 12) for q in DEV}))
    assert _run(fx) == 0
    counts = _read_record(fx)["counts"]
    assert {counts[s][k]["positions_holdout_only"] for s in counts for k in counts[s]} == {0}


def test_outside_only_at_grade_0_is_holdout_only(fx):
    for system in ("bm25", "dense"):
        _edit(fx, system, lambda r: r["rankings"].update(
            {q: _r(2, 6, 7, 8, 9, 10, 11, 12, 13, 14) for q in DEV}))
    assert _run(fx) == 0
    counts = _read_record(fx)["counts"]
    assert {(counts[s][k]["positions_holdout_only"], counts[s][k]["queries_with_any"])
            for s in counts for k in counts[s]} == {(3, 3)}


# --- no ids ----------------------------------------------------------------------------

def test_no_fixture_id_or_constant_id_on_success(fx, capsys):
    assert _run(fx) == 0
    out, err = capsys.readouterr()
    texts = [out, err, _record_path(fx).read_text()]
    _assert_no_leaks(fx, texts)
    _assert_no_unscoreable(fx, texts)


# --- record ----------------------------------------------------------------------------

def test_record_metadata_and_zero_network(fx):
    assert _run(fx) == 0
    record = _read_record(fx)
    for system, run_id in fx.m.pw.RANKING_RUNS.items():
        digest = hashlib.sha256((fx.runs / run_id / "run.json").read_bytes()).hexdigest()
        assert record["ranking_runs"][system] == {"run_id": run_id, "sha256": digest}
    assert record["suite_content_hash"] == fx.m.fs.suite_hash(DEV)
    assert record["labels"] == {
        "frozen_sha256": hashlib.sha256(fx.frozen.read_bytes()).hexdigest(),
        "overrides_sha256": hashlib.sha256(fx.overrides.read_bytes()).hexdigest()}
    assert record["cost"] == {"model_calls": 0, "network_attempts": 0, "spend_usd": 0.0}
    assert isinstance(record["created_utc"], str) and record["created_utc"]
    assert len(record["code_commit"]) == 40 and set(record["code_commit"]) <= set("0123456789abcdef")
    assert isinstance(record["code_dirty"], bool)


def test_reads_names_every_file_opened(fx):
    (fx.root / ".env").write_text("UNRELATED_SETTING=1\n")
    _AUDIT.update(active=True, root=fx.root, touched=[])
    try:
        assert _run(fx) == 0
    finally:
        _AUDIT.update(active=False)
    real_root = os.path.realpath(fx.root)
    out_dir = os.path.realpath(fx.root / "docs" / "windows")
    touched = {os.path.relpath(p, real_root) for p in _AUDIT["touched"]
               if not (p == out_dir or p.startswith(out_dir + os.sep))}
    named = set()
    for value in _read_record(fx)["reads"].values():
        named |= set(value.values()) if isinstance(value, dict) else {value}
    assert touched == named
    assert "suites/holdout.json" not in touched
    assert {".env", "labels/relevance-labels.jsonl",
            "labels/label-corrections-post-freeze.jsonl"} <= touched


# --- import ----------------------------------------------------------------------------

_IMPORT_PROBE = r'''
import os, sys
root = os.path.realpath(sys.argv[1])
seen = []
def hook(event, args):
    if event in ("open", "os.listdir", "os.scandir", "glob.glob") and args:
        t = args[0]
        if isinstance(t, (str, bytes, os.PathLike)):
            p = os.path.realpath(os.fsdecode(t))
            if p == root or p.startswith(root + os.sep):
                seen.append(p)
sys.addaudithook(hook)
sys.path.insert(0, os.path.join(root, "scripts"))
import count_holdout_positions
sys.stdout.write("\n".join(sorted(set(seen))))
'''


def _import_machinery(path: str, root: str) -> bool:
    parts = Path(os.path.relpath(path, root)).parts
    if parts[:1] == (".venv",):
        return True
    if parts[:1] == ("scripts",):
        if len(parts) == 1 or "__pycache__" in parts:
            return True
        return len(parts) == 2 and parts[1].endswith((".py", ".pyc"))
    return False


def _masked(paths: list, root: str) -> list:
    """Outside data/, the full repo-relative path; under data/, at most the first two
    components and a count (desktops 32 and 33): a file directly under data/ shows as
    "data", since a filename there can carry a document id."""
    shown, under_data = set(), {}
    for path in paths:
        parts = Path(os.path.relpath(path, root)).parts
        if parts[:1] == ("data",):
            head = "/".join(parts[:2] if len(parts) > 2 else parts[:1])
            under_data[head] = under_data.get(head, 0) + 1
        else:
            shown.add("/".join(parts))
    return sorted(shown) + [f"{head}: {n}" for head, n in sorted(under_data.items())]


def test_import_opens_nothing_beyond_import_machinery():
    cwd = Path(tempfile.mkdtemp(prefix="test-count-holdout-positions-import-"))
    try:
        proc = subprocess.run([sys.executable, "-I", "-B", "-c", _IMPORT_PROBE, str(REPO_ROOT)],
                              cwd=cwd, capture_output=True, text=True, timeout=120)
    finally:
        shutil.rmtree(cwd)
    code = proc.returncode
    assert code == 0, f"import probe exited {code}"
    root = os.path.realpath(REPO_ROOT)
    shown = _masked([p for p in proc.stdout.splitlines()
                     if p and not _import_machinery(p, root)], root)
    assert shown == []        # any entry here goes to MF for a ruling


def test_deny_gate_fires_under_real_runs(fx):
    # A name that cannot exist: the "open" event is raised before the OS open, so the gate
    # denies it before any real file is touched.
    probe = REPO_ROOT / "runs" / "deny-gate-probe-nonexistent.json"
    try:
        open(probe, "rb").close()
        outcome = "opened"
    except PermissionError as exc:
        outcome = "denied" if str(exc) == DENY_MESSAGE else "other-permission-error"
    except OSError:
        outcome = "not-denied"
    fired = _DENY["fired"]
    _DENY["fired"] = 0
    assert outcome == "denied"
    assert fired == 1


# --- refusals that write no record -------------------------------------------------------

BAD_IDS = ["", "2026-11-03-holdout-position", "2026-11-03-holdout-positions-",
           "2026-11-03-holdout-positions-x", "26-11-03-holdout-positions",
           "../2026-11-03-holdout-positions", "2026-11-03-holdout-positions/x",
           "2026-11-03-holdout-positions\n"]


@pytest.mark.parametrize("bad", BAD_IDS)
def test_invalid_run_id_refused_without_record(fx, capsys, bad):
    texts = _refuse(fx, capsys, bad)
    assert _files(fx.root / "docs" / "windows") == {}
    _assert_no_leaks(fx, texts)


def test_missing_run_id_refused_without_record(fx, capsys):
    with pytest.raises(SystemExit):
        fx.m.chp.main([])
    capsys.readouterr()
    assert _files(fx.root / "docs" / "windows") == {}


def test_run_id_with_suffix_accepted(fx):
    assert _run(fx, RUN_ID + "-2") == 0
    assert _record_path(fx, RUN_ID + "-2").exists()


def test_invalid_run_id_with_reachable_key_refuses_on_run_id(fx, capsys):
    (fx.root / ".env").write_text(_key_line(fx))
    _AUDIT.update(active=True, root=fx.root, touched=[])
    try:
        texts = _refuse(fx, capsys, "not-a-run-id")
    finally:
        _AUDIT.update(active=False)
    assert os.path.realpath(fx.root / ".env") not in _AUDIT["touched"]
    assert _files(fx.root / "docs" / "windows") == {}
    _assert_no_leaks(fx, texts)


def test_key_in_root_env_file_refused_without_record(fx, capsys):
    (fx.root / ".env").write_text(_key_line(fx))
    texts = _refuse(fx, capsys)
    assert _files(fx.root / "docs" / "windows") == {}
    _assert_no_leaks(fx, texts)


def test_key_in_environment_refused_without_record(fx, capsys, monkeypatch):
    monkeypatch.setenv(fx.m.sr.PROVIDER_KEYS[-1], KEY_VALUE_SENTINEL)
    texts = _refuse(fx, capsys)
    assert _files(fx.root / "docs" / "windows") == {}
    _assert_no_leaks(fx, texts)


def test_existing_record_refused_and_unchanged(fx, capsys):
    path = _record_path(fx)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"existing\n")
    _refuse(fx, capsys)
    assert path.read_bytes() == b"existing\n"


def test_failed_attempt_burns_its_run_id(fx, capsys):
    _edit(fx, "bm25", lambda r: r["suite"].update(name="holdout"))
    _refuse(fx, capsys)
    first = _record_path(fx).read_bytes()
    _edit(fx, "bm25", lambda r: r["suite"].update(name="dev"))
    _refuse(fx, capsys)
    assert _record_path(fx).read_bytes() == first


# --- refusals that write a failure record -----------------------------------------------

def _set_first_entry(value):
    return lambda r: r["rankings"][DEV[0]].__setitem__(0, value)


POST_LOAD = {
    "suite_name_not_dev": lambda r: r["suite"].update(name="holdout"),
    "system_mismatch": lambda r: r.update(system="dense"),
    "redaction_placeholder": _set_first_entry([PLACEHOLDER, 1.0]),
    "dev_query_absent": lambda r: r["rankings"].pop(DEV[2]),
    "query_outside_dev": lambda r: r["rankings"].update({NON_DEV[0]: _r(6, 7, 8, 9, 10)}),
    "content_hash_differs": lambda r: r["suite"].update(content_hash="0" * 64),
    "entry_one_item": _set_first_entry([_d(1)]),
    "entry_three_items": _set_first_entry([_d(1), 1.0, 0]),
    "entry_not_a_list": _set_first_entry(_d(1)),
}
POST_LOAD.update({f"missing_{key}": (lambda k: lambda r: r.pop(k))(key) for key in TOP_KEYS})


@pytest.mark.parametrize("case", sorted(POST_LOAD))
def test_post_load_refusal_writes_failure_record(fx, capsys, case):
    _edit(fx, "bm25", POST_LOAD[case])
    texts = _refuse(fx, capsys)
    record = _failure(fx)
    _assert_no_leaks(fx, texts + [json.dumps(record)])
    _assert_no_unscoreable(fx, texts + [json.dumps(record)])


def _pin(fx, monkeypatch):
    monkeypatch.setattr(fx.m.fs, "LABELS_SHA256", "0" * 64)


def _unknown_override(fx, monkeypatch):
    fx.overrides.write_text(json.dumps({"query_id": OVERRIDE_Q, "doc_id": OVERRIDE_D,
                                        "sheet": "sentinel-sheet.csv", "frozen_label": 1,
                                        "corrected_label": 2}) + "\n")


def _suite_hash(fx, monkeypatch):
    doc = json.loads(fx.dev.read_text())
    doc["content_hash"] = "0" * 64
    fx.dev.write_text(json.dumps(doc))


def _missing_record(fx, monkeypatch):
    (fx.runs / fx.m.pw.RANKING_RUNS["dense"] / "run.json").unlink()


SYSTEM_EXITS = {"labels_pin": _pin, "override_unknown_pair": _unknown_override,
                "suite_hash": _suite_hash, "missing_run_record": _missing_record}


@pytest.mark.parametrize("case", sorted(SYSTEM_EXITS))
def test_load_system_exit_becomes_fixed_refusal(fx, capsys, monkeypatch, case):
    SYSTEM_EXITS[case](fx, monkeypatch)
    texts = _refuse(fx, capsys)
    record = _failure(fx)
    assert record["error_type"] == "SystemExit"
    _assert_no_leaks(fx, texts + [json.dumps(record)])


def test_exception_becomes_fixed_refusal_raised_from_none(fx, capsys, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError(MESSAGE_SENTINEL)
    monkeypatch.setattr(fx.m.sr, "label_provenance", boom)
    with pytest.raises(SystemExit) as exc:
        _run(fx)
    out, err = capsys.readouterr()
    cause_is_none = exc.value.__cause__ is None
    suppressed = bool(exc.value.__suppress_context__)
    assert cause_is_none and suppressed
    record = _failure(fx)
    assert record["error_type"] == "RuntimeError"
    _assert_no_leaks(fx, [str(exc.value.code), out, err, json.dumps(record)])


def test_keyboard_interrupt_propagates_and_writes_failure_record(fx, capsys, monkeypatch):
    def boom(*args, **kwargs):
        raise KeyboardInterrupt(MESSAGE_SENTINEL)
    monkeypatch.setattr(fx.m.sr, "label_provenance", boom)
    with pytest.raises(KeyboardInterrupt):
        _run(fx)
    out, err = capsys.readouterr()
    record = _failure(fx)
    assert record["error_type"] == "KeyboardInterrupt"
    _assert_no_leaks(fx, [out, err, json.dumps(record)])
