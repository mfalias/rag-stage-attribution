"""Tests for scripts/build_windows.py: the count and prep stages of the window-store build.

The vault's decisions/portfolio.md governs them: the entry headed "2026-11-06 — Project 4:
the window-build prep stage and the dated price check", and its two annotations headed
"2026-11-10 — the prep stage: refusals, records, empty documents, decoding, the corpus copy
and the tests." and "2026-11-10 — the prep stage: the repo-root constant, the window-text
file and the store manifest." The build subcommand is a stub here; its tests come later.

Every fixture is made up. The document ids are sentinels that match neither the
document-id pattern nor the shape of a query id, and the corpus text is one repeated
sentinel word. No test reads the real corpus, the verified copy, the tokenizer cache or
the real repo's data directories: the deny gate below refuses them. Each test makes and
removes its own named temporary directory, not pytest's tmp_path. A test that catches an
id or a path asserts on a count and never formats what it caught. Nothing here prints.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

RUN_ID = "2026-11-10-windows-prep"
SUBS = ("count", "prep")
DOC_IDS = ("fxdocalpha", "fxdocbravo", "fxdoccharlie")
WORD = "omegatext"
SENTINELS = (*DOC_IDS, WORD)
TODAY = dt.date(2026, 11, 10)
# Restated, not imported: importing score_retrieval here would install its guard.
PROVIDER_KEYS = ("VOYAGE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")
# Two bytes of UTF-8 in the fixture tokenizer file, as in tests/test_embeddings.py.
_TOKENIZER_BYTES = b'{"fixture": "caf' + bytes([0xC3, 0xA9]) + b'"}'


# --- the audit hook: every open and listing under the test's own root -------------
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


# --- the deny gate (annotation point (11)): design D's list plus two paths outside the repo
DENY_MESSAGE = "deny gate: an open or listing under a protected repo path"
_PROTECTED = tuple(
    os.path.realpath(p) for p in
    [REPO_ROOT / name for name in
     ("runs", "suites", "labels", "judging", "data", "manifests", "docs", ".env")]
    + [Path.home() / "rag-corpus-stage1-verified", Path.home() / ".cache" / "huggingface"]
)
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


# --- fixtures ----------------------------------------------------------------------
@pytest.fixture(autouse=True)
def gates():
    """Both hooks off between calls; the deny gate must never have fired."""
    _DENY.update(active=False, fired=0)
    _AUDIT.update(active=False, root=None, touched=[])
    yield
    _DENY["active"] = False
    _AUDIT["active"] = False
    fired = _DENY["fired"]
    assert fired == 0


@pytest.fixture(autouse=True)
def guard_restore():
    """Annotation point (9): undo score_retrieval's socket patch after every test."""
    saved = {name: getattr(socket, name)
             for name in ("socket", "create_connection", "getaddrinfo")}
    had = "score_retrieval" in sys.modules
    module = sys.modules.get("score_retrieval")
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(socket, name, value)
        if had:
            sys.modules["score_retrieval"] = module
        else:
            sys.modules.pop("score_retrieval", None)


@pytest.fixture
def named_tmp(request):
    """A temporary directory named for the test, made here and removed here."""
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", request.node.name)
    path = Path(tempfile.mkdtemp(prefix=f"test_build_windows-{name}-"))
    try:
        yield path
    finally:
        shutil.rmtree(path)


@pytest.fixture
def mods():
    """The module under test first, so until it exists every test errors at setup with
    the same ModuleNotFoundError. score_retrieval is not imported here. The deny gate is on
    around the imports, so an open or listing under a protected path at import time fails
    the test."""
    _DENY["active"] = True
    try:
        import build_windows as bw
        import passage_windows as pw
        import pool_candidates as pc
        import stage2_rebuild as s2
    finally:
        _DENY["active"] = False
    return SimpleNamespace(bw=bw, pw=pw, pc=pc, s2=s2)


class _FakeEncoding:
    def __init__(self, text: str) -> None:
        self.ids = text.split()


class _FakeTokenizer:
    def no_truncation(self) -> None:
        pass

    def encode(self, text: str) -> _FakeEncoding:
        return _FakeEncoding(text)


def _fake_tokenizers(monkeypatch) -> dict[str, int]:
    """A stand-in `tokenizers` in sys.modules; tokens are whitespace words. Counts calls."""
    calls = {"from_str": 0, "from_file": 0, "from_pretrained": 0}

    def loader(name: str) -> staticmethod:
        def load(argument: object) -> _FakeTokenizer:
            calls[name] += 1
            return _FakeTokenizer()

        return staticmethod(load)

    fake = types.ModuleType("tokenizers")
    fake.Tokenizer = type("Tokenizer", (), {n: loader(n) for n in calls})
    monkeypatch.setitem(sys.modules, "tokenizers", fake)
    return calls


@pytest.fixture
def env(named_tmp, mods, monkeypatch):
    """A made-up repo root, verified copy and tokenizer file, with every constant patched."""
    repo, verified = named_tmp / "repo", named_tmp / "verified"
    (repo / "manifests").mkdir(parents=True)
    verified.mkdir()
    texts = {DOC_IDS[0]: " ".join([WORD] * 1200),
             DOC_IDS[1]: " ".join([WORD] * 10),
             DOC_IDS[2]: " \n\t "}
    for doc_id, text in texts.items():
        (verified / f"{doc_id}.txt").write_text(text, encoding="utf-8")
    manifest = repo / "manifests" / "corpus-manifest.json"
    manifest.write_text(json.dumps({"documents": [{"id": d} for d in DOC_IDS]}),
                        encoding="utf-8")
    tokenizer = named_tmp / "tokenizer.json"
    tokenizer.write_bytes(_TOKENIZER_BYTES)
    monkeypatch.setattr(mods.bw, "REPO_ROOT", repo)
    monkeypatch.setattr(mods.bw, "VERIFIED_CORPUS_DIR", verified)
    monkeypatch.setattr(mods.bw, "WINDOWS_RECORD_DIR", repo / "docs" / "windows")
    monkeypatch.setattr(mods.bw, "WINDOWS_DATA_DIR", repo / "data" / "windows")
    monkeypatch.setattr(mods.bw, "_today", lambda: TODAY)
    monkeypatch.setattr(mods.pc, "MANIFEST_PATH", manifest)
    for key in PROVIDER_KEYS:
        monkeypatch.delenv(key, raising=False)
    calls = _fake_tokenizers(monkeypatch)
    return SimpleNamespace(root=named_tmp, repo=repo, verified=verified, manifest=manifest,
                           tokenizer=tokenizer, calls=calls, texts=texts)


# --- helpers -----------------------------------------------------------------------
def _record(env, name: str, run_id: str = RUN_ID) -> Path:
    return env.repo / "docs" / "windows" / run_id / name


def _data_dir(env, run_id: str = RUN_ID) -> Path:
    return env.repo / "data" / "windows" / run_id


def _prepare(sub: str, env) -> None:
    """The prep's precondition: its own count.json, outcome completed."""
    if sub == "prep":
        path = _record(env, "count.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"outcome": "completed", "reads": {}}), encoding="utf-8")


def _argv(sub: str, env, over: dict | None = None) -> list[str]:
    args = {"--run-id": RUN_ID, "--tokenizer": str(env.tokenizer)}
    if sub == "prep":
        args.update({"--price-per-mtok": "0.02", "--price-checked": "2026-11-09",
                     "--max-price-age-days": "7", "--empty-documents": "one-window"})
    args.update(over or {})
    argv = [sub]
    for flag, value in args.items():
        if value is not None:
            argv += [flag, value]
    return argv


def _call(mods, argv: list[str], audit_root: Path | None = None):
    """Run main with the deny gate on; return its exit code or SystemExit's code."""
    _AUDIT.update(active=audit_root is not None,
                  root=str(audit_root) if audit_root else None, touched=[])
    _DENY["active"] = True
    try:
        try:
            result = mods.bw.main(argv)
        except SystemExit as exc:
            result = exc.code
    finally:
        _DENY["active"] = False
        _AUDIT["active"] = False
    return result


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --- S1 to S8: shared by the count and the prep ---------------------------------------
NO_RECORD_CASES = ("bad_run_id", "build_run_id", "key_in_environment", "key_in_dotenv",
                   "existing_record")


@pytest.mark.parametrize("case", NO_RECORD_CASES)
@pytest.mark.parametrize("sub", SUBS)
def test_no_record_refusals(sub, case, env, mods, monkeypatch):
    """Prep entry items 5 and 12: refused before the claim, nothing written."""
    _prepare(sub, env)
    run_id = {"bad_run_id": "not a run id",
              "build_run_id": "2026-11-10-windows-build"}.get(case, RUN_ID)
    record = _record(env, f"{sub}.json", run_id)
    if case == "key_in_environment":
        monkeypatch.setenv("VOYAGE_API_KEY", "fixture-not-a-key")
    elif case == "key_in_dotenv":
        (env.repo / ".env").write_text("VOYAGE_API_KEY=fixture-not-a-key\n", encoding="utf-8")
    elif case == "existing_record":
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_bytes(b"earlier")
    code = _call(mods, _argv(sub, env, {"--run-id": run_id}))
    refused = code not in (0, None)
    assert refused
    path_hits = str(code).count(str(env.root))
    assert path_hits == 0
    if case == "existing_record":
        unchanged = record.read_bytes() == b"earlier"
        assert unchanged
    else:
        written = record.exists()
        assert not written
    data_written = _data_dir(env, run_id).exists()
    assert not data_written


@pytest.mark.parametrize("sub", SUBS)
def test_missing_manifest_refuses_without_path(sub, env, mods):
    """Annotation point (12): a fixed refusal with no path, and a failure record (point (2))."""
    _prepare(sub, env)
    env.manifest.unlink()
    code = _call(mods, _argv(sub, env))
    assert code == "refused: the corpus manifest is missing or unreadable"
    text = _record(env, f"{sub}.json").read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["outcome"] == "refused: corpus manifest"
    assert data["exception_type"] == "SystemExit"
    assert data["reason"] == "the corpus manifest is missing or unreadable"
    path_hits = (str(code) + text).count(str(env.root))
    assert path_hits == 0


@pytest.mark.parametrize("sub", SUBS)
def test_missing_tokenizer_writes_failure_record(sub, env, mods):
    """Prep entry item 8 and annotation point (2): the type and a fixed reason only."""
    _prepare(sub, env)
    env.tokenizer.unlink()
    code = _call(mods, _argv(sub, env))
    assert code == "refused: the tokenizer file is absent"
    text = _record(env, f"{sub}.json").read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["outcome"] == "refused: tokenizer"
    assert data["exception_type"] == "FileNotFoundError"
    assert data["reason"] == "the tokenizer file is absent"
    assert env.calls["from_str"] == 0
    path_hits = (str(code) + text).count(str(env.root))
    assert path_hits == 0


@pytest.mark.parametrize("sub", SUBS)
def test_undecodable_text_writes_failure_record(sub, env, mods):
    """Annotation point (5): strict UTF-8, refused, with no replacement character anywhere."""
    _prepare(sub, env)
    (env.verified / f"{DOC_IDS[1]}.txt").write_bytes(WORD.encode() + b" " + bytes([0xFF, 0xFE]))
    code = _call(mods, _argv(sub, env))
    assert code == "refused: a corpus text is not valid UTF-8"
    text = _record(env, f"{sub}.json").read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["outcome"] == "refused: corpus text"
    assert data["exception_type"] == "UnicodeDecodeError"
    assert data["reason"] == "a corpus text is not valid UTF-8"
    replaced = text.count(chr(0xFFFD))
    assert replaced == 0
    hits = sum((str(code) + text).count(s) for s in SENTINELS)
    assert hits == 0


@pytest.mark.parametrize("sub", SUBS)
def test_guard_installed_and_zero_attempts(sub, env, mods):
    """Prep entry item 4, annotation points (3) and (9): guard on, no network, no spend."""
    _prepare(sub, env)
    code = _call(mods, _argv(sub, env))
    assert code in (0, None)
    guarded = socket.socket is sys.modules["score_retrieval"]._NoNetworkSocket
    assert guarded
    cost = _load(_record(env, f"{sub}.json"))["cost"]
    assert cost == {"model_calls": 0, "network_attempts": 0, "spend_usd": 0.0}


@pytest.mark.parametrize("sub", SUBS)
def test_outputs_hold_no_ids_and_pass_check_record(sub, env, mods, capfd):
    """Prep entry item 11 and annotation point (7): no sentinel in stdout, stderr or the
    record, and the record passes check_record."""
    _prepare(sub, env)
    code = _call(mods, _argv(sub, env))
    out, err = capfd.readouterr()
    assert code in (0, None)
    text = _record(env, f"{sub}.json").read_text(encoding="utf-8")
    hits = sum((out + err + text).count(s) for s in SENTINELS)
    assert hits == 0
    mods.s2.check_record(json.loads(text))


@pytest.mark.parametrize("sub", SUBS)
def test_check_record_refusal_leaves_empty_record(sub, env, mods, monkeypatch):
    """Annotation points (6) and (7): claimed, refused by check_record, never written."""
    _prepare(sub, env)

    def refuse(record: dict) -> None:
        raise SystemExit("record refused: fixture")

    monkeypatch.setattr(mods.s2, "check_record", refuse)
    code = _call(mods, _argv(sub, env))
    refused = code not in (0, None)
    assert refused
    size = _record(env, f"{sub}.json").stat().st_size
    assert size == 0


@pytest.mark.parametrize("sub", SUBS)
def test_reads_name_every_file_opened(sub, env, mods):
    """Prep entry item 3 and the in-process-read rule: the record names every file the run
    opens, and every read it names was opened. Its own writes are not reads."""
    _prepare(sub, env)
    code = _call(mods, _argv(sub, env), audit_root=env.root)
    assert code in (0, None)
    expected = {"corpus_manifest": env.manifest, "corpus_texts": env.verified,
                "tokenizer": env.tokenizer}
    if sub == "prep":
        expected["count_record"] = _record(env, "count.json")
    labels = set(_load(_record(env, f"{sub}.json"))["reads"])
    assert labels == set(expected)
    allowed = [os.path.realpath(p) for p in expected.values()]
    writes = {os.path.realpath(_record(env, f"{sub}.json")),
              os.path.realpath(_data_dir(env) / "windows.jsonl")}
    touched = set(_AUDIT["touched"]) - writes
    unnamed = sum(1 for t in touched
                  if not any(t == a or t.startswith(a + os.sep) for a in allowed))
    assert unnamed == 0
    unopened = sum(1 for a in allowed
                   if not any(t == a or t.startswith(a + os.sep) for t in touched))
    assert unopened == 0


# --- shared by part two -------------------------------------------------------------
ROW_KEYS = ["doc_id", "index", "start_word", "end_word", "start_char", "end_char", "text"]
PREP_ONLY_KEYS = ("price_check", "projected_cost_usd", "ceiling_usd", "empty_document_rule",
                  "windows_file")
PREP_FLAGS = ("--run-id", "--tokenizer", "--price-per-mtok", "--price-checked",
              "--max-price-age-days", "--empty-documents")
BUILD_STUB_MESSAGE = "refused: build is not built yet"
# Fixture totals: 750 + 700 words in the long document's two windows, 10, and 0.
FIXTURE_TOKENS = 1460


def _complete(sub: str, env, mods, over: dict | None = None) -> dict:
    code = _call(mods, _argv(sub, env, over))
    assert code in (0, None)
    return _load(_record(env, f"{sub}.json"))


def _expected_rows(mods, texts: dict[str, str]) -> list[dict]:
    """windows.jsonl's rows (second annotation, point (2)): manifest order, then window."""
    rows = []
    for doc_id in DOC_IDS:
        text = texts[doc_id]
        for w in mods.pw.cut(text):
            rows.append({"doc_id": doc_id, "index": w.index, "start_word": w.start_word,
                         "end_word": w.end_word, "start_char": w.start_char,
                         "end_char": w.end_char, "text": w.text(text)})
    return rows


# --- C1 to C4: the count --------------------------------------------------------------
def test_count_completed_record(env, mods):
    """Prep entry items 9 and 11, annotation points (2) and (3)."""
    import hashlib
    data = _complete("count", env, mods)
    assert data["outcome"] == "completed"
    assert data["run_id"] == RUN_ID
    assert data["counts"] == {"documents": 3, "windows": 4, "tokens": FIXTURE_TOKENS,
                              "empty_documents": 1}
    assert data["window_plan"] == {"window_words": 750, "window_stride": 500}
    assert data["tokenizer_sha256"] == hashlib.sha256(_TOKENIZER_BYTES).hexdigest()
    assert data["exception_type"] is None
    assert data["reason"] is None
    assert isinstance(data["checks_run"], list)
    assert isinstance(data["created_utc"], str)
    assert re.fullmatch(r"[0-9a-f]{40}", data["code_commit"])
    assert isinstance(data["code_dirty"], bool)


def test_count_whitespace_only_document_is_empty(env, mods):
    """Annotation point (4): zero words under the word rule is empty, whitespace or not."""
    (env.verified / f"{DOC_IDS[1]}.txt").write_text("\t \n", encoding="utf-8")
    counts = _complete("count", env, mods)["counts"]
    assert counts == {"documents": 3, "windows": 4, "tokens": FIXTURE_TOKENS - 10,
                      "empty_documents": 2}


def test_count_record_has_no_price_or_rule(env, mods):
    """Annotation point (2): no price check, projected cost or empty-document rule."""
    data = _complete("count", env, mods)
    present = sum(1 for key in PREP_ONLY_KEYS if key in data)
    assert present == 0


@pytest.mark.parametrize("flag", ("--run-id", "--tokenizer"))
def test_count_requires_arguments(flag, env, mods):
    """Prep entry items 5 and 8: both required; argparse refuses, nothing written."""
    code = _call(mods, _argv("count", env, {flag: None}))
    assert code == 2
    written = _record(env, "count.json").parent.exists()
    assert not written


# --- P1 to P9: the prep ---------------------------------------------------------------
def test_prep_completed_record_and_window_texts(env, mods):
    """Prep entry items 6, 9 and 11; second annotation point (2): the file and its digest."""
    import hashlib
    count = _complete("count", env, mods)
    data = _complete("prep", env, mods)
    assert data["outcome"] == "completed"
    assert data["counts"] == count["counts"]
    assert data["tokenizer_sha256"] == count["tokenizer_sha256"]
    assert data["window_plan"] == count["window_plan"]
    assert data["price_check"] == {"checked": "2026-11-09", "price_per_mtok": 0.02,
                                   "age_days": 1, "max_age_days": 7}
    assert data["projected_cost_usd"] == FIXTURE_TOKENS * 0.02 / 1_000_000
    assert data["ceiling_usd"] == 2.00
    assert data["empty_document_rule"] == "one-window"
    raw = (_data_dir(env) / "windows.jsonl").read_bytes()
    expected = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                       for row in _expected_rows(mods, env.texts)).encode("utf-8")
    same_bytes = raw == expected
    assert same_bytes
    assert data["windows_file"] == {"sha256": hashlib.sha256(raw).hexdigest(), "lines": 4}


@pytest.mark.parametrize("state", ("missing", "failed", "empty"))
def test_prep_refuses_without_completed_count(state, env, mods):
    """Prep entry item 12, annotation point (6): no completed count, no record."""
    path = _record(env, "count.json")
    if state != "missing":
        path.parent.mkdir(parents=True)
        path.write_text("" if state == "empty" else
                        json.dumps({"outcome": "failed", "reads": {}}), encoding="utf-8")
    code = _call(mods, _argv("prep", env))
    refused = code not in (0, None)
    assert refused
    path_hits = str(code).count(str(env.root))
    assert path_hits == 0
    written = _record(env, "prep.json").exists() or _data_dir(env).exists()
    assert not written


def test_prep_refuses_existing_data_dir_without_record(env, mods):
    """Annotation point (1): refused before the claim; the directory is left as it was."""
    _prepare("prep", env)
    _data_dir(env).mkdir(parents=True)
    code = _call(mods, _argv("prep", env))
    refused = code not in (0, None)
    assert refused
    written = _record(env, "prep.json").exists()
    assert not written
    entries = len(list(_data_dir(env).iterdir()))
    assert entries == 0


@pytest.mark.parametrize("flag", PREP_FLAGS)
def test_prep_requires_arguments(flag, env, mods):
    """Prep entry items 5, 6, 8 and 10: all six required; argparse refuses, nothing written."""
    _prepare("prep", env)
    code = _call(mods, _argv("prep", env, {flag: None}))
    assert code == 2
    written = _record(env, "prep.json").exists() or _data_dir(env).exists()
    assert not written


AGE_CASES = {"age_7_passes": ("2026-11-03", None),
             "age_8_refused": ("2026-11-02", "the price check is older than the allowed age"),
             "future_dated_refused": ("2026-11-11", "the price check is dated after the run date")}


@pytest.mark.parametrize("case", tuple(AGE_CASES))
def test_prep_price_age(case, env, mods):
    """Prep entry item 6 with N passed as 7, as ruled 2026-11-04: 7 days passes, 8 is refused,
    and a check dated after the run date is refused."""
    checked, reason = AGE_CASES[case]
    _prepare("prep", env)
    code = _call(mods, _argv("prep", env, {"--price-checked": checked}))
    data = _load(_record(env, "prep.json"))
    if reason is None:
        assert code in (0, None)
        assert data["outcome"] == "completed"
        assert data["price_check"]["age_days"] == 7
    else:
        assert code == "refused: " + reason
        assert data["outcome"] == "refused: price check"
        assert data["exception_type"] == "SystemExit"
        assert data["reason"] == reason


def test_prep_price_per_mtok_must_match(env, mods):
    """Prep entry item 6: a price other than VOYAGE_PRICE_PER_MTOK_USD is refused."""
    _prepare("prep", env)
    code = _call(mods, _argv("prep", env, {"--price-per-mtok": "0.03"}))
    reason = "the price per million tokens differs from the recorded rate"
    assert code == "refused: " + reason
    data = _load(_record(env, "prep.json"))
    assert data["outcome"] == "refused: price check"
    assert data["exception_type"] == "SystemExit"
    assert data["reason"] == reason


@pytest.mark.parametrize("case", ("over", "at"))
def test_prep_ceiling(case, env, mods, monkeypatch):
    """Prep entry item 7, annotation point (10): preflight is strict, so a projection exactly
    at the ceiling passes and one over it is refused."""
    projected = FIXTURE_TOKENS * 0.02 / 1_000_000
    monkeypatch.setattr(mods.bw, "WINDOW_STORE_CEILING_USD",
                        projected / 2 if case == "over" else projected)
    _prepare("prep", env)
    code = _call(mods, _argv("prep", env))
    data = _load(_record(env, "prep.json"))
    if case == "at":
        assert code in (0, None)
        assert data["outcome"] == "completed"
    else:
        reason = "the projected cost passes the ceiling"
        assert code == "refused: " + reason
        assert data["outcome"] == "refused by the preflight"
        assert data["exception_type"] == "EmbedBudgetExceeded"
        assert data["reason"] == reason


@pytest.mark.parametrize("rule", ("skip", "refuse", "one-window"))
def test_prep_records_empty_document_rule(rule, env, mods):
    """Prep entry item 10: required and recorded. The corpus here has no empty document, so
    no option's behaviour is reached; that pair follows MF's ruling after the count."""
    (env.verified / f"{DOC_IDS[2]}.txt").write_text(WORD, encoding="utf-8")
    _prepare("prep", env)
    data = _complete("prep", env, mods, {"--empty-documents": rule})
    assert data["empty_document_rule"] == rule


def test_prep_window_texts_match_cut(env, mods):
    """Prep entry item 9 and spec section 2: every window is passage_windows.cut's own."""
    _prepare("prep", env)
    _complete("prep", env, mods)
    lines = (_data_dir(env) / "windows.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    expected = _expected_rows(mods, env.texts)
    assert len(rows) == len(expected)
    mismatched = sum(1 for got, want in zip(rows, expected) if got != want)
    assert mismatched == 0
    wrong_keys = sum(1 for row in rows if list(row) != ROW_KEYS)
    assert wrong_keys == 0


INTERIM_EMPTY_MESSAGE = "refused: this empty-document rule is not built yet"


@pytest.mark.parametrize("rule", ("skip", "refuse"))
def test_prep_refuses_unbuilt_empty_document_rule(rule, env, mods, capfd):
    """Ruling (j) of 2026-11-11 and the 2026-11-12 annotation to the prep entry: with
    skip or refuse and an empty document in count.json, the prep refuses before the claim
    with a fixed message, writing no record and no window file, printing no path or id."""
    path = _record(env, "count.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"outcome": "completed", "reads": {},
                                "counts": {"empty_documents": 1}}), encoding="utf-8")
    code = _call(mods, _argv("prep", env, {"--empty-documents": rule}))
    out, err = capfd.readouterr()
    assert code == INTERIM_EMPTY_MESSAGE
    path_hits = (str(code) + out + err).count(str(env.root))
    assert path_hits == 0
    id_hits = sum((str(code) + out + err).count(s) for s in SENTINELS)
    assert id_hits == 0
    written = _record(env, "prep.json").exists() or _data_dir(env).exists()
    assert not written


RUN_ID_MESSAGE = "refused: the run id does not match the required pattern"
KEY_MESSAGE = "refused: a provider key is reachable"
ENV_MESSAGE = "refused: the .env file is unreadable"
COUNT_MESSAGE = "refused: the count record for this run id is missing or not completed"
NO_RECORD_MESSAGES = {
    "bad_run_id": RUN_ID_MESSAGE,
    "build_run_id": RUN_ID_MESSAGE,
    "key_in_environment": KEY_MESSAGE,
    "key_in_dotenv": KEY_MESSAGE,
    "dotenv_unreadable": ENV_MESSAGE,
    "dotenv_not_utf8": ENV_MESSAGE,
    "existing_record": "refused: a record for this run id already exists",
    "count_missing": COUNT_MESSAGE,
    "count_failed": COUNT_MESSAGE,
    "count_empty": COUNT_MESSAGE,
    "existing_data_dir": "refused: a window directory for this run id already exists",
}
PREP_ONLY_CASES = ("count_missing", "count_failed", "count_empty", "existing_data_dir")
MESSAGE_CASES = tuple((sub, case) for case in NO_RECORD_MESSAGES for sub in SUBS
                      if sub == "prep" or case not in PREP_ONLY_CASES)


@pytest.mark.parametrize(("sub", "case"), MESSAGE_CASES)
def test_no_record_refusal_messages(sub, case, env, mods, monkeypatch, capfd):
    """MF's rulings of 2026-11-12: each refusal before the claim has its fixed message,
    writes no record and no window file, and prints no path."""
    if case not in ("count_missing", "count_failed", "count_empty"):
        _prepare(sub, env)
    run_id = {"bad_run_id": "not a run id",
              "build_run_id": "2026-11-10-windows-build"}.get(case, RUN_ID)
    record = _record(env, f"{sub}.json", run_id)
    count_record = _record(env, "count.json")
    dotenv = env.repo / ".env"
    if case == "key_in_environment":
        monkeypatch.setenv("VOYAGE_API_KEY", "fixture-not-a-key")
    elif case == "key_in_dotenv":
        dotenv.write_text("VOYAGE_API_KEY=fixture-not-a-key\n", encoding="utf-8")
    elif case == "dotenv_unreadable":
        dotenv.mkdir()
    elif case == "dotenv_not_utf8":
        dotenv.write_bytes(bytes([0xFF, 0xFE]))
    elif case == "existing_record":
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_bytes(b"earlier")
    elif case in ("count_failed", "count_empty"):
        count_record.parent.mkdir(parents=True)
        count_record.write_text("" if case == "count_empty" else
                                json.dumps({"outcome": "failed", "reads": {}}),
                                encoding="utf-8")
    elif case == "existing_data_dir":
        _data_dir(env).mkdir(parents=True)
    code = _call(mods, _argv(sub, env, {"--run-id": run_id}))
    out, err = capfd.readouterr()
    assert code == NO_RECORD_MESSAGES[case]
    path_hits = (str(code) + out + err).count(str(env.root))
    assert path_hits == 0
    if case == "existing_record":
        unchanged = record.read_bytes() == b"earlier"
        assert unchanged
    else:
        written = record.exists()
        assert not written
    if case == "existing_data_dir":
        entries = len(list(_data_dir(env).iterdir()))
        assert entries == 0
    else:
        data_written = _data_dir(env, run_id).exists()
        assert not data_written


@pytest.mark.parametrize("sub", SUBS)
def test_unexpected_error_writes_failed_record(sub, env, mods, monkeypatch, capfd):
    """MF's ruling of 2026-11-12 on errors no other refusal covers: an exception after
    the claim is recorded as failed with its type and a fixed reason, never its message."""
    _prepare(sub, env)

    def boom(*args, **kwargs):
        raise RuntimeError(WORD)

    monkeypatch.setattr(mods.pw, "cut", boom)
    code = _call(mods, _argv(sub, env))
    out, err = capfd.readouterr()
    assert code == "failed: an unexpected error"
    text = _record(env, f"{sub}.json").read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["outcome"] == "failed"
    assert data["exception_type"] == "RuntimeError"
    assert data["reason"] == "an unexpected error"
    hits = sum((str(code) + out + err + text).count(s) for s in (*SENTINELS, str(env.root)))
    assert hits == 0


# --- T0, B1, B2 ---------------------------------------------------------------------
def test_fixed_path_defaults(mods):
    """Prep entry items 2, 5 and 9, annotation point (13), second annotation point (1)."""
    bw = mods.bw
    assert bw.REPO_ROOT == REPO_ROOT
    assert bw.VERIFIED_CORPUS_DIR == Path.home() / "rag-corpus-stage1-verified"
    assert bw.WINDOWS_RECORD_DIR == REPO_ROOT / "docs" / "windows"
    assert bw.WINDOWS_DATA_DIR == REPO_ROOT / "data" / "windows"


def test_build_stub_refuses_and_writes_nothing(env, mods):
    """The build is a stub until its own pair: a fixed refusal, no import, no read, no write."""
    before = sorted(env.root.rglob("*"))
    code = _call(mods, ["build"])
    assert code == BUILD_STUB_MESSAGE
    unchanged = sorted(env.root.rglob("*")) == before
    assert unchanged
    imported = "score_retrieval" in sys.modules
    assert not imported
    assert env.calls["from_str"] == 0


def test_build_installs_no_guard_in_a_fresh_process(mods, named_tmp):
    """Prep entry item 4, annotation points (9) and (10): in a fresh interpreter, importing
    build_windows and running the build installs no guard. The child prints True or False
    only and writes no file."""
    import subprocess
    child = (
        "import socket, sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'scripts')!r})\n"
        "saved = socket.socket\n"
        "import build_windows\n"
        "try:\n"
        "    build_windows.main(['build'])\n"
        "except SystemExit:\n"
        "    pass\n"
        "print(socket.socket is saved and 'score_retrieval' not in sys.modules)\n"
    )
    environ = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for key in PROVIDER_KEYS:
        environ.pop(key, None)
    result = subprocess.run([sys.executable, "-c", child], cwd=named_tmp, env=environ,
                            capture_output=True, text=True, timeout=60)
    stdout = result.stdout.strip()
    assert stdout == "True"
    stderr_chars = len(result.stderr)
    assert stderr_chars == 0
