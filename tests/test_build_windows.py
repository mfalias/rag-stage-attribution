"""Tests for scripts/build_windows.py: the count, prep and build stages of the window store.

The vault's decisions/portfolio.md governs them: the entry headed "2026-11-06 — Project 4:
the window-build prep stage and the dated price check", and its two annotations headed
"2026-11-10 — the prep stage: refusals, records, empty documents, decoding, the corpus copy
and the tests." and "2026-11-10 — the prep stage: the repo-root constant, the window-text
file and the store manifest." The build's tests follow the entry headed "2026-11-13 —
Project 4: the keyed window-store build" and its annotation to the 2026-11-05 entry. The
build's refusal of an empty window list has no test: it is unreachable behind the
counts.windows and line-count checks.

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
PROVIDER_KEYS = ("VOYAGE_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY")
# The .env fixtures' dummy value, inserted by f-string so no assignment-shaped literal is committed.
FIXTURE_VALUE = "fixture-not-a-key"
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
        path.write_text(json.dumps({"outcome": "completed", "reads": {},
                                    "counts": {"empty_documents": 0}}), encoding="utf-8")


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
        (env.repo / ".env").write_text(f"VOYAGE_API_KEY={FIXTURE_VALUE}\n", encoding="utf-8")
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


# MF's rulings of 2026-12-29: an absent file keeps its own reason, and every other failure to
# load the tokenizer has this one, at all three stages. The exception type tells them apart.
TOKENIZER_LOAD_REASON = "the tokenizer could not be loaded"
TOKENIZER_LOAD_CASES = {"unreadable": "PermissionError", "not_utf8": "ValueError",
                        "unparsable": "ValueError"}


def _break_tokenizer(case: str, env, monkeypatch) -> None:
    """Make the fixture tokenizer file fail to load in one way. The planted errors carry the
    sentinel word and the fixture root, so a message that got through would be counted."""
    planted = f"{WORD} {env.root}"
    if case == "not_utf8":
        env.tokenizer.write_bytes(b"\xff\xfe")
    elif case == "unreadable":
        target, original = env.tokenizer.resolve(), Path.read_bytes

        def read(self):
            if self == target:
                raise PermissionError(planted)
            return original(self)

        monkeypatch.setattr(Path, "read_bytes", read)
    elif case == "unparsable":
        def from_str(text):
            raise RuntimeError(planted)

        monkeypatch.setattr(sys.modules["tokenizers"].Tokenizer, "from_str",
                            staticmethod(from_str))


@pytest.mark.parametrize("case", tuple(TOKENIZER_LOAD_CASES))
@pytest.mark.parametrize("sub", SUBS)
def test_tokenizer_load_failure_is_a_fixed_refusal(sub, case, env, mods, monkeypatch, capfd):
    """Spec section 7, the 2026-12-17 annotation: a file that is there but cannot be loaded
    is a refusal with its type and a fixed reason, not an unexpected error."""
    _prepare(sub, env)
    _break_tokenizer(case, env, monkeypatch)
    code = _call(mods, _argv(sub, env))
    out, err = capfd.readouterr()
    assert code == "refused: " + TOKENIZER_LOAD_REASON
    text = _record(env, f"{sub}.json").read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["outcome"] == "refused: tokenizer"
    assert data["exception_type"] == TOKENIZER_LOAD_CASES[case]
    assert data["reason"] == TOKENIZER_LOAD_REASON
    hits = sum((str(code) + out + err + text).count(s) for s in (*SENTINELS, str(env.root)))
    assert hits == 0
    data_written = _data_dir(env).exists()
    assert not data_written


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
    listed = "no_empty_document_missed" in data["checks_run"]
    assert listed is (rule != "one-window")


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
        dotenv.write_text(f"VOYAGE_API_KEY={FIXTURE_VALUE}\n", encoding="utf-8")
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


# --- group D, ruled 2026-12-22: items 60 and 64 --------------------------------------
def _git_run(cwd: Path, *args: str):
    import subprocess
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)


def _assert_script_head(data: dict, outside: Path) -> None:
    """Item 60: code_commit is the HEAD of the script's own checkout, though the run's
    working directory is outside every repo."""
    assert _git_run(outside, "rev-parse", "HEAD").returncode != 0
    head = _git_run(REPO_ROOT, "rev-parse", "HEAD").stdout.strip()
    assert re.fullmatch(r"[0-9a-f]{40}", head)
    assert data["code_commit"] == head


@pytest.mark.parametrize("sub", SUBS)
def test_code_commit_is_the_scripts_own_head(sub, env, mods, monkeypatch):
    monkeypatch.chdir(env.root)
    _prepare(sub, env)
    _assert_script_head(_complete(sub, env, mods), env.root)


PREP_ORDER_PAIRS = (
    ("bad_run_id", "dotenv_unreadable"),
    ("dotenv_unreadable", "key_in_environment"),
    ("key_in_environment", "existing_record"),
    ("existing_record", "count_missing"),
    ("count_missing", "existing_data_dir"),
    ("empty_rule", "existing_data_dir"),
)


def _prep_condition(case: str, env, monkeypatch) -> dict:
    """Set one condition the prep refuses before the claim; return its argv changes."""
    if case == "bad_run_id":
        return {"--run-id": "not a run id"}
    if case == "dotenv_unreadable":
        (env.repo / ".env").mkdir()
    elif case == "key_in_environment":
        monkeypatch.setenv("VOYAGE_API_KEY", FIXTURE_VALUE)
    elif case == "existing_record":
        _record(env, "prep.json").write_bytes(b"earlier")
    elif case == "count_missing":
        _record(env, "count.json").unlink()
    elif case == "existing_data_dir":
        _data_dir(env).mkdir(parents=True)
    elif case == "empty_rule":
        _record(env, "count.json").write_text(
            json.dumps({"outcome": "completed", "counts": {"empty_documents": 1}}), encoding="utf-8")
        return {"--empty-documents": "skip"}
    return {}


@pytest.mark.parametrize(("first", "second"), PREP_ORDER_PAIRS)
def test_prep_no_record_order_pairs(first, second, env, mods, monkeypatch):
    """Item 64: with two adjacent conditions set, the earlier refusal wins."""
    _prepare("prep", env)
    over = {**_prep_condition(first, env, monkeypatch),
            **_prep_condition(second, env, monkeypatch)}
    code = _call(mods, _argv("prep", env, over))
    expected = {**NO_RECORD_MESSAGES, "empty_rule": INTERIM_EMPTY_MESSAGE}[first]
    assert code == expected


# --- group D items 62 and 70, ruled 2026-12-29 ----------------------------------------
@pytest.mark.parametrize("extra", ({}, {"counts": {"documents": 3}}),
                         ids=("no_counts", "no_field"))
@pytest.mark.parametrize("rule", ("skip", "refuse", "one-window"))
def test_prep_refuses_a_count_record_without_the_empty_field(rule, extra, env, mods, capfd):
    """Item 62: a completed count.json that does not say how many documents are empty is
    refused before the claim under every rule, with no record and no window file."""
    path = _record(env, "count.json")
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"outcome": "completed", "reads": {}, **extra}),
                    encoding="utf-8")
    code = _call(mods, _argv("prep", env, {"--empty-documents": rule}))
    out, err = capfd.readouterr()
    assert code == COUNT_MESSAGE
    path_hits = (str(code) + out + err).count(str(env.root))
    assert path_hits == 0
    written = _record(env, "prep.json").exists() or _data_dir(env).exists()
    assert not written


EMPTY_FOUND_OUTCOME = "refused: empty documents"
EMPTY_FOUND_REASON = "the corpus has an empty document that the count record does not show"


@pytest.mark.parametrize("rule", ("skip", "refuse"))
def test_prep_refuses_an_empty_document_the_count_record_missed(rule, env, mods, capfd):
    """Item 70: the prep checks its own count. The count record says no document is empty and
    the fixture corpus has one, so skip and refuse are refused, recorded, with no window file."""
    _prepare("prep", env)
    code = _call(mods, _argv("prep", env, {"--empty-documents": rule}))
    out, err = capfd.readouterr()
    assert code == "refused: " + EMPTY_FOUND_REASON
    text = _record(env, "prep.json").read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["outcome"] == EMPTY_FOUND_OUTCOME
    assert data["exception_type"] == "SystemExit"
    assert data["reason"] == EMPTY_FOUND_REASON
    assert data["counts"]["empty_documents"] == 1
    hits = sum((str(code) + out + err + text).count(s) for s in (*SENTINELS, str(env.root)))
    assert hits == 0
    data_written = _data_dir(env).exists()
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


# --- T0 -----------------------------------------------------------------------------
def test_fixed_path_defaults(mods):
    """Prep entry items 2, 5 and 9, annotation point (13), second annotation point (1)."""
    bw = mods.bw
    assert bw.REPO_ROOT == REPO_ROOT
    assert bw.VERIFIED_CORPUS_DIR == Path.home() / "rag-corpus-stage1-verified"
    assert bw.WINDOWS_RECORD_DIR == REPO_ROOT / "docs" / "windows"
    assert bw.WINDOWS_DATA_DIR == REPO_ROOT / "data" / "windows"


# --- the keyed build (entry headed "2026-11-13 - Project 4: the keyed window-store build")
# BUILD_RUN_ID's date is not tied to the patched _today; only its pattern matters.
BUILD_RUN_ID = "2026-11-13-windows-build"
EARLIER_RUN_ID = "2026-11-12-windows-build"
BUILD_REQUIRED = ("--run-id", "--prep-run-id", "--tokenizer", "--price-per-mtok")
MODEL = "voyage-4-lite"
DIMENSION = 1024
FIXTURE_WINDOWS = 4
FIRST_WINDOW_TOKENS = 750
EARLIER_PATTERN = "docs/windows/*-windows-build*/build.json"
ROW_ORDER_RULE = "vector row i is windows.jsonl line i"
COMPLETED_LINE = ("build completed: {windows} windows, {tokens} tokens, {requests} requests,"
                  " {billed} billed tokens")

# Refusals that write no record, one message per family.
BUILD_RUN_ID_MESSAGE = "refused: the run id does not match the required pattern"
BUILD_EXISTING_RECORD_MESSAGE = "refused: a record for this run id already exists"
PREP_RECORD_MESSAGE = ("refused: the prep record is missing, empty, unreadable"
                       " or not completed")
EARLIER_BUILD_MESSAGE = "refused: an earlier build record shows spend or cannot be classified"
BUILD_DATA_DIR_MESSAGE = "refused: a window directory for this run id already exists"

# Refusals after the claim: (recorded outcome, recorded reason); the exit is "refused: " + reason.
PRICE_OUTCOME = "refused: price check"
CEILING_OUTCOME = "refused by the preflight"
WINDOWS_OUTCOME = "refused: window texts"
TOKENIZER_OUTCOME = "refused: tokenizer"
KEY_OUTCOME = "refused: provider key"
BILLED_OUTCOME = "refused: embedder cannot report billed tokens"
BILLED_REASON = "the embedder cannot report billed tokens"
STOPPED_OUTCOME = "stopped by the ceiling"
STOPPED_REASON = "the next request would pass the ceiling"
UNEXPECTED_MESSAGE = "failed: an unexpected error"
UNEXPECTED_REASON = "an unexpected error"
INTERRUPTED_REASON = "the run was interrupted"
READBACK_MESSAGE = "failed: the vector file differs on read-back"
READBACK_REASON = "the vector file differs on read-back"
_WINDOWS_COUNT_REASON = "the window count differs from the prep record's"
_WINDOWS_PARSE_REASON = "the window texts are not valid UTF-8 JSON lines"
_DOTENV_KEY_REASON = "a provider key is in the .env file"
_DOTENV_READ_REASON = "the .env file is unreadable"
POST_CLAIM_CASES = {
    "price_after_n": (PRICE_OUTCOME, "the price check is older than the allowed age"),
    "price_future": (PRICE_OUTCOME, "the price check is dated after the run date"),
    "price_rate_constant": (PRICE_OUTCOME,
                            "the price per million tokens differs from the recorded rate"),
    "price_rate_prep": (PRICE_OUTCOME,
                        "the price per million tokens differs from the prep record's price"),
    "ceiling": (CEILING_OUTCOME, "the projected cost passes the ceiling"),
    "window_count_zero": (WINDOWS_OUTCOME, "the prep record counts no windows"),
    "tokenizer_absent": (TOKENIZER_OUTCOME, "the tokenizer file is absent"),
    "tokenizer_not_utf8": (TOKENIZER_OUTCOME, TOKENIZER_LOAD_REASON),
    "tokenizer_unreadable": (TOKENIZER_OUTCOME, TOKENIZER_LOAD_REASON),
    "tokenizer_unparsable": (TOKENIZER_OUTCOME, TOKENIZER_LOAD_REASON),
    "tokenizer_digest": (TOKENIZER_OUTCOME, "the tokenizer digest differs from the prep record's"),
    "windows_sha": (WINDOWS_OUTCOME, "the window texts digest differs from the prep record's"),
    "windows_lines_file": (WINDOWS_OUTCOME, _WINDOWS_COUNT_REASON),
    "windows_lines_counts": (WINDOWS_OUTCOME, _WINDOWS_COUNT_REASON),
    "windows_not_json": (WINDOWS_OUTCOME, _WINDOWS_PARSE_REASON),
    "windows_not_utf8": (WINDOWS_OUTCOME, _WINDOWS_PARSE_REASON),
    "windows_token_sum": (WINDOWS_OUTCOME, "the token count differs from the prep record's"),
    "env_unreadable": (KEY_OUTCOME, _DOTENV_READ_REASON),
    "env_not_utf8": (KEY_OUTCOME, _DOTENV_READ_REASON),
    "env_key_voyage": (KEY_OUTCOME, _DOTENV_KEY_REASON),
    "env_key_anthropic": (KEY_OUTCOME, _DOTENV_KEY_REASON),
    "env_key_openai": (KEY_OUTCOME, _DOTENV_KEY_REASON),
    "env_key_auth_token": (KEY_OUTCOME, _DOTENV_KEY_REASON),
    "env_export_key": (KEY_OUTCOME, _DOTENV_KEY_REASON),
    "key_missing": (KEY_OUTCOME, "no provider key is set"),
}
BUILD_RECORD_KEYS = ("run_id", "outcome", "exception_type", "reason", "checks_run", "reads",
                     "tokenizer_sha256", "created_utc", "code_commit", "code_dirty", "cost",
                     "billed_tokens", "store_manifest_sha256")
BUILD_CHECKS_RUN = ("run_id_pattern", "no_existing_record", "prep_record_readable",
                    "no_blocking_earlier_record", "no_existing_window_directory",
                    "price_check", "ceiling", "window_count", "tokenizer_digest",
                    "window_texts", "no_provider_key_in_dotenv", "provider_key",
                    "billed_tokens")


@pytest.fixture
def build_mods(mods):
    """mods plus embeddings and embed_corpus, imported with the deny gate on. Used only by
    the build's tests; mods is unchanged."""
    _DENY["active"] = True
    try:
        import embed_corpus as ec
        import embeddings as eb
    finally:
        _DENY["active"] = False
    return SimpleNamespace(bw=mods.bw, pw=mods.pw, pc=mods.pc, s2=mods.s2, eb=eb, ec=ec)


class _FakeEmbedder:
    """Offline and deterministic: row r of the run is one-hot at r mod DIMENSION. Bills the
    tokens it is given, records each call's kind and size, and can raise on a chosen call."""

    def __init__(self, reports_spend: bool = True) -> None:
        self.name = MODEL
        self.dimension = DIMENSION
        if reports_spend:
            self.tokens_used = 0
        self.calls: list[tuple[str, int]] = []
        self.raise_on_call: int | None = None
        self.raise_with: BaseException | None = None
        self.extra_billed = 0
        self._rows = 0

    def embed(self, texts, kind="document", token_counts=None):
        import numpy as np
        self.calls.append((kind, len(texts)))
        if self.raise_on_call == len(self.calls):
            raise self.raise_with
        if hasattr(self, "tokens_used"):
            self.tokens_used += sum(token_counts or []) + self.extra_billed
            self.extra_billed = 0
        rows = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i in range(len(texts)):
            rows[i, (self._rows + i) % self.dimension] = 1.0
        self._rows += len(texts)
        return rows


@pytest.fixture
def build_env(env, build_mods, monkeypatch):
    """A completed count and prep under RUN_ID as the build's input; then score_retrieval
    set to None in sys.modules, so any import of it during the build raises (entry item
    4); embeddings.REPO_ROOT patched to the fixture repo; VoyageEmbedder.from_env returning
    a fake, counted."""
    _complete("count", env, build_mods)
    _complete("prep", env, build_mods)
    monkeypatch.setitem(sys.modules, "score_retrieval", None)
    monkeypatch.setattr(build_mods.eb, "REPO_ROOT", env.repo)
    key = SimpleNamespace(embedder=_FakeEmbedder(), calls=0, missing=False)

    def from_env(*args, **kwargs):
        key.calls += 1
        if key.missing:
            raise RuntimeError("VOYAGE_API_KEY is not set")
        return key.embedder

    monkeypatch.setattr(build_mods.eb.VoyageEmbedder, "from_env", from_env)
    return SimpleNamespace(env=env, mods=build_mods, key=key, prep=_record(env, "prep.json"),
                           windows=_data_dir(env) / "windows.jsonl")


def _build_argv(env, over: dict | None = None) -> list[str]:
    args = {"--run-id": BUILD_RUN_ID, "--prep-run-id": RUN_ID,
            "--tokenizer": str(env.tokenizer), "--price-per-mtok": "0.02"}
    args.update(over or {})
    argv = ["build"]
    for flag, value in args.items():
        if value is not None:
            argv += [flag, value]
    return argv


def _build_record(b, run_id: str = BUILD_RUN_ID) -> Path:
    return _record(b.env, "build.json", run_id)


def _build_data_dir(b, run_id: str = BUILD_RUN_ID) -> Path:
    return _data_dir(b.env, run_id)


def _last_line(err: str) -> str:
    lines = err.strip().splitlines()
    return lines[-1] if lines else ""


def _clean_earlier() -> dict:
    """An earlier failed attempt that billed nothing and left no request unanswered."""
    return {"outcome": "failed", "reads": {}, "billed_tokens": 0,
            "cost": {"model_calls": 0, "network_attempts": 0, "requests_sent": 0,
                     "spend_usd": 0.0}}


def _earlier_content(case: str):
    if case == "earlier_empty":
        return b""
    if case == "earlier_unreadable":
        return b"\xff\xfe"
    data = _clean_earlier()
    if case == "earlier_billed":
        data["billed_tokens"] = 5
    elif case == "earlier_billed_missing":
        del data["billed_tokens"]
    elif case == "earlier_billed_null":
        data["billed_tokens"] = None
    elif case == "earlier_attempts_missing":
        del data["cost"]["network_attempts"]
    elif case == "earlier_sent_missing":
        del data["cost"]["requests_sent"]
    elif case == "earlier_unanswered":
        data["cost"]["network_attempts"] = 1
    return data


def _earlier_record(b, content, run_id: str = EARLIER_RUN_ID) -> Path:
    path = _build_record(b, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = content if isinstance(content, bytes) else json.dumps(content).encode("utf-8")
    path.write_bytes(data)
    return path


def _edit_prep(b, change) -> None:
    data = _load(b.prep)
    change(data)
    b.prep.write_text(json.dumps(data), encoding="utf-8")


def _set_windows(b, raw: bytes) -> None:
    """Replace windows.jsonl and record its digest in prep.json, so the sha check passes."""
    import hashlib
    b.windows.write_bytes(raw)
    _edit_prep(b, lambda d: d["windows_file"].update(sha256=hashlib.sha256(raw).hexdigest()))


def _one_input_per_request(b, monkeypatch) -> None:
    original = b.mods.eb.plan_batches
    cap = b.mods.eb.VOYAGE_REQUEST_TOKEN_CAP

    def plan(sizes, cap_tokens=cap, max_inputs=1):
        return original(sizes, cap_tokens, 1)

    monkeypatch.setattr(b.mods.eb, "plan_batches", plan)


def _assert_cost_block(data: dict) -> None:
    """Every recorded failure fills the cost block: ints, spend a number or null, and
    billed_tokens 0, an int, or null only where reading it failed."""
    cost = data["cost"]
    for key in ("model_calls", "network_attempts", "requests_sent"):
        value = cost[key]
        assert isinstance(value, int) and not isinstance(value, bool)
    spend = cost["spend_usd"]
    assert spend is None or (isinstance(spend, (int, float)) and not isinstance(spend, bool))
    billed = data["billed_tokens"]
    assert billed is None or (isinstance(billed, int) and not isinstance(billed, bool))
    assert cost["model_calls"] == cost["requests_sent"]


def _leaks(b, *texts: str) -> int:
    """Sentinels and the fixture root, counted and never formatted."""
    return sum(t.count(s) for t in texts for s in (*SENTINELS, str(b.env.root)))


NO_RECORD_BUILD_CASES = {
    "bad_run_id": BUILD_RUN_ID_MESSAGE,
    "prep_run_id_shape": BUILD_RUN_ID_MESSAGE,
    "existing_record": BUILD_EXISTING_RECORD_MESSAGE,
    "own_id_record_with_spend": BUILD_EXISTING_RECORD_MESSAGE,
    "prep_absent": PREP_RECORD_MESSAGE,
    "prep_empty": PREP_RECORD_MESSAGE,
    "prep_unreadable": PREP_RECORD_MESSAGE,
    "prep_not_completed": PREP_RECORD_MESSAGE,
    "earlier_empty": EARLIER_BUILD_MESSAGE,
    "earlier_unreadable": EARLIER_BUILD_MESSAGE,
    "earlier_billed": EARLIER_BUILD_MESSAGE,
    "earlier_billed_missing": EARLIER_BUILD_MESSAGE,
    "earlier_billed_null": EARLIER_BUILD_MESSAGE,
    "earlier_attempts_missing": EARLIER_BUILD_MESSAGE,
    "earlier_sent_missing": EARLIER_BUILD_MESSAGE,
    "earlier_unanswered": EARLIER_BUILD_MESSAGE,
    "existing_data_dir": BUILD_DATA_DIR_MESSAGE,
}


def _no_record_condition(case: str, b, run_id: str | None = None) -> str:
    """Set one condition the build refuses before the claim; return the run id to call."""
    if run_id is None:
        run_id = {"bad_run_id": "not a run id",
                  "prep_run_id_shape": "2026-11-13-windows-prep"}.get(case, BUILD_RUN_ID)
    if case == "existing_record":
        _earlier_record(b, b"earlier", run_id)
    elif case == "own_id_record_with_spend":
        data = _clean_earlier()
        data["billed_tokens"] = 5
        _earlier_record(b, data, run_id)
    elif case == "prep_absent":
        b.prep.unlink()
    elif case == "prep_empty":
        b.prep.write_bytes(b"")
    elif case == "prep_unreadable":
        b.prep.write_bytes(b"\xff\xfe")
    elif case == "prep_not_completed":
        _edit_prep(b, lambda d: d.update(outcome="failed"))
    elif case.startswith("earlier_"):
        _earlier_record(b, _earlier_content(case))
    elif case == "existing_data_dir":
        _build_data_dir(b, run_id).mkdir(parents=True)
    return run_id


def _post_claim_condition(case: str, b, monkeypatch) -> dict:
    """Set one condition the build refuses after the claim; return argv changes."""
    env, bw = b.env, b.mods.bw
    if case == "price_after_n":
        monkeypatch.setattr(bw, "_today", lambda: dt.date(2026, 11, 17))
    elif case == "price_future":
        monkeypatch.setattr(bw, "_today", lambda: dt.date(2026, 11, 8))
    elif case == "price_rate_constant":
        return {"--price-per-mtok": "0.03"}
    elif case == "price_rate_prep":
        _edit_prep(b, lambda d: d["price_check"].update(price_per_mtok=0.03))
    elif case == "ceiling":
        _edit_prep(b, lambda d: d["counts"].update(tokens=100_000_001))
    elif case == "window_count_zero":
        _edit_prep(b, lambda d: d["counts"].update(windows=0))
    elif case == "tokenizer_absent":
        return {"--tokenizer": str(env.root / "absent-tokenizer.json")}
    elif case == "tokenizer_not_utf8":
        path = env.root / "tokenizer-not-utf8.json"
        path.write_bytes(b"\xff\xfe")
        return {"--tokenizer": str(path)}
    elif case in ("tokenizer_unreadable", "tokenizer_unparsable"):
        _break_tokenizer(case.removeprefix("tokenizer_"), env, monkeypatch)
    elif case == "tokenizer_digest":
        path = env.root / "tokenizer-other.json"
        path.write_bytes(b'{"fixture": "other"}')
        return {"--tokenizer": str(path)}
    elif case == "windows_sha":
        with b.windows.open("ab") as handle:
            handle.write(b"\n")
    elif case == "windows_lines_file":
        _edit_prep(b, lambda d: d["windows_file"].update(lines=FIXTURE_WINDOWS + 1))
    elif case == "windows_lines_counts":
        _edit_prep(b, lambda d: d["counts"].update(windows=FIXTURE_WINDOWS + 1))
    elif case == "windows_not_json":
        _set_windows(b, b"not json\n" * FIXTURE_WINDOWS)
    elif case == "windows_not_utf8":
        _set_windows(b, b"\xff\n" * FIXTURE_WINDOWS)
    elif case == "windows_token_sum":
        _edit_prep(b, lambda d: d["counts"].update(tokens=FIXTURE_TOKENS + 1))
    elif case == "env_unreadable":
        (env.repo / ".env").mkdir()
    elif case == "env_not_utf8":
        (env.repo / ".env").write_bytes(b"\xff\n")
    elif case.startswith("env_key_"):
        name = {"env_key_voyage": "VOYAGE_API_KEY", "env_key_anthropic": "ANTHROPIC_API_KEY",
                "env_key_openai": "OPENAI_API_KEY",
                "env_key_auth_token": "ANTHROPIC_AUTH_TOKEN"}[case]
        (env.repo / ".env").write_text(f"{name}=fixture-not-a-key\n", encoding="utf-8")
    elif case == "env_export_key":
        (env.repo / ".env").write_text(f"export VOYAGE_API_KEY={FIXTURE_VALUE}\n",
                                       encoding="utf-8")
    elif case == "key_missing":
        b.key.missing = True
    return {}

def test_build_without_arguments_exits_through_argparse(build_mods, capfd):
    """Ruling of 2026-11-13: no arguments exits through argparse, naming all four flags."""
    code = _call(build_mods, ["build"])
    out, err = capfd.readouterr()
    assert code == 2
    expected = ("build_windows.py build: error: the following arguments are required: "
                + ", ".join(BUILD_REQUIRED))
    assert _last_line(err) == expected


@pytest.mark.parametrize("flag", BUILD_REQUIRED)
def test_build_missing_argument(flag, env, build_mods, capfd):
    """Entry item 2: each required flag, when missing, is the only one argparse names."""
    code = _call(build_mods, _build_argv(env, {flag: None}))
    out, err = capfd.readouterr()
    assert code == 2
    expected = "build_windows.py build: error: the following arguments are required: " + flag
    assert _last_line(err) == expected


@pytest.mark.parametrize("flag", ("--price-checked", "--max-price-age-days"))
def test_build_rejects_prep_flag(flag, env, build_mods, capfd):
    """Entry item 2: the check date and N come from prep.json, never as arguments."""
    value = {"--price-checked": "2026-11-09", "--max-price-age-days": "7"}[flag]
    code = _call(build_mods, _build_argv(env, {flag: value}))
    out, err = capfd.readouterr()
    assert code == 2
    assert _last_line(err) == f"build_windows.py: error: unrecognized arguments: {flag} {value}"


@pytest.mark.parametrize("case", tuple(NO_RECORD_BUILD_CASES))
def test_build_no_record_refusals(case, build_env):
    """Entry items 5 and 7, and the annotation of 2026-11-13: refused before the claim, with
    nothing written, no key read and no request."""
    b = build_env
    run_id = _no_record_condition(case, b)
    record = _build_record(b, run_id)
    before = record.read_bytes() if record.exists() else None
    data_dir = _build_data_dir(b, run_id)
    dir_before = sorted(data_dir.rglob("*")) if data_dir.exists() else None
    code = _call(b.mods, _build_argv(b.env, {"--run-id": run_id}))
    assert code == NO_RECORD_BUILD_CASES[case]
    path_hits = str(code).count(str(b.env.root))
    assert path_hits == 0
    after = record.read_bytes() if record.exists() else None
    assert after == before
    dir_after = sorted(data_dir.rglob("*")) if data_dir.exists() else None
    assert dir_after == dir_before
    assert b.key.calls == 0
    assert b.key.embedder.calls == []


@pytest.mark.parametrize("case", ("zero_spend_failed", "build_json_under_prep_dir"))
def test_build_earlier_records_that_do_not_block(case, build_env):
    """Entry item 7: a zero-spend failed attempt does not block, and the glob reads only
    *-windows-build* directories; the count found is recorded."""
    b = build_env
    if case == "zero_spend_failed":
        _earlier_record(b, _clean_earlier())
        found = 1
    else:
        data = _clean_earlier()
        data["billed_tokens"] = 5
        _earlier_record(b, data, RUN_ID)
        found = 0
    code = _call(b.mods, _build_argv(b.env))
    assert code in (0, None)
    data = _load(_build_record(b))
    assert data["outcome"] == "completed"
    assert data["reads"]["earlier_build_records"] == {"pattern": EARLIER_PATTERN, "found": found}


NO_RECORD_PAIRS = (
    ("bad_run_id", "existing_record"),
    ("existing_record", "prep_absent"),
    ("prep_absent", "earlier_billed"),
    ("earlier_billed", "existing_data_dir"),
)


@pytest.mark.parametrize("first, second", NO_RECORD_PAIRS)
def test_build_no_record_order_pairs(first, second, build_env):
    """Entry item 5's order: with two adjacent conditions set, the earlier refusal wins."""
    b = build_env
    run_id = _no_record_condition(first, b)
    _no_record_condition(second, b, run_id)
    code = _call(b.mods, _build_argv(b.env, {"--run-id": run_id}))
    assert code == NO_RECORD_BUILD_CASES[first]


@pytest.mark.parametrize("case", tuple(POST_CLAIM_CASES))
def test_build_post_claim_refusals(case, build_env, monkeypatch):
    """Entry item 9: refused after the claim with a fixed reason, recorded, before any
    request and before the data directory exists."""
    b = build_env
    over = _post_claim_condition(case, b, monkeypatch)
    outcome, reason = POST_CLAIM_CASES[case]
    code = _call(b.mods, _build_argv(b.env, over))
    assert code == "refused: " + reason
    text = _build_record(b).read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["outcome"] == outcome
    assert data["reason"] == reason
    assert data["billed_tokens"] == 0
    _assert_cost_block(data)
    b.mods.s2.check_record(data)
    assert b.key.embedder.calls == []
    data_dir_made = _build_data_dir(b).exists()
    assert not data_dir_made
    assert _leaks(b, str(code), text) == 0


PASS_CASES = ("env_comment_line", "env_empty_value", "key_in_environment_only",
              "price_age_exactly_n", "run_id_with_suffix")


@pytest.mark.parametrize("case", PASS_CASES)
def test_build_passes(case, build_env, monkeypatch):
    """Entry items 3 and 9: conditions near a refusal that must still complete."""
    b = build_env
    run_id = BUILD_RUN_ID
    if case == "env_comment_line":
        (b.env.repo / ".env").write_text(f"# VOYAGE_API_KEY={FIXTURE_VALUE}\n",
                                         encoding="utf-8")
    elif case == "env_empty_value":
        (b.env.repo / ".env").write_text("VOYAGE_API_KEY=\n", encoding="utf-8")
    elif case == "key_in_environment_only":
        monkeypatch.setenv("VOYAGE_API_KEY", "fixture-not-a-key")
    elif case == "price_age_exactly_n":
        monkeypatch.setattr(b.mods.bw, "_today", lambda: dt.date(2026, 11, 16))
    elif case == "run_id_with_suffix":
        run_id = BUILD_RUN_ID + "-2"
    code = _call(b.mods, _build_argv(b.env, {"--run-id": run_id}))
    assert code in (0, None)
    data = _load(_build_record(b, run_id))
    assert data["outcome"] == "completed"


POST_CLAIM_PAIRS = (
    ("price_after_n", "ceiling"),
    ("ceiling", "window_count_zero"),
    ("window_count_zero", "tokenizer_absent"),
    ("tokenizer_digest", "windows_sha"),
    ("windows_sha", "env_key_voyage"),
    ("env_key_voyage", "key_missing"),
)


@pytest.mark.parametrize("first, second", POST_CLAIM_PAIRS)
def test_build_post_claim_order_pairs(first, second, build_env, monkeypatch):
    """Entry item 9's order: with two adjacent conditions set, the earlier check wins."""
    b = build_env
    over = {**_post_claim_condition(first, b, monkeypatch),
            **_post_claim_condition(second, b, monkeypatch)}
    outcome, reason = POST_CLAIM_CASES[first]
    code = _call(b.mods, _build_argv(b.env, over))
    assert code == "refused: " + reason
    data = _load(_build_record(b))
    assert data["outcome"] == outcome
    assert data["reason"] == reason


@pytest.mark.parametrize("case", ("key_under_embeddings_root", "key_under_build_root_only"))
def test_build_env_check_reads_embeddings_root(case, build_env, monkeypatch):
    """Entry item 9(f): the check reads embeddings.REPO_ROOT / ".env", the file from_env
    reads, not the build's own REPO_ROOT."""
    b = build_env
    other = b.env.root / "embeddings-root"
    other.mkdir()
    monkeypatch.setattr(b.mods.eb, "REPO_ROOT", other)
    target = other if case == "key_under_embeddings_root" else b.env.repo
    (target / ".env").write_text(f"VOYAGE_API_KEY={FIXTURE_VALUE}\n", encoding="utf-8")
    code = _call(b.mods, _build_argv(b.env))
    if case == "key_under_embeddings_root":
        assert code == "refused: " + _DOTENV_KEY_REASON
    else:
        assert code in (0, None)

def test_build_completed_record_and_store(build_env, capfd):
    """Entry items 13 to 16: the record, the reads, the cost block, the vector file and the
    store manifest of a completed build."""
    import hashlib
    import numpy as np
    b = build_env
    (b.env.repo / ".env").write_text("# fixture\n", encoding="utf-8")
    capfd.readouterr()
    code = _call(b.mods, _build_argv(b.env))
    out, err = capfd.readouterr()
    assert code in (0, None)
    assert out == COMPLETED_LINE.format(windows=FIXTURE_WINDOWS, tokens=FIXTURE_TOKENS,
                                        requests=1, billed=FIXTURE_TOKENS) + "\n"
    data = _load(_build_record(b))
    assert sorted(data) == sorted(BUILD_RECORD_KEYS)
    assert data["outcome"] == "completed"
    assert data["checks_run"] == list(BUILD_CHECKS_RUN)
    assert data["tokenizer_sha256"] == hashlib.sha256(_TOKENIZER_BYTES).hexdigest()
    assert data["reads"] == {
        "prep_record": f"docs/windows/{RUN_ID}/prep.json",
        "earlier_build_records": {"pattern": EARLIER_PATTERN, "found": 0},
        "env_file": ".env",
        "provider_key": "VOYAGE_API_KEY",
        "tokenizer": None,
        "window_texts": f"data/windows/{RUN_ID}/windows.jsonl",
    }
    assert data["billed_tokens"] == FIXTURE_TOKENS
    assert data["cost"] == {"model_calls": 1, "network_attempts": 1, "requests_sent": 1,
                            "spend_usd": b.mods.ec.estimate_usd([FIXTURE_TOKENS])}
    store = _build_data_dir(b)
    names = sorted(p.name for p in store.iterdir())
    assert names == ["store-manifest.json", "vectors.f32"]
    vectors = (store / "vectors.f32").read_bytes()
    assert vectors == np.eye(FIXTURE_WINDOWS, DIMENSION, dtype=np.float32).tobytes()
    manifest_bytes = (store / "store-manifest.json").read_bytes()
    assert data["store_manifest_sha256"] == hashlib.sha256(manifest_bytes).hexdigest()
    prep = _load(b.prep)
    assert json.loads(manifest_bytes) == {
        "prep_run_id": RUN_ID,
        "windows_sha256": prep["windows_file"]["sha256"],
        "windows_lines": FIXTURE_WINDOWS,
        "window_plan": prep["window_plan"],
        "empty_document_rule": "one-window",
        "model": MODEL,
        "dimension": DIMENSION,
        "input_type": "document",
        "vectors_file": "vectors.f32",
        "dtype": "float32",
        "shape": [FIXTURE_WINDOWS, DIMENSION],
        "vectors_sha256": hashlib.sha256(vectors).hexdigest(),
        "row_order": ROW_ORDER_RULE,
    }
    assert b.key.embedder.calls == [("document", FIXTURE_WINDOWS)]


@pytest.mark.parametrize("batching", ("default", "one_input_per_request"))
def test_build_requests_and_attempts(batching, build_env, monkeypatch):
    """Entry items 10 and 15, and item 18 (vi): one attempt and one request per slice of
    embeddings.plan_batches, and model_calls equals requests_sent."""
    b = build_env
    slices = 1
    if batching == "one_input_per_request":
        _one_input_per_request(b, monkeypatch)
        slices = FIXTURE_WINDOWS
    code = _call(b.mods, _build_argv(b.env))
    assert code in (0, None)
    data = _load(_build_record(b))
    cost = data["cost"]
    assert cost["network_attempts"] == slices
    assert cost["requests_sent"] == slices
    assert cost["model_calls"] == cost["requests_sent"]
    assert len(b.key.embedder.calls) == slices
    kinds = {kind for kind, _ in b.key.embedder.calls}
    assert kinds == {"document"}
    assert data["billed_tokens"] == FIXTURE_TOKENS


@pytest.mark.parametrize("phase", ("preflight", "billed_tokens", "embed"))
def test_build_budget_stops(phase, build_env, monkeypatch, capfd):
    """Entry item 11 and item 18 (i): each phase's stop is its own outcome, never the
    generic failure, and no dollar figure reaches the exit or the record. An embed-phase
    stop records network_attempts 2 and requests_sent 1 for one request sent: item 10
    counts an attempt before embed_within_ceiling checks the ceiling, and the stopped
    slice is never sent (MF's ruling of 2026-11-16)."""
    b = build_env
    if phase == "preflight":
        _edit_prep(b, lambda d: d["counts"].update(tokens=100_000_001))
        outcome, reason = POST_CLAIM_CASES["ceiling"]
        attempts, sent = 0, 0
    elif phase == "billed_tokens":
        b.key.embedder = _FakeEmbedder(reports_spend=False)
        outcome, reason = BILLED_OUTCOME, BILLED_REASON
        attempts, sent = 0, 0
    else:
        _one_input_per_request(b, monkeypatch)
        b.key.embedder.extra_billed = 100_000_000
        outcome, reason = STOPPED_OUTCOME, STOPPED_REASON
        attempts, sent = 2, 1
    capfd.readouterr()
    code = _call(b.mods, _build_argv(b.env))
    out, err = capfd.readouterr()
    assert code == "refused: " + reason
    text = _build_record(b).read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["outcome"] == outcome
    assert data["reason"] == reason
    assert data["exception_type"] == "EmbedBudgetExceeded"
    assert data["cost"]["network_attempts"] == attempts
    assert data["cost"]["requests_sent"] == sent
    if phase == "billed_tokens":
        assert data["billed_tokens"] is None
    _assert_cost_block(data)
    vectors_written = (_build_data_dir(b) / "vectors.f32").exists()
    assert not vectors_written
    dollars = (str(code) + out + err + text).count("$")
    assert dollars == 0


def test_build_vendor_error_mid_run(build_env, monkeypatch):
    """Entry item 12: a vendor error on the second request is the generic failure, with the
    tokens billed so far and the unanswered attempt recorded."""
    b = build_env
    _one_input_per_request(b, monkeypatch)
    b.key.embedder.raise_on_call = 2
    b.key.embedder.raise_with = RuntimeError(WORD)
    code = _call(b.mods, _build_argv(b.env))
    assert code == UNEXPECTED_MESSAGE
    data = _load(_build_record(b))
    assert data["outcome"] == "failed"
    assert data["exception_type"] == "RuntimeError"
    assert data["reason"] == UNEXPECTED_REASON
    assert data["billed_tokens"] == FIRST_WINDOW_TOKENS
    assert data["cost"]["network_attempts"] == 2
    assert data["cost"]["requests_sent"] == 1
    _assert_cost_block(data)
    names = sorted(p.name for p in _build_data_dir(b).iterdir())
    assert names == []


def test_build_interrupt_is_recorded_and_reraised(build_env):
    """Entry item 12: an interrupt is recorded as failed, the run was interrupted, and
    re-raised."""
    b = build_env
    b.key.embedder.raise_on_call = 1
    b.key.embedder.raise_with = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        _call(b.mods, _build_argv(b.env))
    data = _load(_build_record(b))
    assert data["outcome"] == "failed"
    assert data["exception_type"] == "KeyboardInterrupt"
    assert data["reason"] == INTERRUPTED_REASON
    assert data["billed_tokens"] == 0
    assert data["cost"]["network_attempts"] == 1
    assert data["cost"]["requests_sent"] == 0
    _assert_cost_block(data)


@pytest.mark.parametrize("target", ("vectors.f32", "store-manifest.json"))
def test_build_write_failures(target, build_env, monkeypatch):
    """Entry item 13: a failure writing the vectors leaves no vector file and no temporary
    file; a failure writing the manifest leaves vectors.f32 and no manifest."""
    b = build_env
    original = b.mods.eb._atomic_write_bytes

    def write(path, data):
        if Path(path).name == target:
            raise OSError("fixture write failure")
        original(path, data)

    monkeypatch.setattr(b.mods.eb, "_atomic_write_bytes", write)
    code = _call(b.mods, _build_argv(b.env))
    assert code == UNEXPECTED_MESSAGE
    data = _load(_build_record(b))
    assert data["outcome"] == "failed"
    assert data["exception_type"] == "OSError"
    assert data["billed_tokens"] == FIXTURE_TOKENS
    _assert_cost_block(data)
    names = sorted(p.name for p in _build_data_dir(b).iterdir())
    expected = [] if target == "vectors.f32" else ["vectors.f32"]
    assert names == expected


@pytest.mark.parametrize("route", ("completed", "tokenizer_digest", "vendor_error",
                                   "budget_embed"))
def test_build_outputs_hold_no_ids_and_pass_check_record(route, build_env, monkeypatch, capfd):
    """Item 18 (ii): no sentinel and no fixture path in the exit, stdout, stderr, the record
    or the manifest, and the record passes check_record."""
    b = build_env
    over = {}
    if route == "tokenizer_digest":
        over = _post_claim_condition("tokenizer_digest", b, monkeypatch)
    elif route == "vendor_error":
        b.key.embedder.raise_on_call = 1
        b.key.embedder.raise_with = RuntimeError(WORD)
    elif route == "budget_embed":
        _one_input_per_request(b, monkeypatch)
        b.key.embedder.extra_billed = 100_000_000
    capfd.readouterr()
    code = _call(b.mods, _build_argv(b.env, over))
    out, err = capfd.readouterr()
    text = _build_record(b).read_text(encoding="utf-8")
    manifest = _build_data_dir(b) / "store-manifest.json"
    manifest_text = manifest.read_text(encoding="utf-8") if manifest.exists() else ""
    assert _leaks(b, str(code), out, err, text, manifest_text) == 0
    b.mods.s2.check_record(json.loads(text))


def test_build_provider_key_set_matches_score_retrieval(build_mods):
    """Item 18 (iii): the build's copy of the key set equals score_retrieval's and this
    file's; guard_restore undoes the guard that importing score_retrieval installs."""
    import score_retrieval
    ours = sorted(PROVIDER_KEYS)
    assert sorted(build_mods.bw.PROVIDER_KEYS) == ours
    assert sorted(score_retrieval.PROVIDER_KEYS) == ours


def test_build_installs_no_guard_in_a_fresh_process(named_tmp):
    """Item 18 (iv), ruling of 2026-11-13: in a fresh interpreter the build path imports
    embed_corpus, installs no guard and refuses the bad run id first. The child prints True
    or False only and writes no file."""
    import subprocess
    tokenizer = named_tmp / "tokenizer.json"
    tokenizer.write_bytes(_TOKENIZER_BYTES)
    argv = ["build", "--run-id", "not a run id", "--prep-run-id", RUN_ID,
            "--tokenizer", str(tokenizer), "--price-per-mtok", "0.02"]
    child = (
        "import socket, sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'scripts')!r})\n"
        "saved = socket.socket\n"
        "import build_windows\n"
        "try:\n"
        f"    build_windows.main({argv!r})\n"
        "    code = None\n"
        "except SystemExit as exc:\n"
        "    code = exc.code\n"
        "print(socket.socket is saved and 'score_retrieval' not in sys.modules\n"
        f"      and 'embed_corpus' in sys.modules and code == {BUILD_RUN_ID_MESSAGE!r})\n"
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


def test_build_import_closure(monkeypatch):
    """Ruling of 2026-11-13: importing embed_corpus afresh, with the deny gate on, imports
    no score_retrieval and leaves socket.socket alone. Not a build test; it holds today."""
    saved = socket.socket
    for name in ("score_retrieval", "embed_corpus", "attribute", "pool_candidates",
                 "embeddings"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    _DENY["active"] = True
    try:
        import embed_corpus  # noqa: F401
    finally:
        _DENY["active"] = False
    imported = "score_retrieval" in sys.modules
    assert not imported
    assert socket.socket is saved


def test_build_check_record_refusal_leaves_empty_record(build_env, monkeypatch):
    """Entry item 8: claimed, refused by check_record inside the finally block, never
    written."""
    b = build_env

    def refuse(record: dict) -> None:
        raise SystemExit("record refused: fixture")

    monkeypatch.setattr(b.mods.s2, "check_record", refuse)
    code = _call(b.mods, _build_argv(b.env))
    refused = code not in (0, None)
    assert refused
    size = _build_record(b).stat().st_size
    assert size == 0


def test_build_read_back_mismatch_is_a_failure(build_env, monkeypatch):
    """MF's ruling of 2026-11-16 and entry item 13: vectors.f32 is read back and re-hashed
    before the manifest; a mismatch is a failure with a fixed reason, no manifest is
    written, and vectors.f32 stays, as item 13 states for a failure after the rename."""
    b = build_env
    monkeypatch.setattr(b.mods.bw, "_read_back_bytes", lambda path: b"fixture mismatch")
    code = _call(b.mods, _build_argv(b.env))
    assert code == READBACK_MESSAGE
    data = _load(_build_record(b))
    assert data["outcome"] == "failed"
    assert data["exception_type"] == "SystemExit"
    assert data["reason"] == READBACK_REASON
    assert data["billed_tokens"] == FIXTURE_TOKENS
    _assert_cost_block(data)
    names = sorted(p.name for p in _build_data_dir(b).iterdir())
    assert names == ["vectors.f32"]


def test_build_code_commit_is_the_scripts_own_head(build_env, monkeypatch):
    b = build_env
    monkeypatch.chdir(b.env.root)
    code = _call(b.mods, _build_argv(b.env))
    assert code in (0, None)
    _assert_script_head(_load(_build_record(b)), b.env.root)
