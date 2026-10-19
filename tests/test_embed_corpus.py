"""Tests for the stage 2 embedding ceiling in `embed_corpus.py`.

Ruled by MF on 2026-10-05: $2.00 per keyed run, priced at `voyage-4-lite`'s paid rate of
$0.02 per million tokens. Everything here uses `MockEmbedder`, `MockTokenizer` or a double
built on them: no key, no network, no tokenizer download, and nothing under `runs/` is read.
`do_run` is driven with a stub corpus manifest and temporary query, corpus and output paths,
so no committed manifest, query file or corpus text is opened.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import embed_corpus as ec  # noqa: E402
import embeddings as emb  # noqa: E402

RUNS = emb.REPO_ROOT / "runs"
DOC_IDS = ["doc-a", "doc-b", "doc-c"]

# Every file open and directory listing in this process raises an audit event, whatever
# function made it, so the runs/ check does not depend on which pathlib or io call a later
# change uses. A hook cannot be removed once added; it records only while `active`, and
# with `deny` set it also blocks the operation, so a matched file is never read. Paths are
# compared by os.path.realpath, so direct, "..", relative and symlinked forms all match.
_AUDIT: dict = {"active": False, "root": RUNS, "touched": [], "deny": False}


def _audit(event: str, args: tuple) -> None:
    if not _AUDIT["active"] or event not in ("open", "os.listdir", "os.scandir", "glob.glob"):
        return
    target = args[0] if args else None
    if isinstance(target, (str, bytes, os.PathLike)):
        path = os.path.realpath(os.fsdecode(target))
        root = os.path.realpath(_AUDIT["root"])
        if path == root or path.startswith(root + os.sep):
            _AUDIT["touched"].append(path)
            if _AUDIT["deny"]:
                raise PermissionError(f"audit hook denied {event} on {path}")


sys.addaudithook(_audit)


class BilledMock(emb.MockEmbedder):
    """A mock that reports billed tokens, the double the in-run check needs.

    It bills each call's local token count, or `bill_per_call` when set, to stand in for a
    vendor that bills more than was planned. `events` lets a test see call order.
    """

    def __init__(self, bill_per_call: int | None = None, events: list | None = None) -> None:
        super().__init__(dimension=8)
        self.tokens_used = 0
        self.calls: list[tuple[str, int]] = []
        self.bill_per_call = bill_per_call
        self.events = events if events is not None else []

    def embed(self, texts, kind="document", token_counts=None):
        self.calls.append((kind, len(texts)))
        self.events.append("embed")
        if self.bill_per_call is not None:
            self.tokens_used += self.bill_per_call
        else:
            self.tokens_used += sum(token_counts or [])
        return super().embed(texts, kind=kind, token_counts=token_counts)


class NoMeter(emb.Embedder):
    """A non-mock embedder with no `tokens_used`."""

    name = "no-meter"
    dimension = 8

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts, kind="document", token_counts=None):
        self.calls += 1
        return np.zeros((len(texts), self.dimension), dtype=np.float32)


@pytest.fixture
def mocked_run(tmp_path, monkeypatch):
    """Point `do_run` at a stub manifest and temporary paths; return a runner."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for i, doc_id in enumerate(DOC_IDS):
        (corpus / f"{doc_id}.txt").write_text(" ".join(f"w{i}x{j}" for j in range(20)))
    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        "".join(json.dumps({"query_id": f"t{i}", "query": f"test query {i}"}) + "\n"
                for i in range(2))
    )
    manifest = {"documents": [{"id": d} for d in DOC_IDS], "corpus": {"corpus_sha256": "0" * 64}}
    monkeypatch.setattr(ec, "load_manifest", lambda: manifest)
    default_out_manifest = tmp_path / "out" / "manifest.json"

    def run(embedder, *extra: str, out_manifest: Path | None = None) -> int:
        monkeypatch.setattr(ec, "_embedder", lambda args: embedder)
        target = out_manifest or default_out_manifest
        monkeypatch.setattr(sys, "argv", [
            "embed_corpus.py", "run", "--mock",
            "--queries", str(queries), "--corpus", str(corpus),
            "--out-dir", str(tmp_path / "out"), "--out-manifest", str(target),
            *extra,
        ])
        return ec.main()

    run.out_manifest = default_out_manifest
    run.queries, run.corpus = queries, corpus
    return run


def test_the_estimate_prices_planned_tokens_at_the_recorded_rate():
    assert ec.VOYAGE_PRICE_PER_MTOK_USD == 0.02
    assert ec.STAGE2_CEILING_USD == 2.00
    assert ec.estimate_usd([1_000_000]) == pytest.approx(0.02)
    assert ec.estimate_usd([250_000, 750_000, 500_000]) == pytest.approx(0.03)
    assert ec.estimate_usd([]) == 0


def test_preflight_refuses_an_estimate_over_the_ceiling():
    with pytest.raises(ec.EmbedBudgetExceeded, match="exceeds the \\$2.00 ceiling"):
        ec.preflight(ec.estimate_usd([100_000_001]))
    with pytest.raises(ec.EmbedBudgetExceeded, match="refusing to start"):
        ec.preflight(1.01, ceiling_usd=1.00)


def test_preflight_accepts_the_recorded_stage_1_size():
    # 35,500,000 tokens is the size implied by the recorded $0.71 at $0.02 per million
    # tokens: the corpus with its 10% chunk overlap (decisions/portfolio.md in the vault,
    # 2026-08-26 entry on the phase-2 chunking scorer, "2. Chunk overlap: 10%").
    estimate = ec.estimate_usd([35_500_000])
    assert estimate == pytest.approx(0.71)
    ec.preflight(estimate)


def test_preflight_refuses_a_ceiling_that_is_not_above_zero():
    for ceiling in (0.0, -1.0):
        with pytest.raises(ec.EmbedBudgetExceeded, match="must be above \\$0"):
            ec.preflight(0.0, ceiling_usd=ceiling)


def test_the_preflight_runs_before_the_first_embed_call(mocked_run, monkeypatch):
    events: list[str] = []
    real = ec.preflight

    def spy(estimate, ceiling_usd=ec.STAGE2_CEILING_USD):
        events.append("preflight")
        return real(estimate, ceiling_usd)

    monkeypatch.setattr(ec, "preflight", spy)
    assert mocked_run(BilledMock(events=events)) == 0
    assert events[0] == "preflight"
    assert events.count("preflight") == 1
    assert "embed" in events


def test_a_run_stops_before_a_request_that_would_pass_the_ceiling():
    # Three requests of 600,000 tokens: the 900,000-token cap puts each in its own. At $0.02
    # per million the first costs $0.012 and the second would take spend to $0.024, past a
    # $0.02 ceiling. With a 1.2x margin the second request would have gone out.
    double = BilledMock()
    with pytest.raises(ec.EmbedBudgetExceeded, match="run stopped"):
        ec.embed_within_ceiling(double, ["a", "b", "c"], "document",
                                [600_000, 600_000, 600_000], ceiling_usd=0.02)
    assert len(double.calls) == 1
    assert double.tokens_used == 600_000


def test_a_limited_run_is_held_to_the_same_ceiling(mocked_run):
    # A vendor billing 120M tokens for the first request ($2.40 at the recorded rate) leaves
    # no room under the default $2.00 ceiling, so a --limit run stops before its query
    # request: the check counts what the document phase already billed.
    double = BilledMock(bill_per_call=120_000_000)
    with pytest.raises(ec.EmbedBudgetExceeded, match="run stopped"):
        mocked_run(double, "--limit", "2")
    assert double.calls == [("document", 2)]
    assert not mocked_run.out_manifest.exists()


def test_the_ceiling_tests_do_not_open_the_runs_directory(mocked_run, tmp_path):
    # The hook is shown to fire first, against a stand-in directory, so an empty result
    # below is not a hook that never ran.
    sentinel = tmp_path / "sentinel"
    sentinel.mkdir()
    _AUDIT.update(active=True, root=sentinel, touched=[])
    try:
        (sentinel / "probe.txt").write_text("x")
    finally:
        _AUDIT["active"] = False
    assert _AUDIT["touched"], "the audit hook did not record an open"

    # main and do_run do not create the parent of --out-manifest, so the test does.
    for name in ("run1", "run2", "run3"):
        (tmp_path / name).mkdir()
    _AUDIT.update(active=True, root=RUNS, touched=[])
    try:
        test_the_estimate_prices_planned_tokens_at_the_recorded_rate()
        test_preflight_refuses_an_estimate_over_the_ceiling()
        test_preflight_accepts_the_recorded_stage_1_size()
        test_preflight_refuses_a_ceiling_that_is_not_above_zero()
        test_a_run_stops_before_a_request_that_would_pass_the_ceiling()
        test_per_request_calls_give_the_same_matrix_as_one_call()
        # One output manifest per run, so the overwrite guard cannot fire before the ceiling.
        assert mocked_run(BilledMock(), out_manifest=tmp_path / "run1" / "manifest.json") == 0
        with pytest.raises(ec.EmbedBudgetExceeded):
            mocked_run(BilledMock(bill_per_call=120_000_000), "--limit", "2",
                       out_manifest=tmp_path / "run2" / "manifest.json")
        with pytest.raises(ec.EmbedBudgetExceeded):
            mocked_run(NoMeter(), out_manifest=tmp_path / "run3" / "manifest.json")
    finally:
        _AUDIT["active"] = False
    assert _AUDIT["touched"] == []


def test_per_request_calls_give_the_same_matrix_as_one_call():
    # This checks that the wrapper reassembles the matrix in order across requests, using
    # the mock. It does not show that the real embedder gives identical vectors when a
    # corpus is sent in several requests rather than one.
    texts = [f"text {i}" for i in range(5)]
    counts = [600_000, 600_000, 10, 10, 600_000]
    double = BilledMock()
    wrapped = ec.embed_within_ceiling(double, texts, "document", counts)
    assert len(double.calls) == len(emb.plan_batches(counts)) == 3
    whole = emb.MockEmbedder(dimension=8).embed(texts, kind="document", token_counts=counts)
    assert np.array_equal(wrapped, whole)


def test_an_embedder_that_cannot_report_billed_tokens_is_refused(mocked_run):
    meterless = NoMeter()
    with pytest.raises(ec.EmbedBudgetExceeded, match="cannot report billed tokens"):
        mocked_run(meterless)
    assert meterless.calls == 0
    assert ec.billed_tokens(emb.MockEmbedder()) == 0


class Reached(Exception):
    """Raised by a patched step that a refused run must never reach. Not a SystemExit,
    so `pytest.raises(SystemExit)` cannot mistake it for a refusal."""


@pytest.fixture
def refusing_run(tmp_path, monkeypatch):
    """A runner for refusal tests. Every step past the guard raises `Reached`.

    `load_manifest` and `load_queries` would read the real corpus manifest and query
    file, `_embedder` and `VoyageEmbedder.from_env` read the key, `_tokenizer` would
    download the tokenizer, and `embed_within_ceiling` is the embed call. `--mock` is
    not passed, so the key path is the one a real run would take.
    """
    def reached(name):
        def _raise(*args, **kwargs):
            raise Reached(name)
        return _raise

    for name in ("load_manifest", "load_queries", "_embedder", "_tokenizer",
                 "embed_within_ceiling"):
        monkeypatch.setattr(ec, name, reached(name))
    monkeypatch.setattr(emb.VoyageEmbedder, "from_env", reached("from_env"))
    queries = tmp_path / "queries.jsonl"
    queries.write_text(json.dumps({"query_id": "t0", "query": "test query"}) + "\n")
    corpus = tmp_path / "corpus"
    corpus.mkdir()

    def run(*args: str) -> None:
        monkeypatch.setattr(sys, "argv", ["embed_corpus.py", "run", *args])
        ec.main()

    run.tmp, run.queries, run.corpus = tmp_path, queries, corpus
    return run


def _files(root: Path) -> dict[str, bytes]:
    """Every regular file under a temporary directory, with its bytes. Symlinks are
    skipped, never followed, because one of them points at the real query file."""
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and not p.is_symlink()}


def test_a_run_refuses_an_existing_manifest_path(refusing_run):
    existing = refusing_run.tmp / "out" / "manifest.json"
    existing.parent.mkdir()
    existing.write_bytes(b'{"stage": 1}\n')
    before = _files(refusing_run.tmp)
    with pytest.raises(SystemExit, match="already exists"):
        refusing_run("--queries", str(refusing_run.queries), "--corpus", str(refusing_run.corpus),
                     "--out-dir", str(refusing_run.tmp / "out"), "--out-manifest", str(existing))
    assert existing.read_bytes() == b'{"stage": 1}\n'
    assert _files(refusing_run.tmp) == before


def test_run_requires_queries(refusing_run, capsys):
    with pytest.raises(SystemExit) as exc:
        refusing_run("--corpus", str(refusing_run.corpus),
                     "--out-manifest", str(refusing_run.tmp / "out" / "manifest.json"))
    assert exc.value.code == 2
    assert "the following arguments are required: --queries" in capsys.readouterr().err


def test_run_refuses_the_full_query_file(refusing_run, monkeypatch):
    # Self-check first, on a temporary stand-in: deny mode blocks and records the direct,
    # "..", relative and symlinked forms, so an empty record below is not a hook that missed.
    stand_in_dir = refusing_run.tmp / "stand-in"
    stand_in_dir.mkdir()
    stand_in = stand_in_dir / "queries.jsonl"
    stand_in.write_text("{}\n")
    stand_in_link = refusing_run.tmp / "stand-in-link.jsonl"
    os.symlink(str(stand_in), stand_in_link)
    monkeypatch.chdir(stand_in_dir)
    probes = [str(stand_in), str(stand_in_dir / ".." / "stand-in" / "queries.jsonl"),
              "queries.jsonl", str(stand_in_link)]
    _AUDIT.update(active=True, root=stand_in, touched=[], deny=True)
    try:
        for probe in probes:
            with pytest.raises(PermissionError):
                open(probe).close()
    finally:
        _AUDIT.update(active=False, deny=False)
    assert len(_AUDIT["touched"]) == len(probes)

    full = ec.QUERIES_PATH  # suites/queries.jsonl, used only as a path string
    link = refusing_run.tmp / "full-link.jsonl"
    os.symlink(str(full), link)  # creating a symlink reads nothing
    monkeypatch.chdir(emb.REPO_ROOT / "scripts")
    forms = [str(full), str(full.parent.parent / "scripts" / ".." / "suites" / "queries.jsonl"),
             os.path.join("..", "suites", "queries.jsonl"), str(link)]
    before = _files(refusing_run.tmp)
    _AUDIT.update(active=True, root=full, touched=[], deny=True)
    try:
        for form in forms:
            with pytest.raises(SystemExit, match="suites/queries.jsonl"):
                refusing_run("--queries", form, "--corpus", str(refusing_run.corpus),
                             "--out-dir", str(refusing_run.tmp / "out"),
                             "--out-manifest", str(refusing_run.tmp / "out" / "manifest.json"))
    finally:
        _AUDIT.update(active=False, deny=False)
    assert _AUDIT["touched"] == []
    assert _files(refusing_run.tmp) == before


def test_a_run_with_the_default_manifest_path_is_refused(refusing_run, monkeypatch):
    stand_in = refusing_run.tmp / "default" / "embedding-manifest.json"
    stand_in.parent.mkdir()
    stand_in.write_bytes(b'{"stage": 1}\n')
    monkeypatch.setattr(ec.embeddings, "EMBEDDING_MANIFEST", stand_in)
    before = _files(refusing_run.tmp)
    with pytest.raises(SystemExit, match="already exists"):
        refusing_run("--queries", str(refusing_run.queries), "--corpus", str(refusing_run.corpus),
                     "--out-dir", str(refusing_run.tmp / "out"))
    assert stand_in.read_bytes() == b'{"stage": 1}\n'
    assert _files(refusing_run.tmp) == before


@pytest.fixture
def record_dir(tmp_path, monkeypatch):
    """Point the record base at a temporary directory. `STAGE2_RECORD_DIR` does not exist
    before R2, so every test using this fixture errors at setup until then."""
    base = tmp_path / "stage2"
    monkeypatch.setattr(ec, "STAGE2_RECORD_DIR", base)
    return base


def _record(base: Path, run_id: str) -> dict:
    return json.loads((base / run_id / "embed.json").read_text())


def _refused(refusing_run, *extra: str) -> None:
    refusing_run("--queries", str(refusing_run.queries), "--corpus", str(refusing_run.corpus),
                 "--out-dir", str(refusing_run.tmp / "out"),
                 "--out-manifest", str(refusing_run.tmp / "out" / "manifest.json"), *extra)


def _values(obj):
    """Every leaf value in a JSON-shaped object."""
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _values(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _values(value)
    else:
        yield obj


def test_the_record_holds_planned_and_billed_tokens_and_requests(mocked_run, record_dir):
    assert mocked_run(BilledMock(), "--run-id", "r1") == 0
    rec = _record(record_dir, "r1")
    # Mock tokens are whitespace words: three 20-word documents and two 3-word queries.
    assert rec["step"] == "embed" and rec["run_id"] == "r1"
    assert rec["outcome"] == "completed" and rec["exception_type"] is None
    assert rec["planned_tokens"] == rec["billed_tokens"] == 3 * 20 + 2 * 3
    assert rec["requests_planned"] == rec["requests_sent"] == 2


def test_a_ceiling_stop_still_writes_its_record(mocked_run, record_dir):
    with pytest.raises(ec.EmbedBudgetExceeded, match="run stopped"):
        mocked_run(BilledMock(bill_per_call=120_000_000), "--limit", "2", "--run-id", "r2")
    rec = _record(record_dir, "r2")
    assert rec["outcome"] == "stopped by the ceiling" and rec["exception_type"] is None
    assert rec["billed_tokens"] == 120_000_000
    assert rec["requests_planned"] == 2 and rec["requests_sent"] == 1
    assert rec["matrices"] == {"documents": None, "queries": None}
    assert rec["checks_run"] == []


def test_a_preflight_refusal_still_writes_its_record(mocked_run, record_dir, monkeypatch):
    # do_run passes STAGE2_CEILING_USD to preflight at call time, so patching it takes effect.
    monkeypatch.setattr(ec, "STAGE2_CEILING_USD", 1e-9)
    double = BilledMock()
    with pytest.raises(ec.EmbedBudgetExceeded, match="refusing to start"):
        mocked_run(double, "--run-id", "r3")
    rec = _record(record_dir, "r3")
    assert rec["outcome"] == "refused by the preflight"
    assert rec["billed_tokens"] == 0 and rec["requests_sent"] == 0
    assert double.calls == []
    assert rec["matrices"] == {"documents": None, "queries": None}
    assert rec["checks_run"] == []


class Failing(BilledMock):
    def embed(self, texts, kind="document", token_counts=None):
        raise RuntimeError("vendor detail that must not reach the record: doc-a, test query 0")


def test_a_failed_run_records_only_the_exception_type_name(mocked_run, record_dir):
    with pytest.raises(RuntimeError):
        mocked_run(Failing(), "--run-id", "r4")
    text = (record_dir / "r4" / "embed.json").read_text()
    rec = json.loads(text)
    assert rec["outcome"] == "failed" and rec["exception_type"] == "RuntimeError"
    assert "vendor detail" not in text


def test_the_record_names_each_read_and_holds_no_document_id_or_query_text(
        mocked_run, record_dir, tmp_path):
    assert mocked_run(BilledMock(), "--run-id", "r5") == 0
    text = (record_dir / "r5" / "embed.json").read_text()
    rec = json.loads(text)
    assert set(rec) == {"step", "run_id", "outcome", "exception_type", "planned_tokens",
                        "billed_tokens", "requests_planned", "requests_sent", "reads",
                        "matrices", "checks_run"}
    # The temporary queries file and corpus are outside the repo, so they carry no path.
    assert rec["reads"] == {"corpus_manifest": "manifests/corpus-manifest.json",
                            "queries_file": None, "corpus_texts": None}
    assert not any(isinstance(v, str) and v.startswith("/") for v in _values(rec))
    assert str(tmp_path) not in text
    assert not any(doc_id in text for doc_id in DOC_IDS)
    assert "test query" not in text


def test_an_existing_record_is_refused_before_any_embed(refusing_run, record_dir):
    existing = record_dir / "r6" / "embed.json"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b'{"outcome": "completed"}\n')
    before = _files(refusing_run.tmp)
    with pytest.raises(SystemExit, match="already exists; a record is never overwritten"):
        _refused(refusing_run, "--run-id", "r6")
    assert existing.read_bytes() == b'{"outcome": "completed"}\n'
    assert _files(refusing_run.tmp) == before


@pytest.mark.parametrize("bad", ["", "-r", "../r", "r/s", "r..s", "r" * 101, "r é"])
def test_a_run_id_outside_the_rule_is_refused(refusing_run, record_dir, bad):
    before = _files(refusing_run.tmp)
    with pytest.raises(SystemExit, match="run id refused"):
        _refused(refusing_run, f"--run-id={bad}")
    assert not record_dir.exists()
    assert _files(refusing_run.tmp) == before


def test_a_guard_refusal_writes_no_record(refusing_run, record_dir):
    existing = refusing_run.tmp / "out" / "manifest.json"
    existing.parent.mkdir()
    existing.write_bytes(b"{}\n")
    with pytest.raises(SystemExit, match="a run never writes over a manifest"):
        _refused(refusing_run, "--run-id", "r7")
    with pytest.raises(SystemExit, match="suites/queries.jsonl"):
        refusing_run("--queries", str(ec.QUERIES_PATH), "--corpus", str(refusing_run.corpus),
                     "--out-dir", str(refusing_run.tmp / "fresh"),
                     "--out-manifest", str(refusing_run.tmp / "fresh" / "manifest.json"),
                     "--run-id", "r8")
    assert not record_dir.exists()


def test_no_record_without_run_id(mocked_run, record_dir):
    assert mocked_run(BilledMock()) == 0
    assert not record_dir.exists()


class Stopping(BilledMock):
    def embed(self, texts, kind="document", token_counts=None):
        raise SystemExit("vendor stop")


def test_a_system_exit_inside_the_run_is_recorded_as_failed_and_reraised(mocked_run, record_dir):
    with pytest.raises(SystemExit, match="vendor stop"):
        mocked_run(Stopping(), "--run-id", "r9")
    text = (record_dir / "r9" / "embed.json").read_text()
    rec = json.loads(text)
    assert rec["outcome"] == "failed" and rec["exception_type"] == "SystemExit"
    assert "vendor stop" not in text


def test_an_embedder_that_cannot_report_billed_tokens_records_its_refusal(mocked_run, record_dir):
    meterless = NoMeter()
    with pytest.raises(ec.EmbedBudgetExceeded, match="cannot report billed tokens"):
        mocked_run(meterless, "--run-id", "r10")
    rec = _record(record_dir, "r10")
    assert rec["outcome"] == "refused: embedder cannot report billed tokens"
    assert rec["outcome"] != "refused by the preflight"
    assert rec["exception_type"] is None
    assert rec["requests_sent"] == 0 and meterless.calls == 0


def test_the_record_carries_each_matrix_digest_and_size_check(mocked_run, record_dir):
    assert mocked_run(BilledMock(), "--run-id", "r11") == 0
    rec = _record(record_dir, "r11")
    manifest = json.loads(mocked_run.out_manifest.read_text())
    dim = manifest["embedding_dimension"]
    rows = {"documents": manifest["n_rows"], "queries": len(manifest["query_ids"])}
    files = {"documents": manifest["matrix_path"], "queries": manifest["query_matrix_path"]}
    assert set(rec["matrices"]) == {"documents", "queries"}
    for name in ("documents", "queries"):
        data = Path(files[name]).read_bytes()
        assert rec["matrices"][name] == {"sha256": hashlib.sha256(data).hexdigest(),
                                         "size_bytes": len(data),
                                         "size_ok": len(data) == rows[name] * dim * 4}
        assert rec["matrices"][name]["size_ok"] is True
    assert rec["checks_run"] == ["file_sha256", "size_rows_x_dim_x_4"]


def test_the_record_is_claimed_before_the_first_read(refusing_run, record_dir):
    with pytest.raises(Reached, match="load_manifest"):
        _refused(refusing_run, "--run-id", "r12")
    rec = _record(record_dir, "r12")
    assert rec["outcome"] == "failed" and rec["exception_type"] == "Reached"


def test_reads_inside_the_repo_carry_a_repo_relative_path_and_outside_reads_the_label_only(
        mocked_run, record_dir, tmp_path, monkeypatch):
    fake_root = tmp_path / "repo"
    (fake_root / "data" / "stage2").mkdir(parents=True)
    inside = fake_root / "data" / "stage2" / "dev-queries.jsonl"
    inside.write_text(mocked_run.queries.read_text())
    monkeypatch.setattr(ec.embeddings, "REPO_ROOT", fake_root)
    # argparse keeps the last --queries, so this one replaces the fixture's.
    assert mocked_run(BilledMock(), "--run-id", "r13", "--queries", str(inside)) == 0
    rec = _record(record_dir, "r13")
    assert rec["reads"]["queries_file"] == "data/stage2/dev-queries.jsonl"
    assert rec["reads"]["corpus_texts"] is None


# The --out-dir guard (MF's ruling of 2026-10-19): --out-dir is required, and a directory that
# resolves to EMBEDDING_DIR is refused, so a run's matrices never land beside stage 1's.
OUTDIR_SENTINEL_ID = "zz-outdir-sentinel-41"
OUTDIR_SENTINEL_TEXT = "PLUM-OUTDIR-SENTINEL question text"
OUTDIR_REFUSAL = "resolves to the stage 1 embedding directory"
DOC_ID_SHAPE = "[0-9]{4}-[0-9]{5}"


@pytest.fixture
def outdir_run(monkeypatch):
    """A runner for the --out-dir tests, on its own named temporary directory.

    Built on monkeypatch only, not tmp_path and not the fixtures above. Every step past the
    guards raises `Reached`, as in `refusing_run`. `EMBEDDING_DIR` is left alone here; each
    test patches it to the stand-in or leaves it real. The directory is removed at teardown
    and checked to be gone.
    """
    base = Path(tempfile.mkdtemp(prefix="test-embed-outdir-"))
    try:
        repo = base / "repo"
        stand_in = repo / "data" / "embeddings"
        stand_in.mkdir(parents=True)
        queries = base / "queries.jsonl"
        queries.write_text(json.dumps({"query_id": OUTDIR_SENTINEL_ID,
                                       "query": OUTDIR_SENTINEL_TEXT}) + "\n")
        corpus = base / "corpus"
        corpus.mkdir()

        def reached(name):
            def _raise(*args, **kwargs):
                raise Reached(name)
            return _raise

        for name in ("load_manifest", "load_queries", "_embedder", "_tokenizer",
                     "embed_within_ceiling"):
            monkeypatch.setattr(ec, name, reached(name))
        monkeypatch.setattr(emb.VoyageEmbedder, "from_env", reached("from_env"))
        monkeypatch.setattr(ec, "STAGE2_RECORD_DIR", base / "stage2")
        monkeypatch.chdir(repo)

        def run(*args: str) -> None:
            monkeypatch.setattr(sys, "argv", ["embed_corpus.py", "run", *args])
            ec.main()

        run.base, run.repo, run.stand_in = base, repo, stand_in
        run.args = ("--queries", str(queries), "--corpus", str(corpus),
                    "--out-manifest", str(base / "out" / "manifest.json"))
        yield run
    finally:
        monkeypatch.undo()  # restore the working directory before removing what it points into
        shutil.rmtree(base)
    assert not base.exists()


def _deny_self_check(root: Path) -> None:
    """Deny mode blocks and records an open under `root`, so an empty record later is not a
    hook that missed."""
    _AUDIT.update(active=True, root=root, touched=[], deny=True)
    try:
        with pytest.raises(PermissionError):
            open(root / "probe.f32", "wb").close()
    finally:
        _AUDIT.update(active=False, deny=False)
    assert _AUDIT["touched"], "the audit hook did not record an open"


def test_run_requires_out_dir(outdir_run, capsys):
    before = _files(outdir_run.base)
    with pytest.raises(SystemExit) as exc:
        outdir_run(*outdir_run.args)
    assert exc.value.code == 2
    assert "the following arguments are required: --out-dir" in capsys.readouterr().err
    assert not (outdir_run.base / "stage2").exists()
    assert _files(outdir_run.base) == before


@pytest.mark.parametrize("form", ["relative", "trailing slash", "absolute", "dot-dot", "symlink"])
def test_run_refuses_the_embedding_dir_in_every_path_form(outdir_run, monkeypatch, form):
    stand_in = outdir_run.stand_in
    monkeypatch.setattr(ec.embeddings, "EMBEDDING_DIR", stand_in)
    link = outdir_run.base / "embeddings-link"
    os.symlink(str(stand_in), link)
    paths = {"relative": "data/embeddings", "trailing slash": "data/embeddings/",
             "absolute": str(stand_in),
             "dot-dot": os.path.join("data", "..", "data", "embeddings"),
             "symlink": str(link)}
    _deny_self_check(stand_in)
    before = _files(outdir_run.base)
    _AUDIT.update(active=True, root=stand_in, touched=[], deny=True)
    try:
        with pytest.raises(SystemExit, match=OUTDIR_REFUSAL):
            outdir_run(*outdir_run.args, "--out-dir", paths[form])
    finally:
        _AUDIT.update(active=False, deny=False)
    assert _AUDIT["touched"] == []
    assert _files(outdir_run.base) == before


def test_run_refuses_the_real_embedding_dir_as_a_path_only(outdir_run, monkeypatch):
    _deny_self_check(outdir_run.stand_in)
    real = ec.embeddings.EMBEDDING_DIR  # data/embeddings, used only as a path string
    link = outdir_run.base / "real-embeddings-link"
    os.symlink(str(real), link)  # creating a symlink reads nothing
    monkeypatch.chdir(emb.REPO_ROOT / "scripts")
    forms = [str(real), os.path.join("..", "data", "embeddings"),
             str(emb.REPO_ROOT / "scripts" / ".." / "data" / "embeddings"), str(link)]
    _AUDIT.update(active=True, root=real, touched=[], deny=True)
    try:
        for form in forms:
            with pytest.raises(SystemExit, match=OUTDIR_REFUSAL):
                outdir_run(*outdir_run.args, "--out-dir", form)
    finally:
        _AUDIT.update(active=False, deny=False)
    assert _AUDIT["touched"] == []
    assert not (outdir_run.base / "stage2").exists()
    assert not (outdir_run.base / "out").exists()


def test_an_out_dir_refusal_writes_no_record(outdir_run, monkeypatch):
    monkeypatch.setattr(ec.embeddings, "EMBEDDING_DIR", outdir_run.stand_in)
    with pytest.raises(SystemExit, match=OUTDIR_REFUSAL):
        outdir_run(*outdir_run.args, "--out-dir", "data/embeddings", "--run-id", "r-out")
    assert not (outdir_run.base / "stage2").exists()


def test_the_out_dir_refusal_names_no_id_and_no_path(outdir_run, monkeypatch, capsys):
    monkeypatch.setattr(ec.embeddings, "EMBEDDING_DIR", outdir_run.stand_in)
    with pytest.raises(SystemExit, match=OUTDIR_REFUSAL) as exc:
        outdir_run(*outdir_run.args, "--out-dir", str(outdir_run.stand_in), "--run-id", "r-noid")
    printed = capsys.readouterr()
    for text in (str(exc.value), printed.out, printed.err):
        assert OUTDIR_SENTINEL_ID not in text and "PLUM-OUTDIR-SENTINEL" not in text
        assert "r-noid" not in text
        assert str(outdir_run.base) not in text
        assert os.path.realpath(outdir_run.base) not in text
        assert not re.search(DOC_ID_SHAPE, text)


def test_a_data_directory_that_is_not_the_embedding_dir_passes_the_out_dir_check(
        outdir_run, monkeypatch):
    monkeypatch.setattr(ec.embeddings, "EMBEDDING_DIR", outdir_run.stand_in)
    before = _files(outdir_run.base)
    with pytest.raises(Reached, match="load_manifest"):
        outdir_run(*outdir_run.args, "--out-dir", "data/stage2/embeddings")
    assert not (outdir_run.base / "stage2").exists()
    assert not (outdir_run.repo / "data" / "stage2").exists()
    assert _files(outdir_run.base) == before
