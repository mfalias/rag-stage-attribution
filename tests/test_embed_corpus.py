"""Tests for the stage 2 embedding ceiling in `embed_corpus.py`.

Ruled by MF on 2026-10-05: $2.00 per keyed run, priced at `voyage-4-lite`'s paid rate of
$0.02 per million tokens. Everything here uses `MockEmbedder`, `MockTokenizer` or a double
built on them: no key, no network, no tokenizer download, and nothing under `runs/` is read.
`do_run` is driven with a stub corpus manifest and temporary query, corpus and output paths,
so no committed manifest, query file or corpus text is opened.
"""

from __future__ import annotations

import json
import os
import sys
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
# change uses. A hook cannot be removed once added; it records only while `active`.
_AUDIT: dict = {"active": False, "root": RUNS, "touched": []}


def _audit(event: str, args: tuple) -> None:
    if not _AUDIT["active"] or event not in ("open", "os.listdir", "os.scandir", "glob.glob"):
        return
    target = args[0] if args else None
    if isinstance(target, (str, bytes, os.PathLike)):
        path = os.path.abspath(os.fsdecode(target))
        root = str(_AUDIT["root"])
        if path == root or path.startswith(root + os.sep):
            _AUDIT["touched"].append(path)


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
    out_manifest = tmp_path / "out" / "manifest.json"

    def run(embedder, *extra: str) -> int:
        monkeypatch.setattr(ec, "_embedder", lambda args: embedder)
        monkeypatch.setattr(sys, "argv", [
            "embed_corpus.py", "run", "--mock",
            "--queries", str(queries), "--corpus", str(corpus),
            "--out-dir", str(tmp_path / "out"), "--out-manifest", str(out_manifest),
            *extra,
        ])
        return ec.main()

    run.out_manifest = out_manifest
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

    _AUDIT.update(active=True, root=RUNS, touched=[])
    try:
        test_the_estimate_prices_planned_tokens_at_the_recorded_rate()
        test_preflight_refuses_an_estimate_over_the_ceiling()
        test_preflight_accepts_the_recorded_stage_1_size()
        test_preflight_refuses_a_ceiling_that_is_not_above_zero()
        test_a_run_stops_before_a_request_that_would_pass_the_ceiling()
        test_per_request_calls_give_the_same_matrix_as_one_call()
        assert mocked_run(BilledMock()) == 0
        with pytest.raises(ec.EmbedBudgetExceeded):
            mocked_run(BilledMock(bill_per_call=120_000_000), "--limit", "2")
        with pytest.raises(ec.EmbedBudgetExceeded):
            mocked_run(NoMeter())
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
