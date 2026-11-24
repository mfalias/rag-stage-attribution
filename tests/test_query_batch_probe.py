"""Tests for scripts/query_batch_probe.py, the task 3 T2 keyed batch-composition probe.

The ruling is decisions/portfolio.md in the vault, 2026-11-24 ("Task 3 T2: keyed
batch-composition probe for the query side"). No test sends a request: the embedder is
MockEmbedder or the fake below, and the tokenizer is MockTokenizer.
"""
from __future__ import annotations

import hashlib
import json
import os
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

REAL_ROOT = Path(__file__).resolve().parent.parent

# G0. The audit pattern of tests/test_embed_corpus.py and tests/test_stage2_rebuild.py,
# with this file's own state and hook: every open and listing raises an event; with `deny`
# set a match is blocked as well as recorded; paths are compared by realpath.
_AUDIT: dict = {"active": False, "root": None, "touched": [], "deny": False}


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

BP_DIM = 1024
BP_N = 35
BP_KEY = "zz-not-a-key"
SIZES = [35, 35, 35, 17, 18, 50]
LABELS = ["A", "A2", "B", "C1", "C2", "D"]
S, S15 = 3 * 35, 3 * 15                     # MockTokenizer counts the three words per text
PLANNED = 5 * S + S15                       # 570
COSINE_FIELDS = {"rows", "zero_norm_rows", "below_0_999", "below_0_9999",
                 "min", "p1", "p5", "p50", "skipped"}
STAT_FIELDS = {"bytewise_identical", "max_abs_diff", "cosine"}
COMPARISONS = {"A2", "B", "C", "D", "D_within", "E"}
RECORD_FIELDS = {"outcome", "exception_type", "reads", "checks_run", "queries", "requests",
                 "planned_tokens", "estimate_usd", "ceiling_usd", "billed_tokens",
                 "tokenizer_sha256", "matrices", "e_query_ids", "comparisons", "step",
                 "run_id"}
CHECKS = ["query_count", "preflight", "required_keys", "dimension", "duplicate_ids",
          "stage2_query_size", "stage2_query_bound_digest"]


def _ids(n: int) -> list[str]:
    return [f"zz-bp-dev-{i:02d}" for i in range(1, n + 1)]


def _texts(n: int) -> list[str]:
    return [f"zzbptext{i:02d} alpha beta" for i in range(1, n + 1)]


def _never(what: str):
    def refuse(*args, **kwargs):
        raise AssertionError(f"{what} was used")
    return refuse


class FakeEmbedder(emb.Embedder):
    """Records every call and reports billed tokens. With `dependent`, each vector also
    depends on the request's size and the text's position in it."""

    name = "fake-batch-probe"
    version = "fake-1"

    def __init__(self, dependent: bool = False, bill: int = 1,
                 fail_on: int | None = None) -> None:
        self.dimension = BP_DIM
        self.dependent, self.bill, self.fail_on = dependent, bill, fail_on
        self.calls: list[dict] = []
        self.tokens_used = 0

    def embed(self, texts, kind="document", token_counts=None):
        self.calls.append({"n": len(texts), "kind": kind, "texts": list(texts),
                           "counts": None if token_counts is None else list(token_counts)})
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            raise RuntimeError("fake failure")
        self.tokens_used += self.bill * sum(token_counts or [])
        out = np.zeros((len(texts), BP_DIM), dtype=emb.DTYPE)
        for i, text in enumerate(texts):
            salt = f"{len(texts)}:{i}" if self.dependent else ""
            seed = hashlib.sha256(f"{kind}\x00{salt}\x00{text}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(seed[:8], "big"))
            out[i] = rng.standard_normal(BP_DIM, dtype=np.float32)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.fixture
def sr():
    import stage2_rebuild
    return stage2_rebuild


@pytest.fixture
def probe():
    """The module under test, imported here so that until it exists every test that needs
    it errors at setup with the same ModuleNotFoundError, instead of the file failing to
    collect."""
    import query_batch_probe
    return query_batch_probe


def _write_queries(path: Path, n: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"query_id": q, "query": t}) + "\n"
                            for q, t in zip(_ids(n), _texts(n))))


def _write_stage2(root: Path, ids: list[str], texts: list[str]) -> Path:
    """A minimal stage 2 manifest: the four keys the probe reads, query rows from
    MockEmbedder at dimension 1024, and the bound digest over those rows."""
    rows = emb.MockEmbedder(dimension=BP_DIM).embed(texts, kind="query")
    matrices = root / "data" / "stage2" / "embeddings"
    matrices.mkdir(parents=True, exist_ok=True)
    (matrices / "stage2.queries.f32").write_bytes(
        np.ascontiguousarray(rows, dtype=emb.DTYPE).tobytes())
    manifest = root / "data" / "stage2" / "embedding-manifest.json"
    manifest.write_text(json.dumps({
        "query_ids": ids, "embedding_dimension": BP_DIM,
        "query_matrix_path": "data/stage2/embeddings/stage2.queries.f32",
        "embedding_query_matrix_sha256": emb.matrix_sha256(rows, ids)}))
    return manifest


@pytest.fixture
def bp(probe, monkeypatch):
    """A named temporary repo root holding the dev query file, a tokenizer file and stage
    2's manifest and query matrix. The probe's two seams are patched, MockTokenizer for the
    tokenizer and MockEmbedder for the embedder, which a test may replace. mkdtemp made the
    root, so it is removed afterwards."""
    root = Path(tempfile.mkdtemp(prefix="test-batch-probe-"))
    try:
        monkeypatch.setattr(emb, "REPO_ROOT", root)
        monkeypatch.setattr(ec, "STAGE2_RECORD_DIR", root / "docs" / "stage2")
        monkeypatch.setenv("VOYAGE_API_KEY", BP_KEY)
        queries = root / "data" / "stage2" / "dev-queries.jsonl"
        _write_queries(queries, BP_N)
        tokenizer = root / "tokenizer" / "tokenizer.json"
        tokenizer.parent.mkdir()
        tokenizer.write_text("{}")
        state = {"root": root, "queries": queries, "tokenizer": tokenizer,
                 "records": root / "docs" / "stage2",
                 "stage2": _write_stage2(root, _ids(BP_N), _texts(BP_N)),
                 "embedder": emb.MockEmbedder(dimension=BP_DIM), "built_with": [],
                 "real_load_tokenizer": probe._load_tokenizer,
                 "real_build_embedder": probe._build_embedder}

        def build(key):
            state["built_with"].append(key)
            return state["embedder"]

        monkeypatch.setattr(probe, "_load_tokenizer", lambda path: emb.MockTokenizer())
        monkeypatch.setattr(probe, "_build_embedder", build)
        yield state
    finally:
        shutil.rmtree(root)


def _run(probe, bp, run_id: str = "bp1") -> int:
    return probe.main(["--run-id", run_id, "--queries", str(bp["queries"]),
                       "--stage2-manifest", str(bp["stage2"]),
                       "--tokenizer-file", str(bp["tokenizer"])])


def _estimate(probe, bp) -> int:
    return probe.main(["--estimate-only", "--queries", str(bp["queries"]),
                       "--tokenizer-file", str(bp["tokenizer"])])


def _record(bp, run_id: str = "bp1") -> dict:
    return json.loads((bp["records"] / run_id / "batch-probe.json").read_text())


def _tree(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*")}


def _comparisons(probe, bp, embedder) -> dict:
    bp["embedder"] = embedder
    assert _run(probe, bp) == 0
    return _record(bp)["comparisons"]


# G1. The plan and the requests.

def test_plan_has_six_requests_of_the_ruled_sizes(probe):
    plan = probe.plan_requests(BP_N)
    assert [label for label, _ in plan] == LABELS
    assert [len(idx) for _, idx in plan] == SIZES


PARTS = {"A": ["A"], "A2": ["A2"], "B": ["B"], "C": ["C1", "C2"], "D": ["D"]}
PLAN_EXPECTED = {"A": [list(range(35))], "A2": [list(range(35))],
                 "B": [list(range(34, -1, -1))],
                 "C": [list(range(17)), list(range(17, 35))],
                 "D": [list(range(35)) + list(range(15))]}


@pytest.mark.parametrize("composition", ["A", "A2", "B", "C", "D"])
def test_plan_order(probe, composition):
    plan = dict(probe.plan_requests(BP_N))
    assert [list(plan[p]) for p in PARTS[composition]] == PLAN_EXPECTED[composition]


def test_six_requests_reach_the_embedder_as_ruled(probe, bp):
    fake = bp["embedder"] = FakeEmbedder()
    assert _run(probe, bp) == 0
    texts = _texts(BP_N)
    assert [c["n"] for c in fake.calls] == SIZES
    assert all(c["kind"] == "query" for c in fake.calls)
    assert all(c["counts"] is not None and len(c["counts"]) == c["n"] for c in fake.calls)
    assert [c["texts"] for c in fake.calls] == [
        texts, texts, texts[::-1], texts[:17], texts[17:], texts + texts[:15]]


# G2. The statistics, on a batch-independent mock and on a batch-dependent fake.

@pytest.mark.parametrize("name", ["A2", "B", "C", "D", "D_within"])
def test_mock_embedder_gives_identical_comparisons(probe, bp, name):
    c = _comparisons(probe, bp, emb.MockEmbedder(dimension=BP_DIM))[name]
    assert set(c) == STAT_FIELDS and set(c["cosine"]) == COSINE_FIELDS
    assert c["bytewise_identical"] is True and c["max_abs_diff"] == 0.0
    assert c["cosine"]["rows"] == (15 if name == "D_within" else 35)
    assert c["cosine"]["below_0_9999"] == 0
    assert c["cosine"]["min"] == pytest.approx(1.0)


def test_fake_repeats_an_identical_request_identically(probe, bp):
    c = _comparisons(probe, bp, FakeEmbedder(dependent=True))["A2"]
    assert c["bytewise_identical"] is True and c["max_abs_diff"] == 0.0


@pytest.mark.parametrize("name", ["B", "C", "D", "D_within"])
def test_fake_batch_dependence_shows_as_a_difference(probe, bp, name):
    c = _comparisons(probe, bp, FakeEmbedder(dependent=True))[name]
    assert c["bytewise_identical"] is False and c["max_abs_diff"] > 0.0
    assert c["cosine"]["min"] < 0.999


def test_the_statistics_and_records_are_the_existing_code(probe, sr):
    assert probe._cosine is sr._cosine
    assert probe.claim_step_record is sr.claim_step_record
    assert probe.fill_step_record is sr.fill_step_record


# G3. Comparison E and stage 2's reads.

def test_e_matches_stage2_when_the_vectors_are_equal(probe, bp):
    assert _run(probe, bp) == 0
    r = _record(bp)
    assert r["e_query_ids"] == {"probe": 35, "matched": 35, "missing_stage2": 0,
                                "missing_probe": 0}
    assert r["comparisons"]["E"]["bytewise_identical"] is True
    assert r["comparisons"]["E"]["max_abs_diff"] == 0.0


def test_e_counts_ids_missing_from_stage2(probe, bp):
    bp["stage2"] = _write_stage2(bp["root"], _ids(33), _texts(33))
    assert _run(probe, bp) == 0
    r = _record(bp)
    assert r["e_query_ids"] == {"probe": 35, "matched": 33, "missing_stage2": 2,
                                "missing_probe": 0}
    assert r["comparisons"]["E"]["cosine"]["rows"] == 33


def _edit(bp, key, value=None, drop=False) -> None:
    data = json.loads(bp["stage2"].read_text())
    if drop:
        data.pop(key)
    else:
        data[key] = value
    bp["stage2"].write_text(json.dumps(data))


def _unreadable(bp):
    bp["stage2"].write_text("not json")


def _drop_key(bp):
    _edit(bp, "embedding_query_matrix_sha256", drop=True)


def _bad_dimension(bp):
    _edit(bp, "embedding_dimension", BP_DIM - 1)


def _duplicate_id(bp):
    _edit(bp, "query_ids", _ids(34) + _ids(1))


def _short_matrix(bp):
    path = bp["root"] / "data" / "stage2" / "embeddings" / "stage2.queries.f32"
    path.write_bytes(path.read_bytes()[:-4])


def _bad_digest(bp):
    _edit(bp, "embedding_query_matrix_sha256", "0" * 64)


@pytest.mark.parametrize("spoil, outcome", [
    (_unreadable, "refused: manifest unreadable"),
    (_drop_key, "refused: missing key"),
    (_bad_dimension, "refused: embedding dimension"),
    (_duplicate_id, "refused: duplicate id"),
    (_short_matrix, "refused: query matrix size"),
    (_bad_digest, "refused: query bound digest")])
def test_stage2_side_refusals_send_nothing(probe, bp, spoil, outcome):
    fake = bp["embedder"] = FakeEmbedder()
    spoil(bp)
    with pytest.raises(SystemExit, match=f"^batch-probe {outcome}$"):
        _run(probe, bp)
    r = _record(bp)
    assert r["outcome"] == outcome and r["exception_type"] is None
    assert r["comparisons"] is None and fake.calls == []


def test_stage2_size_report_drops_size_bytes(probe, bp):
    assert _run(probe, bp) == 0
    assert set(_record(bp)["matrices"]["stage2_query"]) == {"sha256", "size_ok"}


def test_record_names_its_reads(probe, bp):
    assert _run(probe, bp) == 0
    assert _record(bp)["reads"] == {
        "dev_queries": "data/stage2/dev-queries.jsonl", "tokenizer_file": None,
        "stage2_manifest": "data/stage2/embedding-manifest.json",
        "stage2_query_matrix": None}


# G4. The 35-count guard.

@pytest.mark.parametrize("n", [34, 36])
def test_the_probe_refuses_unless_there_are_35_queries(probe, bp, n):
    fake = bp["embedder"] = FakeEmbedder()
    _write_queries(bp["queries"], n)
    with pytest.raises(SystemExit, match="^batch-probe refused: query count$"):
        _run(probe, bp)
    assert _record(bp)["outcome"] == "refused: query count" and fake.calls == []


def test_an_unreadable_query_file_records_failed_and_reraises(probe, bp):
    bp["queries"].write_text("not json\n")
    with pytest.raises(SystemExit):
        _run(probe, bp)
    r = _record(bp)
    assert r["outcome"] == "failed" and r["exception_type"] == "SystemExit"


# G5. Options, the keyless estimate and the local tokenizer.

@pytest.mark.parametrize("missing", ["--run-id", "--queries", "--stage2-manifest",
                                     "--tokenizer-file"])
def test_run_options_are_all_required(probe, bp, capsys, missing):
    given = {"--run-id": "bp1", "--queries": str(bp["queries"]),
             "--stage2-manifest": str(bp["stage2"]),
             "--tokenizer-file": str(bp["tokenizer"])}
    argv = [x for k, v in given.items() if k != missing for x in (k, v)]
    with pytest.raises(SystemExit):
        probe.main(argv)
    assert f"the following arguments are required: {missing}" in capsys.readouterr().err
    assert not bp["records"].exists()


def test_estimate_only_needs_no_key_and_writes_nothing(probe, bp, monkeypatch, capsys):
    monkeypatch.delenv("VOYAGE_API_KEY")
    monkeypatch.setattr(probe, "_build_embedder", _never("an embedder"))
    monkeypatch.setattr(emb, "VoyageEmbedder", _never("VoyageEmbedder"))
    before = _tree(bp["root"])
    assert _estimate(probe, bp) == 0
    assert _tree(bp["root"]) == before
    lines = [x for x in capsys.readouterr().out.splitlines() if "planned_tokens=" in x]
    assert len(lines) == 1 and "estimate_usd=$" in lines[0]


def test_the_estimate_is_five_s_plus_s15(probe, bp, capsys):
    assert _estimate(probe, bp) == 0
    out = capsys.readouterr().out
    assert f"planned_tokens={PLANNED}" in out
    assert f"estimate_usd=${ec.estimate_usd([PLANNED]):.6f}" in out


def test_the_tokenizer_comes_from_the_given_file_never_the_hub(probe, bp, monkeypatch):
    seen = []

    class LocalStub(emb.MockTokenizer):
        def __init__(self, path, model=emb.VOYAGE_MODEL):
            seen.append(Path(path))
            self.tokenizer_sha256 = "ab" * 32

    monkeypatch.setattr(probe, "_load_tokenizer", bp["real_load_tokenizer"])
    monkeypatch.setattr(emb, "LocalVoyageTokenizer", LocalStub)
    monkeypatch.setattr(emb, "VoyageTokenizer", _never("VoyageTokenizer"))
    assert _run(probe, bp) == 0
    assert seen == [bp["tokenizer"]]
    assert _record(bp)["tokenizer_sha256"] == "ab" * 32


# G6. The ceiling.

def test_preflight_runs_on_the_whole_plan_at_five_cents(probe, bp, monkeypatch):
    calls, real = [], ec.preflight

    def spy(estimate, ceiling_usd=ec.STAGE2_CEILING_USD):
        calls.append((estimate, ceiling_usd))
        return real(estimate, ceiling_usd)

    monkeypatch.setattr(ec, "preflight", spy)
    assert probe.CEILING_USD == 0.05
    assert _run(probe, bp) == 0
    assert calls[0] == (ec.estimate_usd([PLANNED]), 0.05)
    r = _record(bp)
    assert r["planned_tokens"] == PLANNED and r["ceiling_usd"] == 0.05
    assert r["estimate_usd"] == ec.estimate_usd([PLANNED])


def test_preflight_refuses_a_plan_over_the_ceiling_before_any_request(probe, bp,
                                                                       monkeypatch):
    fake = bp["embedder"] = FakeEmbedder()
    monkeypatch.setattr(probe, "CEILING_USD", 1e-9)
    with pytest.raises(ec.EmbedBudgetExceeded):
        _run(probe, bp)
    r = _record(bp)
    assert r["outcome"] == "failed" and r["exception_type"] == "EmbedBudgetExceeded"
    assert fake.calls == []


def test_the_per_request_check_stops_before_the_crossing_request(probe, bp, monkeypatch):
    fake = bp["embedder"] = FakeEmbedder(bill=1000)
    monkeypatch.setattr(probe, "CEILING_USD", 0.001)
    with pytest.raises(ec.EmbedBudgetExceeded):
        _run(probe, bp)
    assert len(fake.calls) == 1
    r = _record(bp)
    assert r["exception_type"] == "EmbedBudgetExceeded" and r["billed_tokens"] == 1000 * S


# G7. The key check.

def test_a_missing_key_refuses_before_the_claim(probe, bp, monkeypatch):
    monkeypatch.delenv("VOYAGE_API_KEY")
    with pytest.raises(SystemExit, match="^batch-probe refused: VOYAGE_API_KEY is not set$"):
        _run(probe, bp)
    assert not bp["records"].exists() and bp["built_with"] == []
    monkeypatch.setenv("VOYAGE_API_KEY", BP_KEY)
    assert _run(probe, bp) == 0


def test_the_embedder_is_built_from_the_environment_key(probe, bp, monkeypatch, capsys):
    built = []

    class VoyageStub(FakeEmbedder):
        def __init__(self, api_key, model=emb.VOYAGE_MODEL):
            super().__init__()
            built.append(api_key)

        @classmethod
        def from_env(cls, *args, **kwargs):
            raise AssertionError("from_env was called")

    monkeypatch.setattr(probe, "_build_embedder", bp["real_build_embedder"])
    monkeypatch.setattr(emb, "VoyageEmbedder", VoyageStub)
    assert _run(probe, bp) == 0
    assert built == [BP_KEY]
    captured = capsys.readouterr()
    assert BP_KEY not in captured.out + captured.err + json.dumps(_record(bp))


# G8. The step record and the retry rule.

def test_claim_step_record_accepts_batch_probe(sr, tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "STAGE2_RECORD_DIR", tmp_path / "stage2")
    claim = sr.claim_step_record("bp1", "batch-probe")
    claim.handle.close()
    assert claim.path == tmp_path / "stage2" / "bp1" / "batch-probe.json"
    assert claim.path.exists()


def test_the_same_run_id_is_refused_and_its_record_kept(probe, bp):
    assert _run(probe, bp) == 0
    first = (bp["records"] / "bp1" / "batch-probe.json").read_bytes()
    with pytest.raises(SystemExit, match="already exists; a record is never overwritten"):
        _run(probe, bp)
    assert (bp["records"] / "bp1" / "batch-probe.json").read_bytes() == first


def test_a_retry_takes_a_new_run_id(probe, bp):
    bp["embedder"] = FakeEmbedder(fail_on=1)
    with pytest.raises(RuntimeError):
        _run(probe, bp, "2026-11-24-stage2-batch-probe")
    bp["embedder"] = FakeEmbedder()
    assert _run(probe, bp, "2026-11-24-stage2-batch-probe-r2") == 0
    assert _record(bp, "2026-11-24-stage2-batch-probe")["outcome"] == "failed"
    assert _record(bp, "2026-11-24-stage2-batch-probe-r2")["outcome"] == "completed"


def test_a_completed_record_holds_the_ruled_fields(probe, bp):
    assert _run(probe, bp) == 0
    r = _record(bp)
    assert set(r) == RECORD_FIELDS
    assert r["outcome"] == "completed" and r["exception_type"] is None
    assert r["step"] == "batch-probe" and r["run_id"] == "bp1"
    assert r["queries"] == 35 and r["requests"] == SIZES and r["checks_run"] == CHECKS
    assert set(r["comparisons"]) == COMPARISONS
    assert all(set(c) == STAT_FIELDS for c in r["comparisons"].values())
    assert r["tokenizer_sha256"] is None          # MockTokenizer carries no digest


def test_billed_tokens_come_from_the_embedder_meter(probe, bp):
    fake = bp["embedder"] = FakeEmbedder(bill=2)
    assert _run(probe, bp) == 0
    assert _record(bp)["billed_tokens"] == fake.tokens_used == 2 * PLANNED


def test_output_and_record_hold_no_query_id_text_or_vector_value(probe, bp, capsys):
    assert _run(probe, bp) == 0
    captured = capsys.readouterr()
    text = captured.out + captured.err + json.dumps(_record(bp))
    assert "zz-bp-dev" not in text and "zzbptext" not in text
    row = emb.MockEmbedder(dimension=BP_DIM).embed(_texts(1), kind="query")[0]
    assert sum(repr(float(v)) in text for v in row[:8]) == 0


def test_the_probe_writes_nothing_but_its_record(probe, bp):
    before = _tree(bp["root"])
    assert _run(probe, bp) == 0
    assert _tree(bp["root"]) - before == {
        "docs", "docs/stage2", "docs/stage2/bp1", "docs/stage2/bp1/batch-probe.json"}
    assert before <= _tree(bp["root"])


# G9. Exit codes.

def test_a_completed_run_exits_zero_whatever_it_finds(probe, bp):
    bp["embedder"] = FakeEmbedder(dependent=True)
    assert _run(probe, bp) == 0
    assert _record(bp)["outcome"] == "completed"


def test_a_failure_records_its_type_and_reraises(probe, bp):
    bp["embedder"] = FakeEmbedder(fail_on=3)
    with pytest.raises(RuntimeError):
        _run(probe, bp)
    r = _record(bp)
    assert r["outcome"] == "failed" and r["exception_type"] == "RuntimeError"
    assert r["billed_tokens"] == 2 * S


# G10. The audit: a positive control, then the forbidden roots.

def test_the_hook_catches_every_spelling_of_a_path(tmp_path, monkeypatch):
    stand_dir = tmp_path / "stand-in"
    stand_dir.mkdir()
    stand = stand_dir / "queries.jsonl"
    stand.write_text("{}\n")
    link = tmp_path / "stand-in-link.jsonl"
    os.symlink(str(stand), link)
    monkeypatch.chdir(stand_dir)
    probes = [str(stand), str(stand_dir / ".." / "stand-in" / "queries.jsonl"),
              "queries.jsonl", str(link)]
    _AUDIT.update(active=True, root=stand, touched=[], deny=True)
    try:
        for spelling in probes:
            with pytest.raises(PermissionError):
                open(spelling).close()
    finally:
        _AUDIT.update(active=False, deny=False)
    assert len(_AUDIT["touched"]) == len(probes)


@pytest.mark.parametrize("name", ["suites", "data/embeddings",
                                  "manifests/embedding-manifest.json", ".env"])
def test_the_probe_never_opens_a_forbidden_path(probe, bp, name):
    _AUDIT.update(active=True, root=REAL_ROOT / name, touched=[], deny=True)
    try:
        assert _run(probe, bp) == 0
    finally:
        _AUDIT.update(active=False, deny=False)
    assert _AUDIT["touched"] == []
