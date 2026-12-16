"""Hand-built fixture for scripts/score_retrieval.py.

Every expected value below was worked out by hand from the fixture, not read back from
the scorer. Recall, judged@k and McNemar's p are compared as exact fractions; nDCG, which
involves log2, is compared against its closed form written out term by term.

Fixture labels (query, doc: grade):
  q1: d1 2, d2 1, d3 0, d4 2      two grade-2 documents, three graded >= 1
  q2: d5 1, d6 0                  no grade 2: left out at grade 2, scored at grade >= 1
  q3: d8 0                        nothing relevant: left out at both thresholds (q002's case)
  q4: d12 2                       one grade-2 document that run A never retrieves
Documents x*, y* are unjudged, so they count as non-relevant.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import socket
import sys
import tempfile
import traceback
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import score_retrieval as sr  # noqa: E402
# Imported after score_retrieval, so its network guard is in place first.
import numpy as np  # noqa: E402
import pool_candidates as pc  # noqa: E402

LABELS = {
    ("q1", "d1"): 2, ("q1", "d2"): 1, ("q1", "d3"): 0, ("q1", "d4"): 2,
    ("q2", "d5"): 1, ("q2", "d6"): 0,
    ("q3", "d8"): 0,
    ("q4", "d12"): 2,
}
QUERIES = ["q1", "q2", "q3", "q4"]

RUN_A = {
    "q1": ["d3", "d1", "x1", "d2", "x2", "x3", "d4", "x4", "x5", "x6"],
    "q2": ["d6", "x7", "d5", "x8", "x9", "x10", "x11", "x12", "x13", "x14"],
    "q3": ["d8", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9"],
    "q4": ["y1", "y2", "y3", "y4", "y5", "y6", "y7", "y8", "y9", "y10"],
}
RUN_B = {
    "q1": ["x1", "x2", "x3", "x4", "x5", "d3", "x6", "x7", "x8", "x9"],
    "q2": ["d5", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9"],
    "q3": ["x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "d8"],
    "q4": ["d12", "y1", "y2", "y3", "y4", "y5", "y6", "y7", "y8", "y9"],
}

# q1's nDCG by hand. Ranks: d3 (0) at 1, d1 (2) at 2, d2 (1) at 4, d4 (2) at 7.
# Ideal: judged grades sorted 2, 2, 1, 0 -> 2/log2(2) + 2/log2(3) + 1/log2(4) = 2.5 + 2/log2(3).
Q1_IDCG = 2.5 + 2 / math.log2(3)
Q1_NDCG5 = (2 / math.log2(3) + 1 / math.log2(5)) / Q1_IDCG
Q1_NDCG10 = (2 / math.log2(3) + 1 / math.log2(5) + 2 / math.log2(8)) / Q1_IDCG
# q2: d5 (1) at rank 3 -> 1/log2(4) = 0.5; ideal 1/log2(2) = 1.
Q2_NDCG = 0.5


@pytest.fixture(autouse=True)
def _fresh_attempt_count(monkeypatch):
    """Each test starts with the guard's attempt counter at 0; the old value comes back after.

    The counter is a module global that a blocked attempt raises and nothing lowers, so
    test_network_guard_blocks_and_counts would leave 2 behind for every later run that
    checks it.
    """
    monkeypatch.setattr(sr, "NETWORK_ATTEMPTS", 0)


@pytest.fixture
def m():
    return sr.score(RUN_A, LABELS, QUERIES)


def f(x):
    return float(Fraction(x))


def test_exclusions_follow_the_threshold(m):
    g2, g1 = m["thresholds"]["grade2"], m["thresholds"]["grade1"]
    assert (g2["scored"], g2["excluded"]) == (["q1", "q4"], ["q2", "q3"])
    assert (g1["scored"], g1["excluded"]) == (["q1", "q2", "q4"], ["q3"])


def test_per_query_q1(m):
    q = m["per_query"]["q1"]
    assert q["recall@5_grade2"] == f("1/2") and q["recall@10_grade2"] == 1.0
    assert q["recall@5_grade1"] == f("2/3") and q["recall@10_grade1"] == 1.0
    assert q["judged@5"] == f("3/5") and q["judged@10"] == f("2/5")
    assert q["hit@5_grade2"] == 1 and q["hit@10_grade2"] == 1
    assert q["ndcg@5"] == pytest.approx(Q1_NDCG5, abs=1e-15)
    assert q["ndcg@10"] == pytest.approx(Q1_NDCG10, abs=1e-15)


def test_unjudged_counts_as_non_relevant(m):
    q4 = m["per_query"]["q4"]
    assert q4["recall@10_grade2"] == 0.0 and q4["hit@10_grade2"] == 0
    assert q4["judged@10"] == 0.0 and q4["ndcg@10"] == 0.0


def test_aggregates_grade2(m):
    t = m["thresholds"]["grade2"]["k"]
    assert t["10"]["recall_mean"] == f("1/2") and t["5"]["recall_mean"] == f("1/4")
    assert t["10"]["judged_mean"] == f("1/5") and t["10"]["judged_min"] == 0.0
    assert t["5"]["judged_mean"] == f("3/10") and t["5"]["judged_min"] == 0.0
    assert t["10"]["hits"] == 1 and t["5"]["hits"] == 1
    assert t["10"]["ndcg_mean"] == pytest.approx(Q1_NDCG10 / 2, abs=1e-15)
    assert t["5"]["ndcg_mean"] == pytest.approx(Q1_NDCG5 / 2, abs=1e-15)


def test_aggregates_grade1(m):
    t = m["thresholds"]["grade1"]["k"]
    assert t["10"]["recall_mean"] == f("2/3") and t["5"]["recall_mean"] == f("5/9")
    assert t["10"]["judged_mean"] == f("1/5") and t["5"]["judged_mean"] == f("1/3")
    assert t["10"]["hits"] == 2
    assert t["10"]["ndcg_mean"] == pytest.approx((Q1_NDCG10 + Q2_NDCG) / 3, abs=1e-15)
    assert t["5"]["ndcg_mean"] == pytest.approx((Q1_NDCG5 + Q2_NDCG) / 3, abs=1e-15)


@pytest.mark.parametrize("b,c,p", [
    (6, 0, "1/32"),     # spec §5: the smallest significant split, p = 0.031
    (0, 6, "1/32"),
    (5, 0, "1/16"),     # five in one direction does not reach 0.05
    (3, 1, "5/8"),      # 2 * (C(4,0) + C(4,1)) / 2^4 = 10/16
    (7, 2, "23/128"),   # 2 * (1 + 9 + 36) / 2^9 = 92/512
    (1, 1, "1"),        # 2 * 3/4 = 3/2, capped at 1
    (0, 0, "1"),
])
def test_mcnemar_exact(b, c, p):
    assert sr.mcnemar_exact(b, c) == Fraction(p)


def test_paired_names_the_moved_queries():
    a, b = sr.score(RUN_A, LABELS, QUERIES), sr.score(RUN_B, LABELS, QUERIES)
    r = sr.paired(a, b, "grade2", 10)
    assert (r["b"], r["c"], r["discordant"], r["p_exact"]) == (1, 1, 2, "1/1")
    assert (r["b_ids"], r["c_ids"], r["concordant"]) == (["q1"], ["q4"], 0)
    r1 = sr.paired(a, b, "grade1", 10)
    assert (r1["b_ids"], r1["c_ids"], r1["concordant"]) == (["q1"], ["q4"], 1)


def test_reachable_keys_reads_env_and_dotenv(tmp_path):
    assert sr.reachable_keys(tmp_path, {}) == []
    assert sr.reachable_keys(tmp_path, {"ANTHROPIC_API_KEY": "x"}) == ["ANTHROPIC_API_KEY"]
    (tmp_path / ".env").write_text("VOYAGE_API_KEY=\n", encoding="utf-8")
    assert sr.reachable_keys(tmp_path, {}) == []          # empty value is not a key
    (tmp_path / ".env").write_text("export VOYAGE_API_KEY='abc'\n", encoding="utf-8")
    assert sr.reachable_keys(tmp_path, {}) == ["VOYAGE_API_KEY"]


def test_network_guard_blocks_and_counts():
    before = sr.NETWORK_ATTEMPTS
    with pytest.raises(RuntimeError):
        socket.create_connection(("127.0.0.1", 9))
    with pytest.raises(RuntimeError):
        socket.socket().connect(("127.0.0.1", 9))
    assert sr.NETWORK_ATTEMPTS == before + 2


def test_recompute_round_trip_and_tamper(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "RUNS", tmp_path)
    monkeypatch.setattr(sr.label_overrides, "load", lambda: dict(LABELS))
    monkeypatch.setattr(sr, "label_provenance", lambda: {"frozen_sha256": "f", "overrides_sha256": "o"})
    record = {"labels": {"frozen_sha256": "f", "overrides_sha256": "o"},
              "rankings": {q: [[d, 0.0] for d in r] for q, r in RUN_A.items()},
              "metrics": json.loads(json.dumps(sr.score(RUN_A, LABELS, QUERIES)))}
    (tmp_path / "fx").mkdir()
    (tmp_path / "fx" / "run.json").write_text(json.dumps(record), encoding="utf-8")
    sr.do_recompute(type("A", (), {"run_id": "fx"}))
    record["metrics"]["thresholds"]["grade2"]["k"]["10"]["hits"] = 2
    (tmp_path / "fx" / "run.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit, match="differ"):
        sr.do_recompute(type("A", (), {"run_id": "fx"}))


def test_holdout_refused_without_a_committed_log_entry(monkeypatch):
    monkeypatch.setattr(sr, "reachable_keys", lambda: [])
    args = type("A", (), {"holdout": True, "run_id": "fixture-never-logged", "system": "bm25"})
    with pytest.raises(SystemExit, match="refusing a holdout run"):
        sr.do_run(args)


def test_run_refuses_while_a_key_is_reachable(monkeypatch):
    monkeypatch.setattr(sr, "reachable_keys", lambda: ["VOYAGE_API_KEY"])
    args = type("A", (), {"holdout": False, "run_id": "x", "system": "bm25"})
    with pytest.raises(SystemExit, match="refusing to start"):
        sr.do_run(args)


# --- the rank() pair: each in-process read named in the record, no non-dev text out ---
#
# decisions/portfolio.md in the vault: the 2026-10-05 in-process-read entry and its
# annotation on rank()'s third read. Every fixture below is made up: the holdout row, its
# text and the holdout-only document are sentinels, not real data. Each test makes its
# own named temporary directory and removes it, and do_run runs with every path it reads
# patched into a made-up repository root inside that directory.

# The audit pattern of tests/test_embed_corpus.py: every open and listing raises an
# event; with `deny` set a match is blocked as well as recorded; paths are compared
# by realpath, so direct, "..", relative and symlinked forms all match.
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

REAL_ROOT = sr.ROOT  # taken before any test patches sr.ROOT
DEV_IDS = ["dq-01", "dq-02"]
SENTINEL_ID = "zz-holdout-sentinel-77"
SENTINEL_TEXT = "PLUM-HOLDOUT-SENTINEL question text"
HOLDOUT_DOC = "zz-holdout-only-doc-55"

# The holdout-only document shares terms with both dev queries, so BM25 ranks it for
# each, and dense ranks every document. It is judged only for the holdout row.
CORPUS = {
    "doc-river": "river flood levels rose along the river bank",
    "doc-grain": "grain export tariffs on grain shipments",
    "doc-other": "a note about the weather and nothing else",
    HOLDOUT_DOC: "river flood grain export",
}
FIXTURE_LABELS = {
    ("dq-01", "doc-river"): 2,
    ("dq-02", "doc-grain"): 2, ("dq-02", "doc-other"): 0,
    (SENTINEL_ID, HOLDOUT_DOC): 2,
}
# File order differs from DEV_IDS, and the holdout row sits between the dev rows.
QUERY_ROWS = [
    {"query_id": "dq-02", "query": "grain export tariffs"},
    {"query_id": SENTINEL_ID, "query": SENTINEL_TEXT},
    {"query_id": "dq-01", "query": "river flood levels"},
]
DOC_VECTORS = {
    "doc-river": [1.0, 0.0], "doc-grain": [0.0, 1.0],
    "doc-other": [-1.0, -1.0], HOLDOUT_DOC: [0.7, 0.7],
}
QUERY_VECTORS = {"dq-01": [1.0, 0.0], "dq-02": [0.0, 1.0], SENTINEL_ID: [0.6, 0.8]}


class FakeStore:
    """Only the attributes score_corpus_dense uses, one chunk per document. It holds a
    query vector for the holdout row too."""

    aggregation = "max"

    def __init__(self, doc_ids: list[str]) -> None:
        self._doc_ids = list(doc_ids)
        self.matrix = np.asarray([DOC_VECTORS[d] for d in self._doc_ids], dtype=np.float32)
        self.query_ids = sorted(QUERY_VECTORS)
        self.query_matrix = np.asarray([QUERY_VECTORS[q] for q in self.query_ids],
                                       dtype=np.float32)

    def rows_for_doc(self) -> dict[str, list[int]]:
        return {d: [i] for i, d in enumerate(self._doc_ids)}


def _write_queries(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            print(json.dumps(row), file=fh)


@pytest.fixture
def named_tmp(request):
    """A temporary directory named for the test, made here and removed here."""
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", request.node.name)
    path = Path(tempfile.mkdtemp(prefix=f"test_score_retrieval-{name}-"))
    try:
        yield path
    finally:
        shutil.rmtree(path)


@pytest.fixture
def fake_repo(named_tmp, monkeypatch):
    """A made-up repository root holding every file a run reads, with each path that
    score_retrieval, pool_candidates and embeddings read patched into it. The store is
    held in a dict, so a test can swap it before the run."""
    root = named_tmp / "repo"
    (root / "suites").mkdir(parents=True)
    (root / "manifests").mkdir()
    (root / "data" / "corpus").mkdir(parents=True)
    _write_queries(root / "suites" / "queries.jsonl", QUERY_ROWS)
    for doc_id, text in CORPUS.items():
        (root / "data" / "corpus" / f"{doc_id}.txt").write_text(text, encoding="utf-8")
    (root / "manifests" / "corpus-manifest.json").write_text(
        json.dumps({"documents": [{"id": d} for d in sorted(CORPUS)]}), encoding="utf-8")
    (root / "manifests" / "embedding-manifest.json").write_text(
        json.dumps({"embedding_model": "fixture-2d", "embedding_matrix_sha256": "0" * 64}),
        encoding="utf-8")
    store = {"value": FakeStore(sorted(CORPUS))}

    monkeypatch.setattr(sr, "ROOT", root)
    monkeypatch.setattr(sr, "RUNS", root / "runs")
    monkeypatch.setattr(sr, "reachable_keys", lambda: [])
    monkeypatch.setattr(sr, "git", lambda *args: "")
    monkeypatch.setattr(sr, "suite", lambda holdout: {
        "suite": "dev", "content_hash": "fixture", "query_ids": list(DEV_IDS)})
    monkeypatch.setattr(sr.label_overrides, "load", lambda: dict(FIXTURE_LABELS))
    monkeypatch.setattr(sr, "label_provenance",
                        lambda: {"frozen_sha256": "f", "overrides_sha256": "o"})
    monkeypatch.setattr(pc, "REPO_ROOT", root)
    monkeypatch.setattr(pc, "QUERIES_PATH", root / "suites" / "queries.jsonl")
    monkeypatch.setattr(pc, "MANIFEST_PATH", root / "manifests" / "corpus-manifest.json")
    monkeypatch.setattr(pc, "CORPUS_DIR", root / "data" / "corpus")
    monkeypatch.setattr(pc.embeddings, "REPO_ROOT", root)
    monkeypatch.setattr(pc.embeddings, "EMBEDDING_MANIFEST",
                        root / "manifests" / "embedding-manifest.json")
    monkeypatch.setattr(pc.embeddings.EmbeddingStore, "read",
                        staticmethod(lambda path: store["value"]))
    return {"root": root, "store": store}


def _hook_fires_on_a_stand_in(directory: Path) -> None:
    """The hook is shown to fire first, on a stand-in, so an empty record after a run is
    not a hook that never ran: the check in tests/test_embed_corpus.py."""
    stand_in = directory / "stand-in"
    stand_in.mkdir()
    _AUDIT.update(active=True, root=stand_in, touched=[], deny=False)
    try:
        (stand_in / "probe.txt").write_text("x")
    finally:
        _AUDIT["active"] = False
    assert _AUDIT["touched"], "the audit hook did not record an open"


def _run(named_tmp: Path, system: str, run_id: str) -> str:
    """do_run on the made-up repository, with the hook recording every open or listing
    under the real one. It returns run.json's text. A refusal propagates, and the caller
    then checks _AUDIT["touched"] itself."""
    _hook_fires_on_a_stand_in(named_tmp)
    args = type("A", (), {"holdout": False, "run_id": run_id, "system": system})
    _AUDIT.update(active=True, root=REAL_ROOT, touched=[], deny=False)
    try:
        sr.do_run(args)
    finally:
        _AUDIT["active"] = False
    assert _AUDIT["touched"] == []
    return (sr.RUNS / run_id / "run.json").read_text(encoding="utf-8")


def _holds_no_non_dev_text(*texts: str) -> None:
    for text in texts:
        assert SENTINEL_ID not in text and "PLUM-HOLDOUT-SENTINEL" not in text
        assert HOLDOUT_DOC not in text


def _ids(rankings: dict) -> dict[str, list[str]]:
    return {q: [d for d, _ in rows] for q, rows in rankings.items()}


@pytest.mark.parametrize("system,added", [
    ("bm25", {"corpus_texts": "data/corpus"}),
    ("dense", {"embedding_manifest": "manifests/embedding-manifest.json",
               "embedding_matrices": ["data/embeddings/fixture-2d.docs.f32",
                                      "data/embeddings/fixture-2d.queries.f32"]}),
], ids=["bm25", "dense"])
def test_run_record_names_ranks_in_process_reads(named_tmp, fake_repo, monkeypatch, system,
                                                 added):
    """The record's reads field names every file the run read (MF's rulings of
    2026-10-07): the reads below on every dev run, plus each system's own. The label files
    and the suite file are patched into the made-up root, as the other reads are; load(),
    label_provenance() and suite() are stubbed, so none of them is opened. The two matrix
    paths are the ones the fixture's embedding manifest names, as a sorted list."""
    root = fake_repo["root"]
    monkeypatch.setattr(sr.freeze_suites, "DEV_OUT", root / "suites" / "dev.json")
    monkeypatch.setattr(sr.freeze_suites, "LABELS_OUT",
                        root / "labels" / "relevance-labels.jsonl")
    monkeypatch.setattr(sr.label_overrides, "OVERRIDES",
                        root / "labels" / "label-corrections-post-freeze.jsonl")
    if system == "dense":
        (root / "manifests" / "embedding-manifest.json").write_text(json.dumps({
            "embedding_model": "fixture-2d", "embedding_matrix_sha256": "0" * 64,
            "matrix_path": "data/embeddings/fixture-2d.docs.f32",
            "query_matrix_path": "data/embeddings/fixture-2d.queries.f32",
        }), encoding="utf-8")
    expected = {"queries_file": "suites/queries.jsonl",
                "corpus_manifest": "manifests/corpus-manifest.json",
                "relevance_labels": "labels/relevance-labels.jsonl",
                "label_overrides": "labels/label-corrections-post-freeze.jsonl",
                "suite_file": "suites/dev.json", **added}
    reads = json.loads(_run(named_tmp, system, f"fixture-{system}-reads"))["reads"]
    assert "env_file" not in reads and "holdout_log" not in reads
    assert set(reads) == set(expected)
    assert reads == expected


@pytest.mark.parametrize("system", ["bm25", "dense"])
def test_rank_output_holds_no_non_dev_text(named_tmp, fake_repo, capsys, system):
    text = _run(named_tmp, system, f"fixture-{system}-text")
    printed = capsys.readouterr()
    _holds_no_non_dev_text(text, printed.out, printed.err)
    assert sorted(json.loads(text)["rankings"]) == DEV_IDS


@pytest.mark.parametrize("system", ["bm25", "dense"])
def test_redaction_leaves_the_metrics_unchanged(named_tmp, fake_repo, capsys, system):
    """The record's rankings against the same ranking unredacted, computed here with the
    scorer rank() calls. Redaction replaces each holdout-only document with one fixed
    placeholder at the same position, keeps every score, and changes no metric."""
    run_id = f"fixture-{system}-metrics"
    record = json.loads(_run(named_tmp, system, run_id))
    queries = [row for row in QUERY_ROWS if row["query_id"] in DEV_IDS]
    doc_ids = sorted(CORPUS)
    if system == "bm25":
        scored = pc.score_corpus(queries, doc_ids)
    else:
        scored = pc.score_corpus_dense(queries, doc_ids, fake_repo["store"]["value"])
    full = {q: [[d, s] for s, d in scored[q][:sr.K_MAX]] for q in sorted(scored)}
    kept = record["rankings"]
    assert sorted(kept) == sorted(full) == DEV_IDS
    assert all(len(kept[q]) == len(full[q]) for q in full)
    assert all(kept[q][i][1] == full[q][i][1] for q in full for i in range(len(full[q])))
    holdout_positions = [(q, i) for q in full for i, (d, _) in enumerate(full[q])
                         if d == HOLDOUT_DOC]
    moved = [(q, i) for q in full for i in range(len(full[q]))
             if kept[q][i][0] != full[q][i][0]]
    assert moved, "no position was redacted"
    assert moved == holdout_positions
    placeholders = {kept[q][i][0] for q, i in moved}
    assert len(placeholders) == 1
    assert not placeholders & ({d for _, d in FIXTURE_LABELS} | set(CORPUS))
    on_kept = json.loads(json.dumps(sr.score(_ids(kept), FIXTURE_LABELS, DEV_IDS)))
    on_full = json.loads(json.dumps(sr.score(_ids(full), FIXTURE_LABELS, DEV_IDS)))
    assert on_kept == on_full == record["metrics"]
    sr.do_recompute(type("A", (), {"run_id": run_id}))
    assert "identical  OK" in capsys.readouterr().out


def test_rank_refuses_a_duplicated_query_id_without_showing_it(named_tmp, fake_repo, capsys):
    _write_queries(fake_repo["root"] / "suites" / "queries.jsonl",
                   QUERY_ROWS + [{"query_id": SENTINEL_ID, "query": "again"}])
    with pytest.raises(SystemExit,
                       match="^rank refused: duplicate query ids in the query file: 1$") as exc:
        _run(named_tmp, "bm25", "fixture-duplicate")
    assert _AUDIT["touched"] == []
    printed = capsys.readouterr()
    trace = "".join(traceback.format_exception(type(exc.value), exc.value,
                                               exc.value.__traceback__))
    _holds_no_non_dev_text(str(exc.value), printed.out, printed.err, trace)
    assert not (sr.RUNS / "fixture-duplicate").exists()


def test_rank_refuses_documents_absent_from_the_store_without_showing_them(
        named_tmp, fake_repo, capsys):
    fake_repo["store"]["value"] = FakeStore([d for d in sorted(CORPUS) if d != HOLDOUT_DOC])
    with pytest.raises(SystemExit,
                       match="^rank refused: documents with no stored vectors: 1$") as exc:
        _run(named_tmp, "dense", "fixture-absent")
    assert _AUDIT["touched"] == []
    printed = capsys.readouterr()
    trace = "".join(traceback.format_exception(type(exc.value), exc.value,
                                               exc.value.__traceback__))
    _holds_no_non_dev_text(str(exc.value), printed.out, printed.err, trace)
    assert not (sr.RUNS / "fixture-absent").exists()


def test_rank_refusal_counts_every_duplicated_query_id(named_tmp, fake_repo, capsys):
    """Two holdout ids, each written twice, so a fixed 1 cannot pass: the count is real.
    Two ids each written twice is 2 whether duplicates are counted by id or by extra row."""
    second_id = "zz-holdout-sentinel-78"
    rows = QUERY_ROWS + [
        {"query_id": SENTINEL_ID, "query": "again"},
        {"query_id": second_id, "query": "PLUM-HOLDOUT-SENTINEL second question"},
        {"query_id": second_id, "query": "PLUM-HOLDOUT-SENTINEL second question again"},
    ]
    _write_queries(fake_repo["root"] / "suites" / "queries.jsonl", rows)
    with pytest.raises(SystemExit,
                       match="^rank refused: duplicate query ids in the query file: 2$") as exc:
        _run(named_tmp, "bm25", "fixture-duplicates-2")
    assert _AUDIT["touched"] == []
    printed = capsys.readouterr()
    trace = "".join(traceback.format_exception(type(exc.value), exc.value,
                                               exc.value.__traceback__))
    texts = (str(exc.value), printed.out, printed.err, trace)
    _holds_no_non_dev_text(*texts)
    assert not any(second_id in text for text in texts)
    assert not (sr.RUNS / "fixture-duplicates-2").exists()


def test_rank_refusal_counts_every_absent_document(named_tmp, fake_repo, capsys):
    """Two documents with no stored vectors, so a fixed 1 cannot pass: the count is real."""
    absent = (HOLDOUT_DOC, "doc-other")
    fake_repo["store"]["value"] = FakeStore([d for d in sorted(CORPUS) if d not in absent])
    with pytest.raises(SystemExit,
                       match="^rank refused: documents with no stored vectors: 2$") as exc:
        _run(named_tmp, "dense", "fixture-absent-2")
    assert _AUDIT["touched"] == []
    printed = capsys.readouterr()
    trace = "".join(traceback.format_exception(type(exc.value), exc.value,
                                               exc.value.__traceback__))
    texts = (str(exc.value), printed.out, printed.err, trace)
    _holds_no_non_dev_text(*texts)
    assert not any("doc-other" in text for text in texts)
    assert not (sr.RUNS / "fixture-absent-2").exists()
