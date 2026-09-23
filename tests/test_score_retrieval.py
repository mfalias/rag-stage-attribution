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
import socket
import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import score_retrieval as sr  # noqa: E402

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
