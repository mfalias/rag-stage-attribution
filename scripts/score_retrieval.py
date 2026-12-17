#!/usr/bin/env python3
"""Score a retriever against the frozen relevance labels: `docs/retrieval-eval-spec.md`.

Three subcommands:

    run --system {bm25,dense}   rank the suite, score it, write runs/<run_id>/run.json
    recompute RUN_ID            re-derive every metric from the committed record, no corpus
    compare RUN_A RUN_B         McNemar's exact test on hit@k, from two run records

Retrieval evaluation makes no model calls, and a run proves it rather than asserting it
(spec §6): a network guard installed before anything else is imported, a refusal to
start while a provider key is reachable, and a call count and spend in the record.

Both systems are `pool_candidates.py`'s own ranking functions, imported unchanged: a
second implementation would be a second claim about what BM25 means here. Labels are
read through `label_overrides.load()`, which applies the post-freeze corrections, and
nowhere else.

The run record names every file the run read in its `reads` field, by label and
repo-relative path: the query file, the corpus manifest, the frozen labels and the
override file, the suite file, the corpus texts (bm25) or the embedding manifest and the
matrices it names (dense), `.env` when it exists, and the holdout log on a holdout run. On
a dev run, a document labelled for some query outside the suite and for none inside it is
replaced in `rankings` by the placeholder `[redacted: holdout-only]`, at the same position
and with its score, so dev rankings hold no holdout-only document id. Metrics are computed
before the redaction, and `recompute` reproduces them from the redacted record.
"""

from __future__ import annotations

# --- network guard: installed before any other import (spec §6.1) ----------

import socket as _socket

NETWORK_ATTEMPTS = 0


def _blocked(what: str):
    global NETWORK_ATTEMPTS
    NETWORK_ATTEMPTS += 1
    raise RuntimeError(f"network {what} attempted during a $0.00 scoring run")


class _NoNetworkSocket(_socket.socket):
    def connect(self, *args, **kwargs):  # noqa: D102
        _blocked("connect")

    def connect_ex(self, *args, **kwargs):  # noqa: D102
        _blocked("connect_ex")


_socket.socket = _NoNetworkSocket
_socket.create_connection = lambda *args, **kwargs: _blocked("create_connection")
_socket.getaddrinfo = lambda *args, **kwargs: _blocked("getaddrinfo")

# --- everything else ---------------------------------------------------------

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from fractions import Fraction  # noqa: E402
from math import comb  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_suites  # noqa: E402
import label_overrides  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
HOLDOUT_LOG = "docs/holdout-log.md"

# Spec §4: k = 10 primary (the pool depth), k = 5 secondary. Rankings are kept to K_MAX.
K_VALUES = (10, 5)
K_MAX = max(K_VALUES)

# Spec §4: grade 2 primary, grade >= 1 secondary, both reported.
THRESHOLDS = {"grade2": 2, "grade1": 1}

# Spec §6.2: keys whose presence refuses a run, in the environment or in .env.
PROVIDER_KEYS = ("VOYAGE_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY")

# --- $0.00 enforcement --------------------------------------------------------


def reachable_keys(root: Path = ROOT, environ: dict | None = None) -> list[str]:
    """Names of provider keys a run could reach. Names only; a value is never read out.

    `scripts/embeddings.py` falls back to `.env` when the variable is unset, so the
    environment alone is not the whole of what is reachable.
    """
    environ = os.environ if environ is None else environ
    found = {name for name in PROVIDER_KEYS if environ.get(name, "").strip()}
    env_file = root / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, sep, value = line.partition("=")
            name = re.sub(r"^\s*export\s+", "", name).strip()
            if sep and name in PROVIDER_KEYS and value.strip().strip("'\""):
                found.add(name)
    return sorted(found)


# --- metrics: pure functions over rankings and a label dict --------------------


def judged_for(labels: dict, query_id: str) -> dict[str, int]:
    return {d: grade for (q, d), grade in labels.items() if q == query_id}


def relevant(judged: dict[str, int], threshold: int) -> set[str]:
    return {d for d, grade in judged.items() if grade >= threshold}


def recall_at_k(ranking: list[str], rel: set[str], k: int) -> Fraction:
    return Fraction(len(set(ranking[:k]) & rel), len(rel))


def hit_at_k(ranking: list[str], rel: set[str], k: int) -> int:
    return int(bool(set(ranking[:k]) & rel))


def judged_at_k(ranking: list[str], judged: dict[str, int], k: int) -> Fraction:
    top = ranking[:k]
    return Fraction(sum(1 for d in top if d in judged), len(top))


def ndcg_at_k(ranking: list[str], judged: dict[str, int], k: int) -> float:
    """Gain is the label (0, 1, 2); unjudged counts as 0; discount 1 / log2(rank + 1).

    The ideal ranking is the query's own judged labels, sorted descending.
    """
    dcg = sum(judged.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranking[:k]))
    ideal = sorted(judged.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def mcnemar_exact(b: int, c: int) -> Fraction:
    """Two-sided exact binomial p over the b + c discordant pairs, capped at 1."""
    n = b + c
    if n == 0:
        return Fraction(1)
    tail = sum(comb(n, i) for i in range(min(b, c) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2 ** n))


def score(rankings: dict[str, list[str]], labels: dict, query_ids: list[str]) -> dict:
    """Every spec §4 figure, per query and aggregated, for both thresholds and both k."""
    per_query: dict[str, dict] = {}
    out: dict[str, dict] = {}
    for name, threshold in THRESHOLDS.items():
        scored, excluded = [], []
        for q in sorted(query_ids):
            (scored if relevant(judged_for(labels, q), threshold) else excluded).append(q)
        by_k = {}
        for k in K_VALUES:
            rec, ndc, jud, hits = [], [], [], 0
            for q in scored:
                judged = judged_for(labels, q)
                rel = relevant(judged, threshold)
                r, n, j, h = (recall_at_k(rankings[q], rel, k), ndcg_at_k(rankings[q], judged, k),
                              judged_at_k(rankings[q], judged, k), hit_at_k(rankings[q], rel, k))
                rec.append(r)
                ndc.append(n)
                jud.append(j)
                hits += h
                per_query.setdefault(q, {}).update({
                    f"recall@{k}_{name}": float(r), f"hit@{k}_{name}": h,
                    f"ndcg@{k}": n, f"judged@{k}": float(j),
                })
            by_k[str(k)] = {
                "recall_mean": float(sum(rec, Fraction(0)) / len(rec)) if rec else None,
                "ndcg_mean": sum(ndc) / len(ndc) if ndc else None,
                "judged_mean": float(sum(jud, Fraction(0)) / len(jud)) if jud else None,
                "judged_min": float(min(jud)) if jud else None,
                "hits": hits,
            }
        out[name] = {"n_scored": len(scored), "scored": scored,
                     "n_excluded": len(excluded), "excluded": excluded, "k": by_k}
    return {"thresholds": out, "per_query": dict(sorted(per_query.items()))}


def paired(a: dict, b: dict, threshold: str, k: int) -> dict:
    """McNemar on per-query hit@k between two scored runs over the same query set."""
    qa, qb = a["thresholds"][threshold]["scored"], b["thresholds"][threshold]["scored"]
    if qa != qb:
        raise SystemExit(f"{threshold}: the two runs score different query sets")
    key = f"hit@{k}_{threshold}"
    only_a = [q for q in qa if a["per_query"][q][key] and not b["per_query"][q][key]]
    only_b = [q for q in qa if b["per_query"][q][key] and not a["per_query"][q][key]]
    p = mcnemar_exact(len(only_a), len(only_b))
    return {"threshold": threshold, "k": k, "n_queries": len(qa),
            "b": len(only_a), "c": len(only_b), "discordant": len(only_a) + len(only_b),
            "p": float(p), "p_exact": f"{p.numerator}/{p.denominator}",
            "b_ids": only_a, "c_ids": only_b,
            "concordant": len(qa) - len(only_a) - len(only_b)}


# --- inputs ---------------------------------------------------------------------


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                          check=True).stdout


def suite(holdout: bool) -> dict:
    path = freeze_suites.HOLDOUT_OUT if holdout else freeze_suites.DEV_OUT
    doc = json.loads(path.read_text(encoding="utf-8"))
    if freeze_suites.suite_hash(doc["query_ids"]) != doc["content_hash"]:
        raise SystemExit(f"{path.name}: stored content_hash does not match its query ids")
    return doc


def label_provenance() -> dict:
    return {
        "frozen_sha256": hashlib.sha256(freeze_suites.LABELS_OUT.read_bytes()).hexdigest(),
        "overrides_sha256": hashlib.sha256(label_overrides.OVERRIDES.read_bytes()).hexdigest(),
    }


def rank(system: str, query_ids: list[str]) -> tuple[dict[str, list[list]], dict, dict]:
    """Rank the suite's queries over the whole corpus, top K_MAX per query.

    Returns the rankings, the system's parameters, and the files read, by label, as paths;
    `do_run` makes them repo-relative. The two refusals that could carry withheld ids are
    re-raised with a count only, from None, so no id reaches the message or the traceback.
    """
    import pool_candidates as pc  # imported here, after the guard, and only for a run

    reads: dict = {"queries_file": pc.QUERIES_PATH}
    try:
        loaded = pc.load_queries(pc.QUERIES_PATH)
    except pc.DuplicateQueryIds as exc:
        raise SystemExit(
            f"rank refused: duplicate query ids in the query file: {exc.count}") from None
    queries = [q for q in loaded if q["query_id"] in set(query_ids)]
    if sorted(q["query_id"] for q in queries) != sorted(query_ids):
        raise SystemExit("the suite names queries that suites/queries.jsonl does not hold")
    reads["corpus_manifest"] = pc.MANIFEST_PATH
    doc_ids = sorted(doc["id"] for doc in pc.load_manifest()["documents"])
    if system == "bm25":
        reads["corpus_texts"] = pc.CORPUS_DIR
        scored = pc.score_corpus(queries, doc_ids)
        params = {"BM25_K1": pc.BM25_K1, "BM25_B": pc.BM25_B}
    else:
        reads["embedding_manifest"] = pc.embeddings.EMBEDDING_MANIFEST
        store = pc.embeddings.EmbeddingStore.read(pc.embeddings.EMBEDDING_MANIFEST)
        try:
            scored = pc.score_corpus_dense(queries, doc_ids, store)
        except pc.MissingDocumentVectors as exc:
            raise SystemExit(
                f"rank refused: documents with no stored vectors: {exc.count}") from None
        manifest = json.loads(pc.embeddings.EMBEDDING_MANIFEST.read_text(encoding="utf-8"))
        # The matrices EmbeddingStore.read opened, as the manifest names them.
        reads["embedding_matrices"] = [ROOT / manifest[k] for k in
                                       ("matrix_path", "query_matrix_path") if manifest.get(k)]
        params = {k: manifest[k] for k in ("embedding_model", "embedding_matrix_sha256")
                  if k in manifest}
    return {q: [[d, s] for s, d in scored[q][:K_MAX]] for q in sorted(scored)}, params, reads


# --- subcommands ------------------------------------------------------------------


def do_run(args: argparse.Namespace) -> None:
    keys = reachable_keys()
    if keys:
        raise SystemExit(
            f"refusing to start: provider key(s) reachable: {', '.join(keys)} (environment or "
            f".env). A retrieval run makes no model calls, and spec §6.2 requires that no key "
            f"be reachable while it runs"
        )
    doc = suite(args.holdout)
    run_id = args.run_id or f"{datetime.now(timezone.utc):%Y-%m-%d}-{args.system}-{doc['suite']}"
    if args.holdout:
        log = git("show", f"HEAD:{HOLDOUT_LOG}")
        if run_id not in log:
            raise SystemExit(
                f"refusing a holdout run: no committed entry in {HOLDOUT_LOG} names {run_id!r}. "
                f"The log entry comes first and the run second"
            )
    out_dir = RUNS / run_id
    if out_dir.exists():
        raise SystemExit(f"{out_dir.relative_to(ROOT)} exists; a run record is never overwritten")

    labels = label_overrides.load()
    query_ids = doc["query_ids"]
    rankings, params, rank_reads = rank(args.system, query_ids)
    # Metrics come from the unredacted ranking. The redaction below changes no figure.
    metrics = score({q: [d for d, _ in r] for q, r in rankings.items()}, labels, query_ids)
    if NETWORK_ATTEMPTS:
        raise SystemExit(f"{NETWORK_ATTEMPTS} network attempt(s) during the run; not recorded")
    if not args.holdout:
        # Dev runs only. A document labelled for some query outside the suite and for none
        # inside it is holdout-only: it is replaced at its position, its score kept, so the
        # record holds no holdout-only document id. It is unjudged for every suite query,
        # so it scored nothing, and the placeholder scores nothing either.
        inside = set(query_ids)
        holdout_only = ({d for q, d in labels if q not in inside}
                        - {d for q, d in labels if q in inside})
        placeholder = "[redacted: holdout-only]"
        rankings = {q: [[placeholder, s] if d in holdout_only else [d, s] for d, s in r]
                    for q, r in rankings.items()}

    def relative(path) -> str | None:
        """Repo-relative when the path lies inside ROOT, else None: no absolute path."""
        try:
            return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            return None

    # Every file the run read, by label (MF's rulings of 2026-10-07). git's own reads of
    # the repository are left out.
    reads: dict = {}
    if (ROOT / ".env").exists():
        reads["env_file"] = relative(ROOT / ".env")
    reads["suite_file"] = relative(freeze_suites.HOLDOUT_OUT if args.holdout
                                   else freeze_suites.DEV_OUT)
    if args.holdout:
        reads["holdout_log"] = HOLDOUT_LOG
    reads["relevance_labels"] = relative(freeze_suites.LABELS_OUT)
    reads["label_overrides"] = relative(label_overrides.OVERRIDES)
    for label, value in rank_reads.items():
        reads[label] = (sorted((relative(p) for p in value), key=str)
                        if isinstance(value, list) else relative(value))

    record = {
        "run_id": run_id,
        "spec": "docs/retrieval-eval-spec.md",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": git("rev-parse", "HEAD").strip(),
        "code_dirty": bool(git("status", "--porcelain", "--", "scripts").strip()),
        "system": args.system,
        "params": params,
        "reads": reads,
        "suite": {"name": doc["suite"], "content_hash": doc["content_hash"], "n_queries": len(query_ids)},
        "labels": label_provenance(),
        "k_values": list(K_VALUES),
        "cost": {"model_calls": 0, "network_attempts": NETWORK_ATTEMPTS, "spend_usd": 0.0},
        "rankings": rankings,
        "metrics": metrics,
    }
    out_dir.mkdir(parents=True)
    (out_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {(out_dir / 'run.json').relative_to(ROOT)}")
    report(record)


def load_record(run_id: str) -> dict:
    path = RUNS / run_id / "run.json"
    if not path.exists():
        raise SystemExit(f"{path.relative_to(ROOT)} does not exist")
    return json.loads(path.read_text(encoding="utf-8"))


def do_recompute(args: argparse.Namespace) -> None:
    record = load_record(args.run_id)
    if label_provenance() != record["labels"]:
        raise SystemExit(
            f"the labels have moved since {args.run_id} was scored: recorded {record['labels']}, "
            f"now {label_provenance()}"
        )
    labels = label_overrides.load()
    rankings = {q: [d for d, _ in r] for q, r in record["rankings"].items()}
    fresh = score(rankings, labels, sorted(record["rankings"]))
    if fresh != record["metrics"]:
        raise SystemExit(f"{args.run_id}: recomputed metrics differ from the record")
    print(f"{args.run_id}: every metric recomputed from the record and identical  OK")


POWER_NOTE = (
    "Power (spec §5): with the exact test no split of five or fewer discordant queries reaches "
    "p < 0.05, and the smallest significant result is six in one direction (p = 0.031). The "
    "grade-2 primary is likely underpowered, so a non-significant result is not evidence the "
    "systems perform the same. If grade 2 and grade >= 1 disagree, the comparison with more "
    "discordant queries (b + c, not the query count) is the better-powered result."
)


def do_compare(args: argparse.Namespace) -> None:
    a, b = load_record(args.run_a), load_record(args.run_b)
    if a["labels"] != b["labels"] or a["suite"] != b["suite"]:
        raise SystemExit("the two runs were scored against different labels or suites")
    for name, k in (("grade2", 10), ("grade2", 5), ("grade1", 10), ("grade1", 5)):
        r = paired(a["metrics"], b["metrics"], name, k)
        tag = "PRIMARY" if (name, k) == ("grade2", 10) else "secondary"
        print(f"[{tag}] hit@{k} {name}, {r['n_queries']} queries: b={r['b']} c={r['c']} "
              f"b+c={r['discordant']} p={r['p_exact']} ({r['p']:.4f})")
        print(f"    b ({args.run_a} hits, {args.run_b} misses): {r['b_ids']}")
        print(f"    c ({args.run_b} hits, {args.run_a} misses): {r['c_ids']}")
    print(POWER_NOTE)


def report(record: dict) -> None:
    m = record["metrics"]["thresholds"]
    for name in THRESHOLDS:
        t = m[name]
        print(f"{name}: {t['n_scored']} scored, {t['n_excluded']} left out {t['excluded']}")
        for k in K_VALUES:
            f = t["k"][str(k)]
            print(f"  k={k:2d}  recall {f['recall_mean']:.4f}  nDCG {f['ndcg_mean']:.4f}  "
                  f"hits {f['hits']}/{t['n_scored']}  judged@{k} mean {f['judged_mean']:.4f} "
                  f"min {f['judged_min']:.4f}")
    c = record["cost"]
    print(f"cost: {c['model_calls']} model calls, {c['network_attempts']} network attempts, "
          f"${c['spend_usd']:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="rank the suite, score it, write the run record")
    r.add_argument("--system", choices=("bm25", "dense"), required=True)
    r.add_argument("--run-id")
    r.add_argument("--holdout", action="store_true",
                   help="score holdout; refused unless a committed holdout-log entry names the run")
    rc = sub.add_parser("recompute", help="re-derive every metric from a committed run record")
    rc.add_argument("run_id")
    c = sub.add_parser("compare", help="McNemar's exact test on hit@k between two runs")
    c.add_argument("run_a")
    c.add_argument("run_b")
    args = ap.parse_args()
    {"run": do_run, "recompute": do_recompute, "compare": do_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
