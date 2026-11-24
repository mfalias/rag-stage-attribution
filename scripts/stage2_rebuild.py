#!/usr/bin/env python3
"""Stage 2 rebuild: step records, the matrix check, and the comparison subcommands.

    stage2_rebuild.py dev-queries        the dev rows of the query file, and a record
    stage2_rebuild.py compare-manifest   the new manifest against the stored, and a record
    stage2_rebuild.py compare-rankings   the new dev rankings against the baseline, and a record
    stage2_rebuild.py compare-queries    the dev rows of the two query matrices, and a record

Stage 2 is the Now #2 corpus re-embedding. Its design is the 2026-10-05 entry in the
vault's decisions/portfolio.md and the annotations under it. Each step writes one record
at `<STAGE2_RECORD_DIR>/<run-id>/<step>.json`, claimed by exclusive create and never
overwritten. The record base is `embed_corpus.STAGE2_RECORD_DIR`, read at call time, so
the embed record and the step records share one constant.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import embed_corpus  # noqa: E402
import embeddings  # noqa: E402
import pool_candidates  # noqa: E402
from attribute import check_run_id  # noqa: E402

STEPS = ("embed", "dev-queries", "compare-manifest", "compare-rankings",
         "compare-queries", "batch-probe")

# The corpus's document-id shape. A record holds counts, names, hashes and the outcome,
# never a document id.
_DOC_ID = re.compile(r"\d{4}-\d{5}")


@dataclass
class StepClaim:
    """A claimed record: the file exists, empty, until `fill_step_record` writes it."""

    path: Path
    run_id: str
    step: str
    handle: TextIO


def claim_step_record(run_id: str, step: str) -> StepClaim:
    """Claim `<record dir>/<run-id>/<step>.json` by exclusive create. Nothing is created
    until both the step and the run id pass."""
    if step not in STEPS:
        raise SystemExit(f"step refused: {step!r} is not one of {', '.join(STEPS)}")
    check_run_id(run_id)
    directory = embed_corpus.STAGE2_RECORD_DIR / run_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{step}.json"
    try:
        handle = path.open("x", encoding="ascii")
    except FileExistsError:
        raise SystemExit(
            f"the {step} record for run {run_id!r} already exists; a record is never overwritten"
        ) from None
    return StepClaim(path=path, run_id=run_id, step=step, handle=handle)


def _check_types(value) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise SystemExit(f"record refused: type: a key of type {type(key).__name__}")
            _check_types(item)
    elif isinstance(value, list):
        for item in value:
            _check_types(item)
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise SystemExit(f"record refused: type: a value of type {type(value).__name__}")


def _strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def check_record(record: dict) -> None:
    """Refuse a record that could carry more than counts, names, hashes and the outcome.
    The refusal messages never repeat the offending value."""
    if not isinstance(record, dict) or not isinstance(record.get("reads"), dict):
        raise SystemExit("record refused: no reads mapping; every record names its reads")
    _check_types(record)
    strings = list(_strings(record))
    if any(s.startswith(("/", "~")) for s in strings):
        raise SystemExit("record refused: absolute path in a value")
    if any(_DOC_ID.search(s) for s in strings):
        raise SystemExit("record refused: document id in a value")


def fill_step_record(claim: StepClaim, record: dict) -> None:
    """Validate the supplied record, then write it with `step` and `run_id` added. A
    refusal still closes the handle and leaves the claimed file empty."""
    try:
        check_record(record)
        full = {**record, "step": claim.step, "run_id": claim.run_id}
        claim.handle.write(json.dumps(full, sort_keys=True, indent=2, ensure_ascii=True) + "\n")
    finally:
        claim.handle.close()


def repo_relative(path: Path) -> str | None:
    """The path relative to the repo root when it lies inside it, else None, so a record
    never holds an absolute path."""
    try:
        return Path(path).resolve().relative_to(embeddings.REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return None


def check_matrix(path: Path, rows: int, dimension: int, expected_sha256: str | None = None) -> dict:
    """The sha256 of a matrix file's bytes and its size against rows x dimension x 4
    (float32). A wrong size, or a digest that differs from the one expected, is refused."""
    size = Path(path).stat().st_size
    if size != rows * dimension * 4:
        raise SystemExit(f"matrix refused: size {size} bytes, expected {rows} x {dimension} x 4")
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    sha256 = digest.hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise SystemExit("matrix refused: sha256 of the file bytes differs from the one expected")
    return {"sha256": sha256, "size_bytes": size, "size_ok": True}


def do_dev_queries(args: argparse.Namespace) -> int:
    """Write the query file's dev rows, in dev.json's sorted order, and one record.

    The query file holds withheld rows, so nothing from a row is printed, and a query file
    that cannot be read is refused without saying why. The output is refused if it already
    exists, before the record is claimed, so that refusal writes no record.
    """
    check_run_id(args.run_id)
    out = Path(args.out)
    if out.is_symlink() or out.exists():
        raise SystemExit("dev-queries refused: the output already exists. Delete it by hand "
                         "to regenerate it.")
    claim = claim_step_record(args.run_id, "dev-queries")
    record = {"outcome": None, "exception_type": None, "reads": {}, "dev_ids": None,
              "rows_read": None, "rows_kept": None, "rows_dropped": None, "missing": None,
              "output": None}
    try:
        dev_path = Path(args.dev)
        record["reads"]["dev_suite"] = repo_relative(dev_path)
        dev_ids = sorted(set(json.loads(dev_path.read_text(encoding="utf-8"))["query_ids"]))
        record["dev_ids"] = len(dev_ids)

        queries_path = Path(args.queries)
        record["reads"]["queries_file"] = repo_relative(queries_path)
        try:
            rows = pool_candidates.load_queries(queries_path)
        except (SystemExit, Exception):
            record["outcome"] = "refused: the query file could not be read as queries"
            raise SystemExit(
                "dev-queries refused: the query file could not be read as queries. Its first "
                "problem is not shown, because the file holds withheld rows."
            ) from None
        record["rows_read"] = len(rows)

        by_id = {row["query_id"]: row for row in rows}
        missing = sum(1 for q in dev_ids if q not in by_id)
        record["missing"] = missing
        if missing:
            record["outcome"] = "refused: dev ids missing from the query file"
            raise SystemExit(f"dev-queries refused: dev ids missing from the query file: {missing}")

        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as fh:
            for qid in dev_ids:
                fh.write(json.dumps(by_id[qid], ensure_ascii=False) + "\n")
        written = out.read_bytes()
        record["rows_kept"] = len(dev_ids)
        record["rows_dropped"] = len(rows) - len(dev_ids)
        record["output"] = {"path": repo_relative(out),
                            "sha256": hashlib.sha256(written).hexdigest(), "rows": len(dev_ids)}
        record["outcome"] = "completed"
    except BaseException as exc:
        if record["outcome"] is None:
            record["outcome"], record["exception_type"] = "failed", type(exc).__name__
        raise
    finally:
        fill_step_record(claim, record)
    location = record["output"]["path"] or "(outside the repo)"
    print(f"dev-queries: dev_ids={record['dev_ids']} rows_read={record['rows_read']} "
          f"rows_kept={record['rows_kept']} rows_dropped={record['rows_dropped']} "
          f"missing=0 output={location}")
    return 0


# compare-manifest. Design: the 2026-10-05 stage 2 entry and its 2026-10-20 annotations
# (the dev subset; the checks and the record; the arguments, exit status and record
# details).
REQUIRED_KEYS = ("chunks", "query_ids", "matrix_path", "embedding_matrix_sha256",
                 "embedding_dimension", "chunking")
# The four fields that carry vector bytes (2026-09-29): present on both sides, never
# compared across them.
EXEMPT_KEYS = ("embedding_matrix_sha256", "embedding_query_matrix_sha256", "matrix_path",
               "query_matrix_path")
# Checked by their own rules, not as bytes.
CARVED_KEYS = ("query_ids", "chunks")
COSINE_FIELDS = ("rows", "zero_norm_rows", "below_0_999", "below_0_9999", "min", "p1", "p5",
                 "p50")
COSINE_SKIPPED = ("the chunk plans differ, so the rows do not align; the revisit condition "
                  "of the 2026-10-01 entry applies")

# compare-rankings (2026-10-21 annotation): the pinned pre-fix baseline, the marker a
# post-fix dev run leaves in its rankings, the query-matrix keys, and the depths compared.
BASELINE_RUN = "runs/2026-09-23-dense-dev/run.json"
REDACTED = "[redacted: holdout-only]"
QUERY_MATRIX_KEYS = ("query_matrix_path", "embedding_query_matrix_sha256")
RANKINGS_K = (5, 10)
RANKINGS_DEPTH = max(RANKINGS_K)

# compare-queries (decisions/portfolio.md, 2026-11-05): the dimension is a code constant,
# never taken from a filename, and these are the keys each side must hold.
QUERY_DIMENSION = 1024
QUERY_REQUIRED_KEYS = ("query_ids", "embedding_dimension") + QUERY_MATRIX_KEYS


class _Refusal(Exception):
    """A compare step's refusal after the claim. Its text is the
    recorded outcome, and it names no id and no path."""


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _load_manifest(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise _Refusal("refused: manifest unreadable") from None
    if not isinstance(data, dict):
        raise _Refusal("refused: manifest unreadable")
    return data


def _set_counts(old: list, new: list) -> dict:
    """Matched, missing and extra as counts, with the order flag set only when the sets
    are equal."""
    a, b = set(old), set(new)
    return {"matched": len(a & b), "missing": len(a - b), "extra": len(b - a),
            "order_same": list(old) == list(new) if a == b else None}


def _check_matrix_side(manifest: dict) -> tuple[list, np.ndarray, dict]:
    """check_matrix for size, then the bound digest recomputed over this side's chunk keys
    and compared with this side's embedding_matrix_sha256 only."""
    chunks = [embeddings.ChunkRef.from_dict(c) for c in manifest["chunks"]]
    dimension = manifest["embedding_dimension"]
    path = embeddings.REPO_ROOT / manifest["matrix_path"]  # absolute paths absorb the root
    try:
        report = check_matrix(path, rows=len(chunks), dimension=dimension)
    except SystemExit:
        raise _Refusal("refused: matrix size") from None
    matrix = np.frombuffer(path.read_bytes(), dtype=embeddings.DTYPE).reshape(
        len(chunks), dimension)
    if embeddings.matrix_sha256(matrix, [c.key for c in chunks]) \
            != manifest["embedding_matrix_sha256"]:
        raise _Refusal("refused: bound digest")
    return chunks, matrix, report


def _cosine(old: np.ndarray, new: np.ndarray) -> dict:
    """Row i against row i. A row with zero norm on either side is counted in
    zero_norm_rows and left out of rows and every statistic. Percentiles are nearest-rank:
    the value at rank ceil(p / 100 * n) of the n sorted cosines."""
    a, b = old.astype(np.float64), new.astype(np.float64)
    norm_a, norm_b = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    keep = (norm_a > 0.0) & (norm_b > 0.0)
    values = np.sort((a[keep] * b[keep]).sum(axis=1) / (norm_a[keep] * norm_b[keep]))
    n = len(values)

    def rank(p: int) -> float | None:
        return float(values[max(1, math.ceil(p / 100 * n)) - 1]) if n else None

    return {"rows": n, "zero_norm_rows": int((~keep).sum()),
            "below_0_999": int((values < 0.999).sum()),
            "below_0_9999": int((values < 0.9999).sum()),
            "min": float(values[0]) if n else None,
            "p1": rank(1), "p5": rank(5), "p50": rank(50), "skipped": None}


def do_compare_manifest(args: argparse.Namespace) -> int:
    """Compare the new embedding manifest with the stored one, and write one record.

    Both manifests hold withheld values: chunk document ids, and holdout query ids on the
    stored side. Only key names, counts, hashes and the outcome are printed or recorded. A
    refusal after the claim records its outcome and names no id and no path. A completed
    run exits 0 whatever its verdict.
    """
    claim = claim_step_record(args.run_id, "compare-manifest")
    reads: dict = {}
    record = {"outcome": None, "exception_type": None, "reads": reads, "checks_run": [],
              "matrices": None, "keys": None, "fields": None, "chunking": None,
              "query_ids": None, "chunk_plan": None, "cosine": None, "identical": None}
    try:
        stored_path, new_path = Path(args.stored), Path(args.new)
        reads["stored_manifest"] = repo_relative(stored_path)
        stored = _load_manifest(stored_path)
        reads["new_manifest"] = repo_relative(new_path)
        new = _load_manifest(new_path)

        record["keys"] = {"only_in_stored": sorted(set(stored) - set(new)),
                          "only_in_new": sorted(set(new) - set(stored))}
        if any(key not in stored or key not in new for key in REQUIRED_KEYS):
            raise _Refusal("refused: missing key")

        # Matrix reads are named by label with a null path: a matrix filename can hold a
        # string the document-id pattern in check_record matches.
        sides: dict = {}
        record["matrices"] = {}
        for side, manifest in (("stored", stored), ("new", new)):
            reads[f"{side}_doc_matrix"] = None
            sides[side] = _check_matrix_side(manifest)
            record["matrices"][side] = sides[side][2]
        record["checks_run"] += ["size", "bound_digest"]
        for side, manifest in (("stored", stored), ("new", new)):
            if embeddings.chunk_plan_sha256(sides[side][0]) \
                    != manifest["chunking"]["chunk_plan_sha256"]:
                raise _Refusal("refused: plan digest")
        record["checks_run"].append("plan_digest")

        dev_path = Path(args.dev)
        reads["dev_suite"] = repo_relative(dev_path)
        dev_ids = set(json.loads(dev_path.read_text(encoding="utf-8"))["query_ids"])
        record["query_ids"] = _set_counts([q for q in stored["query_ids"] if q in dev_ids],
                                          new["query_ids"])

        digest_equal = (stored["chunking"]["chunk_plan_sha256"]
                        == new["chunking"]["chunk_plan_sha256"])
        record["chunk_plan"] = {"digest_equal": digest_equal, **(
            dict.fromkeys(("matched", "missing", "extra", "order_same")) if digest_equal
            else _set_counts([c.key for c in sides["stored"][0]],
                             [c.key for c in sides["new"][0]]))}

        compared = sorted((set(stored) & set(new)) - set(EXEMPT_KEYS) - set(CARVED_KEYS)
                          - {"chunking"})
        record["fields"] = {key: "equal" if _canonical(stored[key]) == _canonical(new[key])
                            else "differs" for key in compared}
        old_sub, new_sub = stored["chunking"], new["chunking"]
        record["chunking"] = {
            key: "equal" if key in old_sub and key in new_sub
            and _canonical(old_sub[key]) == _canonical(new_sub[key]) else "differs"
            for key in sorted(set(old_sub) | set(new_sub))}

        record["cosine"] = (_cosine(sides["stored"][1], sides["new"][1]) if digest_equal
                            else {**dict.fromkeys(COSINE_FIELDS), "skipped": COSINE_SKIPPED})
        record["identical"] = (record["keys"] == {"only_in_stored": [], "only_in_new": []}
                               and "differs" not in record["fields"].values()
                               and "differs" not in record["chunking"].values()
                               and record["query_ids"]["missing"] == 0
                               and record["query_ids"]["extra"] == 0
                               and digest_equal)
        record["outcome"] = "completed"
    except _Refusal as exc:
        record["outcome"] = str(exc)
        raise SystemExit(f"compare-manifest {exc}") from None
    except BaseException as exc:
        if record["outcome"] is None:
            record["outcome"], record["exception_type"] = "failed", type(exc).__name__
        raise
    finally:
        fill_step_record(claim, record)
    counts = record["query_ids"]
    print(f"compare-manifest: identical={record['identical']} "
          f"keys_one_side={sum(len(v) for v in record['keys'].values())} "
          f"fields_differ={list(record['fields'].values()).count('differs')} "
          f"chunking_differ={list(record['chunking'].values()).count('differs')} "
          f"query_ids matched={counts['matched']} missing={counts['missing']} "
          f"extra={counts['extra']} plan_digest_equal={record['chunk_plan']['digest_equal']} "
          f"cosine_rows={record['cosine']['rows']}")
    return 0


def _is_pair(pair) -> bool:
    return (isinstance(pair, list) and len(pair) == 2 and isinstance(pair[0], str)
            and isinstance(pair[1], (int, float)) and not isinstance(pair[1], bool))


def _every_string(value):
    """Every string in a parsed JSON value, dict keys included."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _every_string(item)
    elif isinstance(value, list):
        for item in value:
            yield from _every_string(item)
    elif isinstance(value, str):
        yield value


def _load_baseline(path: Path) -> tuple[bytes, dict]:
    """The baseline run record's bytes and its parse. Only `rankings` is required: a dict
    of [doc, score] pair lists at least RANKINGS_DEPTH deep. The 2026-09-23 record has no
    reads field, so none is asked for."""
    try:
        data = path.read_bytes()
        baseline = json.loads(data)
    except (OSError, ValueError):
        raise _Refusal("refused: baseline unreadable") from None
    rankings = baseline.get("rankings") if isinstance(baseline, dict) else None
    if not isinstance(rankings, dict) or not all(
            isinstance(rows, list) and len(rows) >= RANKINGS_DEPTH
            and all(map(_is_pair, rows)) for rows in rankings.values()):
        raise _Refusal("refused: baseline unreadable")
    return data, baseline


def _rankings_cell(new: dict, old: dict, name: str, k: int) -> dict:
    """One grade at one k: the scored and excluded counts, the number of scored queries
    whose recall, nDCG and judged at k are all exactly equal, and the number whose hit at
    k changed. Both sides are scored against the same labels and queries, so their scored
    sets must agree."""
    side, other = new["thresholds"][name], old["thresholds"][name]
    if side["scored"] != other["scored"]:
        raise RuntimeError("the two sides scored different queries")
    metrics = (f"recall@{k}_{name}", f"ndcg@{k}", f"judged@{k}")
    hit = f"hit@{k}_{name}"
    a, b = new["per_query"], old["per_query"]
    return {"scored": side["n_scored"], "excluded": side["n_excluded"],
            "metrics_equal": sum(all(a[q][m] == b[q][m] for m in metrics)
                                 for q in side["scored"]),
            "hit_changed": sum(a[q][hit] != b[q][hit] for q in side["scored"])}


def _check_query_size(query_path: Path, query_ids: list, dimension: int) -> dict:
    """Return the query matrix's size report; a size mismatch refuses."""
    try:
        return check_matrix(query_path, rows=len(query_ids), dimension=dimension)
    except SystemExit:
        raise _Refusal("refused: query matrix size") from None


def _check_query_digest(query_path: Path, query_ids: list, dimension: int,
                        manifest: dict) -> None:
    """Recompute the query matrix's bound digest over every row; a mismatch refuses."""
    query_matrix = np.frombuffer(query_path.read_bytes(), dtype=embeddings.DTYPE)
    if embeddings.matrix_sha256(query_matrix.reshape(len(query_ids), dimension),
                                query_ids) != manifest["embedding_query_matrix_sha256"]:
        raise _Refusal("refused: query bound digest")


def do_compare_rankings(args: argparse.Namespace) -> int:
    """Rank the dev queries on the new store, compare the result with the pinned
    baseline run, and write one record.

    The baseline, the store and the labels hold withheld values: document ids, and
    holdout queries in the labels. The new rankings stay in memory, and only counts,
    names, hashes and the outcome are printed or recorded. A refusal after the claim
    records its outcome and names no id and no path. A completed run exits 0 whatever
    it finds.
    """
    check_run_id(args.run_id)
    pinned = embeddings.REPO_ROOT / BASELINE_RUN  # looked up now, so tests can patch both
    if Path(args.baseline).resolve() != pinned.resolve():
        raise SystemExit("compare-rankings refused: baseline path")
    claim = claim_step_record(args.run_id, "compare-rankings")
    reads: dict = {}
    record = {"outcome": None, "exception_type": None, "reads": reads,
              "checks_run": ["baseline_path"], "gate": None, "baseline": None,
              "matrices": None, "query_ids": None, "primary": None, "secondary": None,
              "document_vectors_missing": None, "network_attempts": None}
    try:
        import freeze_suites
        import label_overrides
        import score_retrieval  # installs its network guard for the rest of the process

        gate_path = embed_corpus.STAGE2_RECORD_DIR / args.run_id / "compare-manifest.json"
        reads["compare_manifest_record"] = repo_relative(gate_path)
        if not gate_path.is_file():
            raise _Refusal("refused: no compare-manifest record")
        try:
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise _Refusal("refused: compare-manifest not completed") from None
        if not isinstance(gate, dict) or gate.get("outcome") != "completed":
            raise _Refusal("refused: compare-manifest not completed")
        record["gate"] = {"outcome": "completed", "identical": gate.get("identical")}
        record["checks_run"].append("gate")

        # The pinned path is read and recorded: the given one resolves to the same file.
        reads["baseline_run"] = BASELINE_RUN
        baseline_bytes, baseline = _load_baseline(pinned)
        record["baseline"] = {"sha256": hashlib.sha256(baseline_bytes).hexdigest()}
        if REDACTED in _every_string(baseline):
            raise _Refusal("refused: baseline redacted")
        record["checks_run"].append("marker")

        new_path = Path(args.new)
        reads["new_manifest"] = repo_relative(new_path)
        new = _load_manifest(new_path)
        if any(key not in new for key in REQUIRED_KEYS) \
                or any(new.get(key) in (None, "") for key in QUERY_MATRIX_KEYS):
            raise _Refusal("refused: missing key")
        reads["new_doc_matrix"] = None
        chunks, _, doc_report = _check_matrix_side(new)
        record["checks_run"] += ["size", "bound_digest"]
        reads["new_query_matrix"] = None
        query_ids, dimension = list(new["query_ids"]), new["embedding_dimension"]
        query_path = embeddings.REPO_ROOT / new["query_matrix_path"]
        query_report = _check_query_size(query_path, query_ids, dimension)
        record["matrices"] = {"new_doc": doc_report, "new_query": query_report}
        record["checks_run"].append("query_size")
        if embeddings.chunk_plan_sha256(chunks) != new["chunking"]["chunk_plan_sha256"]:
            raise _Refusal("refused: plan digest")
        record["checks_run"].append("plan_digest")
        _check_query_digest(query_path, query_ids, dimension, new)
        record["checks_run"].append("query_bound_digest")
        store = embeddings.EmbeddingStore.read(new_path, root=embeddings.REPO_ROOT)
        record["checks_run"].append("store_read")

        dev_path = Path(args.dev)
        reads["dev_suite"] = repo_relative(dev_path)
        dev_ids = set(json.loads(dev_path.read_text(encoding="utf-8"))["query_ids"])
        dev = sorted(dev_ids)
        record["query_ids"] = {"baseline": _set_counts(dev, sorted(baseline["rankings"])),
                               "store": _set_counts(dev, sorted(store.query_ids or []))}
        if any(counts["missing"] for counts in record["query_ids"].values()):
            raise _Refusal("refused: query set")
        record["checks_run"].append("query_set")

        reads["relevance_labels"] = repo_relative(freeze_suites.LABELS_OUT)
        reads["label_overrides"] = repo_relative(label_overrides.OVERRIDES)
        try:
            labels = {pair: grade for pair, grade in label_overrides.load().items()
                      if pair[0] in dev_ids}
        except SystemExit:
            raise _Refusal("refused: labels") from None
        try:
            ranked = pool_candidates.score_corpus_dense(
                [{"query_id": q} for q in dev], store.doc_ids, store)
        except pool_candidates.MissingDocumentVectors as exc:
            record["document_vectors_missing"] = exc.count
            raise _Refusal("refused: document vectors") from None
        except SystemExit:
            raise _Refusal("refused: query vectors") from None
        new_ids = {q: [d for _, d in ranked[q][:RANKINGS_DEPTH]] for q in dev}
        old_ids = {q: [pair[0] for pair in baseline["rankings"][q][:RANKINGS_DEPTH]]
                   for q in dev}
        new_scores = score_retrieval.score(new_ids, labels, dev)
        old_scores = score_retrieval.score(old_ids, labels, dev)

        record["primary"] = {"queries": len(dev)}
        for k in RANKINGS_K:
            record["primary"][f"k{k}"] = sum(new_ids[q][:k] == old_ids[q][:k] for q in dev)
        record["secondary"] = {name: {f"k{k}": _rankings_cell(new_scores, old_scores, name, k)
                                      for k in RANKINGS_K}
                               for name in score_retrieval.THRESHOLDS}
        record["network_attempts"] = score_retrieval.NETWORK_ATTEMPTS
        record["outcome"] = "completed"
    except _Refusal as exc:
        record["outcome"] = str(exc)
        raise SystemExit(f"compare-rankings {exc}") from None
    except BaseException as exc:
        if record["outcome"] is None:
            record["outcome"], record["exception_type"] = "failed", type(exc).__name__
        raise
    finally:
        fill_step_record(claim, record)
    primary = record["primary"]
    print(f"compare-rankings: queries={primary['queries']} k5_identical={primary['k5']} "
          f"k10_identical={primary['k10']} manifest_identical={record['gate']['identical']} "
          f"network_attempts={record['network_attempts']}")
    return 0


def do_compare_queries(args: argparse.Namespace) -> int:
    """Compare the dev rows of the stored and new query matrices, and write one record.

    Both sides are checked whole, because the bound digest covers every row: the stored
    manifest's query ids and every stored row pass through memory, and only dev rows are
    compared. Nothing about a non-dev entry is counted, printed or recorded, so the stored
    side's size_bytes is dropped. The document side is not read. A refusal after the
    claim records its outcome and names no id and no path. A completed run exits 0
    whatever it finds.
    """
    claim = claim_step_record(args.run_id, "compare-queries")
    reads: dict = {}
    record = {"outcome": None, "exception_type": None, "reads": reads, "checks_run": [],
              "matrices": None, "query_ids": None, "bytewise_identical": None,
              "max_abs_diff": None, "cosine": None, "identical": None}
    try:
        stored_path, new_path = Path(args.stored), Path(args.new)
        reads["stored_manifest"] = repo_relative(stored_path)
        stored = _load_manifest(stored_path)
        reads["new_manifest"] = repo_relative(new_path)
        new = _load_manifest(new_path)
        sides = (("stored", stored), ("new", new))
        if any(key not in stored or key not in new for key in QUERY_REQUIRED_KEYS):
            raise _Refusal("refused: missing key")
        record["checks_run"].append("required_keys")
        if any(manifest["embedding_dimension"] != QUERY_DIMENSION for _, manifest in sides):
            raise _Refusal("refused: embedding dimension")
        record["checks_run"].append("dimension")
        if any(len(set(manifest["query_ids"])) != len(manifest["query_ids"])
               for _, manifest in sides):
            raise _Refusal("refused: duplicate id")
        record["checks_run"].append("duplicate_ids")

        # Matrix reads are named by label with a null path, as for the document matrices.
        matrices: dict = {}
        record["matrices"] = {}
        for side, manifest in sides:
            reads[f"{side}_query_matrix"] = None
            query_ids = list(manifest["query_ids"])
            path = embeddings.REPO_ROOT / manifest["query_matrix_path"]
            report = _check_query_size(path, query_ids, QUERY_DIMENSION)
            if side == "stored":  # the non-dev row count could be derived from the size
                report = {key: value for key, value in report.items() if key != "size_bytes"}
            record["matrices"][f"{side}_query"] = report
            record["checks_run"].append(f"{side}_query_size")
            _check_query_digest(path, query_ids, QUERY_DIMENSION, manifest)
            record["checks_run"].append(f"{side}_query_bound_digest")
            matrices[side] = np.frombuffer(path.read_bytes(), dtype=embeddings.DTYPE).reshape(
                len(query_ids), QUERY_DIMENSION)

        dev_path = Path(args.dev)
        reads["dev_suite"] = repo_relative(dev_path)
        dev_ids = set(json.loads(dev_path.read_text(encoding="utf-8"))["query_ids"])
        rows = {side: {q: i for i, q in enumerate(manifest["query_ids"]) if q in dev_ids}
                for side, manifest in sides}
        matched = sorted(set(rows["stored"]) & set(rows["new"]))
        record["query_ids"] = {"dev": len(dev_ids), "matched": len(matched),
                               "missing_stored": len(dev_ids - set(rows["stored"])),
                               "missing_new": len(dev_ids - set(rows["new"]))}
        old = matrices["stored"][[rows["stored"][q] for q in matched]]
        fresh = matrices["new"][[rows["new"][q] for q in matched]]
        record["cosine"] = _cosine(old, fresh)
        if matched:
            record["bytewise_identical"] = old.tobytes() == fresh.tobytes()
            record["max_abs_diff"] = float(np.abs(old.astype(np.float64)
                                                  - fresh.astype(np.float64)).max())
        counts = record["query_ids"]
        record["identical"] = (counts["missing_stored"] == 0 and counts["missing_new"] == 0
                               and record["bytewise_identical"] is True)
        record["outcome"] = "completed"
    except _Refusal as exc:
        record["outcome"] = str(exc)
        raise SystemExit(f"compare-queries {exc}") from None
    except BaseException as exc:
        if record["outcome"] is None:
            record["outcome"], record["exception_type"] = "failed", type(exc).__name__
        raise
    finally:
        fill_step_record(claim, record)
    print(f"compare-queries: dev={counts['dev']} matched={counts['matched']} "
          f"bytewise_identical={record['bytewise_identical']} identical={record['identical']} "
          f"cosine_rows={record['cosine']['rows']} max_abs_diff={record['max_abs_diff']}")
    return 0


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    dev = sub.add_parser("dev-queries", help="write the dev rows of the query file")
    for option in ("--run-id", "--queries", "--dev", "--out"):
        dev.add_argument(option, required=True)
    dev.set_defaults(func=do_dev_queries)
    compare = sub.add_parser("compare-manifest",
                             help="compare the new embedding manifest with the stored one")
    for option in ("--run-id", "--stored", "--new", "--dev"):
        compare.add_argument(option, required=True)
    compare.set_defaults(func=do_compare_manifest)
    rankings = sub.add_parser("compare-rankings",
                              help="compare the new dev rankings with the baseline run")
    for option in ("--run-id", "--baseline", "--new", "--dev"):
        rankings.add_argument(option, required=True)
    rankings.set_defaults(func=do_compare_rankings)
    queries = sub.add_parser("compare-queries",
                             help="compare the dev rows of the stored and new query matrices")
    for option in ("--run-id", "--stored", "--new", "--dev"):
        queries.add_argument(option, required=True)
    queries.set_defaults(func=do_compare_queries)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
