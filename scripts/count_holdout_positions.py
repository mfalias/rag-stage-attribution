#!/usr/bin/env python3
"""Count the top-k positions of the kept Now #2 dev rankings that hold a holdout-only document.

Design: decisions/portfolio.md in the vault, the 2026-10-28 entry on the holdout-position
count program (amended 2026-10-29), which is read (1) of the 2026-10-28 entry on in-process
reads for the window-store work, with the field definitions and rulings of 2026-11-03.

A document labelled for some query outside the dev suite and for none inside it is
holdout-only (do_run's rule in score_retrieval.py). For each system in RANKING_RUNS and each
k in sorted(K_VALUES) the record holds counts only, with no query id and no document id. The
program makes no model call; score_retrieval's network guard is installed on import.

    count_holdout_positions.py --run-id YYYY-MM-DD-holdout-positions[-N]

The record is docs/windows/<run-id>/count.json. An invalid run id, a reachable provider key
or an existing record refuses with no record. Any later failure writes a two-key failure
record (the exception type and a fixed reason, never the message), so every attempt past
those three checks burns its run id. Output is counts and fixed strings only.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_retrieval  # noqa: E402  (first of the repo modules: installs the network guard)
import freeze_suites  # noqa: E402
import label_overrides  # noqa: E402
import passage_windows  # noqa: E402

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

# Data paths derive from ROOT at call time; the tests patch it. CODE_ROOT is for git only
# and is never patched (desktop 29).
ROOT = Path(__file__).resolve().parent.parent
CODE_ROOT = Path(__file__).resolve().parent.parent

RUN_ID_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}-holdout-positions(-[0-9]+)?")
PLACEHOLDER = "[redacted: holdout-only]"
TOP_KEYS = ("run_id", "spec", "created_utc", "code_commit", "code_dirty", "system", "params",
            "suite", "labels", "k_values", "cost", "rankings", "metrics")
COUNT_FIELDS = ("dev_queries", "topk_positions", "positions_holdout_only", "queries_with_any",
                "queries_shorter_than_k")

REASON_LOAD = "an input failed to load"
REASON_EXCEPTION = "an unexpected exception"
REASON_INTERRUPTED = "interrupted"


class _PostLoadRefusal(SystemExit):
    """A refusal after the inputs load: a fixed reason and a count, no id and no path."""

    def __init__(self, reason: str, count: int):
        super().__init__(f"refused: {reason}: {count}")
        self.reason = reason


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(CODE_ROOT), *args], capture_output=True, text=True,
                          check=True).stdout


def _relative(path) -> str | None:
    """Root-relative when the path lies inside ROOT, else None: no absolute path."""
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return None


def _run_file(run_id: str) -> Path:
    return score_retrieval.RUNS / run_id / "run.json"


def _check(records: dict, dev_ids: list, content_hash: str) -> None:
    """Item 6 of the D entry, after the inputs load. Each refusal carries a count only."""
    inside = set(dev_ids)
    for system, record in records.items():
        missing = [key for key in TOP_KEYS if key not in record]
        if missing:
            raise _PostLoadRefusal("a ranking record lacks a required top-level key", len(missing))
        if record["suite"].get("name") != "dev":
            raise _PostLoadRefusal("a ranking record's suite name is not dev", 1)
        if record["system"] != system:
            raise _PostLoadRefusal("a ranking record's system does not match its ranking run", 1)
        if record["suite"].get("content_hash") != content_hash:
            raise _PostLoadRefusal("a ranking record's suite content hash differs from the dev suite", 1)
        rankings = record["rankings"]
        outside = [q for q in rankings if q not in inside]
        if outside:
            raise _PostLoadRefusal("a ranking record ranks a query outside the dev suite", len(outside))
        absent = [q for q in dev_ids if q not in rankings]
        if absent:
            raise _PostLoadRefusal("a ranking record lacks a dev query", len(absent))
        malformed = sum(1 for ranking in rankings.values() for entry in ranking
                        if not (isinstance(entry, list) and len(entry) == 2))
        if malformed:
            raise _PostLoadRefusal("a ranking entry is not a two-item list", malformed)
        redacted = sum(1 for ranking in rankings.values() for entry in ranking
                       if entry[0] == PLACEHOLDER)
        if redacted:
            raise _PostLoadRefusal("a ranking record holds the redaction placeholder", redacted)


def _counts(rankings: dict, dev_ids: list, holdout_only: set, k: int) -> dict:
    """The field definitions ruled 2026-11-03 (desktop 24)."""
    topk = holdout_positions = with_any = shorter = 0
    for q in dev_ids:
        docs = [entry[0] for entry in rankings[q]]
        head = docs[:k]
        hits = sum(1 for d in head if d in holdout_only)
        topk += len(head)
        holdout_positions += hits
        with_any += 1 if hits else 0
        shorter += 1 if len(docs) < k else 0
    return {"dev_queries": len(dev_ids), "topk_positions": topk,
            "positions_holdout_only": holdout_positions, "queries_with_any": with_any,
            "queries_shorter_than_k": shorter}


def _reads() -> dict:
    """Every file the run reads, by label, root-relative. The record's own write is not a read."""
    reads: dict = {}
    if (ROOT / ".env").exists():
        reads["env_file"] = _relative(ROOT / ".env")
    reads["suite_file"] = _relative(freeze_suites.DEV_OUT)
    reads["relevance_labels"] = _relative(freeze_suites.LABELS_OUT)
    reads["label_overrides"] = _relative(label_overrides.OVERRIDES)
    reads["ranking_runs"] = {system: _relative(_run_file(run_id))
                             for system, run_id in passage_windows.RANKING_RUNS.items()}
    return reads


def _build() -> dict:
    doc = score_retrieval.suite(False)
    dev_ids = list(doc["query_ids"])
    labels = label_overrides.load()
    provenance = score_retrieval.label_provenance()
    runs = passage_windows.RANKING_RUNS
    records = {system: score_retrieval.load_record(run_id) for system, run_id in runs.items()}
    _check(records, dev_ids, doc["content_hash"])

    inside = set(dev_ids)
    holdout_only = ({d for q, d in labels if q not in inside}
                    - {d for q, d in labels if q in inside})
    ks = sorted(score_retrieval.K_VALUES)
    counts = {system: {str(k): _counts(records[system]["rankings"], dev_ids, holdout_only, k)
                       for k in ks}
              for system in runs}
    ranking_runs = {system: {"run_id": run_id,
                             "sha256": hashlib.sha256(_run_file(run_id).read_bytes()).hexdigest()}
                    for system, run_id in runs.items()}
    return {
        "counts": counts,
        "k_values": ks,
        "ranking_runs": ranking_runs,
        "suite_content_hash": doc["content_hash"],
        "labels": provenance,
        "reads": _reads(),
        "cost": {"model_calls": 0, "network_attempts": score_retrieval.NETWORK_ATTEMPTS,
                 "spend_usd": 0.0},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": _git("rev-parse", "HEAD").strip(),
        "code_dirty": bool(_git("status", "--porcelain", "--", "scripts").strip()),
    }


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _report(record: dict) -> None:
    for system, by_k in record["counts"].items():
        for k, counts in by_k.items():
            print(f"{system} k={k}: " + ", ".join(f"{f} {counts[f]}" for f in COUNT_FIELDS))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="count_holdout_positions.py",
                                     description="Count holdout-only documents in the kept dev rankings.")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    run_id = args.run_id

    # The three refusals that write no record, in this order (D entry, items 4 and 5).
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise SystemExit("refused: the run id does not match the required pattern")
    keys = score_retrieval.reachable_keys(root=ROOT)
    if keys:
        raise SystemExit(f"refused: {len(keys)} provider key(s) reachable")
    record_path = ROOT / "docs" / "windows" / run_id / "count.json"
    if record_path.exists():
        raise SystemExit("refused: a record for this run id already exists")

    record_path.parent.mkdir(parents=True, exist_ok=True)
    record = failure = None
    try:
        record = _build()
    except _PostLoadRefusal as exc:
        failure = {"error_type": "SystemExit", "reason": exc.reason}
        raise SystemExit(exc.code) from None
    except SystemExit:
        failure = {"error_type": "SystemExit", "reason": REASON_LOAD}
        raise SystemExit(f"refused: {REASON_LOAD}") from None
    except Exception as exc:
        failure = {"error_type": type(exc).__name__, "reason": REASON_EXCEPTION}
        raise SystemExit(f"refused: {REASON_EXCEPTION}") from None
    except BaseException as exc:
        failure = {"error_type": type(exc).__name__, "reason": REASON_INTERRUPTED}
        raise
    finally:
        _write(record_path, record if record is not None else failure)
    _report(record)
    return 0


if __name__ == "__main__":
    sys.exit(main())
