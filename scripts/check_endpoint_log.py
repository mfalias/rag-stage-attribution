#!/usr/bin/env python3
"""Check the request-log sample before it is committed: `docs/endpoint-spec.md` §8.9.

    check_endpoint_log.py --log PATH --dev-suite PATH

Reads both files in-process and prints counts only: never a query id, a path or a value
from the log. The first line is "records N", then one line per check with its passed and
failed counts, then "result pass" or "result fail". The checks:

- every record passes endpoint_log.check_record against the dev suite's query_ids;
- no line holds an absolute-path prefix (ABSOLUTE_PATH_PREFIXES) or a key marker
  (KEY_MARKERS);
- the file holds exactly the four requests of §8.9, in any order (EXPECTED), with seq 1 to 4;
- the two /rank 200 records are one BM25 and one dense, with the same query_id and the same
  text_sha256, neither of them null.

Exit 0 on a pass, 1 on a failed check, 2 when the log or the dev suite cannot be read or
the log is not JSON lines. This program is run by MF on the sample; Claude Code never opens
the sample.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import endpoint_log as el  # noqa: E402
import endpoint_ranking as er  # noqa: E402

# (route, status, outcome) of the four requests of §8.9, compared as a multiset.
EXPECTED = (
    ("/rank", 200, "ok"),
    ("/rank", 200, "ok"),
    ("/rank", 400, er.LABEL_UNKNOWN_QUERY),
    ("/versions", 200, "ok"),
)
ABSOLUTE_PATH_PREFIXES = ("/Users/", "/home/", "/private/", "/tmp/", "/var/", "/app/",
                          "/logs/", "/root/", "/etc/", "/opt/", "/mnt/", "/Volumes/", ":\\")
KEY_MARKERS = ("sk-ant-", "sk-", "pa-", "ANTHROPIC_", "VOYAGE_")

LABEL_LOG_UNREADABLE = "abort: the log could not be read"
LABEL_SUITE_UNREADABLE = "abort: the dev suite could not be read"


def _read_suite(path: Path) -> list[str] | None:
    try:
        suite = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    ids = suite.get("query_ids") if isinstance(suite, dict) else None
    if not isinstance(ids, list) or not all(isinstance(q, str) for q in ids):
        return None
    return ids


def _read_log(path: Path) -> tuple[list[str], list[dict]] | None:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]
    except (OSError, ValueError):
        return None
    if not all(isinstance(r, dict) for r in records):
        return None
    return lines, records


def _markers_clean(line: str) -> bool:
    return not any(marker in line for marker in ABSOLUTE_PATH_PREFIXES + KEY_MARKERS)


def _requests_ok(records: list[dict]) -> bool:
    keys = [(r.get("route"), r.get("status"), r.get("outcome")) for r in records]
    if not all(isinstance(route, str) and type(status) is int and isinstance(outcome, str)
               for route, status, outcome in keys):
        return False
    seqs = [r.get("seq") for r in records]
    if not all(type(s) is int for s in seqs):
        return False
    return Counter(keys) == Counter(EXPECTED) and sorted(seqs) == [1, 2, 3, 4]


def _pair_ok(records: list[dict]) -> bool:
    served = [r for r in records if r.get("route") == "/rank" and r.get("status") == 200]
    if len(served) != 2:
        return False
    a, b = served
    systems = [a.get("system"), b.get("system")]
    if not all(isinstance(s, str) for s in systems) or sorted(systems) != ["bm25", "dense"]:
        return False
    return (a.get("query_id") is not None and a.get("query_id") == b.get("query_id")
            and a.get("text_sha256") is not None and a.get("text_sha256") == b.get("text_sha256"))


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check and return the exit code."""
    parser = argparse.ArgumentParser(prog="check_endpoint_log")
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--dev-suite", required=True, type=Path)
    args = parser.parse_args(sys.argv[1:] if argv is None else list(argv))
    dev_ids = _read_suite(args.dev_suite)
    if dev_ids is None:
        print(LABEL_SUITE_UNREADABLE)
        return 2
    read = _read_log(args.log)
    if read is None:
        print(LABEL_LOG_UNREADABLE)
        return 2
    lines, records = read
    print(f"records {len(records)}")
    checks = {
        "records": [el.check_record(r, dev_ids) for r in records],
        "markers": [_markers_clean(line) for line in lines],
        "requests": [_requests_ok(records)],
        "pair": [_pair_ok(records)],
    }
    for name, results in checks.items():
        passed = sum(1 for ok in results if ok)
        print(f"check {name}: passed {passed}, failed {len(results) - passed}")
    ok = all(all(results) for results in checks.values())
    print("result pass" if ok else "result fail")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
