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

STUB for task 8 round 1: main raises NotImplementedError until round 2.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import endpoint_log as el  # noqa: E402,F401  (el.check_record, from round 2)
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check and return the exit code. STUB for task 8 round 1."""
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
