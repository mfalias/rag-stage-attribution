#!/usr/bin/env python3
"""Turn the phase-1 labelling sheet into the JSONL `--exclude` expects.

`pool_candidates.py --exclude` reads JSONL keyed on `query_id` and `doc_id`;
the phase-1 labels live in `labels/labelling-sheet-bm25.csv`. Phase 2 pools
"newly-surfaced documents only" (`docs/labelling-protocol.md` §4), so this
conversion is what stops a pair being judged twice.

    labels_to_exclude.py write    emit the JSONL
    labels_to_exclude.py verify   re-derive it and compare to the committed file

Two properties, both of which the `verify` subcommand exists to hold:

**Deterministic.** Rows are sorted by `(query_id, doc_id)` before writing, so
the output is a function of the sheet's content and not of its row order. A
file that changes when nothing changed cannot be re-derived.

**Complete, and only over judged rows.** A row with an empty `label` was never
judged, so excluding it would silently drop a pair phase 2 should still be able
to surface. The count of skipped rows is reported rather than assumed to be
zero.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SHEET = REPO_ROOT / "labels" / "labelling-sheet-bm25.csv"
OUT = REPO_ROOT / "labels" / "phase1-labelled-pairs.jsonl"


def derive(sheet: Path) -> tuple[list[dict], int]:
    if not sheet.exists():
        sys.exit(f"labelling sheet not found: {sheet}")
    with sheet.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for field in ("query_id", "doc_id", "label"):
        if rows and field not in rows[0]:
            sys.exit(f"{sheet}: missing column '{field}'")

    pairs: set[tuple[str, str]] = set()
    unjudged = 0
    for row in rows:
        if not str(row["label"]).strip():
            unjudged += 1
            continue
        pairs.add((str(row["query_id"]).strip(), str(row["doc_id"]).strip()))
    records = [{"query_id": q, "doc_id": d} for q, d in sorted(pairs)]
    return records, unjudged


def render(records: list[dict]) -> str:
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)


def digest(records: list[dict]) -> str:
    return hashlib.sha256(render(records).encode()).hexdigest()


def do_write(args: argparse.Namespace) -> int:
    records, unjudged = derive(Path(args.sheet))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(records))
    print(f"Wrote {len(records)} labelled pairs to {out}")
    print(f"  sha256 {digest(records)}")
    if unjudged:
        print(f"  {unjudged} unjudged row(s) skipped -- they stay eligible for phase 2")
    return 0


def do_verify(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if not out.exists():
        print(f"FAILED -- {out} does not exist; run `write` first", file=sys.stderr)
        return 1
    records, _ = derive(Path(args.sheet))
    if out.read_text() != render(records):
        print(
            f"FAILED -- {out} does not match what the sheet re-derives.\n"
            f"  committed sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}\n"
            f"  re-derived       {digest(records)}",
            file=sys.stderr,
        )
        return 1
    print(f"{out} re-derived and matching: {len(records)} pairs, sha256 {digest(records)}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name, fn in (("write", do_write), ("verify", do_verify)):
        cmd = sub.add_parser(name)
        cmd.add_argument("--sheet", default=str(SHEET))
        cmd.add_argument("--out", default=str(OUT))
        cmd.set_defaults(func=fn)
    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
