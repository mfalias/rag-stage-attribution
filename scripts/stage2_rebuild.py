#!/usr/bin/env python3
"""Stage 2 rebuild: step records, the matrix check, and the comparison subcommands.

    stage2_rebuild.py dev-queries        the dev rows of the query file, and a record
    stage2_rebuild.py compare-manifest   not built yet
    stage2_rebuild.py compare-rankings   not built yet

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
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

sys.path.insert(0, str(Path(__file__).resolve().parent))

import embed_corpus  # noqa: E402
import embeddings  # noqa: E402
import pool_candidates  # noqa: E402
from attribute import check_run_id  # noqa: E402

STEPS = ("embed", "dev-queries", "compare-manifest", "compare-rankings")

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


def _not_built(args: argparse.Namespace) -> int:
    raise SystemExit(
        f"{args.command} is not built yet. Its tests and its logic land in their own commits "
        "before it runs."
    )


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    dev = sub.add_parser("dev-queries", help="write the dev rows of the query file")
    for option in ("--run-id", "--queries", "--dev", "--out"):
        dev.add_argument(option, required=True)
    dev.set_defaults(func=do_dev_queries)
    for name in ("compare-manifest", "compare-rankings"):
        sub.add_parser(name).set_defaults(func=_not_built)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
