#!/usr/bin/env python3
"""Stage 2 rebuild: step records, the matrix check, and the comparison subcommands.

    stage2_rebuild.py dev-queries        not built yet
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


def _not_built(args: argparse.Namespace) -> int:
    raise SystemExit(
        f"{args.command} is not built yet. Its tests and its logic land in their own commits "
        "before it runs."
    )


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("dev-queries", "compare-manifest", "compare-rankings"):
        sub.add_parser(name).set_defaults(func=_not_built)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
