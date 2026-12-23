#!/usr/bin/env python3
"""The two hand-judging sheets for Now #3's answers: `docs/attribution-spec.md` §4.2.

Three subcommands:

    build-pass1 --run RUN_ID --seed-file PATH --out PATH   the blind correctness sheet
    check-pass1 PATH                                       a filled pass-1 sheet is valid
    build-pass2 --run RUN_ID --seed-file PATH --pass1 PATH --out PATH   the grounding sheet

**The format was confirmed by MF on 2026-09-24, as proposed.** It follows the labelling
sheets' conventions (`docs/labelling-protocol.md` §5): one CSV per pass, a fixed column
set, CRLF line endings as `csv` writes them, blank cells for the judge to fill, and rows
shuffled under a seed fixed before the sheet is generated. The sheets live under
`judging/<pass>/`. `query_id` is shown, since §4.2 does not withhold it. Pass 2 is not
re-shuffled, so its rows keep their pass-1 order and `row_id`s. Composite passages the
2026-09-24 ruling excludes from `retrieval_miss` scoring (q033, q035) still appear as
reference here, because that exclusion does not reach judging.

Pass 1 (correctness, blind). Each row is one (query, configuration) answer. It shows the
query, the answer, and the query's grade-2 answering passages and write-ups as reference.
It **withholds** the system, k, the context shown and whether an answering passage was in
it (§4.2). Rows are shuffled across the whole pass, so a query's four answers do not sit
together. `row_id` is an opaque sequence number in shuffled order; which configuration a
row came from is re-derived from the seed and the generation runs, never stored beside
the sheet. The judge fills `judgement` with one of JUDGEMENTS (§4.1), a reason when it is
`cannot_judge`, and optional notes.

Pass 2 (grounding), built only from a committed and fully judged pass-1 sheet. It carries
the pass-1 rows judged `correct`, in the same order and under the same `row_id`s, now with
the context the generator was shown. The judge fills `grounded` with one of GROUNDED.

Building a sheet makes no model call and no network call. The CLI installs
`score_retrieval.py`'s network guard first, as the other $0.00 processes do.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent

PASS1_COLUMNS = ["row_id", "query_id", "query", "answer", "reference",
                 "judgement", "cannot_judge_reason", "notes"]
PASS2_COLUMNS = ["row_id", "query_id", "query", "answer", "context", "grounded", "notes"]
JUDGEMENTS = ("correct", "incorrect", "abstained", "cannot_judge")   # §4.1
GROUNDED = ("supported", "not_supported")                              # §4.2 pass 2
NO_REFERENCE = "(no grade-2 document for this query)"
SEGMENT_JOIN = " [...] "


def reference_text(query_id: str, passages: dict, write_ups: dict) -> str:
    """The query's grade-2 answering passages, one block per document, in doc-id order.

    A composite passage (§5.1) shows its segments joined by SEGMENT_JOIN, so the judge sees
    that they are not contiguous. A write-up, where one exists, follows its passage.
    """
    blocks = []
    for (qid, doc_id), p in sorted(passages.items()):
        if qid != query_id:
            continue
        block = f"[{doc_id}] " + SEGMENT_JOIN.join(p["segments"])
        if write_ups.get((qid, doc_id)):
            block += f"\n[{doc_id}] write-up: {write_ups[(qid, doc_id)]}"
        blocks.append(block)
    return "\n\n".join(blocks) if blocks else NO_REFERENCE


def base_order(answers: list[dict]) -> list[dict]:
    """The pre-shuffle order: sorted by query, system, k. Independent of input order."""
    return sorted(answers, key=lambda a: (a["query_id"], a["system"], a["k"]))


def shuffled(answers: list[dict], seed: int) -> list[dict]:
    rows = base_order(answers)
    random.Random(seed).shuffle(rows)
    return rows


def row_key(answers: list[dict], seed: int) -> dict[str, tuple[str, str, int]]:
    """row_id -> (query_id, system, k): re-derived, never written beside the sheet."""
    return {f"r{i:03d}": (a["query_id"], a["system"], a["k"])
            for i, a in enumerate(shuffled(answers, seed), start=1)}


def build_pass1(answers: list[dict], queries: dict[str, str], passages: dict,
                write_ups: dict, seed: int) -> list[dict]:
    rows = []
    for i, a in enumerate(shuffled(answers, seed), start=1):
        rows.append({
            "row_id": f"r{i:03d}",
            "query_id": a["query_id"],
            "query": queries[a["query_id"]],
            "answer": a["answer"],
            "reference": reference_text(a["query_id"], passages, write_ups),
            "judgement": "", "cannot_judge_reason": "", "notes": "",
        })
    return rows


def check_pass1(rows: list[dict]) -> list[str]:
    """Problems with a filled pass-1 sheet; empty means it is complete and valid."""
    problems = []
    ids = [r["row_id"] for r in rows]
    if len(ids) != len(set(ids)):
        problems.append("duplicate row_id")
    for r in rows:
        j = r["judgement"].strip()
        if j not in JUDGEMENTS:
            problems.append(f"{r['row_id']}: judgement {j!r} is not one of {', '.join(JUDGEMENTS)}")
        elif j == "cannot_judge" and not r["cannot_judge_reason"].strip():
            problems.append(f"{r['row_id']}: cannot_judge needs a reason (§4.1)")
    return problems


def build_pass2(pass1_rows: list[dict], contexts: dict[str, str]) -> list[dict]:
    """The rows judged correct, same order and row_ids, with the context that was shown."""
    problems = check_pass1(pass1_rows)
    if problems:
        raise SystemExit("pass 1 is not fully and validly judged: " + "; ".join(problems[:5]))
    return [{"row_id": r["row_id"], "query_id": r["query_id"], "query": r["query"],
             "answer": r["answer"], "context": contexts[r["row_id"]], "grounded": "", "notes": ""}
            for r in pass1_rows if r["judgement"].strip() == "correct"]


def write_sheet(path: Path, columns: list[str], rows: list[dict]) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists; a judging sheet is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def read_sheet(path: Path, columns: list[str]) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != columns:
            raise SystemExit(f"{path}: columns {reader.fieldnames} are not {columns}")
        return list(reader)


def is_committed(path: Path, repo: Path = ROOT) -> bool:
    """Tracked, and identical to HEAD: the precondition for building on a file."""
    rel = str(Path(path).resolve().relative_to(Path(repo).resolve()))
    tracked = subprocess.run(["git", "-C", str(repo), "ls-files", "--error-unmatch", rel],
                             capture_output=True).returncode == 0
    clean = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", rel],
                           capture_output=True).returncode == 0
    return tracked and clean


def check_runs(run_ids: list[str], seed_record: dict, repo: Path = ROOT) -> None:
    """Refuse any --run that is not a committed generation record the seed file lists.

    Runs before load_record opens anything: membership is a string test against the seed's
    own `runs` list, and is_committed asks git, whose diff may read the file but prints none of it.
    """
    listed = {r["run_id"]: r["path"] for r in seed_record.get("runs", [])}
    for run_id in run_ids:
        if run_id not in listed:
            raise SystemExit(f"--run {run_id} is not a generation run listed in the seed file; "
                             f"refused before it is opened")
        expected = f"runs/{run_id}/run.json"
        if listed[run_id] != expected:
            raise SystemExit(f"--run {run_id}: the seed file lists {listed[run_id]}, not "
                             f"{expected}; refused before it is opened")
        if not is_committed(repo / expected, repo):
            raise SystemExit(f"--run {run_id}: {expected} is not committed and unchanged; "
                             f"refused before it is opened")


# --- CLI ------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    import score_retrieval as guard  # network guard before any work, as the $0.00 processes do

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p1 = sub.add_parser("build-pass1")
    p1.add_argument("--run", action="append", required=True, help="a generation run id; repeat per configuration")
    p1.add_argument("--seed-file", type=Path, required=True)
    p1.add_argument("--out", type=Path, required=True)
    chk = sub.add_parser("check-pass1")
    chk.add_argument("path", type=Path)
    p2 = sub.add_parser("build-pass2")
    p2.add_argument("--run", action="append", required=True)
    p2.add_argument("--seed-file", type=Path, required=True)
    p2.add_argument("--pass1", type=Path, required=True)
    p2.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "check-pass1":
        problems = check_pass1(read_sheet(args.path, PASS1_COLUMNS))
        print("\n".join(problems) if problems else "pass 1 complete and valid")
        return 1 if problems else 0

    if not is_committed(args.seed_file):
        raise SystemExit(f"{args.seed_file} is not committed; the seed is fixed in its own "
                         f"commit before the sheet is generated (§4.2)")
    seed_record = json.loads(args.seed_file.read_text(encoding="utf-8"))
    seed = seed_record["seed"]
    check_runs(args.run, seed_record)
    answers = []
    for run_id in args.run:
        answers.extend(guard.load_record(run_id)["answers"])

    if args.command == "build-pass1":
        import answering_passages
        import pool_candidates as pc

        queries = {q["query_id"]: q["query"] for q in pc.load_queries(pc.QUERIES_PATH)}
        write_ups = {}
        for sheet in ("labelling-sheet-bm25.csv", "labelling-sheet-dense.csv"):
            with (ROOT / "labels" / sheet).open(newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    if r.get("write_up", "").strip():
                        write_ups[(r["query_id"], r["doc_id"])] = r["write_up"].strip()
        rows = build_pass1(answers, queries, answering_passages.load(), write_ups, seed)
        write_sheet(args.out, PASS1_COLUMNS, rows)
    else:
        if not is_committed(args.pass1):
            raise SystemExit(f"{args.pass1} is not committed; pass 2 is built only after "
                             f"pass 1 is committed (§4.2)")
        key = row_key(answers, seed)
        by_config = {(a["query_id"], a["system"], a["k"]): a for a in answers}
        contexts = {rid: by_config[cfg]["context"] for rid, cfg in key.items()}
        rows = build_pass2(read_sheet(args.pass1, PASS1_COLUMNS), contexts)
        write_sheet(args.out, PASS2_COLUMNS, rows)
    print(f"wrote {args.out}: {len(rows)} rows; network attempts {guard.NETWORK_ATTEMPTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
