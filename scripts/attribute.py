#!/usr/bin/env python3
"""The one-stage rule: `docs/attribution-spec.md` §5, with MF's rulings of 2026-09-25.

One subcommand:

    run --gen RUN_ID [--gen RUN_ID ...] --selections PATH --seed-file PATH --pass1 PATH

Every failed (query, configuration) answer is assigned exactly one stage, or listed in the
residual class. Reported as a two-way split with counts per configuration plus the
residual count, never as a single end-to-end score.

For each answer, in order (§5):

  1. **not attributed** if pass 1 judged it `correct`. It is not a failure. A correct answer
     to a query with no usable answering passage is marked not checkable (§4.2).
  2. **residual** if pass 1 judged it `cannot_judge`, or the query has no grade-2 row with
     a usable passage.
  3. **generation_failure** if any usable answering passage is present, **retrieval_miss**
     otherwise, for answers judged `incorrect` or `abstained` (both failures under §4.1;
     abstentions are flagged).

**Present**, under MF's rulings of 2026-09-25 (the vault's `decisions/portfolio.md`):

  - the match is searched in the **window texts only**, never in the stored context's
    template text or the query (ruling 1);
  - a passage is present only in **its own answering document's selected window**, every
    segment by exact match. The same text in another document's window does not count,
    so a retriever that surfaces shared boilerplate instead of the answering document is
    not credited with finding it (ruling 2).

**The retrieval_miss sub-reason** is diagnostic and creates no third stage. It is
`retrieved_window_missed` if any answering document was among the shown documents, and
`not_in_top_k` if none was. With several answering documents and mixed outcomes,
`retrieved_window_missed` wins (ruling 3).

Rows in `passage_windows.UNSCOREABLE` (q033 / 2024-00476, q035 / 2024-02805, ruled
2026-09-24) never count toward presence; their queries are attributed on their other rows.

**Truncated answers**, under MF's rulings of 2026-09-30: an answer is truncated if its
generation record's `stop_reason` is `max_tokens`, and only then. It is attributed like any
other answer. The record carries `counts` over every answer, unchanged, plus
`counts_without_truncated` and `truncated_by_configuration`; `docs/unattributed/<run-id>.md` marks a
truncated residual case in its Reason cell. An answer with no `stop_reason` refuses the run.
A configuration whose answers are all truncated stays in `counts_without_truncated`, at zero
with `answers` 0.

The residual class is written case by case to `docs/unattributed/<run-id>.md` by this tool, and
committed with each run (ruling 5). The file names the run it came from.

**Inputs are checked, not trusted.** Each generation run's `selections_sha256` must match
the selections record given. The windows are rebuilt from that record and the corpus, and
`generate.build_context` over them must reproduce each answer's stored context byte for
byte, so the windows matched against are exactly the ones the generator was shown. The
pass-1 sheet must be committed and pass `judging_sheets.check_pass1`, and each row is
joined to its configuration through `judging_sheets.row_key` under the committed seed,
with its query and answer checked against the run's. Dev only: any answer to a query
outside `suites/dev.json` refuses the run until a holdout-log entry names the pass (§8).

Attribution makes no model call and no network call (§7.1): `score_retrieval.py`'s network
guard is installed first, the run refuses while a provider key is reachable, and it refuses
while this file is uncommitted or modified, so the logic is committed before it runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
UNATTRIBUTED_DIR = ROOT / "docs" / "unattributed"

FAILED = ("incorrect", "abstained")
STAGES = ("generation_failure", "retrieval_miss")
SUB_REASONS = ("retrieved_window_missed", "not_in_top_k")


# --- the rule (§5), pure ------------------------------------------------------------------


def present_in_own_window(segments: list[str], window: str | None) -> bool:
    """Every segment of the passage, by exact match, inside its own document's window."""
    return window is not None and all(s in window for s in segments)


def attribute_one(judgement: str, windows: dict[str, str], passages: dict[str, list[str]],
                  excluded: set[str] = frozenset()) -> dict:
    """One answer's outcome.

    `windows` maps each shown document id to the window text the generator saw for it.
    `passages` maps each of the query's answering document ids to its passage segments.
    `excluded` names answering documents whose rows are ruled unscoreable.
    """
    usable = {d: segs for d, segs in passages.items() if d not in excluded}
    if judgement == "correct":
        return {"outcome": "not_attributed", "checkable": bool(usable)}
    if judgement == "cannot_judge":
        return {"outcome": "residual", "reason": "judged cannot_judge"}
    if judgement not in FAILED:
        raise ValueError(f"judgement {judgement!r} is not one of correct, incorrect, "
                         f"abstained, cannot_judge")
    abstained = judgement == "abstained"
    if not usable:
        return {"outcome": "residual", "reason": "no grade-2 row with a usable passage",
                "abstained": abstained}
    found = sorted(d for d, segs in usable.items() if present_in_own_window(segs, windows.get(d)))
    if found:
        return {"outcome": "generation_failure", "present_in": found, "abstained": abstained}
    retrieved = sorted(d for d in usable if d in windows)
    return {"outcome": "retrieval_miss",
            "sub_reason": "retrieved_window_missed" if retrieved else "not_in_top_k",
            "retrieved_answering_docs": retrieved, "abstained": abstained}


def zero_counts() -> dict:
    return {"answers": 0, "correct": 0, "correct_not_checkable": 0,
            "generation_failure": 0, "retrieval_miss": 0,
            "retrieval_miss_by_sub_reason": {s: 0 for s in SUB_REASONS},
            "residual": 0, "abstained_attributed": 0}


def tally(results: list[dict], configurations: list[str] | None = None) -> dict[str, dict]:
    """Counts per configuration: the two-way split, the sub-reasons, the residual. Each of
    `configurations`, when given, is listed even with no results, at zero."""
    out: dict[str, dict] = {cfg: zero_counts() for cfg in configurations or ()}
    for r in results:
        c = out.setdefault(r["configuration"], zero_counts())
        c["answers"] += 1
        o = r["outcome"]
        if o == "not_attributed":
            c["correct"] += 1
            c["correct_not_checkable"] += 0 if r["checkable"] else 1
            continue
        c[o] += 1
        if o == "retrieval_miss":
            c["retrieval_miss_by_sub_reason"][r["sub_reason"]] += 1
        if o in STAGES and r.get("abstained"):
            c["abstained_attributed"] += 1
    return dict(sorted(out.items()))


def is_truncated(answer: dict) -> bool:
    """Stopped at `max_tokens` (MF's ruling of 2026-09-30); any other stop, `refusal`
    included, is not truncation."""
    return answer["stop_reason"] == "max_tokens"


def truncated_by_configuration(results: list[dict]) -> dict[str, int]:
    """Truncated answers per configuration, every configuration listed."""
    out: dict[str, int] = {}
    for r in results:
        out[r["configuration"]] = out.get(r["configuration"], 0) + (1 if r["truncated"] else 0)
    return dict(sorted(out.items()))


def counts_both_ways(results: list[dict]) -> dict[str, dict]:
    """The record's count fields: `counts` over every answer, as before, plus the same counts
    without truncated answers and the truncated count per configuration (MF's rulings of
    2026-09-30)."""
    every = sorted({r["configuration"] for r in results})
    return {"counts": tally(results),
            "counts_without_truncated": tally([r for r in results if not r["truncated"]], every),
            "truncated_by_configuration": truncated_by_configuration(results)}


def configuration(system: str, k: int) -> str:
    return f"{system} k={k}"


# --- joining the inputs, pure -------------------------------------------------------------


def join_judgements(answers: list[dict], pass1_rows: list[dict], seed: int) -> dict:
    """(query_id, system, k) -> pass-1 row, re-derived through the committed seed."""
    import judging_sheets as js

    problems = js.check_pass1(pass1_rows)
    if problems:
        raise SystemExit("pass 1 is not fully and validly judged: " + "; ".join(problems[:5]))
    key = js.row_key(answers, seed)
    if sorted(key) != sorted(r["row_id"] for r in pass1_rows):
        raise SystemExit("the pass-1 sheet's row_ids do not match the answers and the seed")
    by_config = {(a["query_id"], a["system"], a["k"]): a for a in answers}
    joined = {}
    for r in pass1_rows:
        cfg = key[r["row_id"]]
        a = by_config[cfg]
        if r["query_id"] != a["query_id"] or r["answer"] != a["answer"]:
            raise SystemExit(f"{r['row_id']}: the sheet's query or answer is not the run's for {cfg}")
        joined[cfg] = r
    return joined


def shown_windows(answer: dict, item: dict) -> dict[str, str]:
    """The windows this answer's generator saw, checked against its stored context."""
    import generate

    if generate.build_context(item["query"], item["windows"]) != answer["context"]:
        raise SystemExit(f"{answer['query_id']} {configuration(answer['system'], answer['k'])}: "
                         f"the windows rebuilt from the selections record do not reproduce the "
                         f"stored context")
    if [d for d, _ in item["windows"]] != answer["shown_doc_ids"]:
        raise SystemExit(f"{answer['query_id']}: rebuilt documents are not the shown_doc_ids")
    return dict(item["windows"])


def attribute_pass(answers: list[dict], joined: dict, windows: dict, passages: dict,
                   excluded: set[tuple[str, str]], dev: set[str]) -> list[dict]:
    """Every answer's outcome. `passages` is `answering_passages.load()`'s shape."""
    outside = sorted({a["query_id"] for a in answers} - dev)
    if outside:
        raise SystemExit(f"answers to queries outside dev: {', '.join(outside)}; attribution "
                         f"runs on dev only until a holdout-log entry names the pass (§8)")
    unmarked = sorted({(a["query_id"], configuration(a["system"], a["k"])) for a in answers
                       if "stop_reason" not in a})
    if unmarked:
        raise SystemExit(f"answers with no stop_reason: {unmarked[:5]}; truncation is read from "
                         f"the generation record and never assumed")
    results = []
    for a in sorted(answers, key=lambda a: (a["query_id"], a["system"], a["k"])):
        cfg = (a["query_id"], a["system"], a["k"])
        row = joined[cfg]
        mine = {d: p["segments"] for (q, d), p in passages.items() if q == a["query_id"]}
        mine_excluded = {d for (q, d) in excluded if q == a["query_id"]}
        r = attribute_one(row["judgement"].strip(), windows[cfg], mine, mine_excluded)
        if r["outcome"] == "residual" and r["reason"] == "judged cannot_judge":
            r["reason"] += f": {row['cannot_judge_reason'].strip()}"
        results.append({"query_id": a["query_id"], "configuration": configuration(a["system"], a["k"]),
                        "row_id": row["row_id"], "truncated": is_truncated(a), **r})
    return results


def unattributed_markdown(run_id: str, results: list[dict]) -> str:
    """`docs/unattributed/<run-id>.md`, generated: every residual case, one per line."""
    residual = [r for r in results if r["outcome"] == "residual"]
    lines = [
        "# Unattributed failures",
        "",
        f"*Generated by `scripts/attribute.py` from run `{run_id}`; do not edit by hand. "
        f"Committed with each run (MF's ruling of 2026-09-25). `docs/attribution-spec.md` §5: "
        f"a residual case is listed individually and folded into neither stage.*",
        "",
        f"**{len(residual)} residual cases.**",
        "",
        "| Query | Configuration | Reason |",
        "|---|---|---|",
    ]
    lines += [f"| {r['query_id']} | {r['configuration']} | {r['reason'].replace('|', '/')}"
              f"{' (truncated)' if r['truncated'] else ''} |"
              for r in residual]
    return "\n".join(lines) + "\n"


RUN_ID_MAX = 100


def check_run_id(run_id: str) -> str:
    """A run id names a directory under runs/ and a file under docs/unattributed/, so it is
    ASCII letters, digits, '.', '_' and '-' only, starts with a letter or digit, holds no
    '..', and is at most RUN_ID_MAX characters (MF's ruling of 2026-10-01)."""
    if not run_id:
        raise SystemExit("run id refused: it is empty")
    if len(run_id) > RUN_ID_MAX:
        raise SystemExit(f"run id refused: it is longer than {RUN_ID_MAX} characters")
    if not (run_id[0].isascii() and run_id[0].isalnum()):
        raise SystemExit("run id refused: it must start with an ASCII letter or digit")
    bad = sorted({c for c in run_id if not (c.isascii() and (c.isalnum() or c in "._-"))})
    if bad:
        raise SystemExit(f"run id refused: characters outside ASCII letters, digits, '.', '_' "
                         f"and '-': {bad!r}")
    if ".." in run_id:
        raise SystemExit("run id refused: it contains '..'")
    return run_id


def unattributed_free(run_id: str, directory: Path) -> bool:
    """No residual file exists yet for this run (MF's ruling of 2026-10-01)."""
    check_run_id(run_id)
    return not (Path(directory) / f"{run_id}.md").exists()


def write_unattributed(run_id: str, results: list[dict], directory: Path) -> Path:
    """`<directory>/<run_id>.md` from `unattributed_markdown`: one file per run, never
    overwritten (MF's ruling of 2026-10-01)."""
    check_run_id(run_id)
    path = Path(directory) / f"{run_id}.md"
    if not unattributed_free(run_id, directory):
        raise SystemExit(f"{path} exists; a residual list is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(unattributed_markdown(run_id, results))
    return path


# --- CLI ----------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    import score_retrieval as guard  # network guard first, as the other $0.00 processes do

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--gen", action="append", required=True,
                     help="a generation run id; repeat per configuration")
    run.add_argument("--selections", type=Path, required=True,
                     help="the passage_windows.py select record the generation runs used")
    run.add_argument("--seed-file", type=Path, required=True)
    run.add_argument("--pass1", type=Path, required=True)
    run.add_argument("--run-id")
    args = parser.parse_args(argv)

    import judging_sheets as js

    keys = guard.reachable_keys()
    if keys:
        raise SystemExit(f"refusing to start: provider key(s) reachable: {', '.join(keys)}; "
                         f"attribution runs at $0.00 with no key reachable (§7.1)")
    if not js.is_committed(Path(__file__)):
        raise SystemExit("scripts/attribute.py is uncommitted or modified; its logic is "
                         "committed before it runs")
    for path, what in ((args.seed_file, "seed file"), (args.pass1, "pass-1 sheet")):
        if not js.is_committed(path):
            raise SystemExit(f"the {what} {path} is not committed")
    run_id = check_run_id(args.run_id or f"{datetime.now(timezone.utc):%Y-%m-%d}-attribution-dev")
    out_dir = guard.RUNS / run_id
    if out_dir.exists():
        raise SystemExit(f"{out_dir.relative_to(ROOT)} exists; a run record is never overwritten")
    if not unattributed_free(run_id, UNATTRIBUTED_DIR):
        raise SystemExit(f"{UNATTRIBUTED_DIR.relative_to(ROOT)}/{run_id}.md exists; "
                         f"a residual list is never overwritten")

    import answering_passages
    import generate
    import passage_windows
    import pool_candidates as pc

    selections = json.loads(args.selections.read_text(encoding="utf-8"))
    selections_sha = sha256_file(args.selections)
    gen_records = {g: guard.load_record(g) for g in args.gen}
    for g, rec in gen_records.items():
        if rec["selections_sha256"] != selections_sha:
            raise SystemExit(f"{g} was generated from other selections than {args.selections}")
    answers = [a for rec in gen_records.values() for a in rec["answers"]]

    queries = {q["query_id"]: q["query"] for q in pc.load_queries(pc.QUERIES_PATH)}
    windows = {}
    for k in sorted({a["k"] for a in answers}):
        items = {i["query_id"]: i for i in generate.items_from_selections(
            selections, k, queries, answering_passages.doc_text)}
        for a in answers:
            if a["k"] == k:
                windows[(a["query_id"], a["system"], a["k"])] = shown_windows(a, items[a["query_id"]])

    seed = json.loads(args.seed_file.read_text(encoding="utf-8"))["seed"]
    joined = join_judgements(answers, js.read_sheet(args.pass1, js.PASS1_COLUMNS), seed)
    dev = set(guard.suite(False)["query_ids"])
    results = attribute_pass(answers, joined, windows, answering_passages.load(),
                             set(passage_windows.UNSCOREABLE), dev)

    record = {
        "run_id": run_id, "spec": "docs/attribution-spec.md §5, MF's rulings of 2026-09-25",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": guard.git("rev-parse", "HEAD").strip(),
        "inputs": {
            "generation_runs": {g: sha256_file(guard.RUNS / g / "run.json") for g in args.gen},
            "selections_sha256": selections_sha,
            "pass1": str(args.pass1), "pass1_sha256": sha256_file(args.pass1),
            "seed_file": str(args.seed_file), "seed": seed,
            "labels": guard.label_provenance(),
            "answering_passage_segments_sha256": sha256_file(answering_passages.SEGMENTS),
            "answering_passage_corrections_sha256": sha256_file(answering_passages.CORRECTIONS),
            "unscoreable": sorted(list(p) for p in passage_windows.UNSCOREABLE),
        },
        **counts_both_ways(results),
        "results": results,
        "cost": {"model_calls": 0, "network_attempts": guard.NETWORK_ATTEMPTS, "spend_usd": 0.0},
    }
    out_dir.mkdir(parents=True)
    (out_dir / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    unattributed = write_unattributed(run_id, results, UNATTRIBUTED_DIR)
    for cfg, c in record["counts"].items():
        print(f"{cfg}: generation_failure {c['generation_failure']}, retrieval_miss "
              f"{c['retrieval_miss']}, residual {c['residual']}, correct {c['correct']}")
    for cfg, c in record["counts_without_truncated"].items():
        print(f"{cfg} without truncated ({record['truncated_by_configuration'][cfg]} left out): "
              f"generation_failure {c['generation_failure']}, retrieval_miss "
              f"{c['retrieval_miss']}, residual {c['residual']}, correct {c['correct']}")
    print(f"wrote {out_dir.relative_to(ROOT)}/run.json and {unattributed.relative_to(ROOT)}; "
          f"network attempts {guard.NETWORK_ATTEMPTS}   model calls: 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
