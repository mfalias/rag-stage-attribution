"""The §6 hand-check: attributed failures checked by hand against the computed stage.

Three subcommands, each run on MF's separate go:

    draw --attribution RUN_ID [--attribution RUN_ID ...] --seed-file PATH --out PATH
    sheet --draw PATH --attribution RUN_ID [--attribution RUN_ID ...] --seed-file PATH --out PATH
    compare --draw PATH --sheet PATH --attribution RUN_ID [--attribution RUN_ID ...] --seed-file PATH --out PATH

Under `docs/attribution-spec.md` §6 and MF's rulings of 2026-12-01 (the vault's
`decisions/portfolio.md`, entry of that date):

  - One pool across the four configurations of the dev pass, from the attribution
    records named. Only pairs whose computed outcome is `generation_failure` or
    `retrieval_miss` enter it; residual and not-attributed pairs stay out, and truncated
    pairs stay in.
  - The 25 are allotted by stratum: a floor of 5 each where that many exist, then the
    largest-remainder rule on the original stratum sizes, ties to `generation_failure`,
    each stratum capped at its size with any surplus to the other. Fewer than 25 pairs
    is a census.
  - The blind sheet shows row ids, the query, the context shown and the answering
    passages, each labelled with its document id. It never shows a query id, the system,
    the answer, the pass-1 judgement or the computed stage. Passages excluded from
    scoring by the 2026-09-24 ruling are left off, as in the rule.
  - Each output is created once and never overwritten. Each subcommand prints counts
    only, refuses a non-dev query id with a count, and refuses while a provider key is
    reachable. Holdout rows read by load_queries and answering_passages.load() stay in
    memory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from attribute import check_run_id, configuration  # noqa: F401  configuration is re-exported
from judging_sheets import is_committed

STAGES = ("generation_failure", "retrieval_miss")      # fixed order: ties go to the first
TOTAL = 25
FLOOR = 5
CONFIGURATIONS = tuple(configuration(system, k) for system in ("bm25", "dense") for k in (5, 10))
SHEET_COLUMNS = ["row_id", "query", "context", "answering_passages", "stage", "notes"]
LOAD_REFUSED = ("refused: the answering passages or labels did not load; the cause is withheld "
                "because its message can name a holdout row")


# --- pure functions ---------------------------------------------------------------------------


def build_pool(results_by_run: dict[str, list[dict]], dev_ids: set[str]) -> list[dict]:
    """The attributed failed pairs across the runs given, each with its computed stage."""
    results = [r for rs in results_by_run.values() for r in rs]
    outside = sum(1 for r in results if r["query_id"] not in dev_ids)
    if outside:
        raise SystemExit(f"refused: {outside} pair(s) name a query outside dev")
    unknown = sum(1 for r in results if r["configuration"] not in CONFIGURATIONS)
    if unknown:
        raise SystemExit(f"refused: {unknown} pair(s) carry a configuration that is not one of the four")
    counts = Counter((r["query_id"], r["configuration"]) for r in results)
    repeated = sum(1 for n in counts.values() if n > 1)
    if repeated:
        raise SystemExit(f"refused: {repeated} pair(s) appear more than once across the records")
    return [{"query_id": r["query_id"], "configuration": r["configuration"], "stage": r["outcome"]}
            for r in results if r["outcome"] in STAGES]


def allot(sizes: dict[str, int], total: int = TOTAL, floor: int = FLOOR) -> dict[str, int]:
    """Pairs to draw per stratum: floor first, then largest remainder on the original sizes."""
    sizes = {s: int(sizes.get(s, 0)) for s in STAGES}
    n = sum(sizes.values())
    if n <= total:
        return dict(sizes)
    base = {s: min(floor, sizes[s]) for s in STAGES}
    rest = total - sum(base.values())
    quota = {s: rest * sizes[s] / n for s in STAGES}
    extra = {s: int(quota[s]) for s in STAGES}
    leftover = rest - sum(extra.values())
    by_remainder = sorted(STAGES, key=lambda s: (-(quota[s] - extra[s]), STAGES.index(s)))
    for s in by_remainder[:leftover]:
        extra[s] += 1
    for s in STAGES:
        cap = sizes[s] - base[s]
        if extra[s] > cap:
            other = next(t for t in STAGES if t != s)
            extra[other] += extra[s] - cap
            extra[s] = cap
    return {s: base[s] + extra[s] for s in STAGES}


def draw_pairs(pool: list[dict], seed: int) -> tuple[list[dict], dict]:
    """The drawn pairs, with no stage, and the per-stratum counts."""
    sizes = {s: sum(1 for p in pool if p["stage"] == s) for s in STAGES}
    allotted = allot(sizes)
    rng = random.Random(seed)
    drawn = []
    for s in STAGES:
        members = sorted((p["query_id"], p["configuration"]) for p in pool if p["stage"] == s)
        drawn.extend(members if allotted[s] >= len(members) else rng.sample(members, allotted[s]))
    pairs = [{"query_id": q, "configuration": c} for q, c in sorted(drawn)]
    return pairs, {"pool": sizes, "drawn": allotted, "census": len(pool) < TOTAL}


def row_order(pairs: list[dict], seed: int) -> list[tuple[str, dict]]:
    """(row_id, pair) in sheet order: sorted, then shuffled under the seed. Never stored."""
    ordered = sorted(({"query_id": p["query_id"], "configuration": p["configuration"]} for p in pairs),
                     key=lambda p: (p["query_id"], p["configuration"]))
    random.Random(seed).shuffle(ordered)
    return [(str(i), p) for i, p in enumerate(ordered, start=1)]


def passages_cell(passages: dict, query_id: str, excluded: set) -> str:
    """The query's answering passages, each as "[doc_id] " and its segments joined whole."""
    return "\n\n".join(f"[{d}] " + "".join(p["segments"])
                       for (q, d), p in sorted(passages.items(), key=lambda item: item[0])
                       if q == query_id and (q, d) not in excluded)


def compare(rows: list[dict], key: dict[str, dict], computed: dict) -> dict:
    """The filled stages against the computed ones. Refusals carry counts only."""
    seen = Counter(r["row_id"] for r in rows)
    duplicated = sum(1 for n in seen.values() if n > 1)
    if duplicated:
        raise SystemExit(f"refused: {duplicated} duplicate row id(s) in the filled sheet")
    missing = len(set(key) - set(seen))
    if missing:
        raise SystemExit(f"refused: {missing} row id(s) missing from the filled sheet")
    extra = len(set(seen) - set(key))
    if extra:
        raise SystemExit(f"refused: {extra} row id(s) not in the draw")
    unfilled = sum(1 for r in rows if not r["stage"].strip())
    if unfilled:
        raise SystemExit(f"refused: {unfilled} unfilled stage cell(s)")
    outside = sum(1 for r in rows if r["stage"].strip() not in STAGES)
    if outside:
        raise SystemExit(f"refused: {outside} stage value(s) outside the two stages")
    absent = sum(1 for p in key.values() if computed.get((p["query_id"], p["configuration"])) not in STAGES)
    if absent:
        raise SystemExit(f"refused: {absent} drawn pair(s) have no computed stage of the two")
    mismatching = []
    for r in sorted(rows, key=lambda r: int(r["row_id"])):
        p = key[r["row_id"]]
        stage = computed[(p["query_id"], p["configuration"])]
        if r["stage"].strip() != stage:
            mismatching.append({"row_id": r["row_id"], "query_id": p["query_id"],
                                "configuration": p["configuration"],
                                "filled": r["stage"].strip(), "computed": stage})
    return {"n": len(rows), "mismatches": len(mismatching), "mismatching_pairs": mismatching,
            "distinct_queries": len({p["query_id"] for p in key.values()})}


SEED_UNREADABLE = "refused: the seed file could not be read"
SEED_NOT_UTF8 = "refused: the seed file is not valid UTF-8"
SEED_NOT_JSON = "refused: the seed file is not valid JSON"
SEED_NOT_OBJECT = "refused: the seed file is not a JSON object"


def read_seed(path: Path) -> int:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"the seed file {path} does not exist")
    try:
        raw = path.read_bytes()
    except OSError:
        raise SystemExit(SEED_UNREADABLE) from None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise SystemExit(SEED_NOT_UTF8) from None
    try:
        record = json.loads(text)
    except ValueError:
        raise SystemExit(SEED_NOT_JSON) from None
    if not isinstance(record, dict):
        raise SystemExit(SEED_NOT_OBJECT)
    seed = record.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SystemExit(f"refused: the seed is not an integer in {path}")
    return seed


def reads_path(out: Path) -> Path:
    """The sheet's sidecar: sheet-dev.csv -> sheet-dev-reads.json."""
    out = Path(out)
    return out.with_name(out.stem + "-reads.json")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- reading edges: the only places a record, suite, query or label file is read -------------


def attribution_path(run_id: str) -> Path:
    import score_retrieval as guard
    return guard.RUNS / check_run_id(run_id) / "run.json"


def load_attribution(run_id: str) -> dict:
    import score_retrieval as guard
    return guard.load_record(check_run_id(run_id))


def attribution_sha256(run_id: str) -> str:
    return sha256_file(attribution_path(run_id))


def load_generation(run_id: str) -> dict:
    import score_retrieval as guard
    return guard.load_record(check_run_id(run_id))


def generation_sha256(run_id: str) -> str:
    import score_retrieval as guard
    return sha256_file(guard.RUNS / check_run_id(run_id) / "run.json")


def dev_query_ids() -> set[str]:
    import score_retrieval as guard
    return set(guard.suite(False)["query_ids"])


def load_query_text() -> dict[str, str]:
    """Every query's text, holdout included, in memory only. A repeat refuses with a count."""
    import pool_candidates as pc
    try:
        loaded = pc.load_queries(pc.QUERIES_PATH)
    except pc.DuplicateQueryIds as exc:
        raise SystemExit(f"refused: duplicate query ids in the query file: {exc.count}") from None
    return {q["query_id"]: q["query"] for q in loaded}


def load_passages(loader=None) -> dict:
    """answering_passages.load(), whose refusals (its own and label_overrides.load()'s) can
    name a holdout pair, so any refusal is replaced by a fixed message."""
    if loader is None:
        import answering_passages
        loader = answering_passages.load
    try:
        return loader()
    except SystemExit:
        raise SystemExit(LOAD_REFUSED) from None


def unscoreable() -> set[tuple[str, str]]:
    import passage_windows
    return {tuple(p) for p in passage_windows.UNSCOREABLE}


# --- the three subcommands ----------------------------------------------------------------------


def _read(label: str, fields: list[str], sha256: str | None = None, **extra) -> dict:
    entry = {"label": label, "fields": fields, **extra}
    if sha256 is not None:
        entry["sha256"] = sha256
    return entry


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def _drawn(path: Path, seed: int, dev: set[str]) -> tuple[dict, list[dict]]:
    draw = json.loads(Path(path).read_text(encoding="utf-8"))
    if draw.get("seed") != seed:
        raise SystemExit("refused: the draw record's seed is not the seed file's")
    pairs = draw["pairs"]
    outside = sum(1 for p in pairs if p["query_id"] not in dev)
    if outside:
        raise SystemExit(f"refused: {outside} drawn pair(s) name a query outside dev")
    unknown = sum(1 for p in pairs if p["configuration"] not in CONFIGURATIONS)
    if unknown:
        raise SystemExit(f"refused: {unknown} drawn pair(s) carry a configuration that is not one of the four")
    return draw, pairs


def do_draw(args, seed: int, guard) -> None:
    records = {r: load_attribution(r) for r in args.attribution}
    pool = build_pool({r: rec["results"] for r, rec in records.items()}, dev_query_ids())
    pairs, summary = draw_pairs(pool, seed)
    reads = [_read("seed_file", ["seed"], sha256_file(args.seed_file))]
    reads += [_read("attribution_record", ["results.query_id", "results.configuration", "results.outcome"],
                    attribution_sha256(r), run_id=r) for r in args.attribution]
    reads.append(_read("dev_suite", ["query_ids"]))
    _write_json(args.out, {"spec": "docs/attribution-spec.md §6, MF's rulings of 2026-12-01",
                           "seed": seed, **summary, "pairs": pairs, "reads": reads})
    drawn = summary["drawn"]
    print(f"wrote {args.out}: {len(pairs)} pairs from a pool of {len(pool)}; "
          f"generation_failure {drawn['generation_failure']}, retrieval_miss {drawn['retrieval_miss']}; "
          f"census {summary['census']}; network attempts {guard.NETWORK_ATTEMPTS}")


def do_sheet(args, seed: int, guard) -> None:
    _, pairs = _drawn(args.draw, seed, dev_query_ids())
    records = {r: load_attribution(r) for r in args.attribution}
    generation_runs: dict[str, str] = {}
    for rec in records.values():
        for g, sha in rec["inputs"]["generation_runs"].items():
            if generation_runs.setdefault(g, sha) != sha:
                raise SystemExit(f"refused: the attribution records name two sha256 values for {g}")
    for g, sha in sorted(generation_runs.items()):
        if generation_sha256(g) != sha:
            raise SystemExit(f"refused: the generation record {g} does not match the sha256 its "
                             f"attribution record names")
    wanted = {(p["query_id"], p["configuration"]) for p in pairs}
    contexts = {}
    for g in sorted(generation_runs):
        for a in load_generation(g)["answers"]:          # query_id, system, k and context only
            pair = (a["query_id"], configuration(a["system"], a["k"]))
            if pair in wanted:
                contexts[pair] = a["context"]
    unmatched = len(wanted - set(contexts))
    if unmatched:
        raise SystemExit(f"refused: {unmatched} drawn pair(s) with no matching answer")
    texts = load_query_text()
    no_text = len({q for q, _ in wanted} - set(texts))
    if no_text:
        raise SystemExit(f"refused: {no_text} drawn query(ies) with no text in the query file")
    passages, excluded = load_passages(), unscoreable()
    rows = [{"row_id": row_id, "query": texts[p["query_id"]],
             "context": contexts[(p["query_id"], p["configuration"])],
             "answering_passages": passages_cell(passages, p["query_id"], excluded),
             "stage": "", "notes": ""}
            for row_id, p in row_order(pairs, seed)]
    reads = [_read("draw_record", ["seed", "pairs"], sha256_file(args.draw)),
             _read("seed_file", ["seed"], sha256_file(args.seed_file)),
             _read("dev_suite", ["query_ids"])]
    reads += [_read("attribution_record", ["inputs.generation_runs"], attribution_sha256(r), run_id=r)
              for r in args.attribution]
    reads += [_read("generation_record", ["answers.query_id", "answers.system", "answers.k", "answers.context"],
                    sha, run_id=g) for g, sha in sorted(generation_runs.items())]
    reads += [_read("queries_file", ["query_id", "query"]),
              _read("answering_passages", ["segments"])]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SHEET_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    side = reads_path(args.out)
    _write_json(side, {"sheet": args.out.name, "rows": len(rows), "reads": reads})
    print(f"wrote {args.out} and {side}: {len(rows)} rows; network attempts {guard.NETWORK_ATTEMPTS}")


def do_compare(args, seed: int, guard) -> None:
    draw, pairs = _drawn(args.draw, seed, dev_query_ids())
    with args.sheet.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != SHEET_COLUMNS:
            raise SystemExit("refused: the filled sheet's columns are not the sheet's")
        rows = list(reader)
    wanted = {(p["query_id"], p["configuration"]) for p in pairs}
    computed = {}
    for r in args.attribution:
        for res in load_attribution(r)["results"]:
            pair = (res["query_id"], res["configuration"])
            if pair in wanted:
                computed[pair] = res["outcome"]
    summary = compare(rows, dict(row_order(pairs, seed)), computed)
    reads = [_read("filled_sheet", ["row_id", "stage"], sha256_file(args.sheet)),
             _read("draw_record", ["seed", "pairs", "census"], sha256_file(args.draw)),
             _read("seed_file", ["seed"], sha256_file(args.seed_file)),
             _read("dev_suite", ["query_ids"])]
    reads += [_read("attribution_record", ["results.query_id", "results.configuration", "results.outcome"],
                    attribution_sha256(r), run_id=r) for r in args.attribution]
    _write_json(args.out, {"spec": "docs/attribution-spec.md §6, MF's rulings of 2026-12-01",
                           "census": draw.get("census"), **summary, "reads": reads})
    print(f"wrote {args.out}: n {summary['n']}, mismatches {summary['mismatches']}, "
          f"distinct queries {summary['distinct_queries']}; network attempts {guard.NETWORK_ATTEMPTS}")


# --- CLI ------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--attribution", action="append", required=True, help="an attribution run id; repeat")
    d.add_argument("--seed-file", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--draw", type=Path, required=True)
    s.add_argument("--attribution", action="append", required=True)
    s.add_argument("--seed-file", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--draw", type=Path, required=True)
    c.add_argument("--sheet", type=Path, required=True)
    c.add_argument("--attribution", action="append", required=True)
    c.add_argument("--seed-file", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    import score_retrieval as guard  # network guard first, as the other $0.00 processes do

    args = build_parser().parse_args(argv)
    for path in [args.out] + ([reads_path(args.out)] if args.command == "sheet" else []):
        if path.exists():
            raise SystemExit(f"{path} exists; a hand-check file is never overwritten")
    keys = guard.reachable_keys()
    if keys:
        raise SystemExit(f"refusing to start: provider key(s) reachable: {', '.join(keys)}; "
                         f"the hand-check runs at $0.00 with no key reachable (§7.1)")
    if not is_committed(Path(__file__)):
        raise SystemExit(f"{Path(__file__).name} is not committed or is modified; script logic "
                         f"is committed before it runs")
    if not args.seed_file.exists():
        raise SystemExit(f"the seed file {args.seed_file} does not exist")
    if not is_committed(args.seed_file):
        raise SystemExit(f"the seed file {args.seed_file} is not committed")
    if args.command in ("sheet", "compare") and not is_committed(args.draw):
        raise SystemExit(f"the draw record {args.draw} is not committed")
    if args.command == "compare" and not is_committed(args.sheet):
        raise SystemExit(f"the filled sheet {args.sheet} is not committed")
    for run_id in args.attribution:
        path = attribution_path(run_id)
        if not is_committed(path):
            raise SystemExit(f"the attribution record {path} is not committed")
    seed = read_seed(args.seed_file)
    {"draw": do_draw, "sheet": do_sheet, "compare": do_compare}[args.command](args, seed, guard)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
