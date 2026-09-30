#!/usr/bin/env python3
"""The Now #3 generator and its cost enforcement: `docs/attribution-spec.md` §3 and §7.1.

One subcommand:

    run --system bm25 --k {5,10} --selections PATH   generate one answer per dev query
        [--estimate-only]   count_tokens estimate and preflight, printed; no message created

The generator is shown one window per retrieved document (§2), prefixed with the document
id and joined in rank order under a fixed template, and answers under a fixed system prompt
(§3). Both texts live in this file, and the run record carries their hashes.

**Both are frozen**, signed off by MF on 2026-09-24 with no changes to the drafts and
frozen in their own commit, per §3: *"The prompt is frozen before the first live call."*
The freeze is enforced, not only recorded: FROZEN_SYSTEM_PROMPT_SHA256 and
FROZEN_CONTEXT_TEMPLATE_SHA256 pin both texts, `run` refuses if either text stops matching
its pin, and a test fails the same way. Changing either text is a new freeze, never an
edit.

Request shape, per §3 and the claude-api skill's Sonnet 5 notes: `claude-sonnet-5`,
thinking `{"type": "disabled"}` (Sonnet 5 accepts it), `max_tokens` 1,024, and no sampling
parameters (Sonnet 5 accepts none, and the 1.x SDK has dropped them from its signatures).
Outputs are not reproducible call to call, so every response is stored in a replay cache
keyed on (model id, full request hash). Attribution reads stored answers, never a fresh
call.

Cost enforcement (§7.1), with the ceiling as ruled by MF on 2026-09-24 ($6.00 per full pass;
resized to $8.00 on 2026-09-30, see docs/attribution-spec.md, $60.00 for Now #3's generation
in total):

  - a run declares a ceiling, never above PASS_CEILING_USD;
  - a `count_tokens` estimate is made before the first call, at the worst case of
    `max_tokens` output per uncached request;
  - the run refuses to start if that estimate exceeds its own ceiling, or if the spend
    already recorded under `runs/` plus the estimate would pass TOTAL_CEILING_USD;
  - a live tracker stops the run before a call whose worst-case cost could take spend
    past KILL_FACTOR x the ceiling, and stops it outright if spend ever reaches that.

Spend per call is computed from the response's `usage` at PRICE_*_PER_MTOK and recorded.

The pure functions here take a client and a cache as arguments, so the tests exercise
the whole path with a fake client and never import `anthropic`. Only the live `run`
subcommand constructs a real client.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"

# --- the request (§3) ----------------------------------------------------------------------

MODEL = "claude-sonnet-5"
MAX_TOKENS = 1024
THINKING = {"type": "disabled"}

# Frozen 2026-09-24 on MF's sign-off. `run` refuses unless this reads "frozen" and both
# texts below still hash to their pins.
PROMPT_STATUS = "frozen"
FROZEN_SYSTEM_PROMPT_SHA256 = "3081466c1fc12085a4520c528515d6c2711aad9725d0c03ef7a885d5f0336448"
FROZEN_CONTEXT_TEMPLATE_SHA256 = "4746aa9d27f65e57818d9e0e0878005b4103c708fd50c4a5b0eaa610a125d0b7"

SYSTEM_PROMPT = """\
You answer questions about United States Federal Register documents. The user's message \
gives you passages from those documents, each marked with its document id, followed by \
a question.

Answer the question using only the passages provided. Do not use outside knowledge.

Cite the document id of every passage you rely on, in square brackets, for example \
[2024-01234].

If the passages do not contain the answer, say so plainly and do not answer from \
anything else."""

# One window per retrieved document, in rank order (§2). `{doc_id}` and `{text}` are the
# only substitutions; the window text is the document's own slice, unaltered.
WINDOW_TEMPLATE = '<passage doc_id="{doc_id}">\n{text}\n</passage>'
WINDOW_SEPARATOR = "\n\n"
CONTEXT_TEMPLATE = "Passages, in retrieval rank order:\n\n{windows}\n\nQuestion: {query}"

# --- cost (§7, §7.1) -------------------------------------------------------------------------

# Sonnet 5 standard rates, from the claude-api skill's cached pricing table dated
# 2026-06-24, the source §7 names. Not checked live; a count_tokens estimate replaces the
# token side of the calculation before any run.
PRICE_INPUT_PER_MTOK = 2.00
PRICE_OUTPUT_PER_MTOK = 10.00

PASS_CEILING_USD = 8.00      # per full pass, ruled 2026-09-30 (was 6.00, ruled 2026-09-24)
TOTAL_CEILING_USD = 60.00    # Now #3's generation in total, ruled 2026-09-24
KILL_FACTOR = 1.2            # the plan's cost strategy: stop at 1.2x the run's ceiling

# A bracketed Federal Register document id, e.g. [2024-01234] or [2024-01234--2].
_CITATION = re.compile(r"\[(\d{4}-\d{4,6}(?:--\d+)?)\]")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_provenance() -> dict:
    """What a run record carries about the two fixed texts: their status and hashes."""
    return {
        "prompt_status": PROMPT_STATUS,
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "context_template_sha256": sha256_text(
            WINDOW_TEMPLATE + "\x00" + WINDOW_SEPARATOR + "\x00" + CONTEXT_TEMPLATE),
    }


def check_frozen() -> None:
    """Refuse unless the prompt is frozen and both texts still match their pinned hashes."""
    p = prompt_provenance()
    if p["prompt_status"] != "frozen":
        raise SystemExit("the system prompt and context template are not frozen; §3 requires "
                         "them frozen before the first live call. Refusing to start.")
    if p["system_prompt_sha256"] != FROZEN_SYSTEM_PROMPT_SHA256:
        raise SystemExit("the system prompt no longer matches its frozen hash; a frozen text "
                         "is never edited. Refusing to start.")
    if p["context_template_sha256"] != FROZEN_CONTEXT_TEMPLATE_SHA256:
        raise SystemExit("the context template no longer matches its frozen hash; a frozen "
                         "text is never edited. Refusing to start.")


def build_context(query: str, windows: list[tuple[str, str]]) -> str:
    """The user message: each window prefixed with its document id, in the order given."""
    body = WINDOW_SEPARATOR.join(WINDOW_TEMPLATE.format(doc_id=d, text=t) for d, t in windows)
    return CONTEXT_TEMPLATE.format(windows=body, query=query)


def build_request(query: str, windows: list[tuple[str, str]]) -> dict:
    """The full request, exactly as `messages.create` receives it."""
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "thinking": dict(THINKING),
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": build_context(query, windows)}],
    }


def request_hash(request: dict) -> str:
    """sha256 of the request's canonical JSON: the replay cache's key, with the model id."""
    canonical = json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256_text(canonical)


def cost_usd(usage: dict) -> float:
    return (usage.get("input_tokens", 0) * PRICE_INPUT_PER_MTOK
            + usage.get("output_tokens", 0) * PRICE_OUTPUT_PER_MTOK) / 1_000_000


def worst_case_cost(input_tokens: int) -> float:
    return cost_usd({"input_tokens": input_tokens, "output_tokens": MAX_TOKENS})


# --- response parsing ------------------------------------------------------------------------


def parse_response(message: dict, shown_doc_ids: list[str]) -> dict:
    """Read a stored response (the SDK message's `to_dict()` form).

    Text blocks are joined in order. Citations are the bracketed ids in the text, split
    into ids the context showed and ids it did not. A stop other than `end_turn` is flagged
    rather than retried: `max_tokens` means a truncated answer, and `refusal` carries the
    API's `stop_details`. Nothing here judges the answer; that is §4's hand judgement.
    """
    text = "".join(b.get("text", "") for b in message.get("content", []) if b.get("type") == "text")
    cited = list(dict.fromkeys(_CITATION.findall(text)))
    shown = set(shown_doc_ids)
    usage = message.get("usage") or {}
    stop = message.get("stop_reason")
    return {
        "answer": text,
        "stop_reason": stop,
        "flagged": stop != "end_turn",
        "stop_details": message.get("stop_details") if stop == "refusal" else None,
        "cited_doc_ids": [d for d in cited if d in shown],
        "cited_unknown_ids": [d for d in cited if d not in shown],
        "usage": {"input_tokens": usage.get("input_tokens", 0),
                  "output_tokens": usage.get("output_tokens", 0)},
        "cost_usd": cost_usd(usage),
        "model": message.get("model"),
        "message_id": message.get("id"),
    }


# --- the replay cache --------------------------------------------------------------------------


class ReplayCache:
    """Stored responses keyed on (model id, full request hash), one JSON file each."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, request: dict) -> Path:
        return self.root / request["model"] / f"{request_hash(request)}.json"

    def get(self, request: dict) -> dict | None:
        p = self.path(request)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def put(self, request: dict, message: dict) -> None:
        p = self.path(request)
        if p.exists():
            raise SystemExit(f"replay cache entry {p.name} already exists; a stored response "
                             f"is never overwritten")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"request": request, "response": message}, indent=2,
                                ensure_ascii=False) + "\n", encoding="utf-8")


# --- cost enforcement (§7.1) -------------------------------------------------------------------


class BudgetExceeded(SystemExit):
    """Raised to stop a run; a SystemExit so a live run cannot catch and carry on."""


def recorded_spend(runs_dir: Path = RUNS) -> float:
    """Spend recorded by every run under `runs/`. Retrieval runs record $0.00."""
    total = 0.0
    for record in sorted(Path(runs_dir).glob("*/run.json")):
        total += float(json.loads(record.read_text(encoding="utf-8")).get("cost", {}).get("spend_usd", 0.0))
    return total


def estimate(requests: list[dict], count_tokens) -> dict:
    """Worst-case cost of the uncached requests: counted input, `max_tokens` output each.

    `count_tokens(request)` returns the request's input token count; live, it wraps
    `client.messages.count_tokens`.
    """
    input_tokens = [count_tokens(r) for r in requests]
    return {
        "requests": len(requests),
        "input_tokens": sum(input_tokens),
        "per_request_input_tokens": input_tokens,
        "worst_case_usd": sum(worst_case_cost(n) for n in input_tokens),
    }


def preflight(ceiling_usd: float, estimate_usd: float, already_spent_usd: float) -> None:
    """Refuse to start a run §7.1 would not allow."""
    if not 0 < ceiling_usd <= PASS_CEILING_USD:
        raise BudgetExceeded(f"a run's ceiling must be above $0 and at most "
                             f"${PASS_CEILING_USD:.2f} per pass; got ${ceiling_usd:.2f}")
    if estimate_usd > ceiling_usd:
        raise BudgetExceeded(f"worst-case estimate ${estimate_usd:.4f} exceeds this run's "
                             f"ceiling ${ceiling_usd:.2f}; refusing to start")
    if already_spent_usd + estimate_usd > TOTAL_CEILING_USD:
        raise BudgetExceeded(f"recorded spend ${already_spent_usd:.4f} plus this run's "
                             f"estimate ${estimate_usd:.4f} would pass the "
                             f"${TOTAL_CEILING_USD:.2f} total; refusing to start")


@dataclass
class SpendTracker:
    """The live tracker: stops the run at KILL_FACTOR x its declared ceiling."""

    ceiling_usd: float
    spent_usd: float = 0.0
    calls: int = 0
    log: list[float] = field(default_factory=list)

    @property
    def kill_at_usd(self) -> float:
        return KILL_FACTOR * self.ceiling_usd

    def check_next(self, worst_case_usd: float) -> None:
        if self.spent_usd + worst_case_usd > self.kill_at_usd:
            raise BudgetExceeded(f"next call could take spend from ${self.spent_usd:.4f} past "
                                 f"${self.kill_at_usd:.4f} ({KILL_FACTOR}x the ${self.ceiling_usd:.2f} "
                                 f"ceiling); run stopped")

    def add(self, spent_usd: float) -> None:
        self.spent_usd += spent_usd
        self.calls += 1
        self.log.append(spent_usd)
        if self.spent_usd >= self.kill_at_usd:
            raise BudgetExceeded(f"spend ${self.spent_usd:.4f} reached ${self.kill_at_usd:.4f} "
                                 f"({KILL_FACTOR}x the ${self.ceiling_usd:.2f} ceiling); run stopped")


# --- one answer, and a pass ----------------------------------------------------------------------


def answer_one(item: dict, client, cache: ReplayCache, tracker: SpendTracker,
               input_tokens: int | None) -> dict:
    """Generate, or replay, one answer. `item` carries query_id, query, system, k, windows.

    A cached response costs nothing and makes no call. An uncached one passes the tracker's
    pre-call check at its worst case first, then its actual cost is added.
    """
    request = build_request(item["query"], item["windows"])
    shown = [d for d, _ in item["windows"]]
    message = cache.get(request)
    from_cache = message is not None
    if from_cache:
        message = message["response"]
    else:
        tracker.check_next(worst_case_cost(input_tokens if input_tokens is not None else 0))
        message = client.messages.create(**request).to_dict()
        cache.put(request, message)
    parsed = parse_response(message, shown)
    spent = 0.0 if from_cache else parsed["cost_usd"]
    if not from_cache:
        tracker.add(spent)
    return {
        "query_id": item["query_id"],
        "system": item["system"],
        "k": item["k"],
        "shown_doc_ids": shown,
        # The exact user message sent: pass 2 shows it to the judge, and §5's exact-match
        # test for an answering passage reads it.
        "context": request["messages"][0]["content"],
        "request_sha256": request_hash(request),
        "from_cache": from_cache,
        "spend_usd": spent,
        **{k: v for k, v in parsed.items() if k != "cost_usd"},
    }


def generate_pass(items: list[dict], client, cache: ReplayCache, ceiling_usd: float,
                  runs_dir: Path = RUNS) -> tuple[list[dict], dict]:
    """Estimate, preflight, then answer every item in order under the tracker.

    A preflight refusal raises before anything is spent. A stop by the live tracker does
    not raise: the answers so far and the spend so far are returned with the reason, so
    the caller always writes a record and the spend always reaches `recorded_spend`.
    """
    requests = [build_request(i["query"], i["windows"]) for i in items]
    uncached = [r for r in requests if cache.get(r) is None]
    est = estimate(uncached, lambda r: client.messages.count_tokens(
        model=r["model"], system=r["system"], messages=r["messages"],
        thinking=r["thinking"]).input_tokens)
    preflight(ceiling_usd, est["worst_case_usd"], recorded_spend(runs_dir))
    counts = dict(zip((request_hash(r) for r in uncached), est["per_request_input_tokens"]))
    tracker = SpendTracker(ceiling_usd)
    answers: list[dict] = []
    stopped = None
    try:
        for item, req in zip(items, requests):
            answers.append(answer_one(item, client, cache, tracker, counts.get(request_hash(req))))
    except BudgetExceeded as exc:
        stopped = str(exc)
    cost = {"model_calls": tracker.calls, "spend_usd": tracker.spent_usd,
            "ceiling_usd": ceiling_usd, "kill_at_usd": tracker.kill_at_usd,
            "stopped": stopped, "answered": len(answers), "items": len(items),
            "estimate": {k: v for k, v in est.items() if k != "per_request_input_tokens"}}
    return answers, cost


def estimate_pass(items: list[dict], client, cache: ReplayCache, ceiling_usd: float,
                  runs_dir: Path = RUNS) -> dict:
    """Estimate and preflight exactly as `generate_pass` does, then stop.

    MF's ruling of 2026-09-29 sets the sequence for a live pass: estimate, report, then a
    separate spend go-ahead that names the estimate. `generate_pass` runs all three in one
    step, so this is its first two, returned rather than acted on. The client is used for
    `messages.count_tokens` only; nothing here reaches `messages.create`, and a preflight
    refusal is reported as the verdict instead of raised.
    """
    requests = [build_request(i["query"], i["windows"]) for i in items]
    uncached = [r for r in requests if cache.get(r) is None]
    est = estimate(uncached, lambda r: client.messages.count_tokens(
        model=r["model"], system=r["system"], messages=r["messages"],
        thinking=r["thinking"]).input_tokens)
    already = recorded_spend(runs_dir)
    try:
        preflight(ceiling_usd, est["worst_case_usd"], already)
        verdict = "pass"
    except BudgetExceeded as exc:
        verdict = f"refused: {exc}"
    return {"items": len(items), "uncached": len(uncached), "ceiling_usd": ceiling_usd,
            "recorded_spend_usd": already, "total_ceiling_usd": TOTAL_CEILING_USD,
            "estimate": {k: v for k, v in est.items() if k != "per_request_input_tokens"},
            "preflight": verdict}


def items_from_selections(selections: dict, k: int, queries: dict[str, str], doc_text) -> list[dict]:
    """One item per query: its top-k documents' selected windows, in rank order.

    `selections` is a `passage_windows.py select` record. The k = 5 context is the first
    five windows of the k = 10 one (§1), so both are built from the same k = 10 record.
    """
    if selections["k"] < k:
        raise SystemExit(f"the selections record ranks to k={selections['k']}, fewer than {k}")
    by_query: dict[str, list[dict]] = {}
    for s in selections["selections"]:
        by_query.setdefault(s["query_id"], []).append(s)
    items = []
    for qid in sorted(by_query):
        ranked = sorted(by_query[qid], key=lambda s: s["rank"])[:k]
        windows = []
        for s in ranked:
            text = doc_text(s["doc_id"])
            windows.append((s["doc_id"], text[s["start_char"]:s["end_char"]]))
        items.append({"query_id": qid, "query": queries[qid], "system": selections["system"],
                      "k": k, "windows": windows})
    return items


# --- CLI (live and keyed; refuses while the prompt is a draft) -------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="generate one answer per dev query (live, keyed)")
    run.add_argument("--system", choices=("bm25", "dense"), required=True)
    run.add_argument("--k", type=int, choices=(5, 10), required=True)
    run.add_argument("--selections", type=Path, required=True,
                     help="a passage_windows.py select record for the same system, dev, k=10")
    run.add_argument("--ceiling", type=float, default=PASS_CEILING_USD)
    run.add_argument("--run-id")
    run.add_argument("--estimate-only", action="store_true",
                     help="count_tokens estimate and preflight only: print the estimate, the "
                          "ceiling and the verdict, and exit before any message is created")
    args = parser.parse_args(argv)

    # Guards first, before anything is read or any client exists.
    check_frozen()
    if args.system == "dense":
        raise SystemExit("dense contexts need the window store, which is not built; "
                         "refusing to start")
    selections = json.loads(args.selections.read_text(encoding="utf-8"))
    if selections["system"] != args.system:
        raise SystemExit(f"{args.selections} holds {selections['system']} selections, not {args.system}")
    if args.estimate_only and not (os.environ.get("ANTHROPIC_API_KEY")
                                   or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        raise SystemExit("--estimate-only: no ANTHROPIC_API_KEY in this process's environment. "
                         "count_tokens needs the key, provisioned to the generation process "
                         "alone (§7.1); nothing was called")
    run_id = args.run_id or f"{datetime.now(timezone.utc):%Y-%m-%d}-gen-{args.system}-k{args.k}-dev"
    out_dir = RUNS / run_id
    if not args.estimate_only and out_dir.exists():
        raise SystemExit(f"{out_dir.relative_to(ROOT)} exists; a run record is never overwritten")

    import anthropic  # the live path only; the tests never import it
    import answering_passages
    import pool_candidates as pc

    queries = {q["query_id"]: q["query"] for q in pc.load_queries(pc.QUERIES_PATH)}
    items = items_from_selections(selections, args.k, queries, answering_passages.doc_text)
    if args.estimate_only:
        report = estimate_pass(items, anthropic.Anthropic(), ReplayCache(ROOT / "data" / "replay"),
                               args.ceiling, runs_dir=RUNS)
        print(json.dumps(report, indent=2))
        print("estimate only: no message was created and no run record was written; "
              "a spend go-ahead naming this estimate comes before any run")
        return 0 if report["preflight"] == "pass" else 1
    answers, cost = generate_pass(items, anthropic.Anthropic(), ReplayCache(ROOT / "data" / "replay"),
                                  args.ceiling)
    record = {
        "run_id": run_id, "spec": "docs/attribution-spec.md §3",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "system": args.system, "k": args.k, "model": MODEL, "max_tokens": MAX_TOKENS,
        "thinking": THINKING, **prompt_provenance(),
        "selections_sha256": hashlib.sha256(args.selections.read_bytes()).hexdigest(),
        "cost": cost, "answers": answers,
    }
    out_dir.mkdir(parents=True)
    (out_dir / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                                      encoding="utf-8")
    print(f"wrote {out_dir.relative_to(ROOT)}/run.json: {cost['answered']} of {cost['items']} "
          f"answered, {cost['model_calls']} calls, ${cost['spend_usd']:.4f}"
          + (f"; STOPPED: {cost['stopped']}" if cost["stopped"] else ""))
    return 1 if cost["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
