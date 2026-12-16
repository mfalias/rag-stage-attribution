#!/usr/bin/env python3
"""Run labelling-protocol.md §6 steps 1-3: consolidate the labels, then split the
queries into `dev` and `holdout`.

Two subcommands:

    freeze   write labels/relevance-labels.jsonl, suites/dev.json, suites/holdout.json
    verify   recompute every hash and invariant from the committed files

`verify` exists because a content hash nobody recomputes is a claim, not a check —
the same reason `fetch_corpus.py verify` re-derives all 6,835 checksums rather than
trusting the manifest.

§6's constraints, and where each is enforced below:

  1. Labels consolidated into labels/relevance-labels.jsonl   -> consolidate()
  2. dev and holdout disjoint, each with its content hash     -> split(), suite_hash()
  3. The split is by query, never by pair                     -> split() draws query_ids
  4. holdout untouched during tuning, uses logged             -> not code; docs/holdout-log.md

The parameters below were settled by MF on 2026-09-22 and are constants rather than
arguments, on the same reasoning as the 2026-09-16 ruling that kept
draw_agreement_sample.py's exclusion constants literal: a split that can be re-run
with different numbers is a split that can be re-drawn until it flatters something.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- §6 parameters, settled 2026-09-22 -------------------------------------

SEED = 20260922

# Sheets to consolidate, in the order their phases ran. The two share no
# (query_id, doc_id) pair; labels/README.md records why.
SHEETS = [
    ROOT / "labels" / "labelling-sheet-bm25.csv",
    ROOT / "labels" / "labelling-sheet-dense.csv",
]

# Placed in `dev` before the draw, not carried into it. q002 has no relevant
# document in either phase, so it contributes nothing to recall on either side;
# in `holdout` it would be a query the milestone number cannot move on.
PRESET_DEV = ("q002",)

# Sizes for the draw over the queries left after PRESET_DEV.
DEV_DRAW = 34
HOLDOUT_DRAW = 15

LABELS_OUT = ROOT / "labels" / "relevance-labels.jsonl"
DEV_OUT = ROOT / "suites" / "dev.json"
HOLDOUT_OUT = ROOT / "suites" / "holdout.json"

# The frozen relevance set, pinned 2026-09-23. `verify` checks the file on disk
# AND the file as the freeze commit wrote it against this digest. Rebuilding from
# the sheets cannot catch a sheet label edited and then re-frozen, because both
# sides of that comparison move together; the pin does not move. The digest was
# computed from the blob at LABELS_FREEZE_COMMIT, not copied from a note. The file
# is not re-frozen when a label is corrected (docs/label-corrections.md is the
# override layer), so this pin is not expected to change.
LABELS_FREEZE_COMMIT = "d9d3429"
LABELS_SHA256 = "617924d733ad9f9bde540fbdb778d13cc1537c554a8343d491993b98cf0e10a2"

# --- step 1 ----------------------------------------------------------------


def consolidate() -> list[dict]:
    """Every judged pair from both sheets, as ids and a label.

    Label-0 rows are carried explicitly. Omitting them would make an unjudged
    pair and a pair judged irrelevant indistinguishable downstream, which is the
    difference the whole relevance set exists to record.

    `answering_passage` and `notes` are deliberately not carried. The sheets
    remain their home; this file is ids and labels.
    """
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for sheet in SHEETS:
        with sheet.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                key = (r["query_id"], r["doc_id"])
                if key in seen:
                    raise SystemExit(f"duplicate pair across sheets: {key}")
                seen.add(key)
                label = r["label"].strip()
                if label not in {"0", "1", "2"}:
                    raise SystemExit(f"row {key} carries label {label!r}")
                rows.append(
                    {"query_id": r["query_id"], "doc_id": r["doc_id"], "label": int(label)}
                )
    rows.sort(key=lambda r: (r["query_id"], r["doc_id"]))
    return rows


def write_labels(rows: list[dict]) -> None:
    with LABELS_OUT.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")


# --- steps 2 and 3 ---------------------------------------------------------


def suite_hash(query_ids: list[str]) -> str:
    """sha256 over the suite's membership, canonically ordered.

    Hashing the membership rather than the file is deliberate: the hash has to
    live inside the file it describes, so a file-level hash could not be stored
    there without self-reference. Membership is what §6 freezes.

    Canonical form: the sorted query ids, newline-joined, one trailing newline,
    UTF-8. Recomputable from the committed file by `verify` and by hand.
    """
    canonical = "\n".join(sorted(query_ids)) + "\n"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def strata(rows: list[dict], query_ids: list[str]) -> dict[str, list[str]]:
    """Split queries on whether any of their judged pairs carries a label of 2.

    This is the one property that varies sharply across the set and that a
    recall figure is sensitive to: 23 of the 50 queries have no grade-2 document
    at all, so an unstratified draw could load most of them onto one side.
    """
    has_two = {r["query_id"] for r in rows if r["label"] == 2}
    out = {"has_grade2": [], "no_grade2": []}
    for q in sorted(query_ids):
        out["has_grade2" if q in has_two else "no_grade2"].append(q)
    return out


def allocate(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Largest-remainder allocation of `total` holdout places across strata.

    Proportional shares rarely land on integers; largest remainder is used so the
    rule is stated rather than left to whichever way round() happened to go.
    """
    n = sum(sizes.values())
    exact = {k: v * total / n for k, v in sizes.items()}
    alloc = {k: int(v) for k, v in exact.items()}
    short = total - sum(alloc.values())
    order = sorted(exact, key=lambda k: (-(exact[k] - alloc[k]), k))
    for k in order[:short]:
        alloc[k] += 1
    return alloc


def split(rows: list[dict]) -> tuple[list[str], list[str], dict]:
    all_queries = sorted({r["query_id"] for r in rows})
    preset = [q for q in PRESET_DEV]
    for q in preset:
        if q not in all_queries:
            raise SystemExit(f"preset dev query {q} is not in the label set")

    drawable = [q for q in all_queries if q not in preset]
    if len(drawable) != DEV_DRAW + HOLDOUT_DRAW:
        raise SystemExit(
            f"{len(drawable)} drawable queries, expected {DEV_DRAW + HOLDOUT_DRAW}"
        )

    st = strata(rows, drawable)
    alloc = allocate({k: len(v) for k, v in st.items()}, HOLDOUT_DRAW)

    rng = random.Random(SEED)
    holdout: list[str] = []
    for name in sorted(st):  # fixed stratum order, so the seed reproduces
        holdout.extend(rng.sample(st[name], alloc[name]))

    holdout = sorted(holdout)
    dev = sorted(preset + [q for q in drawable if q not in set(holdout)])

    if set(dev) & set(holdout):
        raise SystemExit("dev and holdout overlap")
    if sorted(dev + holdout) != all_queries:
        raise SystemExit("split does not cover the query set")

    meta = {
        "strata_sizes": {k: len(v) for k, v in st.items()},
        "holdout_allocation": alloc,
        "holdout_by_stratum": {
            k: sorted(q for q in holdout if q in set(st[k])) for k in st
        },
    }
    return dev, holdout, meta


def suite_doc(name: str, query_ids: list[str], note: str) -> dict:
    return {
        "suite": name,
        "n_queries": len(query_ids),
        "seed": SEED,
        "split_by": "query",
        "stratified_on": "presence of at least one label-2 document",
        "content_hash": suite_hash(query_ids),
        "content_hash_algorithm": (
            "sha256 of the sorted query_ids, newline-joined, one trailing newline, UTF-8"
        ),
        "note": note,
        "query_ids": sorted(query_ids),
    }


# --- entry points ----------------------------------------------------------


def do_freeze() -> None:
    rows = consolidate()
    write_labels(rows)
    dev, holdout, meta = split(rows)

    DEV_OUT.write_text(
        json.dumps(
            suite_doc(
                "dev",
                dev,
                "Iteration suite. q002 was placed here before the draw: it has no "
                "relevant document in either phase.",
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    HOLDOUT_OUT.write_text(
        json.dumps(
            suite_doc(
                "holdout",
                holdout,
                "Never touched during tuning. Every use is logged with date and "
                "reason in docs/holdout-log.md.",
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"labels: {len(rows)} pairs -> {LABELS_OUT.relative_to(ROOT)}")
    by_label: dict[int, int] = {}
    for r in rows:
        by_label[r["label"]] = by_label.get(r["label"], 0) + 1
    print(f"  label distribution: {dict(sorted(by_label.items()))}")
    print(f"strata (of the {DEV_DRAW + HOLDOUT_DRAW} drawable): {meta['strata_sizes']}")
    print(f"holdout allocation: {meta['holdout_allocation']}")
    print(f"dev:     {len(dev):2d} queries  {suite_hash(dev)}")
    print(f"holdout: {len(holdout):2d} queries  {suite_hash(holdout)}")
    print(f"  holdout members: {' '.join(holdout)}")
    print(f"  by stratum: {meta['holdout_by_stratum']}")


def labels_at_freeze() -> bytes:
    """relevance-labels.jsonl as the freeze commit wrote it, read from the object database.

    Fails closed.
    """
    path = LABELS_OUT.relative_to(ROOT)
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{LABELS_FREEZE_COMMIT}:{path}"],
            capture_output=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(
            f"cannot read {path} at {LABELS_FREEZE_COMMIT} from the object database: {exc}"
        )
    return out.stdout


def do_verify() -> None:
    """Recompute everything from the committed files."""
    for where, data in (
        ("working tree", LABELS_OUT.read_bytes()),
        (f"blob at {LABELS_FREEZE_COMMIT}", labels_at_freeze()),
    ):
        digest = hashlib.sha256(data).hexdigest()
        if digest != LABELS_SHA256:
            raise SystemExit(
                f"relevance-labels.jsonl ({where}): sha256 {digest}, pinned {LABELS_SHA256}"
            )
    print(f"labels: working tree and {LABELS_FREEZE_COMMIT} both match the pinned sha256  OK")

    fresh = consolidate()
    on_disk = [json.loads(line) for line in LABELS_OUT.read_text(encoding="utf-8").splitlines() if line]
    if fresh != on_disk:
        raise SystemExit("relevance-labels.jsonl does not match the sheets")
    print(f"labels: {len(on_disk)} pairs, rebuild identical to the sheets  OK")

    suites = {}
    for path in (DEV_OUT, HOLDOUT_OUT):
        doc = json.loads(path.read_text(encoding="utf-8"))
        ids = doc["query_ids"]
        recomputed = suite_hash(ids)
        if recomputed != doc["content_hash"]:
            raise SystemExit(f"{path.name}: stored hash {doc['content_hash']}, recomputed {recomputed}")
        if len(ids) != doc["n_queries"] or len(set(ids)) != len(ids):
            raise SystemExit(f"{path.name}: n_queries or uniqueness wrong")
        suites[doc["suite"]] = ids
        print(f"{doc['suite']:8s} {len(ids):2d} queries, hash recomputed  OK")

    dev, holdout = suites["dev"], suites["holdout"]
    if set(dev) & set(holdout):
        raise SystemExit("dev and holdout overlap")
    if sorted(dev + holdout) != sorted({r["query_id"] for r in fresh}):
        raise SystemExit("dev + holdout does not equal the label set's queries")
    print(f"disjoint, and together cover all {len(dev) + len(holdout)} queries  OK")

    # The draw is reproducible from the seed.
    _, redrawn, _ = split(fresh)
    if redrawn != sorted(holdout):
        raise SystemExit("re-running the seeded draw does not reproduce holdout")
    print(f"seeded draw reproduces holdout from seed {SEED}  OK")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "freeze":
        do_freeze()
    elif cmd == "verify":
        do_verify()
    else:
        raise SystemExit(__doc__)
