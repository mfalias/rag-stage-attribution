#!/usr/bin/env python3
"""Section 7 agreement check: join the blind draw to the re-judge, then score it.

Two subcommands, deliberately separable:

    join     build the comparison artefact. Nothing derived: one row per drawn
             pair carrying the original label and the re-judged label, and
             nothing else.
    figures  compute section 7's two figures FROM the artefact only. It does not
             open the labelling sheets.

The split exists so the comparison is committable, and verifiable from the commit
graph, before any figure is derived from it. A figure that looks wrong is then
checked against the join rather than re-derived from the sheets.

Section 7 requires two figures and no threshold:

    "**Reported as two figures, not one:** exact three-way agreement, *and*
     agreement after collapsing {1,2} → relevant."

    "**No agreement threshold gates the freeze.** The criterion requires the rate be
     *computed and committed*, not that it clear a bar."

"three-way" is read here as across the three grades of section 3's scale (0/1/2),
not as three raters: the check is intra-rater and compares exactly two judgements
per pair. This reading is stated rather than assumed.

Every abort below is deliberate. The failure this script exists to avoid is
reporting a rate over a denominator smaller than the draw because a pair went
missing in the join -- a check that returns a clean-looking number over an
incomplete population. There is no path here that produces a figure over fewer
than the drawn pairs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# The log parse is imported, not copied. A second transcription of the parser
# would be the same defect as the hand-transcribed constant, one level up.
from draw_agreement_sample import SHEET_BY_PHASE, logged_exclusions  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

BLIND = REPO / "labels" / "agreement-check-sheet.csv"
PHASE1 = REPO / "labels" / "labelling-sheet-bm25.csv"
REJUDGE = REPO / "labels" / "agreement-check-phase1-rejudge.csv"
JOIN = REPO / "labels" / "agreement-check-phase1-join.csv"

# scripts/draw_agreement_sample.py, DEFAULT_N. The drawn size, not a floor to
# fall back to: the join must produce exactly this many rows or nothing.
EXPECTED_PAIRS = 30

# The commit the draw was taken at. The originals joined here must be the
# originals the draw was taken from; if the source sheet has moved since, they
# are not. Phase 2 needs its own pair of constants, not an edit to these.
DRAW_COMMIT = "70837c2"
SOURCE_SHEET_AT_DRAW = "labels/labelling-sheet-bm25.csv"

# Shape A, ruled 2026-09-16 in the vault's decisions/portfolio.md: one literal
# exclusion set per sheet. Only this constant is split -- BLIND, PHASE1,
# REJUDGE, JOIN, DRAW_COMMIT, SOURCE_SHEET_AT_DRAW and EXPECTED_PAIRS above all
# describe phase 1's draw, which has run; phase 2's draw has not, and they get
# their own values when it does rather than an edit to these.
PHASE = "phase1"

# docs/label-corrections.md, "Excluded from the §7 agreement-check draw".
# The log's eleven distinct pairs resolve to four in bm25 and seven in dense,
# none in neither -- measured 2026-09-17. These are re-asserted against the log
# itself by assert_excluded_matches_log(), not merely against the draw script's
# copy: see that function for what the previous comment here claimed and could
# not do.
EXCLUDED_BY_PHASE = {
    "phase1": frozenset(
        {
            ("q001", "2024-00461"),
            ("q001", "2024-06222"),
            ("q001", "2024-00761"),
            ("q003", "2024-00461"),
        }
    ),
    "phase2": frozenset(
        {
            ("q001", "2024-01347"),
            ("q001", "2024-02869"),
            ("q001", "2024-03163"),
            ("q001", "2024-03167"),
            ("q001", "2024-03660"),
            ("q001", "2024-05129"),
            ("q001", "2024-06418"),
        }
    ),
}

EXCLUDED = EXCLUDED_BY_PHASE[PHASE]

VALID_LABELS = frozenset({"0", "1", "2"})
JOIN_FIELDS = ("query_id", "doc_id", "label_original", "label_rejudge")


def die(msg: str) -> None:
    sys.exit(f"ABORT: {msg}")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_excluded_matches_log() -> None:
    """The draw script's two-way check against docs/label-corrections.md.

    Until 2026-09-17 the comment above EXCLUDED claimed a divergence
    "between the draw and the correction log surfaces rather than passing".
    It could not: nothing in this file read the log, so the only divergence it
    could see was between two hand-transcribed constants, and only if someone
    edited one and not the other. This runs the same check the draw runs,
    against the same log, through the draw script's own parse.
    """
    source = SHEET_BY_PHASE[PHASE]
    present = {(r["query_id"], r["doc_id"]) for r in read_rows(source)}
    logged = logged_exclusions(present)

    unguarded = sorted(logged - EXCLUDED)
    if unguarded:
        listed = ", ".join(f"{q}/{d}" for q, d in unguarded)
        die(
            f"logged in docs/label-corrections.md but absent from EXCLUDED for "
            f"{PHASE}: {listed}. The log is the authority. Widen EXCLUDED "
            f"deliberately; do not remove this check."
        )

    unlogged = sorted(EXCLUDED - logged)
    if unlogged:
        listed = ", ".join(f"{q}/{d}" for q, d in unlogged)
        die(
            f"in EXCLUDED with no entry in docs/label-corrections.md for "
            f"{PHASE}: {listed}. Either the log lost an entry or the constant "
            f"carries a pair never logged. Stop and raise it; do not reconcile "
            f"by editing either side."
        )


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        die(f"{path.relative_to(REPO)} does not exist")
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        die(f"{path.relative_to(REPO)} has no data rows")
    for required in ("query_id", "doc_id", "label"):
        if required not in rows[0]:
            die(f"{path.relative_to(REPO)} has no '{required}' column")
    return rows


def key_of(row: dict) -> tuple[str, str]:
    """The declared identity. Section 5: '`query_id` and `doc_id` are the join keys.'"""
    return (row["query_id"].strip(), row["doc_id"].strip())


def index_unique(rows: list[dict], path: Path) -> dict[tuple[str, str], dict]:
    """Index by join key, refusing duplicates. A duplicated key makes the join
    ambiguous, and picking either row would be a silent choice."""
    seen: dict[tuple[str, str], dict] = {}
    dupes: list[tuple[str, str]] = []
    for row in rows:
        k = key_of(row)
        if k in seen:
            dupes.append(k)
        else:
            seen[k] = row
    if dupes:
        listed = ", ".join(f"{q}/{d}" for q, d in sorted(set(dupes)))
        die(f"{path.relative_to(REPO)} has duplicate join keys: {listed}")
    return seen


def label_of(row: dict, key: tuple[str, str], path: Path) -> str:
    """Exactly one of 0, 1, 2. Empty is malformed, not missing-and-skippable."""
    raw = row.get("label")
    value = "" if raw is None else raw.strip()
    if value == "":
        die(f"{path.relative_to(REPO)}: {key[0]}/{key[1]} has an empty label cell")
    if value not in VALID_LABELS:
        die(
            f"{path.relative_to(REPO)}: {key[0]}/{key[1]} has label {value!r}, "
            f"not one of {sorted(VALID_LABELS)}"
        )
    return value


def collapse(label: str) -> str:
    """Section 7's second figure: {1,2} → relevant, 0 stays not-relevant."""
    return "relevant" if label in {"1", "2"} else "not-relevant"


def git_blob(ref: str, path: str) -> str:
    """The blob id git records for `path` at `ref`. Fails closed."""
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", f"{ref}:{path}"],
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        die(f"cannot read {path} at {ref} from the object database: {exc}")
    return out.stdout.strip()


def git_hash_working(path: Path) -> str:
    """The blob id the working-tree file would have. Fails closed."""
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "hash-object", str(path)],
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        die(f"cannot hash {path}: {exc}")
    return out.stdout.strip()


def assert_source_unmoved() -> None:
    """The phase-1 sheet carries no protection equivalent to the blind sheet's.

    Nothing stops it being edited after the draw, and if it has been, the
    originals joined here are not the originals that were drawn. This compares
    it against its own state at the draw commit and refuses to proceed on any
    difference.
    """
    at_draw = git_blob(DRAW_COMMIT, SOURCE_SHEET_AT_DRAW)
    now = git_hash_working(PHASE1)
    if at_draw != now:
        die(
            f"{SOURCE_SHEET_AT_DRAW} has moved since the draw at {DRAW_COMMIT}.\n"
            f"  at {DRAW_COMMIT}: {at_draw}\n"
            f"  working tree   : {now}\n"
            f"The originals about to be joined are not the originals that were "
            f"drawn, so the comparison would not be the one section 7 specifies.\n"
            f"A legitimate correction logged in docs/label-corrections.md trips "
            f"this too, and that is correct and intended: a proper correction "
            f"still changes what is being compared. Stop and raise it with MF. "
            f"Do not work around this guard."
        )


def do_join() -> None:
    assert_source_unmoved()

    if JOIN.exists():
        die(
            f"{JOIN.relative_to(REPO)} already exists. The join is written once and "
            f"committed; delete it deliberately if it must be rebuilt."
        )

    blind_rows = read_rows(BLIND)
    blind = index_unique(blind_rows, BLIND)

    # The blind must still be intact at join time. A populated label here means
    # the sheet was written to after the draw, and the draw's blindness claim
    # no longer holds.
    populated = [k for k, r in blind.items() if (r.get("label") or "").strip() != ""]
    if populated:
        listed = ", ".join(f"{q}/{d}" for q, d in sorted(populated))
        die(f"blind sheet carries {len(populated)} populated label cell(s): {listed}")

    if len(blind) != EXPECTED_PAIRS:
        die(f"blind sheet has {len(blind)} pairs, expected {EXPECTED_PAIRS}")

    assert_excluded_matches_log()

    smuggled = sorted(set(blind) & EXCLUDED)
    if smuggled:
        listed = ", ".join(f"{q}/{d}" for q, d in smuggled)
        die(f"excluded pair present in the draw: {listed}")

    phase1 = index_unique(read_rows(PHASE1), PHASE1)
    rejudge = index_unique(read_rows(REJUDGE), REJUDGE)

    missing_p1 = sorted(set(blind) - set(phase1))
    missing_rj = sorted(set(blind) - set(rejudge))
    if missing_p1 or missing_rj:
        parts = []
        if missing_p1:
            parts.append(
                f"{len(missing_p1)} not in {PHASE1.name}: "
                + ", ".join(f"{q}/{d}" for q, d in missing_p1)
            )
        if missing_rj:
            parts.append(
                f"{len(missing_rj)} not in {REJUDGE.name}: "
                + ", ".join(f"{q}/{d}" for q, d in missing_rj)
            )
        die("drawn pairs missing from a side of the join -- " + "; ".join(parts))

    extra_rj = sorted(set(rejudge) - set(blind))
    if extra_rj:
        listed = ", ".join(f"{q}/{d}" for q, d in extra_rj)
        die(f"{REJUDGE.name} carries pairs that were not drawn: {listed}")

    out: list[dict[str, str]] = []
    for key in sorted(blind):
        out.append(
            {
                "query_id": key[0],
                "doc_id": key[1],
                "label_original": label_of(phase1[key], key, PHASE1),
                "label_rejudge": label_of(rejudge[key], key, REJUDGE),
            }
        )

    if len(out) != len(blind):
        die(f"join produced {len(out)} rows from {len(blind)} drawn pairs")

    with JOIN.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=JOIN_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)

    print(f"wrote {JOIN.relative_to(REPO)}")
    print(f"rows            : {len(out)} of {EXPECTED_PAIRS} drawn")
    print(f"source pinned    : {SOURCE_SHEET_AT_DRAW} unmoved since {DRAW_COMMIT}")
    print("inputs, sha256 over the bytes on disk:")
    for path in (BLIND, PHASE1, REJUDGE):
        print(f"  {path.relative_to(REPO)} : {sha256(path)}")
    print(f"output          : {sha256(JOIN)}")
    print("nothing derived: the artefact carries the two labels and the keys only.")


def do_figures() -> None:
    rows = []
    if not JOIN.exists():
        die(f"{JOIN.relative_to(REPO)} does not exist -- run `join` first")
    with JOIN.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != JOIN_FIELDS:
            die(f"{JOIN.name} columns are {reader.fieldnames}, expected {list(JOIN_FIELDS)}")
        rows = list(reader)

    seen: set[tuple[str, str]] = set()
    for row in rows:
        k = (row["query_id"].strip(), row["doc_id"].strip())
        if k in seen:
            die(f"{JOIN.name} has a duplicate pair: {k[0]}/{k[1]}")
        seen.add(k)
        for column in ("label_original", "label_rejudge"):
            value = (row[column] or "").strip()
            if value not in VALID_LABELS:
                die(f"{JOIN.name}: {k[0]}/{k[1]} has {column}={value!r}")

    # The denominator is the drawn size or there is no figure. A short join is
    # not scored over what survived it.
    if len(rows) != EXPECTED_PAIRS:
        die(
            f"{JOIN.name} has {len(rows)} rows, expected {EXPECTED_PAIRS}. "
            f"No figure is computed over an incomplete join."
        )

    n = len(rows)
    exact = sum(1 for r in rows if r["label_original"].strip() == r["label_rejudge"].strip())
    collapsed = sum(
        1
        for r in rows
        if collapse(r["label_original"].strip()) == collapse(r["label_rejudge"].strip())
    )

    print("section 7 agreement check -- PHASE 1")
    print(f"source          : {JOIN.relative_to(REPO)} (sha256 {sha256(JOIN)})")
    print(f"pairs           : {n}")
    print(f"exact agreement           : {exact}/{n} = {exact / n:.4f}")
    print(f"collapsed {{1,2}} agreement : {collapsed}/{n} = {collapsed / n:.4f}")
    print("intra-rater. Phase 1. No threshold applies -- section 7 sets none.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("join", help="build the comparison artefact; nothing derived")
    sub.add_parser("figures", help="compute the two figures from the artefact only")
    args = ap.parse_args()
    {"join": do_join, "figures": do_figures}[args.cmd]()


if __name__ == "__main__":
    main()
