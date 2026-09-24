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
import io
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# The log parse is imported, not copied. A second transcription of the parser
# would be the same defect as the hand-transcribed constant, one level up.
from draw_agreement_sample import (  # noqa: E402
    EXCLUDED_AS_OF_BY_PHASE,
    SHEET_BY_PHASE,
    logged_exclusions,
)

REPO = Path(__file__).resolve().parent.parent

# Shape A, ruled 2026-09-16 in the vault's decisions/portfolio.md: one literal
# value per phase, selected by PHASE, rather than a --phase argument. That
# ruling split EXCLUDED_BY_PHASE alone, because phase 2's draw had not run and
# the rest described a draw that had. It has since run, at 7bc1262, so the
# remaining constants are split here on the same pattern (MF, 2026-09-22).
PHASE = "phase2"

BLIND_BY_PHASE = {
    "phase1": REPO / "labels" / "agreement-check-sheet.csv",
    "phase2": REPO / "labels" / "agreement-check-phase2-sheet.csv",
}
SOURCE_BY_PHASE = {
    "phase1": REPO / "labels" / "labelling-sheet-bm25.csv",
    "phase2": REPO / "labels" / "labelling-sheet-dense.csv",
}
REJUDGE_BY_PHASE = {
    "phase1": REPO / "labels" / "agreement-check-phase1-rejudge.csv",
    # Phase 2 wrote its re-judgements back into the drawn sheet rather than into
    # a file of its own. Ruled to satisfy section 7 by MF, 2026-09-22, read
    # narrowly: the rule bars writing to labels/labelling-sheet-*.csv and this
    # is not one of those; "Phase 1 did both" records what phase 1 did, not a
    # shape every phase must take. So BLIND and REJUDGE are one path here, read
    # at two commits -- see BLIND_FROM_GIT_BY_PHASE.
    "phase2": REPO / "labels" / "agreement-check-phase2-sheet.csv",
}
JOIN_BY_PHASE = {
    "phase1": REPO / "labels" / "agreement-check-phase1-join.csv",
    "phase2": REPO / "labels" / "agreement-check-phase2-join.csv",
}

# scripts/draw_agreement_sample.py, DEFAULT_N. The drawn size, not a floor to
# fall back to: the join must produce exactly this many rows or nothing.
EXPECTED_PAIRS_BY_PHASE = {"phase1": 30, "phase2": 30}

# The commit each draw was taken at. The originals joined here must be the
# originals that draw was taken from; if the source sheet has moved since, they
# are not.
DRAW_COMMIT_BY_PHASE = {"phase1": "70837c2", "phase2": "7bc1262"}
SOURCE_SHEET_AT_DRAW_BY_PHASE = {
    "phase1": "labels/labelling-sheet-bm25.csv",
    "phase2": "labels/labelling-sheet-dense.csv",
}

# Where the blind state is read from. Phase 1's blind sheet is a separate file
# and is still blind on disk, so the working tree answers the question. Phase 2's
# blind sheet and re-judge file are one path, so its blind state exists nowhere
# on disk and is read from the object database at the draw commit -- never by
# moving the working tree.
BLIND_FROM_GIT_BY_PHASE = {"phase1": False, "phase2": True}
BLIND_PATH_AT_DRAW_BY_PHASE = {
    "phase1": "labels/agreement-check-sheet.csv",
    "phase2": "labels/agreement-check-phase2-sheet.csv",
}

PHASE_LABEL_BY_PHASE = {"phase1": "PHASE 1", "phase2": "PHASE 2"}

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

BLIND = BLIND_BY_PHASE[PHASE]
SOURCE = SOURCE_BY_PHASE[PHASE]
REJUDGE = REJUDGE_BY_PHASE[PHASE]
JOIN = JOIN_BY_PHASE[PHASE]
EXPECTED_PAIRS = EXPECTED_PAIRS_BY_PHASE[PHASE]
DRAW_COMMIT = DRAW_COMMIT_BY_PHASE[PHASE]
SOURCE_SHEET_AT_DRAW = SOURCE_SHEET_AT_DRAW_BY_PHASE[PHASE]
BLIND_FROM_GIT = BLIND_FROM_GIT_BY_PHASE[PHASE]
BLIND_PATH_AT_DRAW = BLIND_PATH_AT_DRAW_BY_PHASE[PHASE]
PHASE_LABEL = PHASE_LABEL_BY_PHASE[PHASE]
EXCLUDED = EXCLUDED_BY_PHASE[PHASE]
# Exclusions logged AFTER the phase's draw ran, read from draw_agreement_sample.py
# rather than copied here, so there is one current-state list and not two to drift
# apart. EXCLUDED above stays frozen at what the draw saw, as the draw script's does;
# the log check reads the union. The draw script got this split at d1ce8af
# (2026-09-22); this script got it on 2026-09-24, closing the vault's docket item 46,
# where the log check failed on four rows logged after the draw.
EXCLUDED_AS_OF = EXCLUDED_AS_OF_BY_PHASE[PHASE]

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
    if EXCLUDED & EXCLUDED_AS_OF:
        die(
            f"{PHASE}: pairs in both EXCLUDED and EXCLUDED_AS_OF: "
            f"{sorted(EXCLUDED & EXCLUDED_AS_OF)}; EXCLUDED_AS_OF holds only what was "
            f"logged after the draw"
        )
    source = SHEET_BY_PHASE[PHASE]
    present = {(r["query_id"], r["doc_id"]) for r in read_rows(source)}
    logged = logged_exclusions(present)

    # Both directions, across both constants, as the draw script checks since
    # d1ce8af: a logged pair must sit in one of them, and neither may carry a pair
    # the log does not.
    known = EXCLUDED | EXCLUDED_AS_OF
    unguarded = sorted(logged - known)
    if unguarded:
        listed = ", ".join(f"{q}/{d}" for q, d in unguarded)
        die(
            f"logged in docs/label-corrections.md but absent from EXCLUDED and "
            f"EXCLUDED_AS_OF for {PHASE}: {listed}. The log is the authority. Add them "
            f"to EXCLUDED_AS_OF in draw_agreement_sample.py deliberately; EXCLUDED is "
            f"frozen at what the draw saw. Do not remove this check."
        )

    unlogged = sorted(known - logged)
    if unlogged:
        listed = ", ".join(f"{q}/{d}" for q, d in unlogged)
        die(
            f"in EXCLUDED or EXCLUDED_AS_OF with no entry in docs/label-corrections.md for "
            f"{PHASE}: {listed}. Either the log lost an entry or the constant "
            f"carries a pair never logged. Stop and raise it; do not reconcile "
            f"by editing either side."
        )


def validate_rows(rows: list[dict], label: str) -> list[dict]:
    """The shape every sheet read here must have, wherever it was read from."""
    if not rows:
        die(f"{label} has no data rows")
    for required in ("query_id", "doc_id", "label"):
        if required not in rows[0]:
            die(f"{label} has no '{required}' column")
    return rows


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        die(f"{path.relative_to(REPO)} does not exist")
    with path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return validate_rows(rows, str(path.relative_to(REPO)))


def read_rows_at(ref: str, relpath: str) -> list[dict]:
    """The same read, against the object database rather than the working tree.

    Phase 2 wrote its re-judgements back into the drawn sheet, so that sheet's
    blind state is on disk nowhere -- it exists only at the draw commit. The
    vault's rule is that a history question is answered from the object
    database, never by mutating the working tree, so this reads the blob and
    parses it in memory. Fails closed.
    """
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "show", f"{ref}:{relpath}"],
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        die(f"cannot read {relpath} at {ref} from the object database: {exc}")
    rows = list(csv.DictReader(io.StringIO(out.stdout)))
    return validate_rows(rows, f"{relpath} at {ref}")


def key_of(row: dict) -> tuple[str, str]:
    """The declared identity. Section 5: '`query_id` and `doc_id` are the join keys.'"""
    return (row["query_id"].strip(), row["doc_id"].strip())


def index_unique(rows: list[dict], label: str) -> dict[tuple[str, str], dict]:
    """Index by join key, refusing duplicates. A duplicated key makes the join
    ambiguous, and picking either row would be a silent choice.

    `label` names where the rows came from, which is not always a working-tree
    path: phase 2's blind rows are read at a commit.
    """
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
        die(f"{label} has duplicate join keys: {listed}")
    return seen


def label_of(row: dict, key: tuple[str, str], label: str) -> str:
    """Exactly one of 0, 1, 2. Empty is malformed, not missing-and-skippable."""
    raw = row.get("label")
    value = "" if raw is None else raw.strip()
    if value == "":
        die(f"{label}: {key[0]}/{key[1]} has an empty label cell")
    if value not in VALID_LABELS:
        die(
            f"{label}: {key[0]}/{key[1]} has label {value!r}, "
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
    """The source sheet carries no protection equivalent to the blind sheet's.

    Nothing stops it being edited after the draw, and if it has been, the
    originals joined here are not the originals that were drawn. This compares
    it against its own state at the draw commit and refuses to proceed on any
    difference.
    """
    at_draw = git_blob(DRAW_COMMIT, SOURCE_SHEET_AT_DRAW)
    now = git_hash_working(SOURCE)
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

    # Two paths, one question: was the sheet blind when it was drawn?
    #
    # Phase 1's blind sheet is a separate file that was never written to, so the
    # working tree still answers it. Phase 2's blind sheet and re-judge file are
    # one path, so on disk it carries thirty labels and the working tree cannot
    # answer it at all; the blind state is read at the draw commit instead. The
    # guard below is the same guard either way -- only where its rows come from
    # differs, and phase 1's path is unchanged.
    if BLIND_FROM_GIT:
        blind_source = f"{BLIND_PATH_AT_DRAW} at {DRAW_COMMIT}"
        blind_rows = read_rows_at(DRAW_COMMIT, BLIND_PATH_AT_DRAW)
    else:
        blind_source = str(BLIND.relative_to(REPO))
        blind_rows = read_rows(BLIND)
    blind = index_unique(blind_rows, blind_source)

    # The blind must have been intact at draw time. A populated label here means
    # the sheet was written to before the draw, and the draw's blindness claim
    # does not hold.
    populated = [k for k, r in blind.items() if (r.get("label") or "").strip() != ""]
    if populated:
        listed = ", ".join(f"{q}/{d}" for q, d in sorted(populated))
        die(
            f"blind sheet ({blind_source}) carries {len(populated)} populated "
            f"label cell(s): {listed}"
        )

    if len(blind) != EXPECTED_PAIRS:
        die(f"blind sheet has {len(blind)} pairs, expected {EXPECTED_PAIRS}")

    assert_excluded_matches_log()

    # Draw-time EXCLUDED only: a pair logged after the draw could not have been
    # withheld from it, so its presence in the sample is history, not smuggling.
    smuggled = sorted(set(blind) & EXCLUDED)
    if smuggled:
        listed = ", ".join(f"{q}/{d}" for q, d in smuggled)
        die(f"excluded pair present in the draw: {listed}")

    source_label = str(SOURCE.relative_to(REPO))
    rejudge_label = str(REJUDGE.relative_to(REPO))
    source = index_unique(read_rows(SOURCE), source_label)
    rejudge = index_unique(read_rows(REJUDGE), rejudge_label)

    missing_src = sorted(set(blind) - set(source))
    missing_rj = sorted(set(blind) - set(rejudge))
    if missing_src or missing_rj:
        parts = []
        if missing_src:
            parts.append(
                f"{len(missing_src)} not in {SOURCE.name}: "
                + ", ".join(f"{q}/{d}" for q, d in missing_src)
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
                "label_original": label_of(source[key], key, source_label),
                "label_rejudge": label_of(rejudge[key], key, rejudge_label),
            }
        )

    if len(out) != len(blind):
        die(f"join produced {len(out)} rows from {len(blind)} drawn pairs")

    with JOIN.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=JOIN_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)

    print(f"wrote {JOIN.relative_to(REPO)}")
    print(f"phase           : {PHASE_LABEL}")
    print(f"rows            : {len(out)} of {EXPECTED_PAIRS} drawn")
    print(f"source pinned   : {SOURCE_SHEET_AT_DRAW} unmoved since {DRAW_COMMIT}")
    print(f"blind state read: {blind_source}")
    print("inputs, sha256 over the bytes on disk:")
    seen_paths: list[Path] = []
    for path in (BLIND, SOURCE, REJUDGE):
        if path in seen_paths:
            continue
        seen_paths.append(path)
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

    print(f"section 7 agreement check -- {PHASE_LABEL}")
    print(f"source          : {JOIN.relative_to(REPO)} (sha256 {sha256(JOIN)})")
    print(f"pairs           : {n}")
    print(f"exact agreement           : {exact}/{n} = {exact / n:.4f}")
    print(f"collapsed {{1,2}} agreement : {collapsed}/{n} = {collapsed / n:.4f}")
    print(f"intra-rater. {PHASE_LABEL.title()}. No threshold applies -- section 7 sets none.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("join", help="build the comparison artefact; nothing derived")
    sub.add_parser("figures", help="compute the two figures from the artefact only")
    args = ap.parse_args()
    {"join": do_join, "figures": do_figures}[args.cmd]()


if __name__ == "__main__":
    main()
