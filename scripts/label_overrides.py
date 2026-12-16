#!/usr/bin/env python3
"""Read the frozen relevance labels with the post-freeze corrections applied.

One subcommand:

    verify   check the override file against the frozen labels and the correction log

`labelling-protocol.md` §6, *Reading the frozen labels*: `labels/relevance-labels.jsonl`
is never rewritten to absorb a correction, so every reader composes it with the
corrections logged after the freeze. This module is that composition, and the only one:
Now #2's scorer and Now #3's attribution both read labels through `load()`. The
specification is `docs/retrieval-eval-spec.md` §2.

`labels/label-corrections-post-freeze.jsonl` holds only corrections made after the
freeze commit. The corrections logged before it are already carried by the frozen file,
so applying them again would do nothing when it matched and be wrong if it ever did not.

The prose log cannot tell the two kinds apart by date -- the q042 corrections were
logged on 2026-09-22, the day of the freeze, but after it -- so `verify` tells them apart
by commit ancestry: the post-freeze corrections are the grade bullets the log gained
since the freeze commit, read from the object database.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_suites  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

OVERRIDES = ROOT / "labels" / "label-corrections-post-freeze.jsonl"
LOG = ROOT / "docs" / "label-corrections.md"

FIELDS = ("query_id", "doc_id", "sheet", "frozen_label", "corrected_label")

# A grade correction's bullet head, as the log has written them since the 2026-08-27
# amendment that made every entry name its sheet. Earlier entries name no sheet and so
# do not match, which is correct: every one of them predates the freeze.
GRADE_BULLET = re.compile(
    r"^- \*\*(q\d+), doc `(\d{4}-\d{5})` \((labelling-sheet-[a-z0-9]+\.csv) line \d+\): "
    r"([0-2]) → ([0-2])\.\*\*"
)


def _key(entry: dict) -> tuple:
    return tuple(entry[f] for f in FIELDS)


def frozen_labels() -> dict[tuple[str, str], int]:
    """The frozen file, after its pin passes. Nothing reads it before that."""
    digest = hashlib.sha256(freeze_suites.LABELS_OUT.read_bytes()).hexdigest()
    if digest != freeze_suites.LABELS_SHA256:
        raise SystemExit(
            f"relevance-labels.jsonl: sha256 {digest}, pinned {freeze_suites.LABELS_SHA256}"
        )
    rows = [json.loads(line) for line in freeze_suites.LABELS_OUT.read_text(encoding="utf-8").splitlines() if line]
    return {(r["query_id"], r["doc_id"]): r["label"] for r in rows}


def overrides() -> list[dict]:
    """The override file's entries, each carrying exactly the specified fields."""
    entries = []
    for n, line in enumerate(OVERRIDES.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        entry = json.loads(line)
        if set(entry) != set(FIELDS):
            raise SystemExit(f"{OVERRIDES.name} line {n}: fields {sorted(entry)}, expected {list(FIELDS)}")
        entries.append(entry)
    return entries


def load() -> dict[tuple[str, str], int]:
    """Every judged pair's label, with the post-freeze corrections applied.

    Asserts the checks that need nothing beyond the two files: the pin, that each
    override names a pair the frozen file holds at the grade it says, and that no pair
    is overridden twice. `verify` adds the two checks against the log.
    """
    labels = frozen_labels()
    seen: set[tuple[str, str]] = set()
    for e in overrides():
        pair = (e["query_id"], e["doc_id"])
        if pair in seen:
            raise SystemExit(f"{OVERRIDES.name}: {pair} is overridden twice")
        seen.add(pair)
        if pair not in labels:
            raise SystemExit(f"{OVERRIDES.name}: {pair} is not in the frozen label set")
        if labels[pair] != e["frozen_label"]:
            raise SystemExit(
                f"{OVERRIDES.name}: {pair} says frozen_label {e['frozen_label']}, "
                f"the frozen file holds {labels[pair]}"
            )
    for e in overrides():
        labels[(e["query_id"], e["doc_id"])] = e["corrected_label"]
    return labels


def grade_bullets(lines: list[str]) -> list[tuple]:
    out = []
    for line in lines:
        m = GRADE_BULLET.match(line)
        if m:
            q, d, sheet, a, b = m.groups()
            out.append((q, d, sheet, int(a), int(b)))
    return out


def added_since_freeze() -> list[tuple]:
    """Net grade bullets the log has gained since the freeze commit.

    `git diff <freeze commit> -- <log>` compares the log as the freeze commit held it,
    read from the object database, with the log as it stands. A bullet moved within the
    file shows as removed and re-added, so removals are netted off.
    """
    rel = LOG.relative_to(ROOT)
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "diff", freeze_suites.LABELS_FREEZE_COMMIT, "--", str(rel)],
            capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"cannot diff {rel} against {freeze_suites.LABELS_FREEZE_COMMIT}: {exc}")
    added = grade_bullets([ln[1:] for ln in out.splitlines() if ln.startswith("+") and not ln.startswith("+++")])
    removed = grade_bullets([ln[1:] for ln in out.splitlines() if ln.startswith("-") and not ln.startswith("---")])
    net = list(added)
    for r in removed:
        if r in net:
            net.remove(r)
    return net


def do_verify() -> None:
    # 1. The pin, on the file as it stands and on the file as the freeze commit wrote it.
    frozen_labels()
    at_freeze = hashlib.sha256(freeze_suites.labels_at_freeze()).hexdigest()
    if at_freeze != freeze_suites.LABELS_SHA256:
        raise SystemExit(
            f"relevance-labels.jsonl at {freeze_suites.LABELS_FREEZE_COMMIT}: sha256 {at_freeze}, "
            f"pinned {freeze_suites.LABELS_SHA256}"
        )
    print(f"frozen labels: working tree and {freeze_suites.LABELS_FREEZE_COMMIT} match the pin  OK")

    # 2 and 5. Each frozen_label is the frozen file's grade; no pair twice.
    labels = load()
    entries = overrides()
    print(f"overrides: {len(entries)}, each at the frozen file's grade, no pair twice  OK")

    # 3. Each override has its bullet in the log as it stands.
    in_log = set(grade_bullets(LOG.read_text(encoding="utf-8").splitlines()))
    missing = sorted(_key(e) for e in entries if _key(e) not in in_log)
    if missing:
        raise SystemExit(f"overrides with no matching grade bullet in {LOG.name}: {missing}")
    print(f"overrides: every one matches a grade bullet in {LOG.name}  OK")

    # 4. The overrides are exactly the grade bullets added since the freeze.
    since = added_since_freeze()
    if sorted(since) != sorted(_key(e) for e in entries):
        raise SystemExit(
            f"grade bullets added to {LOG.name} since {freeze_suites.LABELS_FREEZE_COMMIT}: "
            f"{sorted(since)}; overrides: {sorted(_key(e) for e in entries)}. The two must be "
            f"the same set -- a correction logged and not overridden, or overridden and not "
            f"logged, is the divergence this check exists to stop"
        )
    print(f"overrides: exactly the {len(since)} grade bullets added since "
          f"{freeze_suites.LABELS_FREEZE_COMMIT}  OK")

    moved = sum(1 for e in entries if labels[(e["query_id"], e["doc_id"])] != e["frozen_label"])
    print(f"labels: {len(labels)} pairs, {moved} read at a corrected grade")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify":
        do_verify()
    else:
        raise SystemExit(__doc__)
