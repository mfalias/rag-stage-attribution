#!/usr/bin/env python3
"""Read every grade-2 row's answering passage, with the passage-side side files applied.

One subcommand:

    verify   check both side files against the sheets, the corpus and the correction log

`docs/attribution-spec.md` §5 decides a failure's stage by whether an answering passage
appears, by exact match, in the context the generator was shown. This module says what
each grade-2 row's answering passage is. Attribution reads passages through `load()` and
nowhere else, as labels are read through `label_overrides.load()`.

A passage is a list of segments, and counts as present only if every segment is found in
the context. Three sources, in order of precedence:

  labels/answering-passage-corrections.jsonl  a passage corrected after the freeze,
                                              replacing the sheet's (§5.1, q032)
  labels/answering-passage-segments.jsonl     a composite passage, split into the
                                              verbatim pieces it was joined from (§5.1)
  the sheet's answering_passage               every other grade-2 row, one segment

The sheets are never edited to carry either kind of correction. Both side files bind to
the sheet text they correct by sha256, so a sheet edit fails `load()` and `verify` alike.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_suites  # noqa: E402
import label_overrides  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

CORRECTIONS = ROOT / "labels" / "answering-passage-corrections.jsonl"
SEGMENTS = ROOT / "labels" / "answering-passage-segments.jsonl"
LOG = ROOT / "docs" / "label-corrections.md"
CORPUS = ROOT / "data" / "corpus"

CORRECTION_FIELDS = ("query_id", "doc_id", "sheet", "recorded_passage_sha256", "corrected_passage")
SEGMENT_FIELDS = ("query_id", "doc_id", "sheet", "passage_sha256", "segments")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path, fields: tuple[str, ...]) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        entry = json.loads(line)
        if set(entry) != set(fields):
            raise SystemExit(f"{path.name} line {n}: fields {sorted(entry)}, expected {list(fields)}")
        pair = (entry["query_id"], entry["doc_id"])
        if pair in out:
            raise SystemExit(f"{path.name}: {pair} appears twice")
        out[pair] = entry
    return out


def sheet_rows(text: str) -> dict[tuple[str, str], tuple[int, dict]]:
    """Rows keyed by pair, with each row's 1-indexed line in the file, header counted."""
    return {
        (r["query_id"], r["doc_id"]): (line, r)
        for line, r in enumerate(csv.DictReader(io.StringIO(text)), start=2)
    }


def working_sheets() -> dict[str, dict]:
    return {s.name: sheet_rows(s.read_text(encoding="utf-8")) for s in freeze_suites.SHEETS}


def committed_sheet(name: str) -> dict:
    """The sheet as HEAD holds it, read from the object database. Fails closed."""
    rel = f"labels/{name}"
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"HEAD:{rel}"],
            capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"cannot read {rel} at HEAD from the object database: {exc}")
    return sheet_rows(out)


def doc_text(doc_id: str) -> str:
    path = CORPUS / f"{doc_id}.txt"
    if not path.exists():
        raise SystemExit(
            f"{path.relative_to(ROOT)} is missing; data/corpus is gitignored and is fetched "
            f"by scripts/fetch_corpus.py"
        )
    return path.read_text(encoding="utf-8")


def _row(sheets: dict, entry: dict, source: str) -> tuple[int, dict]:
    pair = (entry["query_id"], entry["doc_id"])
    rows = sheets.get(entry["sheet"])
    if rows is None or pair not in rows:
        raise SystemExit(f"{source}: {pair} is not a row of {entry['sheet']}")
    return rows[pair]


def load() -> dict[tuple[str, str], dict]:
    """Every grade-2 row (labels read through the override layer), with its passage.

    Each value carries the row's sheet and line, which source supplied the passage, and
    the passage as a list of segments. Asserts that each side-file entry is still bound
    to the sheet text it corrects, and that no row is corrected by both files.
    """
    labels = label_overrides.load()
    sheets = working_sheets()
    corrections = read_jsonl(CORRECTIONS, CORRECTION_FIELDS)
    segments = read_jsonl(SEGMENTS, SEGMENT_FIELDS)

    both = sorted(set(corrections) & set(segments))
    if both:
        raise SystemExit(f"rows in both {CORRECTIONS.name} and {SEGMENTS.name}: {both}")
    for pair, e in corrections.items():
        _, r = _row(sheets, e, CORRECTIONS.name)
        if sha256(r["answering_passage"]) != e["recorded_passage_sha256"]:
            raise SystemExit(f"{CORRECTIONS.name}: {pair}'s sheet passage no longer has the recorded sha256")
    for pair, e in segments.items():
        _, r = _row(sheets, e, SEGMENTS.name)
        if sha256(r["answering_passage"]) != e["passage_sha256"]:
            raise SystemExit(f"{SEGMENTS.name}: {pair}'s sheet passage no longer has the recorded sha256")

    out: dict[tuple[str, str], dict] = {}
    for name, rows in sheets.items():
        for pair, (line, r) in rows.items():
            if labels.get(pair) != 2:
                continue
            if pair in corrections:
                source, segs = "correction", [corrections[pair]["corrected_passage"]]
            elif pair in segments:
                source, segs = "segments", list(segments[pair]["segments"])
            else:
                source, segs = "sheet", [r["answering_passage"]]
            out[pair] = {"sheet": name, "line": line, "source": source, "segments": segs}
    return out


def log_entry(text: str, head: str) -> str:
    """The body of the one log bullet that starts with `head`, up to the next bullet or heading."""
    starts = [m.start() for m in re.finditer(re.escape(head), text)]
    if len(starts) != 1:
        raise SystemExit(f"{LOG.name}: expected one entry headed {head!r}, found {len(starts)}")
    rest = text[starts[0] + len(head):]
    end = re.search(r"^(- \*\*|#)", rest, re.MULTILINE)
    return rest[: end.start()] if end else rest


def do_verify() -> None:
    labels = label_overrides.load()
    passages = load()
    sheets = working_sheets()
    corrections = read_jsonl(CORRECTIONS, CORRECTION_FIELDS)
    segments = read_jsonl(SEGMENTS, SEGMENT_FIELDS)
    log = LOG.read_text(encoding="utf-8")

    # The three segment checks, attribution-spec.md §5.1.
    for pair, e in segments.items():
        _, r = _row(sheets, e, SEGMENTS.name)
        if sha256(r["answering_passage"]) != e["passage_sha256"]:
            raise SystemExit(f"{SEGMENTS.name}: {pair} passage_sha256 does not match the sheet")
        if "".join(e["segments"]) != r["answering_passage"]:
            raise SystemExit(f"{SEGMENTS.name}: {pair} segments do not join to the sheet's passage")
        text = doc_text(pair[1])
        absent = [i for i, s in enumerate(e["segments"]) if s not in text]
        if absent:
            raise SystemExit(f"{SEGMENTS.name}: {pair} segments {absent} not verbatim in {pair[1]}")
    print(f"segments: {len(segments)} rows bound to the sheet, joined exactly, every segment verbatim  OK")

    # The four correction checks.
    for pair, e in corrections.items():
        line, r = _row(sheets, e, CORRECTIONS.name)
        _, committed = _row({e["sheet"]: committed_sheet(e["sheet"])}, e, CORRECTIONS.name)
        # 1. The recorded sha is the committed sheet's, and the sheet as it stands still has it.
        if sha256(committed["answering_passage"]) != e["recorded_passage_sha256"]:
            raise SystemExit(f"{CORRECTIONS.name}: {pair} recorded sha256 does not match the committed sheet")
        if r["answering_passage"] != committed["answering_passage"]:
            raise SystemExit(f"{CORRECTIONS.name}: {pair}'s passage in the working-tree sheet differs from HEAD")
        # 2. The corrected passage is verbatim in its own document.
        if e["corrected_passage"] not in doc_text(pair[1]):
            raise SystemExit(f"{CORRECTIONS.name}: {pair} corrected passage is not verbatim in {pair[1]}")
        # 3. The entry matches its log entry: head, recorded sha and passage. The head
        # records the grade when the passage was corrected, which is always 2 -- only a
        # grade-2 row has an answering passage. Whether it is still 2 is check 4's.
        head = (f"- **{pair[0]}, doc `{pair[1]}` ({e['sheet']} line {line}): "
                f"answering passage corrected, grade unchanged at 2.**")
        body = log_entry(log, head)
        if e["recorded_passage_sha256"] not in body or e["corrected_passage"] not in body:
            raise SystemExit(f"{LOG.name}: {pair}'s entry does not carry its recorded sha256 and corrected passage")
        # 4. The row is still grade 2 after the override layer.
        if labels.get(pair) != 2:
            raise SystemExit(f"{CORRECTIONS.name}: {pair} reads at grade {labels.get(pair)} after overrides, not 2")
    print(f"corrections: {len(corrections)} rows bound to the committed sheet, verbatim, logged, "
          f"still grade 2  OK")

    # Reported, not failed: attribution-spec.md §5.1 treats such a row as never present.
    unusable = sorted(
        pair for pair, p in passages.items()
        if not all(s and s in doc_text(pair[1]) for s in p["segments"])
    )
    by_source = {s: sum(1 for p in passages.values() if p["source"] == s) for s in ("sheet", "segments", "correction")}
    print(f"grade-2 rows: {len(passages)} ({by_source}); passage not verbatim in its document: "
          f"{len(unusable)} {unusable if unusable else ''}".rstrip())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify":
        do_verify()
    else:
        raise SystemExit(__doc__)
