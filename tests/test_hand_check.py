"""Fixture tests for scripts/hand_check.py: the attribution spec's §6 hand-check.

Every id here is synthetic and starts with "zz-", which no real query, document or run id
does: dev queries zz-dev-01 to zz-dev-20, one faked holdout query zz-hold-01 that the
injected dev suite never holds, documents zz-doc-NNNN, and generation runs
zz-gen-<system>-k<k>. The SENTINEL strings mark text that must reach no output. No test
reads a real record, sheet, label or query file: every reading edge is monkeypatched or
pointed at tmp_path.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import hand_check as hc  # noqa: E402

GF, RM = "generation_failure", "retrieval_miss"
CONFIGS = [("bm25", 5), ("bm25", 10), ("dense", 5), ("dense", 10)]
CFG = [hc.configuration(s, k) for s, k in CONFIGS]
DEV = {f"zz-dev-{n:02d}" for n in range(1, 21)}
HOLD = "zz-hold-01"
SENT_ANSWER = "SENTINEL-ANSWER-7f3c"
SENT_HOLD = "SENTINEL-HOLDOUT-TEXT-91ab"
GEN = {CFG[i]: f"zz-gen-{s}-k{k}" for i, (s, k) in enumerate(CONFIGS)}
ATTR = ["zz-attr-bm25", "zz-attr-dense"]
SHA = "a" * 64
IDS = re.compile(r"zz-(dev|hold|doc)-")
QUERY_TEXT = {q: f"Question {q[-2:]}?" for q in DEV} | {HOLD: SENT_HOLD}
PASSAGES = {
    ("zz-dev-01", "zz-doc-0001"): {"sheet": "s", "line": 1, "source": "frozen", "segments": ["Plain passage one."]},
    ("zz-dev-01", "zz-doc-0002"): {"sheet": "s", "line": 2, "source": "frozen",
                                   "segments": ["Composite first.", "Composite second."]},
    ("zz-dev-02", "zz-doc-0003"): {"sheet": "s", "line": 3, "source": "frozen",
                                   "segments": ["Excluded composite A.", "Excluded composite B."]},
    ("zz-dev-02", "zz-doc-0004"): {"sheet": "s", "line": 4, "source": "frozen", "segments": ["Kept passage."]},
    (HOLD, "zz-doc-0009"): {"sheet": "s", "line": 9, "source": "frozen", "segments": [SENT_HOLD]},
}
UNSCOREABLE = {("zz-dev-02", "zz-doc-0003")}
ANSWERS = [{"query_id": q, "system": s, "k": k, "answer": SENT_ANSWER, "stop_reason": "end_turn",
            "context": f'<passage doc_id="zz-doc-{1000 + n:04d}">window text {n}</passage>'}
           for n, (q, (s, k)) in enumerate(((q, c) for q in sorted(DEV) for c in CONFIGS), start=1)]
PAIRS = [("zz-dev-01", CFG[0]), ("zz-dev-01", CFG[3]), ("zz-dev-02", CFG[1]), ("zz-dev-03", CFG[2])]
STAGE = {PAIRS[0]: GF, PAIRS[1]: RM, PAIRS[2]: GF, PAIRS[3]: RM}


def result(q, cfg, outcome, truncated=False):
    return {"query_id": q, "configuration": cfg, "outcome": outcome, "truncated": truncated}


def results_of(triples):
    out = {ATTR[0]: [], ATTR[1]: []}
    for q, c, s in triples:
        out[ATTR[0] if c.startswith("bm25") else ATTR[1]].append(result(q, c, s))
    return out


def pool_of(n_gf, n_rm):
    pairs = [(q, c) for q in sorted(DEV) for c in CFG]
    assert n_gf + n_rm <= len(pairs)
    return ([{"query_id": q, "configuration": c, "stage": GF} for q, c in pairs[:n_gf]]
            + [{"query_id": q, "configuration": c, "stage": RM} for q, c in pairs[n_gf:n_gf + n_rm]])


def as_dicts(pairs):
    return [{"query_id": q, "configuration": c} for q, c in pairs]


def context_of(q, c):
    return next(a["context"] for a in ANSWERS
                if a["query_id"] == q and hc.configuration(a["system"], a["k"]) == c)


def seed_file(tmp_path, value=1):
    p = tmp_path / "seed.json"
    p.write_text(json.dumps({"seed": value}) + "\n", encoding="utf-8")
    return p


def draw_record(tmp_path, pairs, seed=1):
    p = tmp_path / "draw.json"
    p.write_text(json.dumps({"seed": seed, "census": len(pairs) < 25, "pairs": as_dicts(pairs)}) + "\n",
                 encoding="utf-8")
    return p


def write_filled(path, pairs, seed, stage_of):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=hc.SHEET_COLUMNS)
        w.writeheader()
        for row_id, p in hc.row_order(as_dicts(pairs), seed):
            w.writerow({"row_id": row_id, "query": "", "context": "", "answering_passages": "",
                        "stage": stage_of(p["query_id"], p["configuration"]), "notes": ""})
    return path


def wire(monkeypatch, *, results, answers=None, dev=DEV, passages=None, unscoreable=None,
         committed=lambda p: True, gen_sha=SHA):
    """Replace every reading edge with fixture data, and record each read by label."""
    reads = []

    def edge(label, fn):
        def wrapped(*a, **k):
            reads.append(label)
            return fn(*a, **k)
        return wrapped

    answers = ANSWERS if answers is None else answers
    monkeypatch.setattr(hc, "is_committed", lambda p, *a, **k: committed(Path(p)))
    monkeypatch.setattr(hc, "attribution_sha256", lambda run_id: SHA)
    monkeypatch.setattr(hc, "generation_sha256", lambda run_id: gen_sha)
    monkeypatch.setattr(hc, "load_attribution", edge("attribution", lambda run_id: {
        "results": results.get(run_id, []),
        "inputs": {"generation_runs": {g: SHA for g in GEN.values()}}}))
    monkeypatch.setattr(hc, "load_generation", edge("generation", lambda run_id: {
        "answers": [a for a in answers if GEN[hc.configuration(a["system"], a["k"])] == run_id]}))
    monkeypatch.setattr(hc, "dev_query_ids", edge("dev", lambda: set(dev)))
    monkeypatch.setattr(hc, "load_query_text", edge("queries", lambda: dict(QUERY_TEXT)))
    monkeypatch.setattr(hc, "load_passages", edge("passages",
                        lambda: dict(PASSAGES if passages is None else passages)))
    monkeypatch.setattr(hc, "unscoreable", lambda: set(UNSCOREABLE if unscoreable is None else unscoreable))
    return reads


def setup(sub, tmp_path, monkeypatch, *, pairs=PAIRS, filled_stage=None, **wire_kw):
    """Arguments, output path and read log for one subcommand over `pairs`."""
    seed = seed_file(tmp_path)
    results = wire_kw.pop("results", results_of((q, c, STAGE.get((q, c), GF)) for q, c in pairs))
    reads = wire(monkeypatch, results=results, **wire_kw)
    attr = ["--attribution", ATTR[0], "--attribution", ATTR[1]]
    if sub == "draw":
        out = tmp_path / "draw.json"
        return ["draw", *attr, "--seed-file", str(seed), "--out", str(out)], out, reads
    draw = draw_record(tmp_path, pairs)
    if sub == "sheet":
        out = tmp_path / "sheet.csv"
        return ["sheet", "--draw", str(draw), *attr, "--seed-file", str(seed), "--out", str(out)], out, reads
    sheet = write_filled(tmp_path / "sheet.csv", pairs, 1,
                         filled_stage or (lambda q, c: STAGE.get((q, c), GF)))
    out = tmp_path / "check.json"
    return ["compare", "--draw", str(draw), "--sheet", str(sheet), *attr, "--seed-file", str(seed),
            "--out", str(out)], out, reads


# --- draw ---------------------------------------------------------------------------------------


def test_the_pool_holds_only_generation_failure_and_retrieval_miss():
    results = {ATTR[0]: [result("zz-dev-01", CFG[0], GF), result("zz-dev-01", CFG[1], RM),
                         result("zz-dev-02", CFG[0], "residual"), result("zz-dev-02", CFG[1], "not_attributed")]}
    pool = hc.build_pool(results, DEV)
    assert {(p["query_id"], p["configuration"], p["stage"]) for p in pool} == {
        ("zz-dev-01", CFG[0], GF), ("zz-dev-01", CFG[1], RM)}


def test_truncated_pairs_stay_in_the_pool():
    results = {ATTR[0]: [result("zz-dev-01", CFG[0], GF, truncated=True),
                         result("zz-dev-02", CFG[1], RM, truncated=True)]}
    assert len(hc.build_pool(results, DEV)) == 2


def test_the_pool_refuses_a_configuration_outside_the_four():
    results = {ATTR[0]: [result("zz-dev-01", "bm25 k=7", GF), result("zz-dev-02", CFG[0], GF)]}
    with pytest.raises(SystemExit, match=r"1 pair\(s\) .*not one of the four"):
        hc.build_pool(results, DEV)


def test_allot_applies_the_floor_first_then_largest_remainder_on_original_sizes():
    # Floor 5 and 5; the other 15 split 15*100/106 = 14.15 and 15*6/106 = 0.85, so the one
    # leftover goes to the larger remainder: 19 and 6. Largest remainder alone gives 24 and 1.
    assert hc.allot({GF: 100, RM: 6}) == {GF: 19, RM: 6}


def test_allot_breaks_an_equal_remainder_by_stratum_order_generation_failure_first():
    # Floor 5 and 5, then 7.5 and 7.5: the one leftover is tied and goes to generation_failure.
    assert hc.allot({GF: 30, RM: 30}) == {GF: 13, RM: 12}
    assert hc.allot({RM: 30, GF: 30}) == {GF: 13, RM: 12}


def test_allot_caps_a_stratum_at_its_size_and_gives_the_surplus_to_the_other():
    # Floor 5 and 3; the other 17 split 15.81 and 1.19, so 16 and 1 after the leftover.
    # retrieval_miss is already at its size, so its 1 goes to generation_failure: 22 and 3.
    assert hc.allot({GF: 40, RM: 3}) == {GF: 22, RM: 3}


def test_allot_totals_25_and_stays_within_each_size():
    for sizes in ({GF: 60, RM: 20}, {GF: 26, RM: 0}, {GF: 0, RM: 31}):
        allotted = hc.allot(sizes)
        assert sum(allotted.values()) == 25
        assert all(allotted[s] <= sizes[s] for s in sizes)


def test_fewer_than_25_pairs_is_a_census():
    pool = pool_of(10, 8)
    pairs, summary = hc.draw_pairs(pool, 1)
    assert summary["census"] is True and len(pairs) == 18
    assert {(p["query_id"], p["configuration"]) for p in pairs} == {
        (p["query_id"], p["configuration"]) for p in pool}


def test_a_pool_of_25_or_more_is_drawn_to_the_allotment():
    pairs, summary = hc.draw_pairs(pool_of(40, 20), 1)
    assert summary["census"] is False and len(pairs) == 25
    assert summary["drawn"] == hc.allot({GF: 40, RM: 20})


def test_the_same_seed_gives_the_same_draw_and_seeds_differ():
    pool = pool_of(40, 20)
    assert hc.draw_pairs(pool, 7) == hc.draw_pairs(pool, 7)
    draws = {tuple((p["query_id"], p["configuration"]) for p in hc.draw_pairs(pool, s)[0])
             for s in range(1, 6)}
    assert len(draws) > 1


def test_drawn_pairs_carry_no_stage():
    pairs, _ = hc.draw_pairs(pool_of(40, 20), 1)
    assert all(set(p) == {"query_id", "configuration"} for p in pairs)


def test_the_seed_must_be_an_integer(tmp_path):
    p = tmp_path / "seed.json"
    for bad in ('"20261201"', "1.5", "true", "null"):
        p.write_text('{"seed": %s}\n' % bad, encoding="utf-8")
        with pytest.raises(SystemExit, match="seed is not an integer"):
            hc.read_seed(p)
    p.write_text('{"seed": 20261201}\n', encoding="utf-8")
    assert hc.read_seed(p) == 20261201


SEED_NOT_JSON = "refused: the seed file is not valid JSON"
SEED_NOT_OBJECT = "refused: the seed file is not a JSON object"
SEED_NOT_UTF8 = "refused: the seed file is not valid UTF-8"
SEED_UNREADABLE = "refused: the seed file could not be read"


@pytest.mark.parametrize("content, message", [
    (b'{"seed": 1', SEED_NOT_JSON),
    (b"", SEED_NOT_JSON),
    (b"\xef\xbb\xbf" + b'{"seed": 1}', SEED_NOT_JSON),
    (b"[1]", SEED_NOT_OBJECT),
    (b"1", SEED_NOT_OBJECT),
    (b'"1"', SEED_NOT_OBJECT),
    (b"\xff\xfe", SEED_NOT_UTF8),
])
def test_a_malformed_seed_file_refuses_with_a_fixed_message(tmp_path, content, message):
    p = tmp_path / "seed.json"
    p.write_bytes(content)
    with pytest.raises(SystemExit) as e:
        hc.read_seed(p)
    assert str(e.value) == message
    assert str(tmp_path) not in str(e.value)
    assert e.value.__cause__ is None
    assert e.value.__context__ is None or e.value.__suppress_context__


def test_an_unreadable_seed_file_refuses_with_a_fixed_message(tmp_path):
    p = tmp_path / "seed.json"
    p.mkdir()
    with pytest.raises(SystemExit) as e:
        hc.read_seed(p)
    assert str(e.value) == SEED_UNREADABLE
    assert e.value.__cause__ is None and e.value.__suppress_context__


def test_draw_writes_a_record_with_no_computed_stage_that_names_its_reads(tmp_path, monkeypatch):
    results = results_of((p["query_id"], p["configuration"], p["stage"]) for p in pool_of(40, 20))
    args, out, _ = setup("draw", tmp_path, monkeypatch, results=results)
    assert hc.main(args) == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert len(record["pairs"]) == 25 and record["census"] is False
    assert all(set(p) == {"query_id", "configuration"} for p in record["pairs"])
    assert {r["label"] for r in record["reads"]} >= {"seed_file", "attribution_record", "dev_suite"}
    assert any(r["label"] == "attribution_record" and r.get("sha256") == SHA for r in record["reads"])


def test_draw_refuses_a_missing_seed_file_before_any_read(tmp_path, monkeypatch):
    args, out, reads = setup("draw", tmp_path, monkeypatch)
    (tmp_path / "seed.json").unlink()
    with pytest.raises(SystemExit, match="seed file"):
        hc.main(args)
    assert reads == [] and not out.exists()


def test_draw_refuses_an_uncommitted_attribution_record_before_opening_it(tmp_path, monkeypatch):
    args, out, reads = setup("draw", tmp_path, monkeypatch, committed=lambda p: "zz-attr" not in str(p))
    with pytest.raises(SystemExit, match="attribution record .*not committed"):
        hc.main(args)
    assert reads == [] and not out.exists()


# --- sheet --------------------------------------------------------------------------------------


def test_the_sheet_columns_are_exactly_the_ruling(tmp_path, monkeypatch):
    args, out, _ = setup("sheet", tmp_path, monkeypatch)
    assert hc.main(args) == 0
    assert hc.SHEET_COLUMNS == ["row_id", "query", "context", "answering_passages", "stage", "notes"]
    with out.open(newline="", encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == hc.SHEET_COLUMNS


def test_the_sheet_carries_no_hidden_field(tmp_path, monkeypatch):
    args, out, _ = setup("sheet", tmp_path, monkeypatch)
    hc.main(args)
    text = out.read_text(encoding="utf-8")
    for hidden in ("zz-dev-", HOLD, "bm25", "dense", "k=5", "k=10", GF, RM,
                   "correct", "incorrect", "abstained", "cannot_judge"):
        assert hidden not in text
    with out.open(newline="", encoding="utf-8") as fh:
        assert all(r["stage"] == "" and r["notes"] == "" for r in csv.DictReader(fh))


def test_the_answer_text_reaches_no_output(tmp_path, monkeypatch, capsys):
    args, out, _ = setup("sheet", tmp_path, monkeypatch)
    hc.main(args)
    captured = capsys.readouterr()
    for text in (out.read_text(encoding="utf-8"), hc.reads_path(out).read_text(encoding="utf-8"),
                 captured.out, captured.err):
        assert SENT_ANSWER not in text


def test_rows_follow_a_seeded_shuffle_with_opaque_row_ids():
    pairs = as_dicts((q, c) for q in sorted(DEV)[:5] for c in CFG)
    assert hc.row_order(pairs, 3) == hc.row_order(pairs, 3)
    orders = {tuple((p["query_id"], p["configuration"]) for _, p in hc.row_order(pairs, s)) for s in range(1, 6)}
    assert len(orders) > 1
    assert [row_id for row_id, _ in hc.row_order(pairs, 3)] == [str(n) for n in range(1, 21)]


def test_rows_match_answers_through_configuration(tmp_path, monkeypatch):
    args, out, _ = setup("sheet", tmp_path, monkeypatch)
    hc.main(args)
    key = dict(hc.row_order(as_dicts(PAIRS), 1))
    with out.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(PAIRS)
    for r in rows:
        p = key[r["row_id"]]
        assert r["context"] == context_of(p["query_id"], p["configuration"])
        assert r["query"] == QUERY_TEXT[p["query_id"]]


def test_unscoreable_passages_are_left_off_and_a_composite_shows_whole(tmp_path, monkeypatch):
    args, out, _ = setup("sheet", tmp_path, monkeypatch)
    hc.main(args)
    text = out.read_text(encoding="utf-8")
    assert "Excluded composite A." not in text and "zz-doc-0003" not in text
    assert "Composite first.Composite second." in text
    assert "Kept passage." in text


def test_each_passage_is_labelled_with_its_document_id():
    cell = hc.passages_cell(PASSAGES, "zz-dev-01", set())
    assert cell == "[zz-doc-0001] Plain passage one.\n\n[zz-doc-0002] Composite first.Composite second."
    assert hc.passages_cell(PASSAGES, "zz-dev-02", UNSCOREABLE) == "[zz-doc-0004] Kept passage."


def test_sheet_refuses_a_drawn_pair_with_no_matching_answer_with_a_count_only(tmp_path, monkeypatch):
    answers = [a for a in ANSWERS if a["query_id"] != "zz-dev-03"]
    args, out, _ = setup("sheet", tmp_path, monkeypatch, answers=answers)
    with pytest.raises(SystemExit, match=r"1 drawn pair\(s\) with no matching answer") as e:
        hc.main(args)
    assert IDS.search(str(e.value)) is None and not out.exists()


def test_sheet_refuses_a_generation_run_whose_sha256_differs_before_loading_it(tmp_path, monkeypatch):
    args, out, reads = setup("sheet", tmp_path, monkeypatch, gen_sha="b" * 64)
    with pytest.raises(SystemExit, match="sha256"):
        hc.main(args)
    assert "generation" not in reads and not out.exists()


def test_the_sidecar_names_its_reads_and_sha256s_and_holds_no_id(tmp_path, monkeypatch):
    args, out, _ = setup("sheet", tmp_path, monkeypatch)
    hc.main(args)
    side = hc.reads_path(out)
    assert side.name == "sheet-reads.json"
    text = side.read_text(encoding="utf-8")
    assert IDS.search(text) is None
    reads = json.loads(text)["reads"]
    assert {r["label"] for r in reads} >= {"draw_record", "seed_file", "dev_suite", "attribution_record",
                                          "generation_record", "queries_file", "answering_passages"}
    assert all("fields" in r for r in reads)
    assert any(r.get("sha256") == SHA for r in reads)


@pytest.mark.parametrize("existing", ["sheet.csv", "sheet-reads.json"])
def test_sheet_refuses_an_existing_out_or_sidecar_before_any_read(existing, tmp_path, monkeypatch):
    args, _, reads = setup("sheet", tmp_path, monkeypatch)
    (tmp_path / existing).write_text("keep\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="exists"):
        hc.main(args)
    assert reads == [] and (tmp_path / existing).read_text(encoding="utf-8") == "keep\n"


# --- compare ------------------------------------------------------------------------------------


def compare_fixture():
    key = dict(hc.row_order(as_dicts(PAIRS), 1))
    rows = [{"row_id": row_id, "stage": STAGE[(p["query_id"], p["configuration"])]} for row_id, p in key.items()]
    return key, dict(STAGE), rows


def test_a_mismatch_is_counted_when_the_filled_stage_differs():
    key, computed, rows = compare_fixture()
    rows[0]["stage"] = RM if rows[0]["stage"] == GF else GF
    summary = hc.compare(rows, key, computed)
    assert summary["mismatches"] == 1 and len(summary["mismatching_pairs"]) == 1


def test_zero_mismatches_and_distinct_queries_are_reported():
    key, computed, rows = compare_fixture()
    summary = hc.compare(rows, key, computed)
    assert summary["mismatches"] == 0 and summary["n"] == 4 and summary["distinct_queries"] == 3


def test_compare_refuses_an_unfilled_stage_cell():
    key, computed, rows = compare_fixture()
    rows[2]["stage"] = " "
    with pytest.raises(SystemExit, match=r"1 unfilled stage cell"):
        hc.compare(rows, key, computed)


def test_compare_refuses_a_stage_outside_the_two():
    key, computed, rows = compare_fixture()
    rows[1]["stage"] = "residual"
    with pytest.raises(SystemExit, match=r"1 stage value\(s\) outside the two stages"):
        hc.compare(rows, key, computed)


def test_compare_refuses_rows_that_do_not_map_to_the_draw():
    key, computed, rows = compare_fixture()
    with pytest.raises(SystemExit, match=r"1 row id\(s\) missing"):
        hc.compare(rows[1:], key, computed)
    with pytest.raises(SystemExit, match=r"1 row id\(s\) not in the draw"):
        hc.compare(rows + [{"row_id": "999", "stage": GF}], key, computed)


def test_compare_refuses_a_duplicate_row_id():
    key, computed, rows = compare_fixture()
    with pytest.raises(SystemExit, match=r"1 duplicate row id"):
        hc.compare(rows + [dict(rows[0])], key, computed)


def test_compare_refuses_an_uncommitted_sheet_before_any_read(tmp_path, monkeypatch):
    args, out, reads = setup("compare", tmp_path, monkeypatch, committed=lambda p: p.name != "sheet.csv")
    with pytest.raises(SystemExit, match="filled sheet .*not committed"):
        hc.main(args)
    assert reads == [] and not out.exists()


def test_mismatching_pairs_go_to_the_check_file_and_never_to_stdout(tmp_path, monkeypatch, capsys):
    def flip(q, c):
        if (q, c) == PAIRS[0]:
            return RM if STAGE[(q, c)] == GF else GF
        return STAGE[(q, c)]
    args, out, _ = setup("compare", tmp_path, monkeypatch, filled_stage=flip)
    assert hc.main(args) == 0
    check = json.loads(out.read_text(encoding="utf-8"))
    assert check["mismatches"] == 1
    assert [p["query_id"] for p in check["mismatching_pairs"]] == ["zz-dev-01"]
    captured = capsys.readouterr()
    assert IDS.search(captured.out + captured.err) is None


def test_the_check_file_reports_a_census_and_n(tmp_path, monkeypatch):
    args, out, _ = setup("compare", tmp_path, monkeypatch)
    hc.main(args)
    check = json.loads(out.read_text(encoding="utf-8"))
    assert check["census"] is True and check["n"] == 4 and check["mismatches"] == 0
    assert check["distinct_queries"] == 3
    assert {r["label"] for r in check["reads"]} >= {"filled_sheet", "draw_record", "seed_file",
                                                   "dev_suite", "attribution_record"}


# --- every subcommand ---------------------------------------------------------------------------


@pytest.mark.parametrize("sub", ["draw", "sheet", "compare"])
def test_a_non_dev_query_refuses_with_a_count_and_never_the_id(sub, tmp_path, monkeypatch, capsys):
    args, out, _ = setup(sub, tmp_path, monkeypatch, pairs=PAIRS + [(HOLD, CFG[0])])
    with pytest.raises(SystemExit) as e:
        hc.main(args)
    assert re.search(r"\b1\b", str(e.value)) and HOLD not in str(e.value)
    captured = capsys.readouterr()
    assert HOLD not in captured.out + captured.err and not out.exists()


@pytest.mark.parametrize("sub", ["draw", "sheet", "compare"])
def test_stdout_holds_counts_only_and_no_non_dev_text(sub, tmp_path, monkeypatch, capsys):
    args, out, _ = setup(sub, tmp_path, monkeypatch)
    assert hc.main(args) == 0 and out.exists()
    captured = capsys.readouterr()
    for text in (captured.out, captured.err):
        assert IDS.search(text) is None
        assert SENT_ANSWER not in text and SENT_HOLD not in text


@pytest.mark.parametrize("sub", ["draw", "sheet", "compare"])
def test_each_subcommand_refuses_while_a_provider_key_is_reachable_before_any_read(sub, tmp_path, monkeypatch):
    import score_retrieval
    monkeypatch.setattr(score_retrieval, "reachable_keys", lambda *a, **k: ["ANTHROPIC_API_KEY"])
    args, out, reads = setup(sub, tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="provider key") as e:
        hc.main(args)
    assert reads == [] and not out.exists()
    assert IDS.search(str(e.value)) is None


@pytest.mark.parametrize("sub", ["draw", "sheet", "compare"])
def test_each_subcommand_refuses_an_uncommitted_seed_before_any_read(sub, tmp_path, monkeypatch):
    args, out, reads = setup(sub, tmp_path, monkeypatch, committed=lambda p: p.name != "seed.json")
    with pytest.raises(SystemExit, match="seed file .*not committed"):
        hc.main(args)
    assert reads == [] and not out.exists()


@pytest.mark.parametrize("sub", ["draw", "sheet", "compare"])
def test_each_subcommand_refuses_an_existing_out_before_any_read(sub, tmp_path, monkeypatch):
    args, out, reads = setup(sub, tmp_path, monkeypatch)
    out.write_text("keep\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="exists"):
        hc.main(args)
    assert reads == [] and out.read_text(encoding="utf-8") == "keep\n"


def test_a_duplicate_query_id_refuses_with_a_count_only(tmp_path, monkeypatch):
    import pool_candidates as pc
    queries = tmp_path / "queries.jsonl"
    queries.write_text('{"query_id": "zz-dev-01", "query": "Question 01?"}\n' * 2
                       + '{"query_id": "zz-dev-02", "query": "Question 02?"}\n', encoding="utf-8")
    monkeypatch.setattr(pc, "QUERIES_PATH", queries)
    with pytest.raises(SystemExit) as e:
        hc.load_query_text()
    assert re.search(r"\b1\b", str(e.value)) and IDS.search(str(e.value)) is None
    assert e.value.__cause__ is None and e.value.__suppress_context__


def test_a_refusal_inside_load_is_reraised_with_a_fixed_message_and_no_id():
    def refusing_load():
        raise SystemExit(f"label-corrections-post-freeze.jsonl: ('{HOLD}', 'zz-doc-0009') is overridden twice")
    with pytest.raises(SystemExit) as e:
        hc.load_passages(loader=refusing_load)
    assert str(e.value) == hc.LOAD_REFUSED
    assert IDS.search(str(e.value)) is None
    assert e.value.__cause__ is None and e.value.__suppress_context__


def test_the_docstring_usage_names_every_argparse_option():
    parser = hc.build_parser()
    subparsers = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    for name, sub in subparsers.choices.items():
        options = {o for a in sub._actions for o in a.option_strings if o not in ("-h", "--help")}
        line = next(doc_line for doc_line in hc.__doc__.splitlines() if doc_line.strip().startswith(name + " "))
        assert set(re.findall(r"--[a-z][a-z0-9-]*", line)) == options, name
