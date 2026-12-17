"""Fixture tests for scripts/generate.py: the Now #3 generator and its cost enforcement.

No test here reaches the network or imports `anthropic`. A fake client stands in for the
SDK and records every call, so "no call was made" is asserted rather than assumed.

Cost figures are worked by hand at $2.00 / $10.00 per million input / output tokens:
  1,000 in + 200 out            = 0.002 + 0.002            = $0.004
  worst case, 5,000 in + 1,024  = 0.010 + 0.01024          = $0.02024
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import generate as g  # noqa: E402


class FakeMessage:
    def __init__(self, payload: dict):
        self.payload = payload

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self.payload))


class FakeCount:
    def __init__(self, n: int):
        self.input_tokens = n


class FakeMessages:
    def __init__(self, responses, count=5000):
        self.responses = list(responses)
        self.count = count
        self.created: list[dict] = []
        self.counted: list[dict] = []

    def create(self, **request):
        self.created.append(request)
        return FakeMessage(self.responses.pop(0))

    def count_tokens(self, **request):
        self.counted.append(request)
        return FakeCount(self.count)


class FakeClient:
    def __init__(self, responses=(), count=5000):
        self.messages = FakeMessages(responses, count)


def reply(text="An answer [2024-00001].", stop="end_turn", inp=1000, out=200, **extra):
    return {"id": "msg_fixture", "model": g.MODEL, "type": "message", "role": "assistant",
            "content": [{"type": "text", "text": text}], "stop_reason": stop,
            "usage": {"input_tokens": inp, "output_tokens": out}, **extra}


WINDOWS = [("2024-00001", "First window.\nIts second line."), ("2024-00002", "Second window.")]


def item(qid="q001", windows=WINDOWS, k=10):
    return {"query_id": qid, "query": f"Question {qid}?", "system": "bm25", "k": k, "windows": windows}


# --- the request -------------------------------------------------------------------------------


def test_the_request_is_exactly_the_spec():
    r = g.build_request("What is asked?", WINDOWS)
    assert set(r) == {"model", "max_tokens", "thinking", "system", "messages"}
    assert r["model"] == "claude-sonnet-5" and r["max_tokens"] == 1024
    assert r["thinking"] == {"type": "disabled"}
    assert r["system"] == g.SYSTEM_PROMPT
    assert [m["role"] for m in r["messages"]] == ["user"]
    for sampling in ("temperature", "top_p", "top_k"):
        assert sampling not in json.dumps(r)


def test_windows_keep_rank_order_and_their_own_text_and_the_question_comes_last():
    text = g.build_context("What is asked?", WINDOWS)
    first, second = text.index('doc_id="2024-00001"'), text.index('doc_id="2024-00002"')
    assert first < second
    assert "First window.\nIts second line." in text  # the window's own newline survives
    assert text.endswith("Question: What is asked?")
    assert g.build_context("Q", list(reversed(WINDOWS))).index("2024-00002") < \
        g.build_context("Q", list(reversed(WINDOWS))).index("2024-00001")


def test_the_request_hash_is_stable_and_moves_with_any_change():
    a = g.request_hash(g.build_request("Q", WINDOWS))
    assert a == g.request_hash(g.build_request("Q", WINDOWS))
    assert a != g.request_hash(g.build_request("Q", list(reversed(WINDOWS))))
    assert a != g.request_hash(g.build_request("Q?", WINDOWS))


def test_the_prompt_is_frozen_and_both_texts_match_their_pins():
    """Fails if either frozen text is edited: a change is a new freeze, never an edit."""
    p = g.prompt_provenance()
    assert p["prompt_status"] == "frozen"
    assert p["system_prompt_sha256"] == g.FROZEN_SYSTEM_PROMPT_SHA256
    assert p["context_template_sha256"] == g.FROZEN_CONTEXT_TEMPLATE_SHA256
    g.check_frozen()


# --- parsing and cost ---------------------------------------------------------------------------


def test_cost_by_hand():
    assert math.isclose(g.cost_usd({"input_tokens": 1000, "output_tokens": 200}), 0.004)
    assert math.isclose(g.worst_case_cost(5000), 0.02024)


def test_parse_joins_text_and_splits_citations_into_shown_and_unknown():
    msg = reply()
    msg["content"] = [{"type": "text", "text": "Part one [2024-00002]. "},
                      {"type": "text", "text": "Part two [2024-00001] [2024-99999] [2024-00002]."}]
    p = g.parse_response(msg, ["2024-00001", "2024-00002"])
    assert p["answer"] == "Part one [2024-00002]. Part two [2024-00001] [2024-99999] [2024-00002]."
    assert p["cited_doc_ids"] == ["2024-00002", "2024-00001"]
    assert p["cited_unknown_ids"] == ["2024-99999"]
    assert not p["flagged"] and p["stop_details"] is None
    assert math.isclose(p["cost_usd"], 0.004)


def test_a_truncated_answer_and_a_refusal_are_flagged_not_retried():
    assert g.parse_response(reply(stop="max_tokens"), [])["flagged"]
    refusal = g.parse_response(reply(text="", stop="refusal",
                                     stop_details={"type": "refusal", "category": None,
                                                   "explanation": "fixture"}), [])
    assert refusal["flagged"] and refusal["stop_details"]["explanation"] == "fixture"


# --- the replay cache ----------------------------------------------------------------------------


def test_the_cache_serves_a_repeat_request_without_a_call(tmp_path):
    client, cache = FakeClient([reply()]), g.ReplayCache(tmp_path / "replay")
    tracker = g.SpendTracker(6.0)
    first = g.answer_one(item(), client, cache, tracker, 5000)
    again = g.answer_one(item(), client, cache, tracker, 5000)
    assert len(client.messages.created) == 1
    assert not first["from_cache"] and again["from_cache"]
    assert math.isclose(first["spend_usd"], 0.004) and again["spend_usd"] == 0.0
    assert first["answer"] == again["answer"]
    assert first["context"] == g.build_context("Question q001?", WINDOWS) == again["context"]
    assert cache.path(g.build_request("Question q001?", WINDOWS)).parent.name == "claude-sonnet-5"


def test_a_stored_response_is_never_overwritten(tmp_path):
    cache = g.ReplayCache(tmp_path)
    req = g.build_request("Q", WINDOWS)
    cache.put(req, reply())
    with pytest.raises(SystemExit, match="never overwritten"):
        cache.put(req, reply(text="different"))


# --- cost enforcement ----------------------------------------------------------------------------


def test_the_estimate_counts_input_and_assumes_max_tokens_out():
    reqs = [g.build_request("Q1", WINDOWS), g.build_request("Q2", WINDOWS)]
    est = g.estimate(reqs, lambda r: 5000)
    assert est["requests"] == 2 and est["input_tokens"] == 10_000
    assert math.isclose(est["worst_case_usd"], 2 * 0.02024)


@pytest.mark.parametrize("ceiling", [0.0, -1.0, 8.01, 60.0])
def test_a_run_cannot_declare_a_ceiling_above_the_pass_ceiling(ceiling):
    with pytest.raises(g.BudgetExceeded, match="at most \\$8.00"):
        g.preflight(ceiling, 0.0, 0.0)


def test_preflight_refuses_an_estimate_over_the_runs_ceiling():
    with pytest.raises(g.BudgetExceeded, match="exceeds this run's ceiling"):
        g.preflight(1.00, 1.01, 0.0)


def test_preflight_refuses_when_recorded_spend_plus_estimate_passes_sixty():
    with pytest.raises(g.BudgetExceeded, match="would pass the \\$60.00 total"):
        g.preflight(6.00, 0.02, 59.99)
    g.preflight(6.00, 0.02, 59.98)  # exactly $60.00 is not past it


def test_recorded_spend_sums_every_run_record(tmp_path):
    for name, spend in (("a", 0.0), ("b", 1.25), ("c", 2.5)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text(json.dumps({"cost": {"spend_usd": spend}}))
    assert math.isclose(g.recorded_spend(tmp_path), 3.75)


def test_the_real_runs_directory_records_spend_within_the_sixty_dollar_total():
    assert g.recorded_spend() <= 60.0


def test_the_tracker_stops_before_a_call_that_could_cross_one_point_two_times():
    t = g.SpendTracker(ceiling_usd=0.10)          # stops at $0.12
    t.add(0.11)
    with pytest.raises(g.BudgetExceeded, match="next call could take spend"):
        t.check_next(0.02)
    t.check_next(0.01)                             # 0.11 + 0.01 = 0.12, not past it


def test_the_tracker_stops_outright_when_spend_reaches_one_point_two_times():
    t = g.SpendTracker(ceiling_usd=0.10)
    with pytest.raises(g.BudgetExceeded, match="reached"):
        t.add(0.12)


# --- a pass ---------------------------------------------------------------------------------------


def test_a_pass_estimates_first_then_answers_and_records_its_cost(tmp_path):
    client = FakeClient([reply(), reply(text="Not in the passages.")])
    answers, cost = g.generate_pass([item("q001"), item("q002")], client,
                                    g.ReplayCache(tmp_path / "replay"), 6.0, runs_dir=tmp_path / "runs")
    assert len(client.messages.counted) == 2 and len(client.messages.created) == 2
    assert [a["query_id"] for a in answers] == ["q001", "q002"]
    assert cost["model_calls"] == 2 and math.isclose(cost["spend_usd"], 0.008)
    assert cost["stopped"] is None and cost["answered"] == cost["items"] == 2
    assert math.isclose(cost["estimate"]["worst_case_usd"], 2 * 0.02024)


def test_a_second_pass_over_the_same_items_is_free(tmp_path):
    cache = g.ReplayCache(tmp_path / "replay")
    g.generate_pass([item()], FakeClient([reply()]), cache, 6.0, runs_dir=tmp_path / "runs")
    client = FakeClient([])
    answers, cost = g.generate_pass([item()], client, cache, 6.0, runs_dir=tmp_path / "runs")
    assert client.messages.created == [] and client.messages.counted == []
    assert cost["model_calls"] == 0 and cost["spend_usd"] == 0.0 and answers[0]["from_cache"]


def test_an_undercounted_estimate_is_caught_by_the_tracker_and_the_spend_still_recorded(tmp_path):
    """count_tokens says 10 tokens; each call actually costs $0.052. Stops at 1.2 x $0.10."""
    big = dict(inp=1000, out=5000)                 # 0.002 + 0.05 = $0.052 per call
    client = FakeClient([reply(**big), reply(**big), reply(**big)], count=10)
    answers, cost = g.generate_pass([item("q1"), item("q2"), item("q3")], client,
                                    g.ReplayCache(tmp_path / "replay"), 0.10, runs_dir=tmp_path / "runs")
    assert cost["stopped"] and "run stopped" in cost["stopped"]
    assert cost["answered"] == 2 and cost["model_calls"] == 3
    assert math.isclose(cost["spend_usd"], 3 * 0.052)   # the third call's spend is recorded


def test_items_take_the_top_k_windows_from_a_k10_selections_record():
    text = {"D%d" % i: ("w%d " % i) * 20 for i in range(10)}
    sel = {"system": "bm25", "k": 10, "selections": [
        {"query_id": "q1", "rank": r + 1, "doc_id": "D%d" % r, "start_char": 0, "end_char": 6}
        for r in reversed(range(10))]}
    items = g.items_from_selections(sel, 5, {"q1": "Question?"}, text.__getitem__)
    assert [d for d, _ in items[0]["windows"]] == ["D0", "D1", "D2", "D3", "D4"]
    assert items[0]["windows"][0][1] == "w0 w0 " and items[0]["k"] == 5
    with pytest.raises(SystemExit, match="fewer than"):
        g.items_from_selections({**sel, "k": 5}, 10, {"q1": "Q"}, text.__getitem__)


# --- the live path's guards ------------------------------------------------------------------------


def test_the_live_run_refuses_while_the_prompt_is_not_frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(g, "PROMPT_STATUS", "draft")
    with pytest.raises(SystemExit, match="not frozen"):
        g.main(["run", "--system", "bm25", "--k", "10", "--selections", str(tmp_path / "x.json")])


@pytest.mark.parametrize("name, text, which", [
    ("SYSTEM_PROMPT", g.SYSTEM_PROMPT + " ", "system prompt"),
    ("CONTEXT_TEMPLATE", g.CONTEXT_TEMPLATE.replace("Question", "Q"), "context template"),
])
def test_the_live_run_refuses_an_edited_frozen_text(tmp_path, monkeypatch, name, text, which):
    monkeypatch.setattr(g, name, text)
    with pytest.raises(SystemExit, match=f"{which} no longer matches its frozen hash"):
        g.main(["run", "--system", "bm25", "--k", "10", "--selections", str(tmp_path / "x.json")])


def test_importing_the_generator_does_not_import_the_sdk():
    code = ("import sys; sys.path.insert(0, 'scripts'); import generate; "
            "print('anthropic' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent.parent)
    assert out.stdout.strip() == "False", out.stderr


# --- estimate only (MF's ruling of 2026-09-29: estimate, report, then a separate go-ahead) ---------


class NoCreateMessages(FakeMessages):
    def create(self, **request):
        raise AssertionError("estimate-only reached messages.create")


class NoCreateClient:
    def __init__(self, count=5000):
        self.messages = NoCreateMessages([], count)


def _stub_live(monkeypatch, tmp_path, client):
    """Stand-ins for everything the live path imports, so main() runs offline with no SDK."""
    import types

    import answering_passages
    import pool_candidates

    sdk = types.ModuleType("anthropic")
    sdk.Anthropic = lambda: client
    monkeypatch.setitem(sys.modules, "anthropic", sdk)
    monkeypatch.setattr(answering_passages, "doc_text", lambda doc_id: "window text " * 5)
    monkeypatch.setattr(pool_candidates, "load_queries",
                        lambda path: [{"query_id": "q001", "query": "Question?"}])
    monkeypatch.setattr(g, "ROOT", tmp_path)
    monkeypatch.setattr(g, "RUNS", tmp_path / "runs")
    sel = tmp_path / "sel.json"
    sel.write_text(json.dumps({"system": "bm25", "k": 10, "selections": [
        {"query_id": "q001", "rank": 1, "doc_id": "2024-00001", "start_char": 0, "end_char": 12}]}))
    return sel


def _stub_live_dense(monkeypatch, tmp_path, client):
    """_stub_live, then its sel.json rewritten as a dense record with the dense selection
    record's full entry keys, for the same query, document and offsets."""
    sel = _stub_live(monkeypatch, tmp_path, client)
    sel.write_text(json.dumps({"system": "dense", "k": 10, "selections": [
        {"query_id": "q001", "rank": 1, "doc_id": "2024-00001", "start_char": 0, "end_char": 12,
         "start_word": 0, "end_word": 2, "n_windows": 1, "window_index": 0, "score": 0.5,
         "system": "dense"}]}))
    return sel


def test_estimate_only_counts_tokens_and_never_creates_a_message(tmp_path):
    client = NoCreateClient()
    report = g.estimate_pass([item("q001"), item("q002")], client, g.ReplayCache(tmp_path / "replay"),
                             6.0, runs_dir=tmp_path / "runs")
    assert len(client.messages.counted) == 2 and client.messages.created == []
    assert report["preflight"] == "pass" and report["ceiling_usd"] == 6.0
    assert report["items"] == report["uncached"] == 2
    assert math.isclose(report["estimate"]["worst_case_usd"], 2 * 0.02024)
    assert not (tmp_path / "replay").exists() and not (tmp_path / "runs").exists()


def test_estimate_only_matches_the_estimate_a_real_pass_makes(tmp_path):
    items = [item("q001"), item("q002")]
    report = g.estimate_pass(items, NoCreateClient(), g.ReplayCache(tmp_path / "a"), 6.0,
                             runs_dir=tmp_path / "runs")
    _, cost = g.generate_pass(items, FakeClient([reply(), reply()]), g.ReplayCache(tmp_path / "b"),
                              6.0, runs_dir=tmp_path / "runs")
    assert report["estimate"] == cost["estimate"]


def test_estimate_only_reports_a_refusal_instead_of_spending(tmp_path):
    client = NoCreateClient()
    report = g.estimate_pass([item()], client, g.ReplayCache(tmp_path / "replay"), 0.01,
                             runs_dir=tmp_path / "runs")
    assert report["preflight"].startswith("refused: worst-case estimate")
    assert client.messages.created == []


def test_the_estimate_only_flag_cannot_fall_through_to_spending(tmp_path, monkeypatch, capsys):
    client = NoCreateClient()
    sel = _stub_live(monkeypatch, tmp_path, client)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-not-a-key")

    def fell_through(*args, **kwargs):
        raise AssertionError("--estimate-only fell through to generate_pass")

    monkeypatch.setattr(g, "generate_pass", fell_through)
    rc = g.main(["run", "--system", "bm25", "--k", "5", "--selections", str(sel), "--estimate-only"])
    assert rc == 0 and len(client.messages.counted) == 1 and client.messages.created == []
    assert not (tmp_path / "runs").exists()
    out = capsys.readouterr().out
    assert '"preflight": "pass"' in out and "no message was created" in out


def test_the_estimate_only_flag_fails_closed_without_a_key(tmp_path, monkeypatch):
    client = NoCreateClient()
    sel = _stub_live(monkeypatch, tmp_path, client)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="no ANTHROPIC_API_KEY in this process's environment"):
        g.main(["run", "--system", "bm25", "--k", "5", "--selections", str(sel), "--estimate-only"])
    assert client.messages.counted == [] and client.messages.created == []


def test_run_without_the_flag_still_generates_and_records_its_selections_hash(tmp_path, monkeypatch):
    import hashlib

    client = FakeClient([reply()])
    sel = _stub_live(monkeypatch, tmp_path, client)
    rc = g.main(["run", "--system", "bm25", "--k", "5", "--selections", str(sel)])
    assert rc == 0 and len(client.messages.counted) == 1 and len(client.messages.created) == 1
    record = json.loads(next((tmp_path / "runs").glob("*/run.json")).read_text())
    assert record["selections_sha256"] == hashlib.sha256(sel.read_bytes()).hexdigest()


def test_the_live_run_accepts_dense_with_a_dense_selections_record(tmp_path, monkeypatch):
    import hashlib

    client = FakeClient([reply()])
    sel = _stub_live_dense(monkeypatch, tmp_path, client)
    rc = g.main(["run", "--system", "dense", "--k", "5", "--selections", str(sel)])
    assert rc == 0 and len(client.messages.counted) == 1 and len(client.messages.created) == 1
    record = json.loads(next((tmp_path / "runs").glob("*/run.json")).read_text())
    assert record["system"] == "dense"
    assert record["selections_sha256"] == hashlib.sha256(sel.read_bytes()).hexdigest()


def test_the_dense_estimate_only_run_passes_the_guards_and_creates_no_message(
        tmp_path, monkeypatch, capsys):
    client = NoCreateClient()
    sel = _stub_live_dense(monkeypatch, tmp_path, client)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-not-a-key")

    def fell_through(*args, **kwargs):
        raise AssertionError("--estimate-only fell through to generate_pass")

    monkeypatch.setattr(g, "generate_pass", fell_through)
    rc = g.main(["run", "--system", "dense", "--k", "5", "--selections", str(sel), "--estimate-only"])
    assert rc == 0 and len(client.messages.counted) == 1 and client.messages.created == []
    assert not (tmp_path / "runs").exists()
    out = capsys.readouterr().out
    assert '"preflight": "pass"' in out and "no message was created" in out


def test_the_live_run_refuses_dense_against_a_bm25_selections_record(tmp_path, monkeypatch):
    client = NoCreateClient()
    sel = _stub_live(monkeypatch, tmp_path, client)
    with pytest.raises(SystemExit, match="holds bm25 selections, not dense"):
        g.main(["run", "--system", "dense", "--k", "5", "--selections", str(sel)])
    assert client.messages.counted == [] and client.messages.created == []


def test_the_live_run_refuses_bm25_against_a_dense_selections_record(tmp_path, monkeypatch):
    client = NoCreateClient()
    sel = _stub_live_dense(monkeypatch, tmp_path, client)
    with pytest.raises(SystemExit, match="holds dense selections, not bm25"):
        g.main(["run", "--system", "bm25", "--k", "5", "--selections", str(sel)])
    assert client.messages.counted == [] and client.messages.created == []
