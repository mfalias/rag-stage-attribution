"""Build step 10: the generation client and its guard (endpoint spec §10).

Tests 1 to 42, with 3b, 4b, 6b, 9b, 10b, 10c, 12b, 12c, 23b, 36b, 38a to 38n, and 43a to 43e, against
scripts/endpoint_generate.py and endpoint_guard.install_generation_client. Synthetic
fixtures only, with neutral tokens. FakeClient makes the calls generate.py makes:
messages.count_tokens(model=, system=, messages=, thinking=) returning an object with
input_tokens, and messages.create(**request) returning an object with to_dict().
FakeEndpoint stands in for the keyless endpoint. No test imports anthropic, reaches a
non-loopback address, reads a real key, or reads under data/ or runs/.
"""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import endpoint_generate as egen  # noqa: E402
import endpoint_guard as eg  # noqa: E402
import endpoint_run as er  # noqa: E402  (test 42 only)
import generate  # noqa: E402

FIXTURE_KEY = "kilo-fixture-not-a-key"
TEST_NET = "192.0.2.1"        # RFC 5737 TEST-NET-1, documentation only, never routed
TEST_NET_OTHER = "192.0.2.2"
PROVIDER = "provider.invalid"
PORT = 18001
RUN_ID = "2026-01-01-endpoint-gen-bm25-k10-dev"
QUERIES = {"q-alpha": "alpha question text", "q-bravo": "bravo question text"}
DOCS = [f"kilo-{n:02d}" for n in range(1, 13)]
RANKS = {"q-alpha": DOCS[0:10], "q-bravo": DOCS[2:12]}
WINDOW = (0, 24)

# Test 33: generate.main()'s record fields, quoted from its record dict (symbol
# generate.main, commit bfc65f3). **prompt_provenance() expands to prompt_status,
# system_prompt_sha256 and context_template_sha256.
#
#     record = {
#         "run_id": run_id, "spec": "docs/attribution-spec.md §3",
#         "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
#         "system": args.system, "k": args.k, "model": MODEL, "max_tokens": MAX_TOKENS,
#         "thinking": THINKING, **prompt_provenance(),
#         "selections_sha256": hashlib.sha256(args.selections.read_bytes()).hexdigest(),
#         "cost": cost, "answers": answers,
#     }
GENERATE_RECORD_FIELDS = [
    "run_id", "spec", "created_utc", "system", "k", "model", "max_tokens", "thinking",
    "prompt_status", "system_prompt_sha256", "context_template_sha256",
    "selections_sha256", "cost", "answers",
]
ENDPOINT_RECORD_FIELDS = ["endpoint_port", "endpoint_versions", "ranking_check",
                          "guard_blocked", "checks"]

# generate.py's own refusal wording, which the client's output never carries.
GENERATE_MESSAGES = {
    "frozen": "no longer matches its frozen hash",
    "ceiling": "exceeds this run's ceiling",
    "total": "would pass the",
    "range": "a run's ceiling must be above",
    "stopped": "); run stopped",
}


# --- fakes ---------------------------------------------------------------------------------


class FakeMessage:
    def __init__(self, data: dict) -> None:
        self._data = data

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self._data))


class FakeMessages:
    def __init__(self, counted: int = 100, used_input: int = 100, used_output: int = 50) -> None:
        self.counted, self.used_input, self.used_output = counted, used_input, used_output
        self.count_calls: list[dict] = []
        self.create_calls: list[dict] = []

    def count_tokens(self, *, model, system, messages, thinking):
        self.count_calls.append({"model": model, "system": system, "messages": messages,
                                 "thinking": thinking})
        return SimpleNamespace(input_tokens=self.counted)

    def create(self, **request):
        self.create_calls.append(request)
        return FakeMessage({
            "id": f"msg-alpha-{len(self.create_calls):03d}", "model": request["model"],
            "content": [{"type": "text", "text": "alpha answer"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": self.used_input, "output_tokens": self.used_output},
        })


class FakeClient:
    def __init__(self, **kw) -> None:
        self.messages = FakeMessages(**kw)


class FakeEndpoint:
    def __init__(self, events: list) -> None:
        self.events = events
        self.ranks = {q: list(ids) for q, ids in RANKS.items()}
        self.refuse: set[str] = set()
        self.rank_calls: list[tuple] = []
        self.versions_body = {"side": "host", "code_commit": "0" * 40}

    def versions(self) -> dict:
        self.events.append("versions")
        return dict(self.versions_body)

    def rank(self, system: str, query_id: str, text: str) -> dict[int, list[str]]:
        self.events.append("rank")
        self.rank_calls.append((system, query_id, text))
        if query_id in self.refuse:
            raise egen.EndpointRefused()
        ids = list(self.ranks[query_id])
        return {k: ids[:k] for k in egen.KS}


# --- fixtures and helpers --------------------------------------------------------------------


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean_env() -> dict[str, str]:
    """A subprocess environment with no provider key in it."""
    return {"PATH": os.environ.get("PATH", ""), "PYTHONUTF8": "1"}


def _write_manifest(path: Path, tree: Path, drop=(), extra=None) -> None:
    """endpoint_startup.check_corpus_tree's shape."""
    docs = [{"id": d, "sha256": _sha((tree / f"{d}.txt").read_bytes())}
            for d in DOCS if d not in drop]
    docs += [{"id": d, "sha256": s} for d, s in (extra or {}).items()]
    path.write_text(json.dumps({"documents": docs}), encoding="utf-8")


def _write_dev(path: Path, queries: dict) -> None:
    """pool_candidates.load_queries' format: one JSON object per line."""
    path.write_text("".join(json.dumps({"query_id": q, "query": t}) + "\n"
                            for q, t in queries.items()), encoding="utf-8")


def _write_step(step: Path, dev: Path, sha: str | None = None) -> None:
    """endpoint_startup.expected_sha256's shape for ("output", "sha256")."""
    step.write_text(json.dumps({"outcome": "completed",
                                "output": {"sha256": sha or _sha(dev.read_bytes())}}),
                    encoding="utf-8")


def _write_selections(path: Path, system: str, k: int, ranks: dict) -> None:
    rows = [{"query_id": q, "doc_id": d, "rank": r, "start_char": WINDOW[0], "end_char": WINDOW[1]}
            for q, ids in ranks.items() for r, d in enumerate(ids[:k], 1)]
    path.write_text(json.dumps({"system": system, "k": k, "selections": rows}), encoding="utf-8")


@pytest.fixture(autouse=True)
def restore_socket_module():
    saved = (socket.socket, socket.create_connection, socket.getaddrinfo)
    yield
    socket.socket, socket.create_connection, socket.getaddrinfo = saved


@pytest.fixture
def world(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    for d in DOCS:
        (tree / f"{d}.txt").write_text(f"{d} window text, then the rest of {d}.\n", encoding="utf-8")
    manifest = tmp_path / "corpus-manifest.json"
    _write_manifest(manifest, tree)
    dev = tmp_path / "dev-queries.jsonl"
    _write_dev(dev, QUERIES)
    step = tmp_path / "dev-queries-step.json"
    _write_step(step, dev)
    config = tmp_path / "generate-config.json"
    config.write_text(json.dumps({"corpus_tree": str(tree), "corpus_manifest": str(manifest),
                                  "dev_queries": str(dev), "dev_queries_step_record": str(step)}),
                      encoding="utf-8")
    selections = tmp_path / "selections.json"
    _write_selections(selections, "bm25", 10, RANKS)
    runs = tmp_path / "runs"
    runs.mkdir()
    events: list = []
    return SimpleNamespace(
        tmp=tmp_path, tree=tree, manifest=manifest, dev=dev, step=step, config=config,
        selections=selections, runs=runs, cache=tmp_path / "replay", events=events,
        environ={"ANTHROPIC_API_KEY": FIXTURE_KEY, egen.CONFIG_ENV: str(config)},
        client=FakeClient(), endpoint=FakeEndpoint(events), blocked=0, factories=[],
        guard_ports=[],
    )


def _run(w, *extra, run_id=RUN_ID, system="bm25", k=10) -> int:
    argv = ["--port", str(PORT), "--system", system, "--k", str(k),
            "--selections", str(w.selections), "--run-id", run_id, *extra]

    def client_factory():
        w.factories.append("client")
        return w.client

    def endpoint_factory(port):
        w.factories.append("endpoint")
        return w.endpoint

    def install_guard(port):
        w.events.append("guard")
        w.guard_ports.append(port)

    return egen.run(argv, environ=w.environ, client_factory=client_factory,
                    endpoint_factory=endpoint_factory, install_guard=install_guard,
                    blocked_count=lambda: w.blocked, runs_dir=w.runs, cache_root=w.cache)


def _output(capsys) -> str:
    captured = capsys.readouterr()
    return captured.out + captured.err


def _nothing_written(w) -> bool:
    return list(w.runs.iterdir()) == []


def _record(w, run_id=RUN_ID) -> dict:
    return json.loads((w.runs / run_id / "run.json").read_text(encoding="utf-8"))


def _windows(w, q, k=10) -> list[tuple[str, str]]:
    return [(d, (w.tree / f"{d}.txt").read_text(encoding="utf-8")[WINDOW[0]:WINDOW[1]])
            for d in RANKS[q][:k]]


# --- §10.3 steps 1 to 5 --------------------------------------------------------------------


@pytest.mark.parametrize("mode", [[], ["--estimate-only"]])
def test_01_no_api_key_refuses_before_any_client_or_endpoint(world, capsys, mode):
    del world.environ["ANTHROPIC_API_KEY"]
    assert _run(world, *mode) == 2
    assert egen.LABEL_NO_KEY in _output(capsys)
    assert world.factories == [] and world.events == []
    assert _nothing_written(world)


def test_02_an_auth_token_alongside_the_key_refuses(world, capsys):
    world.environ["ANTHROPIC_AUTH_TOKEN"] = FIXTURE_KEY
    assert _run(world) == 2
    assert egen.LABEL_AUTH_TOKEN_SET in _output(capsys)
    assert world.factories == []


def test_03_a_base_url_refuses(world, capsys):
    world.environ["ANTHROPIC_BASE_URL"] = "https://provider.invalid"
    assert _run(world) == 2
    assert egen.LABEL_BASE_URL_SET in _output(capsys)
    assert world.factories == []


@pytest.mark.parametrize("name", ["ANTHROPIC_CUSTOM_HEADERS", "ANTHROPIC_LOG"])
def test_03b_an_sdk_variable_that_changes_a_request_refuses(world, capsys, name):
    label = {"ANTHROPIC_CUSTOM_HEADERS": egen.LABEL_CUSTOM_HEADERS_SET,
             "ANTHROPIC_LOG": egen.LABEL_LOG_SET}[name]
    world.environ[name] = {"ANTHROPIC_CUSTOM_HEADERS": "x-kilo: alpha",
                           "ANTHROPIC_LOG": "debug"}[name]
    assert _run(world) == 2
    assert label in _output(capsys)
    assert world.factories == [] and world.events == []
    assert _nothing_written(world)


@pytest.mark.parametrize("case", ["unset", "relative", "missing_key"])
def test_04_a_bad_config_refuses_under_its_label(world, capsys, case):
    if case == "unset":
        del world.environ[egen.CONFIG_ENV]
        label = egen.LABEL_CONFIG_UNSET
    elif case == "relative":
        world.environ[egen.CONFIG_ENV] = "generate-config.json"
        label = egen.LABEL_CONFIG_RELATIVE
    else:
        cfg = json.loads(world.config.read_text(encoding="utf-8"))
        del cfg["dev_queries_step_record"]
        world.config.write_text(json.dumps(cfg), encoding="utf-8")
        label = egen.LABEL_CONFIG_KEY
    assert _run(world) == 2
    assert label in _output(capsys)
    assert world.factories == [] and world.events == []


@pytest.mark.parametrize("case", ["missing_file", "not_json"])
def test_04b_a_config_that_cannot_be_read_refuses(world, capsys, case):
    if case == "missing_file":
        world.environ[egen.CONFIG_ENV] = str(world.tmp / "no-such-config.json")
    else:
        world.config.write_text("{kilo", encoding="utf-8")
    assert _run(world) == 2
    out = _output(capsys)
    assert egen.LABEL_CONFIG_UNREADABLE in out
    assert str(world.tmp) not in out
    assert world.factories == [] and world.events == []


def test_05_a_frozen_text_mismatch_refuses_under_the_clients_label(world, capsys, monkeypatch):
    monkeypatch.setattr(generate, "SYSTEM_PROMPT", generate.SYSTEM_PROMPT + " bravo")
    assert _run(world) == 2
    out = _output(capsys)
    assert egen.LABEL_NOT_FROZEN in out
    assert GENERATE_MESSAGES["frozen"] not in out
    assert world.factories == [] and world.events == []


@pytest.mark.parametrize("bad", ["", ".alpha", "alpha..bravo", "alpha/bravo", "a" * 101])
def test_06_a_refused_run_id_refuses(world, capsys, bad):
    assert _run(world, run_id=bad) == 2
    assert egen.LABEL_RUN_ID in _output(capsys)
    assert _nothing_written(world)


@pytest.mark.parametrize("system", ["bm25", "dense"])
@pytest.mark.parametrize("k", [5, 10])
def test_06b_the_plan_8a_run_id_form_is_accepted(system, k):
    run_id = f"2026-12-10-endpoint-gen-{system}-k{k}-dev"
    assert egen.check_run_id(run_id) == run_id


def test_07_an_existing_run_directory_refuses(world, capsys):
    (world.runs / RUN_ID).mkdir()
    assert _run(world) == 2
    assert egen.LABEL_RUN_DIR_EXISTS in _output(capsys)
    assert list((world.runs / RUN_ID).iterdir()) == []


def test_08_a_selections_record_for_another_system_refuses(world, capsys):
    assert _run(world, system="dense", run_id="2026-01-01-endpoint-gen-dense-k10-dev") == 2
    assert egen.LABEL_SELECTIONS_SYSTEM in _output(capsys)


def test_09_a_selections_record_ranking_to_fewer_than_k_refuses(world, capsys):
    _write_selections(world.selections, "bm25", 5, RANKS)
    assert _run(world) == 2
    assert egen.LABEL_SELECTIONS_K in _output(capsys)


@pytest.mark.parametrize("case", ["missing_file", "not_json", "missing_field"])
def test_09b_a_selections_record_that_cannot_be_read_refuses(world, capsys, case):
    if case == "missing_file":
        world.selections.unlink()
    elif case == "not_json":
        world.selections.write_text("{kilo", encoding="utf-8")
    else:
        record = json.loads(world.selections.read_text(encoding="utf-8"))
        del record["selections"][0]["doc_id"]
        world.selections.write_text(json.dumps(record), encoding="utf-8")
    assert _run(world) == 2
    out = _output(capsys)
    assert egen.LABEL_SELECTIONS_UNREADABLE in out
    assert str(world.tmp) not in out
    assert world.factories == [] and world.events == []


# --- §10.3 steps 6 and 8: dev query texts and rankings ------------------------------------


@pytest.mark.parametrize("case", ["match", "mismatch"])
def test_10_the_dev_query_hash_check_prints_its_result_and_no_hash(world, capsys, case):
    real = _sha(world.dev.read_bytes())
    recorded = real if case == "match" else "0" * 64
    _write_step(world.step, world.dev, recorded)
    code = _run(world)
    out = _output(capsys)
    assert real not in out and "0" * 64 not in out
    if case == "match":
        assert code == 0 and egen.LABEL_DEV_HASH_MATCH in out
    else:
        assert code == 2 and egen.LABEL_DEV_HASH in out
        assert world.events == [] and _nothing_written(world)


@pytest.mark.parametrize("case", ["no_outcome", "not_a_sha256", "uppercase"])
def test_10b_a_step_record_that_did_not_complete_or_holds_no_sha256_refuses(world, capsys, case):
    real = _sha(world.dev.read_bytes())
    record = {
        "no_outcome": {"output": {"sha256": real}},
        "not_a_sha256": {"outcome": "completed", "output": {"sha256": "not-a-sha256"}},
        "uppercase": {"outcome": "completed", "output": {"sha256": real.upper()}},
    }[case]
    world.step.write_text(json.dumps(record), encoding="utf-8")
    assert _run(world) == 2
    out = _output(capsys)
    assert egen.LABEL_STEP_RECORD in out
    assert real not in out and real.upper() not in out
    assert world.events == []


@pytest.mark.parametrize("case", ["duplicate", "missing_field", "not_json", "empty"])
def test_10c_a_dev_query_file_out_of_shape_refuses_naming_no_id_or_path(world, capsys, case):
    lines = {
        "duplicate": [json.dumps({"query_id": "q-alpha", "query": QUERIES["q-alpha"]})] * 2,
        "missing_field": [json.dumps({"query_id": "q-alpha"})],
        "not_json": ["{q-alpha"],
        "empty": ["// a comment line", ""],
    }[case]
    world.dev.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_step(world.step, world.dev)
    assert _run(world) == 2
    out = _output(capsys)
    label = egen.LABEL_DEV_DUPLICATES if case == "duplicate" else egen.LABEL_DEV_SHAPE
    assert label in out
    assert "q-alpha" not in out and str(world.dev) not in out
    assert world.events == []


def test_11_a_selected_query_with_no_dev_text_refuses(world, capsys):
    _write_dev(world.dev, {"q-alpha": QUERIES["q-alpha"]})
    _write_step(world.step, world.dev)
    assert _run(world) == 2
    assert egen.LABEL_NO_DEV_TEXT in _output(capsys)
    assert world.events == []


def test_12_the_text_sent_to_rank_is_the_dev_files_text(world):
    assert _run(world) == 0
    assert sorted(world.endpoint.rank_calls) == [("bm25", q, QUERIES[q]) for q in sorted(QUERIES)]


def test_12b_dev_texts_are_stripped_and_comment_and_blank_lines_skipped(world):
    world.dev.write_text(
        "// a comment line\n\n"
        + "".join(json.dumps({"query_id": f"  {q} ", "query": f"  {t}\t"}) + "\n"
                  for q, t in QUERIES.items()),
        encoding="utf-8")
    _write_step(world.step, world.dev)
    assert _run(world) == 0
    assert sorted(world.endpoint.rank_calls) == [("bm25", q, QUERIES[q]) for q in sorted(QUERIES)]


DEV_FILES = {
    "plain": (b'{"query_id": "q-alpha", "query": "alpha question text"}\n'
              b'{"query_id": "q-bravo", "query": "bravo question text"}\n'),
    "comments_and_blanks": (b'// a comment line\n\n'
                            b'{"query_id": "q-alpha", "query": "alpha question text"}\n   \n'),
    "whitespace": b'{"query_id": "  q-alpha ", "query": "\\talpha question text  "}\n',
    "crlf": (b'{"query_id": "q-alpha", "query": "alpha question text"}\r\n'
             b'{"query_id": "q-bravo", "query": "bravo question text"}\r\n'),
    "non_ascii": '{"query_id": "q-kilo", "query": "kilo café question — text"}\n'.encode("utf-8"),
}


@pytest.mark.parametrize("name", sorted(DEV_FILES))
def test_12c_the_dev_file_parse_matches_pool_candidates_load_queries(tmp_path, name):
    path = tmp_path / "dev-queries.jsonl"
    path.write_bytes(DEV_FILES[name])
    code = (
        "import json, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
        "import pool_candidates as pc; "
        "print(json.dumps(pc.load_queries(Path(sys.argv[2]))))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPTS), str(path)],
        capture_output=True, text=True, encoding="utf-8", check=True, env=_clean_env(),
        cwd=tmp_path,
    )
    theirs = json.loads(out.stdout.strip().splitlines()[-1])
    assert egen.parse_dev_queries(path.read_bytes()) == {r["query_id"]: r["query"] for r in theirs}


def test_13_equal_rankings_build_items_in_rank_order(world):
    assert _run(world) == 0
    shown = {a["query_id"]: a["shown_doc_ids"] for a in _record(world)["answers"]}
    assert shown == {q: RANKS[q][:10] for q in RANKS}


def test_14_a_ranking_mismatch_on_one_query_refuses_before_any_model_call(world, capsys):
    world.endpoint.ranks["q-bravo"] = list(reversed(RANKS["q-bravo"]))
    assert _run(world) == 2
    assert egen.LABEL_RANKING_MISMATCH in _output(capsys)
    assert world.client.messages.count_calls == [] and world.client.messages.create_calls == []
    assert _nothing_written(world)


def test_15_an_endpoint_refusal_on_one_query_refuses_the_run(world, capsys):
    world.endpoint.refuse = {"q-bravo"}
    assert _run(world) == 2
    assert egen.LABEL_ENDPOINT_REFUSED in _output(capsys)
    assert world.client.messages.create_calls == []


def test_16_k5_uses_the_first_five_windows_of_the_k10_record(world):
    run_id = "2026-01-01-endpoint-gen-bm25-k5-dev"
    assert _run(world, k=5, run_id=run_id) == 0
    shown = {a["query_id"]: a["shown_doc_ids"] for a in _record(world, run_id)["answers"]}
    assert shown == {q: RANKS[q][:5] for q in RANKS}


# --- §10.12: doc_text, and §10.3 step 9: the shown documents -------------------------------


def test_17_doc_text_equals_read_text_on_crlf_and_lone_cr(tmp_path):
    path = tmp_path / "kilo-crlf.txt"
    path.write_bytes(b"alpha\r\nbravo\rkilo\n")
    assert egen.doc_text(tmp_path, "kilo-crlf") == path.read_text(encoding="utf-8")


def test_18_doc_text_equals_read_text_on_non_ascii(tmp_path):
    path = tmp_path / "kilo-utf8.txt"
    path.write_bytes("kilo é ü — ✓\n".encode("utf-8"))
    assert egen.doc_text(tmp_path, "kilo-utf8") == path.read_text(encoding="utf-8")


def test_19_invalid_utf8_raises_in_doc_text_and_refuses_a_run(world, capsys):
    (world.tmp / "kilo-bad.txt").write_bytes(b"kilo \xff\xfe")
    with pytest.raises(UnicodeDecodeError):
        egen.doc_text(world.tmp, "kilo-bad")
    (world.tree / "kilo-03.txt").write_bytes(b"kilo-03 window text \xff\xfe\n")
    _write_manifest(world.manifest, world.tree)
    assert _run(world) == 2
    out = _output(capsys)
    assert egen.LABEL_DOC_NOT_UTF8 in out and "kilo-03" not in out


def test_20_a_missing_shown_document_refuses_naming_no_id_or_path(world, capsys):
    (world.tree / "kilo-03.txt").unlink()
    with pytest.raises(egen.Abort) as exc:
        egen.doc_text(world.tree, "kilo-03")
    assert str(exc.value) == egen.LABEL_DOC_MISSING
    assert _run(world) == 2
    out = _output(capsys)
    assert egen.LABEL_DOC_MISSING in out
    assert "kilo-03" not in out and str(world.tree) not in out


def test_21_windows_come_from_the_configured_tree(world):
    assert _run(world) == 0
    context = {a["query_id"]: a["context"] for a in _record(world)["answers"]}
    for q in RANKS:
        for _, window in _windows(world, q):
            assert window in context[q]


def test_22_a_shown_document_off_its_manifest_hash_refuses_before_the_estimate(world, capsys):
    (world.tree / "kilo-04.txt").write_text("kilo-04 changed after the manifest\n", encoding="utf-8")
    assert _run(world) == 2
    assert egen.LABEL_DOC_MISMATCH in _output(capsys)
    assert world.client.messages.count_calls == []


def test_23_a_shown_document_absent_from_the_manifest_refuses(world, capsys):
    _write_manifest(world.manifest, world.tree, drop={"kilo-05"})
    assert _run(world) == 2
    assert egen.LABEL_DOC_NOT_IN_MANIFEST in _output(capsys)


@pytest.mark.parametrize("case", ["shape", "duplicate"])
def test_23b_a_corpus_manifest_out_of_shape_or_with_duplicate_ids_refuses(world, capsys, case):
    if case == "shape":
        world.manifest.write_text(json.dumps({"documents": [["kilo-01", "0" * 64]]}),
                                  encoding="utf-8")
    else:
        docs = json.loads(world.manifest.read_text(encoding="utf-8"))["documents"]
        world.manifest.write_text(json.dumps({"documents": docs + docs[:1]}), encoding="utf-8")
    assert _run(world) == 2
    assert egen.LABEL_MANIFEST_SHAPE in _output(capsys)
    assert world.client.messages.count_calls == []


def test_24_a_document_not_shown_is_not_checked(world):
    (world.tree / "kilo-99.txt").write_text("kilo-99\n", encoding="utf-8")
    _write_manifest(world.manifest, world.tree, extra={"kilo-99": "0" * 64})
    assert _run(world) == 0


def test_25_each_shown_document_is_opened_once(world, monkeypatch):
    counts: dict[str, int] = {}
    real_open = io.open

    def counting(file, *a, **k):
        if isinstance(file, (str, os.PathLike)) and Path(os.fspath(file)).parent == world.tree:
            name = Path(os.fspath(file)).name
            counts[name] = counts.get(name, 0) + 1
        return real_open(file, *a, **k)

    monkeypatch.setattr(io, "open", counting)
    monkeypatch.setattr(builtins, "open", counting)
    assert _run(world) == 0
    assert set(counts) == {f"{d}.txt" for q in RANKS for d in RANKS[q][:10]}
    assert set(counts.values()) == {1}


# --- §10.4: spend --------------------------------------------------------------------------


def test_26_estimate_only_counts_tokens_creates_nothing_and_writes_nothing(world, capsys):
    assert _run(world, "--estimate-only") == 0
    assert len(world.client.messages.count_calls) == len(RANKS)
    assert world.client.messages.create_calls == []
    assert egen.LABEL_ESTIMATE_PASS in _output(capsys)
    assert _nothing_written(world)


def test_27_estimate_only_with_preflight_refused_exits_1_under_the_clients_label(world, capsys):
    assert _run(world, "--estimate-only", "--ceiling", "0.01") == 1
    out = _output(capsys)
    assert egen.LABEL_ESTIMATE_REFUSED in out
    assert GENERATE_MESSAGES["ceiling"] not in out
    assert _nothing_written(world)


def test_28_live_estimate_above_the_ceiling_refuses_under_the_clients_label(world, capsys):
    assert _run(world, "--ceiling", "0.01") == 2
    out = _output(capsys)
    assert egen.LABEL_PREFLIGHT_REFUSED in out
    assert GENERATE_MESSAGES["ceiling"] not in out
    assert world.client.messages.create_calls == []
    assert _nothing_written(world)


def test_29_recorded_spend_plus_estimate_above_the_total_refuses(world, capsys):
    prior = world.runs / "prior-alpha"
    prior.mkdir()
    (prior / "run.json").write_text(json.dumps({"cost": {"spend_usd": 59.99}}), encoding="utf-8")
    assert _run(world) == 2
    out = _output(capsys)
    assert egen.LABEL_PREFLIGHT_REFUSED in out
    assert GENERATE_MESSAGES["total"] not in out
    assert world.client.messages.create_calls == []
    assert sorted(p.name for p in world.runs.iterdir()) == ["prior-alpha"]


def test_30_a_ceiling_above_the_pass_ceiling_refuses(world, capsys):
    assert _run(world, "--ceiling", "8.01") == 2
    out = _output(capsys)
    assert egen.LABEL_PREFLIGHT_REFUSED in out
    assert GENERATE_MESSAGES["range"] not in out
    assert world.client.messages.create_calls == []


def test_31_cached_items_make_no_call_and_cost_nothing(world):
    cache = generate.ReplayCache(world.cache)
    for q in RANKS:
        request = generate.build_request(QUERIES[q], _windows(world, q))
        cache.put(request, FakeClient().messages.create(**request).to_dict())
    assert _run(world) == 0
    assert world.client.messages.create_calls == []
    cost = _record(world)["cost"]
    assert cost["spend_usd"] == 0.0 and cost["model_calls"] == 0


def test_32_a_tracker_stop_writes_the_record_and_exits_1(world, capsys):
    # Estimate 2 x $0.01044 = $0.02088 <= $0.021; call 1 costs $0.02024 (5,000 in, 1,024 out),
    # so call 2's check, $0.02024 + $0.01044, passes the $0.0252 kill line.
    world.client = FakeClient(counted=100, used_input=5000, used_output=1024)
    assert _run(world, "--ceiling", "0.021") == 1
    out = _output(capsys)
    assert egen.LABEL_STOPPED in out
    assert GENERATE_MESSAGES["stopped"] not in out
    cost = _record(world)["cost"]
    assert cost["stopped"] and cost["answered"] == 1


# --- §10.6: the record ---------------------------------------------------------------------


def test_33_the_record_carries_generate_mains_fields_plus_the_endpoint_fields(world):
    assert _run(world) == 0
    record = _record(world)
    assert not set(GENERATE_RECORD_FIELDS) & set(ENDPOINT_RECORD_FIELDS)
    assert set(record) == set(GENERATE_RECORD_FIELDS) | set(ENDPOINT_RECORD_FIELDS)
    assert record["spec"] == egen.SPEC
    assert record["endpoint_port"] == PORT
    assert record["endpoint_versions"] == world.endpoint.versions_body


def test_34_a_written_record_is_counted_by_recorded_spend(world):
    assert _run(world) == 0
    spent = _record(world)["cost"]["spend_usd"]
    assert spent > 0
    assert generate.recorded_spend(world.runs) == pytest.approx(spent)


def test_35_the_client_receives_exactly_build_requests_dicts(world):
    assert _run(world) == 0
    expected = [generate.build_request(QUERIES[q], _windows(world, q)) for q in sorted(RANKS)]
    assert world.client.messages.create_calls == expected


def test_36_a_write_failure_after_the_directory_is_made_exits_3_and_removes_nothing(
        world, capsys, monkeypatch):
    def failing(run_dir, record):
        raise OSError("alpha")

    monkeypatch.setattr(egen, "write_record", failing)
    assert _run(world) == 3
    assert egen.LABEL_WRITE_FAILED in _output(capsys)
    assert (world.runs / RUN_ID).is_dir()


@pytest.mark.parametrize("where", ["create", "rank"])
def test_36b_an_unexpected_failure_prints_one_label_and_nothing_of_it(world, capsys, where):
    token = "q-kilo-unexpected"

    def failing(*args, **kwargs):
        raise RuntimeError(f"a failure that names {token}")

    if where == "create":
        world.client.messages.create = failing
    else:
        world.endpoint.rank = failing
    assert _run(world) == 2
    out = _output(capsys)
    assert egen.LABEL_UNEXPECTED in out
    assert token not in out and "Traceback" not in out
    assert _nothing_written(world)


def test_37_the_guard_goes_in_before_the_endpoint_and_its_count_is_recorded(world):
    world.blocked = 3
    assert _run(world) == 0
    assert world.events[0] == "guard" and world.guard_ports == [PORT]
    assert _record(world)["guard_blocked"] == 3


# --- §10.5: endpoint_guard.install_generation_client ----------------------------------------


@pytest.fixture
def port():
    """A loopback listener opened before the guard is installed; yields its port."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    try:
        yield srv.getsockname()[1]
    finally:
        srv.close()


def _spy_base(monkeypatch, method: str) -> list:
    """Record any call that reaches socket.socket's own method, the path to the syscall."""
    reached: list = []
    monkeypatch.setattr(socket.socket, method, lambda self, *a, **k: reached.append(a))
    return reached


def _fake_resolver(monkeypatch) -> None:
    """Resolve PROVIDER to TEST_NET without the network; installed before the guard."""
    real = socket.getaddrinfo

    def fake(host, port, *a, **k):
        if host == PROVIDER:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (TEST_NET, port))]
        return real(host, port, *a, **k)

    monkeypatch.setattr(socket, "getaddrinfo", fake)


def test_38a_loopback_on_the_given_port_goes_through(port):
    eg.install_generation_client([port], PROVIDER)
    before = eg.blocked_count()
    socket.create_connection(("127.0.0.1", port), timeout=2).close()
    assert eg.blocked_count() == before


def test_38b_loopback_on_another_port_is_blocked_and_counted(port):
    eg.install_generation_client([port], PROVIDER)
    before = eg.blocked_count()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        with pytest.raises(eg.NetworkBlocked):
            s.connect(("127.0.0.1", port + 1 if port < 65535 else port - 1))
    assert eg.blocked_count() == before + 1


def test_38c_getaddrinfo_resolves_the_provider_host(port, monkeypatch):
    _fake_resolver(monkeypatch)
    eg.install_generation_client([port], PROVIDER)
    before = eg.blocked_count()
    assert socket.getaddrinfo(PROVIDER, 443)[0][4] == (TEST_NET, 443)
    assert eg.blocked_count() == before


def test_38d_a_resolved_provider_address_on_443_reaches_the_socket(port, monkeypatch):
    _fake_resolver(monkeypatch)
    reached = _spy_base(monkeypatch, "connect")
    eg.install_generation_client([port], PROVIDER)
    socket.getaddrinfo(PROVIDER, 443)
    before = eg.blocked_count()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.connect((TEST_NET, 443))
    assert reached == [((TEST_NET, 443),)]
    assert eg.blocked_count() == before


def test_38e_a_resolved_provider_address_on_another_port_is_blocked(port, monkeypatch):
    _fake_resolver(monkeypatch)
    reached = _spy_base(monkeypatch, "connect")
    eg.install_generation_client([port], PROVIDER)
    socket.getaddrinfo(PROVIDER, 443)
    before = eg.blocked_count()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        with pytest.raises(eg.NetworkBlocked):
            s.connect((TEST_NET, 80))
    assert reached == [] and eg.blocked_count() == before + 1


def test_38f_an_address_never_resolved_is_blocked_on_443(port, monkeypatch):
    _fake_resolver(monkeypatch)
    reached = _spy_base(monkeypatch, "connect")
    eg.install_generation_client([port], PROVIDER)
    socket.getaddrinfo(PROVIDER, 443)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        with pytest.raises(eg.NetworkBlocked):
            s.connect((TEST_NET_OTHER, 443))
    assert reached == []


def test_38g_the_provider_address_is_blocked_before_any_resolution(port, monkeypatch):
    reached = _spy_base(monkeypatch, "connect")
    eg.install_generation_client([port], PROVIDER)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        with pytest.raises(eg.NetworkBlocked):
            s.connect((TEST_NET, 443))
    assert reached == []


@pytest.mark.parametrize("name", ["localhost", "other.invalid"])
def test_38h_getaddrinfo_on_any_other_name_is_blocked_and_counted(port, name):
    eg.install_generation_client([port], PROVIDER)
    before = eg.blocked_count()
    with pytest.raises(eg.NetworkBlocked):
        socket.getaddrinfo(name, 443)
    assert eg.blocked_count() == before + 1


def test_38i_create_connection_to_the_provider_host_on_443_goes_through(port, monkeypatch):
    # Spec §10.5, annotation of 2026-12-10: httpcore connects by host name.
    _fake_resolver(monkeypatch)
    reached = _spy_base(monkeypatch, "connect")
    eg.install_generation_client([port], PROVIDER)
    before = eg.blocked_count()
    socket.create_connection((PROVIDER, 443), timeout=2).close()
    assert reached == [((TEST_NET, 443),)]
    assert eg.blocked_count() == before


def test_38j_create_connection_to_the_provider_host_on_another_port_is_blocked(port, monkeypatch):
    _fake_resolver(monkeypatch)
    reached = _spy_base(monkeypatch, "connect")
    eg.install_generation_client([port], PROVIDER)
    with pytest.raises(eg.NetworkBlocked):
        socket.create_connection((PROVIDER, 80), timeout=2)
    assert reached == []


@pytest.mark.parametrize("bad", [[], [0], [65536], ["8000"], [True]])
def test_38k_bad_ports_refuse_as_install_client_does(bad):
    with pytest.raises(eg.Refusal) as exc:
        eg.install_generation_client(bad, PROVIDER)
    assert str(exc.value) == eg.LABEL_PORT_INVALID


@pytest.mark.parametrize("host", ["", "127.0.0.1", "localhost"])
def test_38l_a_provider_host_that_is_not_a_host_name_refuses(port, host):
    with pytest.raises(eg.Refusal) as exc:
        eg.install_generation_client([port], host)
    assert str(exc.value) == eg.LABEL_PROVIDER_HOST_INVALID


def test_38m_uninstall_restores_the_original_socket_functions(port):
    sock, create, gai = socket.socket, socket.create_connection, socket.getaddrinfo
    eg.install_generation_client([port], PROVIDER)
    assert socket.socket is not sock
    eg.uninstall()
    assert (socket.socket, socket.create_connection, socket.getaddrinfo) == (sock, create, gai)


@pytest.mark.parametrize("attempt", ["connect", "getaddrinfo"])
def test_38n_a_blocked_message_is_fixed_and_names_no_host_or_port(port, attempt):
    eg.install_generation_client([port], PROVIDER)
    with pytest.raises(eg.NetworkBlocked) as exc:
        if attempt == "connect":
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.connect((TEST_NET, 4242))
        else:
            socket.getaddrinfo("other.invalid", 4242)
    message = str(exc.value)
    assert message == eg.BLOCKED_MESSAGE
    assert TEST_NET not in message and "other.invalid" not in message and "4242" not in message


# --- §10.9: output, and the import -----------------------------------------------------------


def test_39_no_key_value_reaches_stdout_or_the_record(world, capsys):
    assert _run(world) == 0
    assert FIXTURE_KEY not in _output(capsys)
    assert FIXTURE_KEY not in (world.runs / RUN_ID / "run.json").read_text(encoding="utf-8")


def test_40_stdout_carries_no_id_query_text_or_answer_text(world, capsys):
    assert _run(world) == 0
    out = _output(capsys)
    for token in [*QUERIES, *QUERIES.values(), "kilo-", "alpha answer"]:
        assert token not in out


def test_41_importing_the_client_loads_no_provider_sdk_and_reads_no_key_or_config():
    watched = ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
               "ANTHROPIC_CUSTOM_HEADERS", "ANTHROPIC_LOG", "ENDPOINT_GENERATE_CONFIG",
               "VOYAGE_API_KEY", "OPENAI_API_KEY"]
    code = "\n".join([
        "import json, os, sys",
        "sys.path.insert(0, sys.argv[1])",
        "seen = []",
        "class Recording(dict):",
        "    def __getitem__(self, k): seen.append(k); return dict.__getitem__(self, k)",
        "    def get(self, k, d=None): seen.append(k); return dict.get(self, k, d)",
        "    def __contains__(self, k): seen.append(k); return dict.__contains__(self, k)",
        "os.environ = Recording(os.environ)",
        "import endpoint_generate",
        "print(json.dumps({'anthropic': 'anthropic' in sys.modules,",
        "                  'answering_passages': 'answering_passages' in sys.modules,",
        "                  'httpx': 'httpx' in sys.modules,",
        "                  'seen': seen}))",
    ])
    out = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPTS)], capture_output=True, text=True, check=True,
        env=_clean_env(),
    )
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["anthropic"] is False and result["answering_passages"] is False
    assert result["httpx"] is False
    assert not set(result["seen"]) & set(watched)


# --- the HTTP adapter: parse_rank (42) and HttpEndpoint (43a to 43e) --------------------------


_SCORES = {"5": [1.0] * 5, "10": [1.0] * 10}
RANK_BODIES = [
    (200, {"ids": {"5": DOCS[:5], "10": DOCS[:10]}, "scores": _SCORES}),
    (400, {"ids": {"5": DOCS[:5], "10": DOCS[:10]}, "scores": _SCORES}),
    (200, {"ids": {"5": DOCS[:5], "10": DOCS[:10]}, "scores": _SCORES, "extra": 1}),
    (200, {"ids": {"5": DOCS[:5], "7": DOCS[:7]}, "scores": {"5": [1.0] * 5, "7": [1.0] * 7}}),
    (200, {"ids": {"5": DOCS[:5], "10": DOCS[:10]}, "scores": {"5": [1.0] * 4, "10": [1.0] * 10}}),
    (200, {"ids": {"5": DOCS[:5], "10": DOCS[:10]}, "scores": {"5": [True] * 5, "10": [1.0] * 10}}),
    (200, None),
]


@pytest.mark.parametrize("status, body", RANK_BODIES)
def test_42_parse_rank_agrees_with_endpoint_runs(status, body):
    assert egen.parse_rank(status, body) == er.parse_rank(status, body)


def test_43a_versions_is_a_get_to_loopback_on_the_port():
    seen = []

    def handler(request):
        seen.append((request.method, str(request.url)))
        return httpx.Response(200, json={"side": "host"})

    endpoint = egen.HttpEndpoint(PORT, transport=httpx.MockTransport(handler))
    assert endpoint.versions() == {"side": "host"}
    assert seen == [("GET", f"http://127.0.0.1:{PORT}/versions")]


def test_43b_rank_posts_system_text_and_id_and_returns_ids_per_k():
    seen = []
    body = {"ids": {"5": DOCS[:5], "10": DOCS[:10]}, "scores": _SCORES}

    def handler(request):
        seen.append((request.method, str(request.url), json.loads(request.content)))
        return httpx.Response(200, json=body)

    endpoint = egen.HttpEndpoint(PORT, transport=httpx.MockTransport(handler))
    assert endpoint.rank("bm25", "q-alpha", QUERIES["q-alpha"]) == {5: DOCS[:5], 10: DOCS[:10]}
    assert seen == [("POST", f"http://127.0.0.1:{PORT}/rank",
                     {"system": "bm25", "text": QUERIES["q-alpha"], "query_id": "q-alpha"})]


@pytest.mark.parametrize("status, body", [(400, {"detail": "refused"}), (200, {"ids": {}})])
def test_43c_a_refused_or_malformed_rank_answer_raises_endpoint_refused(status, body):
    endpoint = egen.HttpEndpoint(
        PORT, transport=httpx.MockTransport(lambda r: httpx.Response(status, json=body)))
    with pytest.raises(egen.EndpointRefused):
        endpoint.rank("bm25", "q-alpha", QUERIES["q-alpha"])


def test_43d_versions_other_than_200_aborts():
    endpoint = egen.HttpEndpoint(
        PORT, transport=httpx.MockTransport(lambda r: httpx.Response(503, json={})))
    with pytest.raises(egen.Abort) as exc:
        endpoint.versions()
    assert str(exc.value) == egen.LABEL_VERSIONS


def test_43e_a_transport_error_aborts_naming_no_host_or_port():
    def handler(request):
        raise httpx.ConnectError("alpha", request=request)

    endpoint = egen.HttpEndpoint(PORT, transport=httpx.MockTransport(handler))
    with pytest.raises(egen.Abort) as exc:
        endpoint.rank("bm25", "q-alpha", QUERIES["q-alpha"])
    assert str(exc.value) == egen.LABEL_SIDE_DOWN
    assert str(PORT) not in str(exc.value)
