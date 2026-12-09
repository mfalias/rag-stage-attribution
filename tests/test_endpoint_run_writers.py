"""Step 8, round 2: the compare program's writers and CLI (tests 110 to 126, with 110a, 110b,
110c, 114a, 116a, 116b, 118a, 121a, 121b, 121c, 122a, 122b, 125a and 125b).

The field whitelist, the dev-suite check before printing, never-overwrite, the manifest
shape, the CLI, and one end-to-end run through two FastAPI TestClient apps.

Synthetic fixtures only, with placeholder tokens (alpha, bravo, kilo): no real document id,
query id, query text, path, key or endpoint. Every dev suite, config, transcript and
manifest here is a fixture under tmp_path. The round 1 fixtures are reused from
test_endpoint_run.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import json
import sys
import types
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TESTS))
import endpoint_app as ea  # noqa: E402
import endpoint_compare as ec  # noqa: E402
import endpoint_guard as eg  # noqa: E402
import endpoint_ranking as erk  # noqa: E402
import endpoint_run as erun  # noqa: E402
import endpoint_startup as es  # noqa: E402
import endpoint_versions as ev  # noqa: E402
import test_endpoint_run as r1  # noqa: E402  (fixtures only; its tests stay in its own module)

FIXTURE_VALUE = "fixture-not-a-key"
ARGV = ["--run-id", r1.RUN_ID, "--host-port", "18001", "--container-port", "18002"]


def _record(tmp_path, **kwargs):
    """A RunRecord from a round 1 run over the in-memory sides."""
    code, _, written, _ = r1._run(tmp_path, **kwargs)
    return code, written[0]


def _dev_suite(tmp_path, ids=tuple(r1.TEXTS)):
    path = tmp_path / "dev-suite.json"
    path.write_text(json.dumps({"query_ids": list(ids)}), encoding="utf-8")
    return path


def _config(tmp_path, dev_suite):
    """A host config with every endpoint_startup.CONFIG_LABELS label; only dev_suite is read."""
    data = {label: str(tmp_path / f"unused-{label}") for label in es.CONFIG_LABELS}
    data["dev_suite"] = str(dev_suite)
    path = tmp_path / "host-config.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _run_writing(tmp_path, writer, **kwargs):
    fake = r1.FakeSides(hook=kwargs.pop("hook", None))
    code = erun.run(r1.RUN_ID, ports=r1.PORTS, fetch=fake, select=r1._select(), write=writer,
                    root=tmp_path, environ={}, install_guard=lambda p: None,
                    blocked_count=lambda: 0, preflight=writer.check)
    return code, fake


# --- the field whitelist ---------------------------------------------------------------

def test_110_the_transcript_holds_every_ruled_field(tmp_path):
    code, record = _record(tmp_path)
    text = erun.render_transcript(record)
    top5 = ec.ids_sha256(r1.DOCS[:5])
    for line in [
        f"- run id: {r1.RUN_ID}", "- n: 2", "- verdict: pass", "- exit code: 0",
        f"- host code_commit: {r1.COMMIT}", f"- container code_commit: {r1.COMMIT}",
        "- host base_image_digest: null", f"- container base_image_digest: {r1.DIGEST}",
        "- versions differ: none", "- versions null: none",
        f"| dev_queries | {r1.SHA_A} | {r1.SHA_A} | match |",
        f"| dev_suite | {r1.SHA_C} | {r1.SHA_C} | match |",
        f"- corpus host: checked 12, missing 0, mismatched 0, extra 0, digest {r1.SHA_A}",
        "- rows container: rows 3, dev ids 3, matched 3, missing 0, extra 0",
        "- report differences: none", "- startup differences: none",
        "- selection: considered 3, selected 2, excluded 1", "- excluded same_top_k: 1",
        f"| q-alpha | bm25 | 5 | match | 5 | 5 | {top5} | {top5} |",
        "| bm25 | 10 | 20 |", "- control query: q-alpha, k 10",
        "| bm25_vs_dense | mismatch |", "| swapped_ranks | mismatch |",
        "- guard blocked: compare 0, host 0, container 0",
    ]:
        assert line in text
    assert code == erun.EXIT_PASS


def test_110a_the_known_label_sets_equal_endpoint_startups():
    assert erun.KNOWN_RECORD_LABELS == frozenset(es.RECORD_LABELS)
    assert erun.KNOWN_ARTEFACT_LABELS == (
        frozenset(a for a, _, _ in es.ARTEFACT_SOURCES) | es.NO_OUTCOME_LABELS
        | {"window_store_manifest"})


def test_110b_a_clean_run_renders_the_fixed_sections_and_table_headers(tmp_path):
    # Ruling 3b: the forms render_transcript documents, pinned.
    _, record = _record(tmp_path)
    text = erun.render_transcript(record)
    for line in [
        "# Endpoint transcript", "## Run", "## Versions", "## Startup report", "## Selection",
        "## Comparisons", "## Score reports", "## Negative controls", "## Network guard",
        "| label | host sha256 | container sha256 | result |",
        "| query id | system | k | result | host len | container len | host sha256 "
        "| container sha256 |",
        "| system | k | n | max abs diff | above threshold | p50 | p95 | p99 |",
        "| control | result | host len | container len | host sha256 | container sha256 |",
    ]:
        assert line in text


REQUIREMENTS_FIXTURE = "alpha.bravo==0.0.1\ncharlie_delta==0.0.1\necho-foxtrot==0.0.1\n"
EVERY_FIELD = {"python.implementation", "python.version", "python.build", "platform.system",
               "platform.release", "platform.machine", "packages.alpha.bravo",
               "packages.charlie_delta", "packages.echo-foxtrot", "blas.name", "blas.version",
               "lapack.name", "lapack.version", "requirements_sha256", "code_commit",
               "preferred_encoding", "utf8_mode"}


class _Unequal:
    """A value whose comparison raises, so compare_versions records compare_failed."""

    def __eq__(self, other):
        raise RuntimeError("fixture")

    def __ne__(self, other):
        raise RuntimeError("fixture")


def _metadata(version, missing=()):
    def lookup(name):
        if name in missing:
            raise importlib.metadata.PackageNotFoundError(name)
        return version
    return types.SimpleNamespace(version=lookup,
                                 PackageNotFoundError=importlib.metadata.PackageNotFoundError)


def _side_record(monkeypatch, tmp_path, side, n, environ, missing=()):
    """One ev.version_record output, with the runtime it reads (platform, locale, sys.flags and
    importlib.metadata, as endpoint_versions looks them up) replaced by placeholders numbered
    n, so that two calls can differ in every field."""
    monkeypatch.setattr(ev, "platform", types.SimpleNamespace(
        python_implementation=lambda: f"Impl{n}", python_version=lambda: f"0.0.{n}",
        python_build=lambda: (f"build-{n}", f"date-{n}"), system=lambda: f"System{n}",
        release=lambda: f"release-{n}", machine=lambda: f"machine-{n}"))
    monkeypatch.setattr(ev, "locale", types.SimpleNamespace(
        getpreferredencoding=lambda do_setlocale: f"encoding-{n}"))
    monkeypatch.setattr(ev, "sys", types.SimpleNamespace(flags=types.SimpleNamespace(utf8_mode=n)))
    monkeypatch.setattr(ev, "metadata", _metadata(f"{n}.0", missing))
    path = tmp_path / f"requirements-{side}.txt"
    path.write_text(f"# {side}\n" + REQUIREMENTS_FIXTURE, encoding="utf-8")
    numpy_config = {"Build Dependencies": {"blas": {"name": f"blas{n}", "version": f"{n}"},
                                           "lapack": {"name": f"lapack{n}", "version": f"{n}"}}}
    return ev.version_record(path, environ, numpy_config)


def test_110c_every_name_compare_versions_emits_is_printed(tmp_path, monkeypatch):
    # Round 2 logic revisions, ruling 1a: _version_names covers every name endpoint_versions
    # can emit: field names, <field>.<key> with ".", "_" and "-" in package names, the side
    # prefixes of the null list, and compare_failed.
    _, record = _record(tmp_path)
    container_env = {"CODE_COMMIT": "e" * 40, "BASE_IMAGE_DIGEST": r1.DIGEST}
    host = _side_record(monkeypatch, tmp_path, "host", 1, {"CODE_COMMIT": r1.COMMIT})
    container = _side_record(monkeypatch, tmp_path, "container", 2, container_env)
    null_leaf = _side_record(monkeypatch, tmp_path, "null-leaf", 2, container_env,
                             missing=("echo-foxtrot",))
    failing = {**container, "utf8_mode": _Unequal()}
    cases = [(container, None), (null_leaf, "container.packages.echo-foxtrot"),
             (failing, "compare_failed")]
    for other, expected_null in cases:
        diff = ev.compare_versions(host, other)
        if expected_null is None:
            assert set(diff["differ"]) == EVERY_FIELD
            assert diff["null"] == []
        else:
            assert expected_null in diff["null"]
        both = dataclasses.replace(record, versions={"host": host, "container": other},
                                   version_diff=diff)
        text = erun.render_transcript(both)
        assert f"- versions differ: {', '.join(diff['differ']) or 'none'}" in text
        assert f"- versions null: {', '.join(diff['null']) or 'none'}" in text


def test_111_the_transcript_carries_no_document_id_query_text_path_or_score_list(tmp_path):
    _, record = _record(tmp_path)
    text = erun.render_transcript(record)
    for token in [*r1.DOCS, *r1.TEXTS.values(), str(tmp_path), "12.0", "11.0", "0.9"]:
        assert token not in text


@pytest.mark.parametrize("field", ["artefacts", "records"])
def test_112_a_label_outside_the_known_sets_aborts_before_anything_is_written(tmp_path, field):
    report = r1._report(**{field: {**r1._report()[field], "kilo_label": r1.SHA_A}})
    _, record = _record(tmp_path, reports={"host": report, "container": report})
    with pytest.raises(erun.Abort) as exc:
        erun.render_transcript(record)
    assert str(exc.value) == erun.LABEL_WHITELIST


@pytest.mark.parametrize("field, value", [
    ("artefacts", {"dev_queries": "kilo", "document_matrix": r1.SHA_B}),
    ("corpus", {"checked": 12, "missing": 0, "mismatched": 0, "extra": 0, "digest": "kilo"})])
def test_113_a_hash_of_the_wrong_form_aborts_before_anything_is_written(tmp_path, field, value):
    report = r1._report(**{field: value})
    _, record = _record(tmp_path, reports={"host": report, "container": report})
    with pytest.raises(erun.Abort) as exc:
        erun.render_transcript(record)
    assert str(exc.value) == erun.LABEL_WHITELIST


def test_114_report_and_startup_differences_are_listed_by_field_name(tmp_path):
    rows = {"rows": 3, "dev_ids": 3, "matched": 2, "missing": 1, "extra": 0}
    corpus = {"checked": 12, "missing": 0, "mismatched": 0, "extra": 1, "digest": r1.SHA_A}
    _, record = _record(tmp_path, reports={"container": r1._report(rows=rows)},
                        select=r1._select(startup=r1._startup(corpus=corpus)))
    text = erun.render_transcript(record)
    assert "- report differences: rows" in text
    assert "- startup differences: corpus" in text
    assert "- verdict: fail" in text and "- exit code: 1" in text


def test_114a_refused_rows_unrun_controls_and_uncomputed_reports_render_in_fixed_forms(tmp_path):
    # Ruling 3b: every container dense answer refused leaves both dense score reports without
    # pairs and the controls unrun; an unknown /report field is counted, never named.
    def hook(side, method, path, body):
        if side == "container" and path == "/rank" and body["system"] == "dense":
            return 400, {"error": "unknown query id"}
        return None

    extra = r1._report()
    extra["kilo"] = 1
    _, record = _record(tmp_path, hook=hook, reports={"container": extra})
    text = erun.render_transcript(record)
    for line in [
        "| q-alpha | dense | 5 | refused (container) | - | - | - | - |",
        "| q-bravo | dense | 10 | refused (container) | - | - | - | - |",
        "| dense | 5 | not computed | - | - | - | - | - |",
        "| dense | 10 | not computed | - | - | - | - | - |",
        "- controls: not run",
        "- report differences: other fields: 1",
        "- verdict: fail",
    ]:
        assert line in text
    assert "kilo" not in text


# --- the dev-suite check (rulings 13a and 2c) -----------------------------------------

@pytest.mark.parametrize("missing", ["q-alpha", "q-bravo"])
def test_115_a_query_id_outside_the_dev_suite_aborts_before_anything_is_written(
        tmp_path, missing):
    _, record = _record(tmp_path)
    with pytest.raises(erun.Abort) as exc:
        erun.check_dev_ids(record, frozenset(r1.TEXTS) - {missing})
    assert str(exc.value) == erun.LABEL_NOT_DEV
    dev_suite = _dev_suite(tmp_path, ids=[q for q in r1.TEXTS if q != missing])
    writer = erun.TranscriptWriter(tmp_path / "out", _config(tmp_path, dev_suite))
    with pytest.raises(erun.Abort) as exc:
        writer(record)
    assert str(exc.value) == erun.LABEL_NOT_DEV
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("content", [None, "[]", '{"query_ids": [7]}'])
def test_116_a_dev_suite_that_cannot_be_read_aborts_before_anything_is_written(
        tmp_path, content):
    _, record = _record(tmp_path)
    dev_suite = tmp_path / "dev-suite.json"
    if content is not None:
        dev_suite.write_text(content, encoding="utf-8")
    writer = erun.TranscriptWriter(tmp_path / "out", _config(tmp_path, dev_suite))
    with pytest.raises(erun.Abort) as exc:
        writer(record)
    assert str(exc.value) == erun.LABEL_DEV_SUITE
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("content", [None, "[]", '{"query_ids": [7]}'])
def test_116a_an_unreadable_dev_suite_aborts_at_the_start_before_any_request(
        tmp_path, capsys, content):
    # Ruling 2c: the preflight loads the dev suite, so a bad suite stops the run before /report.
    dev_suite = tmp_path / "dev-suite.json"
    if content is not None:
        dev_suite.write_text(content, encoding="utf-8")
    out = tmp_path / "out"
    writer = erun.TranscriptWriter(out, _config(tmp_path, dev_suite))
    code, fake = _run_writing(tmp_path, writer)
    assert code == erun.EXIT_ABORT
    assert fake.log == []
    assert not out.exists()
    assert erun.LABEL_DEV_SUITE in capsys.readouterr().err


SUITES = [('{"query_ids": ["q-alpha", "q-bravo"]}', True), ("[]", False),
          ('{"query_ids": [7]}', False), ('{"query_ids": "q-alpha"}', False), ("{}", False)]


@pytest.mark.parametrize("content, valid", SUITES)
def test_116b_load_dev_ids_accepts_exactly_the_shapes_endpoint_startup_accepts(
        tmp_path, content, valid):
    path = tmp_path / "dev-suite.json"
    path.write_text(content, encoding="utf-8")
    ids = ["q-alpha", "q-bravo"]
    if valid:
        assert erun.load_dev_ids(path) == frozenset(ids)
        assert es.check_query_rows(ids, path).matched == 2
    else:
        with pytest.raises(erun.Abort) as exc:
            erun.load_dev_ids(path)
        assert str(exc.value) == erun.LABEL_DEV_SUITE
        with pytest.raises(es.StartupRefusal):
            es.check_query_rows(ids, path)


# --- never overwrite (ruling 14a) and writer failure (ruling 4b) ----------------------

def test_117_an_existing_run_directory_aborts_at_the_start_before_any_request(tmp_path, capsys):
    out = tmp_path / "out"
    (out / r1.RUN_ID).mkdir(parents=True)
    writer = erun.TranscriptWriter(out, _config(tmp_path, _dev_suite(tmp_path)))
    code, fake = _run_writing(tmp_path, writer)
    assert code == erun.EXIT_ABORT
    assert fake.log == []
    assert list((out / r1.RUN_ID).iterdir()) == []
    assert erun.LABEL_RUN_EXISTS in capsys.readouterr().err


def test_118_the_writer_never_writes_into_a_directory_that_already_exists(tmp_path):
    _, record = _record(tmp_path)
    out = tmp_path / "out"
    (out / r1.RUN_ID).mkdir(parents=True)
    (out / r1.RUN_ID / "kilo.txt").write_text("fixture", encoding="utf-8")
    writer = erun.TranscriptWriter(out, _config(tmp_path, _dev_suite(tmp_path)))
    with pytest.raises(erun.Abort) as exc:
        writer(record)
    assert str(exc.value) == erun.LABEL_RUN_EXISTS
    assert sorted(p.name for p in (out / r1.RUN_ID).iterdir()) == ["kilo.txt"]


@pytest.mark.parametrize("where", ["parent_is_a_file", "out_root_is_a_file"])
def test_118a_a_run_directory_that_cannot_be_made_exits_2_with_nothing_written(
        tmp_path, capsys, where):
    # Ruling 1a: an OSError making the directories, other than the run directory existing.
    blocker = tmp_path / "blocker"
    blocker.write_text("fixture", encoding="utf-8")
    out = blocker / "out" if where == "parent_is_a_file" else blocker
    writer = erun.TranscriptWriter(out, _config(tmp_path, _dev_suite(tmp_path)))
    before = sorted(p.name for p in tmp_path.iterdir())
    code, _ = _run_writing(tmp_path, writer)
    assert code == erun.EXIT_ABORT
    assert erun.LABEL_RUN_DIR in capsys.readouterr().err
    assert blocker.read_text(encoding="utf-8") == "fixture"
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_119_a_failure_after_the_run_directory_is_made_exits_3_and_removes_nothing(
        tmp_path, monkeypatch, capsys):
    real = erun._write_new

    def failing(path, text):
        if path.name == erun.MANIFEST_NAME:
            raise OSError("fixture failure doc-alpha")
        real(path, text)

    monkeypatch.setattr(erun, "_write_new", failing)
    out = tmp_path / "out"
    writer = erun.TranscriptWriter(out, _config(tmp_path, _dev_suite(tmp_path)))
    code, _ = _run_writing(tmp_path, writer)
    err = capsys.readouterr().err
    assert code == erun.EXIT_PARTIAL
    assert sorted(p.name for p in (out / r1.RUN_ID).iterdir()) == [erun.TRANSCRIPT_NAME]
    assert erun.LABEL_WRITE_PARTIAL in err
    assert "doc-alpha" not in err and "Traceback" not in err


# --- the manifest ---------------------------------------------------------------------

def test_120_the_manifest_is_the_two_version_records_and_nothing_else(tmp_path):
    _, record = _record(tmp_path)
    manifest = json.loads(erun.render_manifest(record))
    assert set(manifest) == {"host", "container"}
    assert manifest["host"] == r1._versions()
    assert manifest["container"] == r1._versions(base_image_digest=r1.DIGEST)
    assert all(set(manifest[side]) == set(ev.FIELDS) for side in manifest)


def test_121_a_version_record_with_a_key_outside_the_fields_aborts_before_writing(tmp_path):
    container = {**r1._versions(base_image_digest=r1.DIGEST), "kilo": "fixture"}
    _, record = _record(tmp_path, versions={"container": container})
    with pytest.raises(erun.Abort) as exc:
        erun.render_manifest(record)
    assert str(exc.value) == erun.LABEL_WHITELIST


NUMPY_CONFIG = {"Build Dependencies": {"blas": {"name": "fixture", "version": "1"},
                                       "lapack": {"name": "fixture", "version": "1"}}}
EMITTED = [
    ("commit_and_digest", {"CODE_COMMIT": r1.COMMIT, "BASE_IMAGE_DIGEST": r1.DIGEST}, True),
    ("digest_with_a_name", {"CODE_COMMIT": r1.COMMIT, "BASE_IMAGE_DIGEST": "python@" + r1.DIGEST},
     True),
    ("no_digest", {"CODE_COMMIT": r1.COMMIT}, True),
    ("no_commit", {}, True),
    ("no_requirements_file", {"CODE_COMMIT": r1.COMMIT}, False),
]


@pytest.mark.parametrize("name, environ, requirements", EMITTED, ids=[e[0] for e in EMITTED])
def test_121a_every_form_endpoint_versions_emits_passes_the_manifest_whitelist(
        tmp_path, name, environ, requirements):
    # Ruling 4a: the allowed forms are exactly what endpoint_versions.version_record emits.
    path = tmp_path / "requirements.txt"
    if requirements:
        path.write_text("pytest==0.0.1\n", encoding="utf-8")
    emitted = ev.version_record(path, environ, NUMPY_CONFIG)
    _, record = _record(tmp_path)
    both = dataclasses.replace(record, versions={"host": emitted, "container": emitted})
    manifest = json.loads(erun.render_manifest(both))
    assert manifest["host"] == manifest["container"] == json.loads(json.dumps(emitted))


def test_121b_the_manifest_patterns_quote_endpoint_versions():
    assert erun._COMMIT.pattern == ev._COMMIT.pattern
    assert ev._DIGEST.pattern.endswith("(" + erun._IMAGE_DIGEST.pattern + ")")
    assert erun._SHA256.pattern == "[0-9a-f]{64}"


BAD_FORMS = [("code_commit", "D" * 40), ("code_commit", "d" * 39), ("code_commit", "d" * 41),
             ("base_image_digest", "python@" + r1.DIGEST),
             ("base_image_digest", "sha256:" + "e" * 63),
             ("base_image_digest", "sha256:" + "e" * 64 + "x"),
             ("requirements_sha256", "kilo"), ("requirements_sha256", "A" * 64),
             ("requirements_sha256", "a" * 65)]


@pytest.mark.parametrize("field, value", BAD_FORMS)
def test_121c_a_manifest_value_of_the_wrong_form_aborts_under_the_whitelist_label(
        tmp_path, field, value):
    _, record = _record(tmp_path)
    container = {**record.versions["container"], field: value}
    bad = dataclasses.replace(record, versions={**record.versions, "container": container})
    with pytest.raises(erun.Abort) as exc:
        erun.render_manifest(bad)
    assert str(exc.value) == erun.LABEL_WHITELIST


# --- the CLI --------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["abc", "8000.0", "", "0x1f"])
def test_122_a_port_that_is_not_a_decimal_integer_aborts_under_the_ports_label(bad):
    with pytest.raises(erun.Abort) as exc:
        erun.parse_args(["--run-id", r1.RUN_ID, "--host-port", bad, "--container-port", "18002"])
    assert str(exc.value) == erun.LABEL_PORTS


def test_122a_parse_args_returns_the_run_id_and_both_ports():
    assert erun.parse_args(ARGV) == (r1.RUN_ID, {"host": 18001, "container": 18002})


@pytest.mark.parametrize("long", ["000018001", "123456"])
def test_122b_a_port_string_longer_than_5_characters_aborts_under_the_ports_label(long):
    # Ruling 2b: "000018001" is all digits and int() would read it as 18001; its length bars it.
    with pytest.raises(erun.Abort) as exc:
        erun.parse_args(["--run-id", r1.RUN_ID, "--host-port", "18001", "--container-port", long])
    assert str(exc.value) == erun.LABEL_PORTS


@pytest.mark.parametrize("environ, label", [
    ({}, ea.LABEL_CONFIG_UNSET),
    ({"ENDPOINT_CONFIG": "relative/host-config.json"}, ea.LABEL_CONFIG_RELATIVE)])
def test_123_endpoint_config_unset_or_relative_aborts_before_any_request(
        tmp_path, capsys, environ, label):
    fake = r1.FakeSides()
    code = erun.main(ARGV, environ=environ, root=tmp_path, fetch=fake, select=r1._select(),
                     install_guard=lambda p: None, blocked_count=lambda: 0)
    assert code == erun.EXIT_ABORT
    assert fake.log == []
    assert label in capsys.readouterr().err
    assert not (tmp_path / "docs").exists()


@pytest.mark.parametrize("refuse, expected", [(False, 0), (True, 1)])
def test_124_main_writes_both_files_under_docs_endpoint_and_returns_the_verdict(
        tmp_path, refuse, expected):
    config = _config(tmp_path, _dev_suite(tmp_path))
    hook = (r1._on("container", "/rank", answer=(400, {"error": "unknown query id"}),
                   query="q-bravo", system="dense") if refuse else None)
    code = erun.main(ARGV, environ={"ENDPOINT_CONFIG": str(config)}, root=tmp_path,
                     fetch=r1.FakeSides(hook=hook), select=r1._select(),
                     install_guard=lambda p: None, blocked_count=lambda: 0)
    run_dir = tmp_path / "docs" / "endpoint" / r1.RUN_ID
    assert code == expected
    assert sorted(p.name for p in run_dir.iterdir()) == [erun.MANIFEST_NAME, erun.TRANSCRIPT_NAME]


def test_125_main_refuses_a_reachable_key_before_reading_its_arguments(tmp_path, capsys):
    code = erun.main(["--kilo"], environ={"OPENAI_API_KEY": FIXTURE_VALUE}, root=tmp_path)
    err = capsys.readouterr().err
    assert code == erun.EXIT_ABORT
    assert eg.LABEL_KEY_REACHABLE in err
    assert "usage" not in err and FIXTURE_VALUE not in err


BAD_ARGV = [
    ("none", []),
    ("unknown", ["--kilo"]),
    ("ports_missing", ["--run-id", r1.RUN_ID]),
    ("help_short", ["-h"]),
    ("help_long", ["--help"]),
    ("abbreviated", ["--run", r1.RUN_ID, "--host-port", "18001", "--container-port", "18002"]),
]


@pytest.mark.parametrize("name, argv", BAD_ARGV, ids=[b[0] for b in BAD_ARGV])
def test_125a_argparse_output_never_reaches_stdout_or_stderr(tmp_path, capsys, name, argv):
    # Ruling 2b: an argument error aborts under LABEL_ARGS alone: no usage, no help text and no
    # echoed argument.
    fake = r1.FakeSides()
    code = erun.main(argv, environ={}, root=tmp_path, fetch=fake, select=r1._select(),
                     install_guard=lambda p: None, blocked_count=lambda: 0)
    out = capsys.readouterr()
    assert code == erun.EXIT_ABORT
    assert out.out == ""
    assert out.err.strip() == erun.LABEL_ARGS
    assert fake.log == []


@pytest.mark.parametrize("error", [RuntimeError, SystemExit])
def test_125b_an_unexpected_exception_in_main_prints_the_label_and_type_name_only(
        tmp_path, capsys, monkeypatch, error):
    # Round 2 logic revisions, ruling 2a: ruling 3c applied to main()'s first try.
    sentinel = "fixture-sentinel-kilo"

    def failing_config_path(environ):
        raise error(sentinel)

    monkeypatch.setattr(ea, "config_path", failing_config_path)
    fake = r1.FakeSides()
    code = erun.main(ARGV, environ={}, root=tmp_path, fetch=fake, select=r1._select(),
                     install_guard=lambda p: None, blocked_count=lambda: 0)
    out = capsys.readouterr()
    assert code == erun.EXIT_ABORT
    assert out.out == ""
    assert out.err == f"{erun.LABEL_INTERNAL}: {error.__name__}\n"  # print() adds the newline
    assert sentinel not in out.out + out.err
    assert fake.log == []


# --- end to end -----------------------------------------------------------------------

def test_126_end_to_end_through_two_testclient_apps(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("CODE_COMMIT", r1.COMMIT)
    monkeypatch.delenv("BASE_IMAGE_DIGEST", raising=False)
    monkeypatch.setattr(eg, "blocked_count", lambda: 0)
    monkeypatch.setattr(erk, "bm25_ranking", lambda text, ids: r1._bm25())
    monkeypatch.setattr(erk, "dense_ranking",
                        lambda adapter, qid, ids: r1.RANKINGS[qid]["dense"])
    served = ea.Served(doc_ids=list(r1.DOCS), dev_texts=dict(r1.TEXTS),
                       adapter=types.SimpleNamespace(query_ids=list(r1.TEXTS)),
                       report=r1._startup())
    clients = {side: TestClient(ea.build_app(served)) for side in erun.SIDES}

    def fetch(side, method, path, body=None):
        response = clients[side].request(method, path, json=body)
        try:
            parsed = response.json()
        except ValueError:
            parsed = None
        return response.status_code, parsed

    config = _config(tmp_path, _dev_suite(tmp_path))
    code = erun.main(ARGV, environ={"ENDPOINT_CONFIG": str(config)}, root=tmp_path,
                     fetch=fetch, select=r1._select(), install_guard=lambda p: None,
                     blocked_count=lambda: 0)
    run_dir = tmp_path / "docs" / "endpoint" / r1.RUN_ID
    transcript = (run_dir / erun.TRANSCRIPT_NAME).read_text(encoding="utf-8")
    manifest_text = (run_dir / erun.MANIFEST_NAME).read_text(encoding="utf-8")
    manifest = json.loads(manifest_text)
    assert code == erun.EXIT_PASS
    assert "- verdict: pass" in transcript
    assert manifest["host"] == manifest["container"] == clients["host"].get("/versions").json()
    for token in [*r1.DOCS, *r1.TEXTS.values(), str(tmp_path)]:
        assert token not in transcript and token not in manifest_text
