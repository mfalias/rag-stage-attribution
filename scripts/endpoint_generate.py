#!/usr/bin/env python3
"""The generation client: endpoint spec §10 (build step 10).

A separate keyed client (§10.1, plan ruling 1b). It takes rankings from the keyless
endpoint over loopback, checks them against a selections record, checks every shown
document against the corpus manifest, and generates through scripts/generate.py's
functions under its own guard, endpoint_guard.install_generation_client (§10.5).
scripts/generate.py and scripts/endpoint_run.py are unchanged, and this module imports
neither scripts/answering_passages.py (draft ruling 10b) nor scripts/endpoint_run.py.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

import endpoint_guard as eg
import generate

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
REPLAY = ROOT / "data" / "replay"

SPEC = "docs/endpoint-spec.md §10"
CONFIG_ENV = "ENDPOINT_GENERATE_CONFIG"
CONFIG_KEYS = ("corpus_tree", "corpus_manifest", "dev_queries", "dev_queries_step_record")
PROVIDER_HOST = "api.anthropic.com"
RUN_ID_MAX = 100  # attribute.RUN_ID_MAX, copied (draft ruling 6a)
KS = (5, 10)
LOOPBACK = "127.0.0.1"
TIMEOUT_SECONDS = 60.0  # endpoint_run.TIMEOUT_SECONDS, copied (MF's ruling of 2026-12-09)
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")  # endpoint_startup._SHA256_HEX, copied

# §10.9's labels.
LABEL_CONFIG_UNSET = "refusing to start: the generation config is not set"
LABEL_CONFIG_RELATIVE = "refusing to start: the generation config is not an absolute path"
LABEL_CONFIG_KEY = "refusing to start: the generation config is missing a key"
LABEL_CONFIG_UNREADABLE = "refusing to start: the generation config could not be read"
LABEL_DEV_HASH = "abort: the dev query texts do not match their recorded hash"
LABEL_NO_DEV_TEXT = "abort: a selected query has no dev query text"
LABEL_ENDPOINT_REFUSED = "abort: the endpoint refused a query"
LABEL_RANKING_MISMATCH = "abort: an endpoint ranking differs from the selections record"
LABEL_DOC_MISSING = "abort: a shown document is missing from the verified tree"
LABEL_DOC_NOT_IN_MANIFEST = "abort: a shown document is not in the corpus manifest"
LABEL_DOC_MISMATCH = "abort: a shown document does not match the corpus manifest"
LABEL_DOC_NOT_UTF8 = "abort: a shown document is not valid UTF-8"
# The other refusals, under §10.9's same rule.
LABEL_NO_KEY = "abort: no ANTHROPIC_API_KEY in the environment"
LABEL_AUTH_TOKEN_SET = "abort: ANTHROPIC_AUTH_TOKEN is set"
LABEL_BASE_URL_SET = "abort: ANTHROPIC_BASE_URL is set"
LABEL_CUSTOM_HEADERS_SET = "abort: ANTHROPIC_CUSTOM_HEADERS is set"
LABEL_LOG_SET = "abort: ANTHROPIC_LOG is set"
LABEL_RUN_ID = "abort: the run id is refused"
LABEL_RUN_DIR_EXISTS = "abort: the run directory exists"
LABEL_NOT_FROZEN = "abort: the frozen prompt check refused"
LABEL_SELECTIONS_SYSTEM = "abort: the selections record is for another system"
LABEL_SELECTIONS_K = "abort: the selections record ranks to fewer than k"
LABEL_SELECTIONS_UNREADABLE = "abort: the selections record could not be read"
LABEL_STEP_RECORD = "abort: the dev-queries step record did not complete or holds no sha256"
LABEL_DEV_SHAPE = "abort: the dev query file is not in the expected shape"
LABEL_DEV_DUPLICATES = "abort: the dev query file repeats query ids"  # ": <count>" appended
LABEL_MANIFEST_SHAPE = "abort: the corpus manifest is not in the expected shape"
LABEL_PREFLIGHT_REFUSED = "abort: the preflight refused the run"
LABEL_WRITE_FAILED = "abort: a write failed after the run directory was made"
LABEL_SIDE_DOWN = "abort: a request did not complete (connection error or timeout)"  # endpoint_run, copied
LABEL_VERSIONS = "abort: GET /versions did not answer 200"  # endpoint_run, copied
LABEL_UNEXPECTED = "abort: the run failed unexpectedly; any spend before the failure is not recorded"
# Results.
LABEL_DEV_HASH_MATCH = "dev query texts: hash match"
LABEL_ESTIMATE_PASS = "estimate only: preflight pass"
LABEL_ESTIMATE_REFUSED = "estimate only: preflight refused"
LABEL_STOPPED = "stopped: the spend tracker stopped the run"
LABEL_MANIFEST_SHA256 = "corpus manifest sha256"  # printed under §10.6


class Abort(Exception):
    """A refusal under a fixed label: "<label>" or "<label>: <count>". Never a path, an id or text."""

    def __init__(self, label: str, count: int | None = None) -> None:
        super().__init__(label if count is None else f"{label}: {count}")
        self.label = label
        self.count = count


class EndpointRefused(Exception):
    """The endpoint answered a request with a refusal."""


class HttpEndpoint:
    """GET /versions and POST /rank on http://127.0.0.1:<port>, one side only.

    endpoint_run.HttpFetch's client settings, copied: one httpx.Client with trust_env=False,
    follow_redirects=False and timeout=TIMEOUT_SECONDS; httpx imported on first use, after the
    guard is installed. transport is for tests (httpx.MockTransport). A transport error aborts
    under LABEL_SIDE_DOWN; /versions other than 200 under LABEL_VERSIONS; a /rank answer
    parse_rank refuses raises EndpointRefused."""

    def __init__(self, port: int, *, timeout: float = TIMEOUT_SECONDS, transport=None) -> None:
        self._port = port
        self._timeout = timeout
        self._transport = transport
        self._client = None
        self._httpx = None

    def _request(self, method: str, path: str, body: dict | None = None) -> tuple[int, object]:
        if self._client is None:
            import httpx  # after run() has installed the guard

            self._httpx = httpx
            self._client = httpx.Client(trust_env=False, follow_redirects=False,
                                        timeout=self._timeout, transport=self._transport)
        url = f"http://{LOOPBACK}:{self._port}{path}"
        try:
            response = self._client.request(method, url, json=body)
        except self._httpx.TransportError:
            raise Abort(LABEL_SIDE_DOWN) from None
        try:
            parsed = response.json()
        except ValueError:
            parsed = None
        return response.status_code, parsed

    def versions(self) -> dict:
        status, body = self._request("GET", "/versions")
        if status != 200:
            raise Abort(LABEL_VERSIONS)
        return body

    def rank(self, system: str, query_id: str, text: str) -> dict[int, list[str]]:
        """POST /rank with {"system", "text", "query_id"}; the ids at each k in KS."""
        status, body = self._request("POST", "/rank",
                                     {"system": system, "text": text, "query_id": query_id})
        parsed = parse_rank(status, body)
        if parsed is None:
            raise EndpointRefused()
        return parsed["ids"]

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


# endpoint_run._finite_number, copied.
def _finite_number(value) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value))


def parse_rank(status: int, body: object) -> dict | None:
    """endpoint_run.parse_rank's rule, copied; test 42 pins agreement."""
    keys = {str(k) for k in KS}
    if status != 200 or not isinstance(body, dict) or set(body) != {"ids", "scores"}:
        return None
    ids, scores = body["ids"], body["scores"]
    if not (isinstance(ids, dict) and isinstance(scores, dict)
            and set(ids) == keys and set(scores) == keys):
        return None
    parsed: dict = {"ids": {}, "scores": {}}
    for k in KS:
        id_list, score_list = ids[str(k)], scores[str(k)]
        if (not isinstance(id_list, list) or not isinstance(score_list, list)
                or len(id_list) != len(score_list)
                or not all(isinstance(d, str) for d in id_list)
                or not all(_finite_number(s) for s in score_list)):
            return None
        parsed["ids"][k] = list(id_list)
        parsed["scores"][k] = [float(s) for s in score_list]
    return parsed


def check_run_id(run_id: str) -> str:
    """attribute.check_run_id's rule, copied; refuses under LABEL_RUN_ID."""
    # endpoint_run.check_run_id's body, copied.
    if (not isinstance(run_id, str) or not run_id or len(run_id) > RUN_ID_MAX
            or not (run_id[0].isascii() and run_id[0].isalnum())
            or any(not (c.isascii() and (c.isalnum() or c in "._-")) for c in run_id)
            or ".." in run_id):
        raise Abort(LABEL_RUN_ID)
    return run_id


def _is_set(environ: Mapping[str, str], name: str) -> bool:
    """endpoint_guard.reachable_keys' rule: set means a value that is not blank."""
    return bool(environ.get(name, "").strip())


def check_keys(environ: Mapping[str, str]) -> None:
    """§10.3 step 1 (draft rulings 4a and 5a)."""
    if not _is_set(environ, "ANTHROPIC_API_KEY"):
        raise Abort(LABEL_NO_KEY)
    for name, label in (("ANTHROPIC_AUTH_TOKEN", LABEL_AUTH_TOKEN_SET),
                        ("ANTHROPIC_BASE_URL", LABEL_BASE_URL_SET),
                        ("ANTHROPIC_CUSTOM_HEADERS", LABEL_CUSTOM_HEADERS_SET),
                        ("ANTHROPIC_LOG", LABEL_LOG_SET)):
        if _is_set(environ, name):
            raise Abort(label)


def load_config(environ: Mapping[str, str]) -> dict[str, Path]:
    """§10.11: ENDPOINT_GENERATE_CONFIG, absolute, exactly CONFIG_KEYS."""
    raw = environ.get(CONFIG_ENV, "")
    if not raw.strip():
        raise Abort(LABEL_CONFIG_UNSET)
    path = Path(raw)
    if not path.is_absolute():
        raise Abort(LABEL_CONFIG_RELATIVE)
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Abort(LABEL_CONFIG_UNREADABLE) from None
    if (not isinstance(config, dict) or set(config) != set(CONFIG_KEYS)
            or not all(isinstance(v, str) and Path(v).is_absolute() for v in config.values())):
        raise Abort(LABEL_CONFIG_KEY)
    return {key: Path(config[key]) for key in CONFIG_KEYS}


def step_record_sha256(path: Path) -> str:
    """endpoint_startup.expected_sha256's rule for ("output", "sha256"), copied: outcome
    "completed", both keys present, and a str value _SHA256_HEX.fullmatch accepts
    (lowercase only); else LABEL_STEP_RECORD."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Abort(LABEL_STEP_RECORD) from None
    if not isinstance(data, dict) or data.get("outcome") != "completed":
        raise Abort(LABEL_STEP_RECORD)
    value = data
    for key in ("output", "sha256"):
        if not isinstance(value, dict) or key not in value:
            raise Abort(LABEL_STEP_RECORD)
        value = value[key]
    if not isinstance(value, str) or not _SHA256_HEX.fullmatch(value):
        raise Abort(LABEL_STEP_RECORD)
    return value


def parse_dev_queries(data: bytes) -> dict[str, str]:
    """pool_candidates.load_queries' rule, copied, on bytes decoded as UTF-8: lines stripped,
    blank and "//" lines skipped, each a JSON object with non-empty query_id and query, both
    stored stripped. Invalid JSON, a missing or empty field, or no queries refuse under
    LABEL_DEV_SHAPE; duplicate ids under LABEL_DEV_DUPLICATES with their count. No refusal
    names an id, a path or a line number. Where pool_candidates.load_queries would crash (a
    line that is not a JSON object, or bytes that are not UTF-8), this refuses under
    LABEL_DEV_SHAPE. Test 12c pins agreement."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise Abort(LABEL_DEV_SHAPE) from None
    queries: dict[str, str] = {}
    duplicated: set[str] = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            raise Abort(LABEL_DEV_SHAPE) from None
        if not isinstance(record, dict):
            raise Abort(LABEL_DEV_SHAPE)
        for field in ("query_id", "query"):
            if field not in record or not str(record[field]).strip():
                raise Abort(LABEL_DEV_SHAPE)
        qid = str(record["query_id"]).strip()
        if qid in queries:
            duplicated.add(qid)
            continue
        queries[qid] = str(record["query"]).strip()
    if duplicated:
        raise Abort(LABEL_DEV_DUPLICATES, len(duplicated))
    if not queries:
        raise Abort(LABEL_DEV_SHAPE)
    return queries


def load_dev_queries(path: Path, step_record: Path) -> dict[str, str]:
    """§10.3 step 6. One read of the file's bytes: sha256 against step_record_sha256, then
    parse_dev_queries on the same bytes."""
    expected = step_record_sha256(step_record)
    try:
        data = Path(path).read_bytes()
    except OSError:
        raise Abort(LABEL_DEV_SHAPE) from None
    if hashlib.sha256(data).hexdigest() != expected:
        raise Abort(LABEL_DEV_HASH)
    return parse_dev_queries(data)


def _manifest_shas(data: bytes) -> dict[str, str]:
    """endpoint_startup.check_corpus_tree's shape rule on the manifest's bytes."""
    try:
        manifest = json.loads(data.decode("utf-8"))
    except ValueError:
        raise Abort(LABEL_MANIFEST_SHAPE) from None
    documents = manifest.get("documents") if isinstance(manifest, dict) else None
    if not isinstance(documents, list) or not all(
            isinstance(e, dict) and isinstance(e.get("id"), str)
            and isinstance(e.get("sha256"), str) for e in documents):
        raise Abort(LABEL_MANIFEST_SHAPE)
    ids = [entry["id"] for entry in documents]
    if len(set(ids)) != len(ids):
        raise Abort(LABEL_MANIFEST_SHAPE)
    return {entry["id"]: entry["sha256"] for entry in documents}


def load_manifest_shas(path: Path) -> dict[str, str]:
    """endpoint_startup.check_corpus_tree's shape rule, copied: {"documents": [{"id",
    "sha256"}, ...]}, duplicate ids refused; else LABEL_MANIFEST_SHAPE."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        raise Abort(LABEL_MANIFEST_SHAPE) from None
    return _manifest_shas(data)


def _document_bytes(tree: Path, doc_id: str) -> bytes:
    try:
        return (Path(tree) / f"{doc_id}.txt").read_bytes()
    except OSError:
        raise Abort(LABEL_DOC_MISSING) from None


def _decode(data: bytes) -> str:
    """The text Path.read_text(encoding="utf-8") would return: strict UTF-8, universal newlines."""
    return io.TextIOWrapper(io.BytesIO(data), encoding="utf-8").read()


def read_document(tree: Path, doc_id: str) -> tuple[str, str]:
    """§10.12: one read of <doc_id>.txt; (sha256 of the bytes, text decoded as read_text would)."""
    data = _document_bytes(tree, doc_id)
    return hashlib.sha256(data).hexdigest(), _decode(data)


def doc_text(tree: Path, doc_id: str) -> str:
    """§10.12: read_document's text."""
    return read_document(tree, doc_id)[1]


def _top_k(selections: dict, k: int) -> dict[str, list[str]]:
    """Each query's top-k document ids by rank, as generate.items_from_selections orders them."""
    by_query: dict[str, list[dict]] = {}
    for s in selections["selections"]:
        by_query.setdefault(s["query_id"], []).append(s)
    return {qid: [s["doc_id"] for s in sorted(by_query[qid], key=lambda s: s["rank"])[:k]]
            for qid in sorted(by_query)}


def check_rankings(selections: dict, rankings: Mapping[str, Mapping[int, Sequence[str]]],
                   k: int) -> dict:
    """§10.3 step 8 (plan ruling 5a): counts only, or Abort(LABEL_RANKING_MISMATCH)."""
    expected = _top_k(selections, k)
    for qid, ids in expected.items():
        got = rankings.get(qid, {}).get(k)
        if got is None or list(got) != ids:
            raise Abort(LABEL_RANKING_MISMATCH)
    return {"queries_compared": len(expected), "queries_matched": len(expected)}


def check_shown_documents(tree: Path, manifest_shas: Mapping[str, str],
                          doc_ids: Sequence[str]) -> dict[str, str]:
    """§10.3 step 9 (draft ruling 3): {doc_id: text} for the checked documents."""
    texts: dict[str, str] = {}
    for doc_id in dict.fromkeys(doc_ids):
        if doc_id not in manifest_shas:
            raise Abort(LABEL_DOC_NOT_IN_MANIFEST)
        data = _document_bytes(tree, doc_id)
        if hashlib.sha256(data).hexdigest() != manifest_shas[doc_id]:
            raise Abort(LABEL_DOC_MISMATCH)
        try:
            texts[doc_id] = _decode(data)
        except UnicodeDecodeError:
            raise Abort(LABEL_DOC_NOT_UTF8) from None
    return texts


def make_run_dir(runs_dir: Path, run_id: str) -> Path:
    """Exclusive creation of runs/<run-id>/ (§10.6)."""
    run_dir = Path(runs_dir) / run_id
    run_dir.mkdir()
    return run_dir


def write_record(run_dir: Path, record: dict) -> None:
    """run.json, opened with mode "x" (§10.6)."""
    with (Path(run_dir) / "run.json").open("x", encoding="utf-8") as f:
        f.write(json.dumps(record, indent=2, ensure_ascii=False) + "\n")


def build_record(**fields) -> dict:
    """generate.main()'s fields plus the endpoint fields and checks (§10.6, plan ruling 2b)."""
    return {
        "run_id": fields["run_id"], "spec": SPEC,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "system": fields["system"], "k": fields["k"], "model": generate.MODEL,
        "max_tokens": generate.MAX_TOKENS, "thinking": generate.THINKING,
        **generate.prompt_provenance(),
        "selections_sha256": fields["selections_sha256"],
        "cost": fields["cost"], "answers": fields["answers"],
        "endpoint_port": fields["port"], "endpoint_versions": fields["versions"],
        "ranking_check": fields["ranking_check"], "guard_blocked": fields["guard_blocked"],
        "checks": fields["checks"],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="endpoint_generate.py",
                                     description="The generation client: endpoint spec §10.")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--system", choices=("bm25", "dense"), required=True)
    parser.add_argument("--k", type=int, choices=KS, required=True)
    parser.add_argument("--selections", type=Path, required=True)
    parser.add_argument("--ceiling", type=float, default=generate.PASS_CEILING_USD)
    parser.add_argument("--run-id")
    parser.add_argument("--estimate-only", action="store_true")
    return parser


def _load_selections(path: Path, system: str, k: int) -> tuple[dict, str]:
    """§10.3 step 5: the record and the sha256 of its bytes."""
    try:
        data = Path(path).read_bytes()
        selections = json.loads(data.decode("utf-8"))
    except (OSError, ValueError):
        raise Abort(LABEL_SELECTIONS_UNREADABLE) from None
    fields = (("query_id", str), ("doc_id", str), ("rank", int), ("start_char", int),
              ("end_char", int))
    if (not isinstance(selections, dict) or not isinstance(selections.get("system"), str)
            or not isinstance(selections.get("k"), int)
            or not isinstance(selections.get("selections"), list)
            or not all(isinstance(s, dict) and all(isinstance(s.get(f), t) for f, t in fields)
                       for s in selections["selections"])):
        raise Abort(LABEL_SELECTIONS_UNREADABLE)
    if selections["system"] != system:
        raise Abort(LABEL_SELECTIONS_SYSTEM)
    if selections["k"] < k:
        raise Abort(LABEL_SELECTIONS_K)
    return selections, hashlib.sha256(data).hexdigest()


def _run(args, environ, client_factory, endpoint_factory, install_guard, blocked_count,
         runs_dir: Path, cache_root: Path, opened: list) -> int:
    # Step 1: the key and the SDK's request variables, before anthropic is imported.
    check_keys(environ)
    # Step 2: the generation config.
    config = load_config(environ)
    # Step 3: the run id and the run directory.
    run_id = check_run_id(args.run_id if args.run_id is not None else
                          f"{datetime.now(timezone.utc):%Y-%m-%d}-endpoint-gen-{args.system}"
                          f"-k{args.k}-dev")
    if (runs_dir / run_id).exists():
        raise Abort(LABEL_RUN_DIR_EXISTS)
    # Step 4: the frozen texts. generate.py's own message is never shown.
    try:
        generate.check_frozen()
    except SystemExit:
        raise Abort(LABEL_NOT_FROZEN) from None
    # Step 5: the selections record.
    selections, selections_sha256 = _load_selections(args.selections, args.system, args.k)
    # Step 6: the dev query texts, before the endpoint is contacted.
    texts = load_dev_queries(config["dev_queries"], config["dev_queries_step_record"])
    print(LABEL_DEV_HASH_MATCH)
    selected = sorted({s["query_id"] for s in selections["selections"]})
    if any(qid not in texts for qid in selected):
        raise Abort(LABEL_NO_DEV_TEXT)
    # Step 7: the guard.
    install_guard(args.port)
    # Step 8: the endpoint's versions, then its rankings.
    endpoint = endpoint_factory(args.port)
    opened.append(endpoint)
    versions = endpoint.versions()
    rankings: dict[str, Mapping[int, Sequence[str]]] = {}
    for qid in selected:
        try:
            rankings[qid] = endpoint.rank(args.system, qid, texts[qid])
        except EndpointRefused:
            raise Abort(LABEL_ENDPOINT_REFUSED) from None
    ranking_check = check_rankings(selections, rankings, args.k)
    print(f"rankings matched: {ranking_check['queries_matched']} of "
          f"{ranking_check['queries_compared']}")
    # Step 9: the shown documents, against the corpus manifest.
    try:
        manifest_bytes = config["corpus_manifest"].read_bytes()
    except OSError:
        raise Abort(LABEL_MANIFEST_SHAPE) from None
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    shown = [d for ids in _top_k(selections, args.k).values() for d in ids]
    checked = check_shown_documents(config["corpus_tree"], _manifest_shas(manifest_bytes), shown)
    print(f"{LABEL_MANIFEST_SHA256}: {manifest_sha256}")
    print(f"shown documents checked: {len(checked)}")
    # Step 10: the items, from the checked texts.
    items = generate.items_from_selections(selections, args.k, texts, lambda d: checked[d])
    client = client_factory()
    opened.append(client)
    cache = generate.ReplayCache(cache_root)
    if args.estimate_only:
        report = generate.estimate_pass(items, client, cache, args.ceiling, runs_dir=runs_dir)
        print(f"estimate: {report['uncached']} uncached of {report['items']}, worst case "
              f"${report['estimate']['worst_case_usd']:.4f}, ceiling ${args.ceiling:.2f}, "
              f"recorded spend ${report['recorded_spend_usd']:.4f}")
        if report["preflight"] == "pass":
            print(LABEL_ESTIMATE_PASS)
            return 0
        print(LABEL_ESTIMATE_REFUSED)
        return 1
    try:
        answers, cost = generate.generate_pass(items, client, cache, args.ceiling,
                                               runs_dir=runs_dir)
    except generate.BudgetExceeded:
        raise Abort(LABEL_PREFLIGHT_REFUSED) from None
    checks = {"dev_queries_hash": "match", "corpus_manifest_sha256": manifest_sha256,
              "shown_documents_checked": len(checked)}
    record = build_record(run_id=run_id, system=args.system, k=args.k,
                          selections_sha256=selections_sha256, cost=cost, answers=answers,
                          port=args.port, versions=versions, ranking_check=ranking_check,
                          guard_blocked=blocked_count(), checks=checks)
    try:
        write_record(make_run_dir(runs_dir, run_id), record)
    except OSError:
        print(LABEL_WRITE_FAILED, file=sys.stderr)
        return 3
    print("run record written")
    print(f"answered {cost['answered']} of {cost['items']}, model calls {cost['model_calls']}, "
          f"spend ${cost['spend_usd']:.4f}")
    print(f"guard blocked: {record['guard_blocked']}")
    if cost["stopped"]:
        print(LABEL_STOPPED)
        return 1
    return 0


def run(argv: Sequence[str], *, environ: Mapping[str, str],
        client_factory: Callable[[], object], endpoint_factory: Callable[[int], object],
        install_guard: Callable[[int], None], blocked_count: Callable[[], int],
        runs_dir: Path, cache_root: Path) -> int:
    """§10.3 in order; returns the §10.8 exit code."""
    args = _parser().parse_args(list(argv))
    opened: list = []
    try:
        return _run(args, environ, client_factory, endpoint_factory, install_guard,
                    blocked_count, Path(runs_dir), Path(cache_root), opened)
    except (Abort, eg.Refusal) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (Exception, SystemExit):
        # Ruling 2a, widened: one fixed label; nothing of the exception is printed, since
        # its message or traceback can carry a query id.
        print(LABEL_UNEXPECTED, file=sys.stderr)
        return 2
    finally:
        for thing in reversed(opened):
            close = getattr(thing, "close", None)
            if close is not None:
                close()


def main(argv: Sequence[str] | None = None) -> int:
    def client_factory():
        import anthropic  # after the guard (§10.3 step 7); never at module import
        import httpx2

        return anthropic.Anthropic(
            api_key=os.environ["ANTHROPIC_API_KEY"], base_url="https://api.anthropic.com",
            http_client=httpx2.Client(trust_env=False, follow_redirects=False))

    return run(sys.argv[1:] if argv is None else argv, environ=os.environ,
               client_factory=client_factory, endpoint_factory=HttpEndpoint,
               install_guard=lambda port: eg.install_generation_client([port], PROVIDER_HOST),
               blocked_count=eg.blocked_count, runs_dir=RUNS, cache_root=REPLAY)


if __name__ == "__main__":
    sys.exit(main())
