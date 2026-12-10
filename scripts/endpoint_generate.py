#!/usr/bin/env python3
"""The generation client: endpoint spec §10 (build step 10).

A separate keyed client (§10.1, plan ruling 1b). It takes rankings from the keyless
endpoint over loopback, checks them against a selections record, checks every shown
document against the corpus manifest, and generates through scripts/generate.py's
functions under its own guard, endpoint_guard.install_generation_client (§10.5).
scripts/generate.py and scripts/endpoint_run.py are unchanged, and this module imports
neither scripts/answering_passages.py (draft ruling 10b) nor scripts/endpoint_run.py.

STUB for the tests stage: the constants, labels and exception classes are final; every
function raises NotImplementedError until the logic stage.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import endpoint_guard as eg  # noqa: F401  (install_generation_client, blocked_count)
import generate  # noqa: F401  (check_frozen, items_from_selections, the passes)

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
        raise NotImplementedError

    def versions(self) -> dict:
        raise NotImplementedError

    def rank(self, system: str, query_id: str, text: str) -> dict[int, list[str]]:
        """POST /rank with {"system", "text", "query_id"}; the ids at each k in KS."""
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


def parse_rank(status: int, body: object) -> dict | None:
    """endpoint_run.parse_rank's rule, copied; test 42 pins agreement."""
    raise NotImplementedError


def check_run_id(run_id: str) -> str:
    """attribute.check_run_id's rule, copied; refuses under LABEL_RUN_ID."""
    raise NotImplementedError


def check_keys(environ: Mapping[str, str]) -> None:
    """§10.3 step 1 (draft rulings 4a and 5a)."""
    raise NotImplementedError


def load_config(environ: Mapping[str, str]) -> dict[str, Path]:
    """§10.11: ENDPOINT_GENERATE_CONFIG, absolute, exactly CONFIG_KEYS."""
    raise NotImplementedError


def step_record_sha256(path: Path) -> str:
    """endpoint_startup.expected_sha256's rule for ("output", "sha256"), copied: outcome
    "completed", both keys present, and a str value _SHA256_HEX.fullmatch accepts
    (lowercase only); else LABEL_STEP_RECORD."""
    raise NotImplementedError


def parse_dev_queries(data: bytes) -> dict[str, str]:
    """pool_candidates.load_queries' rule, copied, on bytes decoded as UTF-8: lines stripped,
    blank and "//" lines skipped, each a JSON object with non-empty query_id and query, both
    stored stripped. Invalid JSON, a missing or empty field, or no queries refuse under
    LABEL_DEV_SHAPE; duplicate ids under LABEL_DEV_DUPLICATES with their count. No refusal
    names an id, a path or a line number. Test 12c pins agreement."""
    raise NotImplementedError


def load_dev_queries(path: Path, step_record: Path) -> dict[str, str]:
    """§10.3 step 6. One read of the file's bytes: sha256 against step_record_sha256, then
    parse_dev_queries on the same bytes."""
    raise NotImplementedError


def load_manifest_shas(path: Path) -> dict[str, str]:
    """endpoint_startup.check_corpus_tree's shape rule, copied: {"documents": [{"id",
    "sha256"}, ...]}, duplicate ids refused; else LABEL_MANIFEST_SHAPE."""
    raise NotImplementedError


def read_document(tree: Path, doc_id: str) -> tuple[str, str]:
    """§10.12: one read of <doc_id>.txt; (sha256 of the bytes, text decoded as read_text would)."""
    raise NotImplementedError


def doc_text(tree: Path, doc_id: str) -> str:
    """§10.12: read_document's text."""
    raise NotImplementedError


def check_rankings(selections: dict, rankings: Mapping[str, Mapping[int, Sequence[str]]],
                   k: int) -> dict:
    """§10.3 step 8 (plan ruling 5a): counts only, or Abort(LABEL_RANKING_MISMATCH)."""
    raise NotImplementedError


def check_shown_documents(tree: Path, manifest_shas: Mapping[str, str],
                          doc_ids: Sequence[str]) -> dict[str, str]:
    """§10.3 step 9 (draft ruling 3): {doc_id: text} for the checked documents."""
    raise NotImplementedError


def make_run_dir(runs_dir: Path, run_id: str) -> Path:
    """Exclusive creation of runs/<run-id>/ (§10.6)."""
    raise NotImplementedError


def write_record(run_dir: Path, record: dict) -> None:
    """run.json, opened with mode "x" (§10.6)."""
    raise NotImplementedError


def build_record(**fields) -> dict:
    """generate.main()'s fields plus the endpoint fields and checks (§10.6, plan ruling 2b)."""
    raise NotImplementedError


def run(argv: Sequence[str], *, environ: Mapping[str, str],
        client_factory: Callable[[], object], endpoint_factory: Callable[[int], object],
        install_guard: Callable[[int], None], blocked_count: Callable[[], int],
        runs_dir: Path, cache_root: Path) -> int:
    """§10.3 in order; returns the §10.8 exit code."""
    raise NotImplementedError


def main(argv: Sequence[str] | None = None) -> int:
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
