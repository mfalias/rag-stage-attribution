#!/usr/bin/env python3
"""The endpoint's app and entry point (build step 5, round 2). Logic-free stub for commit 4.

main() parses --host and --port, installs endpoint_guard before fastapi or uvicorn is
imported, refuses to start when a provider key is reachable, reads ENDPOINT_CONFIG, runs
endpoint_startup.run_startup_checks once, repoints the corpus paths, builds the app and
serves it with uvicorn (spec §2, §3 and §5.3, and their annotations).

The app serves POST /rank and GET /report and nothing else; step 5 has no generation
route. A Refusal becomes a 400 body naming its label only. A request validation error and
an unexpected exception each become a fixed-label body. No id, path or query text reaches
a body or the server's output.
"""

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embeddings  # noqa: E402,F401
import endpoint_guard as eg  # noqa: E402,F401
import endpoint_ranking as er  # noqa: E402,F401
import endpoint_startup as es  # noqa: E402,F401

# fastapi and uvicorn are imported inside build_app and make_server only, after main()
# has installed the guard (ruling 6 of 2026-12-05; test 46).

CONFIG_ENV = "ENDPOINT_CONFIG"
KS = (5, 10)
SYSTEMS = ("bm25", "dense")
ROUTES = ("/rank", "/report")

LABEL_CONFIG_UNSET = "refusing to start: ENDPOINT_CONFIG is not set"
LABEL_CONFIG_RELATIVE = "refusing to start: ENDPOINT_CONFIG is not an absolute path"
LABEL_TEXT_MISMATCH = "query text does not match the stored text"
LABEL_DENSE_NEEDS_ID = "dense needs a dev query id"
LABEL_INVALID_REQUEST = "request is not valid"
LABEL_INTERNAL = "internal error"

STATUS_REFUSED = 400
STATUS_INVALID = 422
STATUS_INTERNAL = 500


@dataclass(frozen=True)
class Served:
    """What the app serves from, loaded once at startup."""

    doc_ids: list[str]
    dev_texts: dict[str, str]
    adapter: er.DenseAdapter | None
    report: dict


def parse_args(argv: Sequence[str]) -> tuple[str, int]:
    """--host and --port. A port that is not an integer refuses under eg.LABEL_PORT_INVALID;
    the port range and the literal-IP host are eg.install's checks."""
    raise NotImplementedError


def config_path(environ: Mapping[str, str]) -> Path:
    """ENDPOINT_CONFIG as an absolute path, or a Refusal under a fixed label."""
    raise NotImplementedError


def report_body(startup: es.StartupReport) -> dict:
    """Labels, hashes and counts from the startup report. No path, no id."""
    raise NotImplementedError


def stage2_chunks(path: Path) -> list[embeddings.ChunkRef]:
    """One ChunkRef per document-matrix row, from the stage 2 manifest's chunks field,
    parsed as endpoint_startup.stage2_rows parses it (66a). Refusals name no key."""
    raise NotImplementedError


def load_served(config: Mapping[str, Path], startup: es.StartupReport) -> Served:
    """Repoint the corpus paths first, then load the doc ids, the dev texts and the adapter,
    from the config's corpus_tree, corpus_manifest, dev_queries, document_matrix,
    dev_query_vectors and stage2_manifest."""
    raise NotImplementedError


def rank(served: Served, system: str, text: str, query_id: str | None) -> dict:
    """{"ids": {k: [...]}, "scores": {k: [...]}} for each k in KS. Raises eg.Refusal."""
    raise NotImplementedError


def build_app(served: Served):
    """The FastAPI app. fastapi is imported here, never at module level."""
    raise NotImplementedError


def make_server(app, host: str, port: int):
    """A uvicorn.Server for app on host and port. uvicorn is imported here."""
    raise NotImplementedError


def main(argv: Sequence[str] | None = None, *, environ: Mapping[str, str] | None = None,
         root: Path = eg.REPO_ROOT) -> int:
    """args, eg.install, the key refusal, ENDPOINT_CONFIG, the checks, the config, load_served,
    build_app, make_server(...).run(). es.StartupRefusal is an Exception, not a SystemExit,
    so main raises SystemExit(str(exc)) from None: the label, reason and counts, no path."""
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
