#!/usr/bin/env python3
"""The endpoint's app and entry point (build step 5, round 2).

main() parses --host and --port, installs endpoint_guard before fastapi or uvicorn is
imported, refuses to start when a provider key is reachable, reads ENDPOINT_CONFIG, runs
endpoint_startup.run_startup_checks once, repoints the corpus paths, builds the app and
serves it with uvicorn (spec §2, §3 and §5.3, and their annotations). After the key
refusal it opens the request log of spec §8.6, and the app it serves logs each request (§8).

The app serves POST /rank, GET /report and GET /versions and nothing else; there is no
generation route. A Refusal becomes a 400 body naming its label only. A request validation
error, a body that cannot be parsed and an unexpected exception each become a fixed-label
body. A POST /rank body over BODY_MAX_BYTES gets a fixed-label 413 from BodyCap. No id, path
or query text reaches a body or the server's output.

This module has no `from __future__ import annotations`: FastAPI resolves the route's body
model, which build_app defines locally, from the annotation object itself.
"""

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import embeddings  # noqa: E402
import endpoint_guard as eg  # noqa: E402
import endpoint_log as el  # noqa: E402
import endpoint_ranking as er  # noqa: E402
import endpoint_startup as es  # noqa: E402
import endpoint_versions as ev  # noqa: E402

# fastapi, pydantic and uvicorn are imported inside build_app and make_server only, after
# main() has installed the guard (ruling 6 of 2026-12-05; test 46).

CONFIG_ENV = "ENDPOINT_CONFIG"
KS = (5, 10)
SYSTEMS = ("bm25", "dense")
ROUTES = ("/rank", "/report", "/versions")
REQUIREMENTS_PATH = eg.REPO_ROOT / "requirements.txt"  # /app/requirements.txt in the image

LABEL_CONFIG_UNSET = "refusing to start: ENDPOINT_CONFIG is not set"
LABEL_CONFIG_RELATIVE = "refusing to start: ENDPOINT_CONFIG is not an absolute path"
LABEL_STAGE2_MANIFEST = "refusing to start: the stage 2 manifest could not be loaded"
LABEL_DOCUMENT_MATRIX = "refusing to start: the document matrix could not be loaded"
LABEL_QUERY_VECTORS = "refusing to start: the dev query vectors could not be loaded"
LABEL_STARTUP_FAILED = "refusing to start: startup failed"
LABEL_TEXT_MISMATCH = "query text does not match the stored text"
LABEL_DENSE_NEEDS_ID = "dense needs a dev query id"
LABEL_INVALID_REQUEST = "request is not valid"
LABEL_BODY_TOO_LARGE = "request body is too large"
LABEL_INTERNAL = "internal error"

STATUS_REFUSED = 400
STATUS_TOO_LARGE = 413
STATUS_INVALID = 422
STATUS_INTERNAL = 500

BODY_MAX_BYTES = 65_536  # the largest POST /rank body served (spec §2, 2026-12-24)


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
    parser = argparse.ArgumentParser(prog="endpoint_app")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True)
    args = parser.parse_args(list(argv))
    try:
        port = int(args.port, 10)
    except ValueError:
        raise eg.Refusal(eg.LABEL_PORT_INVALID) from None
    return args.host, port


def config_path(environ: Mapping[str, str]) -> Path:
    """ENDPOINT_CONFIG as an absolute path, or a Refusal under a fixed label."""
    value = environ.get(CONFIG_ENV, "")
    if not value:
        raise eg.Refusal(LABEL_CONFIG_UNSET) from None
    path = Path(value)
    if not path.is_absolute():
        raise eg.Refusal(LABEL_CONFIG_RELATIVE) from None
    return path


def report_body(startup: es.StartupReport) -> dict:
    """Labels, hashes and counts from the startup report. No path, no id."""
    return {
        "artefacts": {a.label: a.sha256 for a in startup.artefacts},
        "records": dict(startup.record_hashes),
        "corpus": dataclasses.asdict(startup.corpus),
        "rows": dataclasses.asdict(startup.rows),
    }


def stage2_chunks(path: Path) -> list[embeddings.ChunkRef]:
    """One ChunkRef per document-matrix row, from the stage 2 manifest's chunks field,
    parsed as endpoint_startup.stage2_rows parses it (66a). Refusals name no key."""
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise eg.Refusal(LABEL_STAGE2_MANIFEST) from None
    chunks = manifest.get("chunks") if isinstance(manifest, dict) else None
    if not isinstance(chunks, list):
        raise eg.Refusal(LABEL_STAGE2_MANIFEST) from None
    try:
        return [embeddings.ChunkRef.from_dict(c) for c in chunks]
    except (KeyError, TypeError, ValueError):
        raise eg.Refusal(LABEL_STAGE2_MANIFEST) from None


def _load_matrix(path: Path, rows: int, label: str) -> np.ndarray:
    """A float32 matrix of rows x QUERY_DIMENSION, as stored: never normalised. The size is
    checked before any reshape, as in endpoint_startup.check_bound_digest."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        raise eg.Refusal(label) from None
    itemsize = np.dtype(embeddings.DTYPE).itemsize
    if len(raw) != rows * es.QUERY_DIMENSION * itemsize:
        raise eg.Refusal(label) from None
    return np.frombuffer(raw, dtype=embeddings.DTYPE).reshape(rows, es.QUERY_DIMENSION)


def load_served(config: Mapping[str, Path], startup: es.StartupReport) -> Served:
    """Repoint the corpus paths first, then load the doc ids, the dev texts and the adapter,
    from the config's corpus_tree, corpus_manifest, dev_queries, document_matrix,
    dev_query_vectors and stage2_manifest."""
    er.repoint_corpus(config["corpus_tree"], config["corpus_manifest"])
    doc_ids = er.load_doc_ids()
    dev_texts = er.load_dev_queries(config["dev_queries"])
    chunk_keys, query_ids = es.stage2_rows(config["stage2_manifest"])
    chunks = stage2_chunks(config["stage2_manifest"])
    if [c.key for c in chunks] != chunk_keys:
        raise eg.Refusal(LABEL_STAGE2_MANIFEST) from None
    matrix = _load_matrix(config["document_matrix"], len(chunks), LABEL_DOCUMENT_MATRIX)
    query_matrix = _load_matrix(config["dev_query_vectors"], len(query_ids), LABEL_QUERY_VECTORS)
    adapter = er.DenseAdapter(matrix, query_matrix, chunks, query_ids)
    return Served(doc_ids=doc_ids, dev_texts=dev_texts, adapter=adapter,
                  report=report_body(startup))


def _stage(timer: el.StageTimer | None, name: str):
    """timer.stage(name), or a context that times nothing when there is no timer."""
    return timer.stage(name) if timer is not None else contextlib.nullcontext()


def rank(served: Served, system: str, text: str, query_id: str | None,
         timer: el.StageTimer | None = None) -> dict:
    """{"ids": {k: [...]}, "scores": {k: [...]}} for each k in KS. Raises eg.Refusal.

    An id outside the dev texts gets er.LABEL_UNKNOWN_QUERY before anything else, so an
    unknown id and a holdout id are refused alike (spec §2). timer, spec §8.5's optional
    stage timer, times the check, the scoring and the selection; the return value is the
    same with or without it (test 154)."""
    with _stage(timer, "check_us"):
        if query_id is not None:
            stored = served.dev_texts.get(query_id)
            if stored is None:
                raise eg.Refusal(er.LABEL_UNKNOWN_QUERY) from None
            if text != stored:
                raise eg.Refusal(LABEL_TEXT_MISMATCH) from None
    with _stage(timer, "score_us"):
        if system == "bm25":
            ranking = er.bm25_ranking(text, served.doc_ids)
        else:
            if query_id is None:
                raise eg.Refusal(LABEL_DENSE_NEEDS_ID) from None
            ranking = er.dense_ranking(served.adapter, query_id, served.doc_ids)
    with _stage(timer, "select_us"):
        return {"ids": {str(k): [d for d, _ in er.top_k(ranking, k)] for k in KS},
                "scores": {str(k): [float(s) for _, s in er.top_k(ranking, k)] for k in KS}}


def rank_log_fields(served: Served, system: str, text: str, query_id: str | None,
                    timer: el.StageTimer | None, result: dict | None,
                    error: str | None) -> dict:
    """Spec §8.3's /rank fields, and the outcome, for one validated request. The id is kept
    only when it is a dev id; an id refused as unknown leaves no trace beyond its presence.
    The text's hash is kept only when it equals the stored dev text."""
    known = query_id is not None and query_id in served.dev_texts
    refused_unknown = query_id is not None and not known
    matched = known and text == served.dev_texts[query_id]
    return {
        "outcome": el.outcome_of(error),
        "system": system,
        "query_id_present": query_id is not None,
        "query_id": query_id if known else None,
        "text_chars": None if refused_unknown else len(text),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest() if matched else None,
        "free_text": query_id is None,
        "ids": el.ids_field(result["ids"]) if result is not None else None,
        "stages": timer.as_dict() if timer is not None else dict.fromkeys(el.STAGES),
    }


def _note_outcome(request, label: str) -> None:
    """Hand a fixed label to spec §8's LogMiddleware, when the app is logged."""
    fields = request.scope.get(el.SCOPE_KEY)
    if fields is not None:
        fields["outcome"] = el.outcome_of(label)


def _declared_length(scope) -> int:
    """The request's Content-Length, or 0 when there is none or it is not a number."""
    for name, value in scope.get("headers", ()):
        if name == b"content-length" and value.isdigit():
            return int(value)
    return 0


class BodyCap:
    """Spec §2's annotation of 2026-12-24: a POST /rank body over BODY_MAX_BYTES gets the
    refusal, an ASGI response, before the body is parsed. A Content-Length over the cap is
    refused with nothing read. Otherwise the bytes are counted as they arrive, and the chunk
    that passes the cap is the last one read. A body within the cap is handed on whole. Any
    other path or method passes through untouched."""

    def __init__(self, app, refusal) -> None:
        self.app = app
        self.refusal = refusal

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or (scope.get("method"), scope.get("path")) != ("POST", "/rank"):
            await self.app(scope, receive, send)
            return
        too_large = _declared_length(scope) > BODY_MAX_BYTES
        body, message = bytearray(), {"more_body": True}
        while not too_large and message.get("more_body", False):
            message = await receive()
            body += message.get("body", b"")
            too_large = len(body) > BODY_MAX_BYTES
        if too_large:
            fields = scope.get(el.SCOPE_KEY)
            if fields is not None:
                fields["outcome"] = el.outcome_of(LABEL_BODY_TOO_LARGE)
            await self.refusal(scope, receive, send)
            return
        # A client that left mid-body is handed on as its disconnect message.
        if message["type"] == "http.request":
            message = {"type": "http.request", "body": bytes(body), "more_body": False}
        pending = [message]

        async def replay():
            return pending.pop() if pending else await receive()

        await self.app(scope, replay, send)


def build_app(served: Served, log: el.RequestLog | None = None):
    """The FastAPI app. fastapi and pydantic are imported here, never at module level.

    With log (spec §8), the app is returned inside el.LogMiddleware, and the routes hand
    their record fields to it through the request scope; without log it is the bare app."""
    from typing import Literal

    from fastapi import FastAPI, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, ConfigDict, Field

    class RankRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        system: Literal["bm25", "dense"]
        text: str = Field(min_length=1, max_length=4000)
        query_id: str | None = Field(default=None, max_length=64)

    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    # Inside LogMiddleware, so a 413 is logged (§8.2), and ahead of the route's body parsing.
    app.add_middleware(BodyCap, refusal=JSONResponse(
        status_code=STATUS_TOO_LARGE, content={"error": LABEL_BODY_TOO_LARGE}))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # A fixed body: the default 422 body echoes the input, which can carry text or an id.
        _note_outcome(request, LABEL_INVALID_REQUEST)
        return JSONResponse(status_code=STATUS_INVALID, content={"error": LABEL_INVALID_REQUEST})

    @app.exception_handler(400)
    async def unparseable_body(request: Request, exc):
        # FastAPI raises its own HTTPException 400 for a body it cannot read or parse.
        _note_outcome(request, LABEL_INVALID_REQUEST)
        return JSONResponse(status_code=STATUS_INVALID, content={"error": LABEL_INVALID_REQUEST})

    @app.post("/rank")
    def rank_route(body: RankRequest, request: Request):
        # A Refusal is a SystemExit, which an app exception handler may not see, so it is
        # caught here and becomes its label. Anything else becomes the fixed 500, its message
        # neither returned nor logged; there is no exception_handler(Exception).
        fields = request.scope.get(el.SCOPE_KEY)
        timer = el.StageTimer() if fields is not None else None
        result = error = None
        try:
            result = rank(served, body.system, body.text, body.query_id, timer)
            with _stage(timer, "serialise_us"):
                response = JSONResponse(content=result)
        except eg.Refusal as refusal:
            result, error = None, str(refusal)
            response = JSONResponse(status_code=STATUS_REFUSED, content={"error": error})
        except (Exception, SystemExit):
            result, error = None, LABEL_INTERNAL
            response = JSONResponse(status_code=STATUS_INTERNAL, content={"error": LABEL_INTERNAL})
        if fields is not None:
            fields.update(rank_log_fields(served, body.system, body.text, body.query_id, timer,
                                          result, error))
        return response

    @app.get("/report")
    def report_route():
        return JSONResponse(content={**served.report, "guard_blocked": eg.blocked_count()})

    versions_cache: dict = {}

    @app.get("/versions")
    def versions_route(request: Request):
        # Built once, on the first request, from this process's environment and the
        # requirements.txt beside the code (D1). Any failure is the fixed 500, its message
        # neither returned nor logged.
        try:
            if "record" not in versions_cache:
                versions_cache["record"] = ev.version_record(REQUIREMENTS_PATH, os.environ)
            return JSONResponse(content=versions_cache["record"])
        except (Exception, SystemExit):
            _note_outcome(request, LABEL_INTERNAL)
            return JSONResponse(status_code=STATUS_INTERNAL, content={"error": LABEL_INTERNAL})

    if log is None:
        return app
    log.bind_dev_ids(served.dev_texts)
    return el.LogMiddleware(app, log)


def make_server(app, host: str, port: int):
    """A uvicorn.Server for app on host and port. uvicorn is imported here. The access log
    is off; the app's own bodies carry no id, path or query text."""
    import uvicorn

    config = uvicorn.Config(app, host=host, port=port, access_log=False, log_level="warning")
    return uvicorn.Server(config)


def main(argv: Sequence[str] | None = None, *, environ: Mapping[str, str] | None = None,
         root: Path = eg.REPO_ROOT) -> int:
    """args, eg.install, the key refusal, the log (spec §8.6), ENDPOINT_CONFIG, the checks,
    the config, load_served, build_app, make_server(...).run(). es.StartupRefusal is an
    Exception, not a SystemExit, so main raises SystemExit(str(exc)) from None: the label,
    reason and counts, no path. The log is closed however main ends."""
    environ = os.environ if environ is None else environ
    host, port = parse_args(sys.argv[1:] if argv is None else argv)
    eg.install(host, port)
    eg.refuse_if_keys_reachable(root, environ)
    log = el.open_log(environ, el.side_of(environ))
    try:
        path = config_path(environ)
        try:
            startup = es.run_startup_checks(path)
            config = es.load_config(path)
            served = load_served(config, startup)
        except es.StartupRefusal as exc:
            raise SystemExit(str(exc)) from None
        except eg.Refusal:
            raise
        except (Exception, SystemExit):
            raise SystemExit(LABEL_STARTUP_FAILED) from None
        make_server(build_app(served, log=log), host, port).run()
    finally:
        log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
