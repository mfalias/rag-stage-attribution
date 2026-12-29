"""The count, prep and keyed build stages of the window store.

count  counts the documents, windows, tokens and empty documents of the verified corpus
       copy and writes docs/windows/<prep-run-id>/count.json.
prep   repeats the count, checks the dated price and the ceiling, writes the window texts
       to data/windows/<prep-run-id>/windows.jsonl and writes docs/windows/<prep-run-id>/prep.json.
build  embeds a completed prep's window texts with voyage-4-lite, writes vectors.f32 and
       store-manifest.json to data/windows/<build-run-id>/, and writes
       docs/windows/<build-run-id>/build.json. It is the keyed stage: it reads
       VOYAGE_API_KEY from the environment and refuses a provider key in .env.

The vault's decisions/portfolio.md governs this script: for the count and the prep, the
entry of 2026-11-06 headed "Project 4: the window-build prep stage and the dated price
check", and its annotations of 2026-11-10 and 2026-11-12; for the build, the entry of
2026-11-13 headed "Project 4: the keyed window-store build", its annotation to the
2026-11-05 entry, and its annotations of 2026-11-16 and 2026-11-17. Output is counts
only: no query id, document id or BIRD task key is printed or recorded.

MF's rulings of 2026-12-29 add to these: the count record must carry
counts.empty_documents, which changes point (4) of the 2026-11-12 annotation, and under
skip or refuse the prep refuses when its own count finds an empty document.

No project module is imported at the top. The count and the prep import score_retrieval,
which installs a network guard. The build imports embeddings, stage2_rebuild and
embed_corpus first, and never score_retrieval, because it needs the network. Some of the
build's behaviour has no test: the refusal of an empty window list, unreachable behind the
counts.windows and line-count checks, and the five points of the annotation of 2026-11-17
(the prep run id check, the matrix shape check, the classification of earlier records, the
line split of windows.jsonl, and a missing field in prep.json or a row).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFIED_CORPUS_DIR = Path.home() / "rag-corpus-stage1-verified"
WINDOWS_RECORD_DIR = REPO_ROOT / "docs" / "windows"
WINDOWS_DATA_DIR = REPO_ROOT / "data" / "windows"
WINDOW_STORE_CEILING_USD = 2.00

RUN_ID_PATTERN = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}-windows-prep(-[0-9]+)?$")
EMPTY_DOCUMENT_RULES = ("skip", "refuse", "one-window")
_PLUS_08 = dt.timezone(dt.timedelta(hours=8))

RUN_ID_MESSAGE = "refused: the run id does not match the required pattern"
KEY_MESSAGE = "refused: a provider key is reachable"
ENV_MESSAGE = "refused: the .env file is unreadable"
EXISTING_RECORD_MESSAGE = "refused: a record for this run id already exists"
COUNT_MESSAGE = "refused: the count record for this run id is missing or not completed"
INTERIM_EMPTY_MESSAGE = "refused: this empty-document rule is not built yet"
EXISTING_DATA_DIR_MESSAGE = "refused: a window directory for this run id already exists"


def _today() -> dt.date:
    """The run date: the system date in +08 (prep entry item 6)."""
    return dt.datetime.now(_PLUS_08).date()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="build_windows.py")
    subs = parser.add_subparsers(dest="sub", required=True)
    for name in ("count", "prep"):
        sub = subs.add_parser(name)
        sub.add_argument("--run-id", required=True)
        sub.add_argument("--tokenizer", required=True)
        if name == "prep":
            sub.add_argument("--price-per-mtok", required=True, type=float)
            sub.add_argument("--price-checked", required=True, type=dt.date.fromisoformat)
            sub.add_argument("--max-price-age-days", required=True, type=int)
            sub.add_argument("--empty-documents", required=True, choices=EMPTY_DOCUMENT_RULES)
    build = subs.add_parser("build")
    build.add_argument("--run-id", required=True)
    build.add_argument("--prep-run-id", required=True)
    build.add_argument("--tokenizer", required=True)
    build.add_argument("--price-per-mtok", required=True, type=float)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.sub == "build":
        return _build(args)
    return _run(args)


def _refuse_before_claim(args) -> dict[str, Path]:
    """The refusals that write no record, in the order of the 2026-11-12 annotation's
    point (2). Returns the reads they made, by label, for the record."""
    import score_retrieval  # the first project import: installs the network guard (item 4)

    if RUN_ID_PATTERN.fullmatch(args.run_id) is None:
        raise SystemExit(RUN_ID_MESSAGE)
    reads: dict[str, Path] = {}
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        reads["env_file"] = env_file
    try:
        keys = score_retrieval.reachable_keys(REPO_ROOT)
    except (OSError, UnicodeDecodeError):
        raise SystemExit(ENV_MESSAGE) from None
    if keys:
        raise SystemExit(KEY_MESSAGE)
    run_dir = WINDOWS_RECORD_DIR / args.run_id
    if os.path.lexists(run_dir / f"{args.sub}.json"):
        raise SystemExit(EXISTING_RECORD_MESSAGE)
    if args.sub == "prep":
        count_record = run_dir / "count.json"
        empty = _completed_count_empty_documents(count_record)
        reads["count_record"] = count_record
        if args.empty_documents in ("skip", "refuse") and empty > 0:
            raise SystemExit(INTERIM_EMPTY_MESSAGE)
        if os.path.lexists(WINDOWS_DATA_DIR / args.run_id):
            raise SystemExit(EXISTING_DATA_DIR_MESSAGE)
    return reads


def _completed_count_empty_documents(path: Path) -> int:
    """Item 12's count.json check, widened by the 2026-11-12 annotation's point (4) to one
    field. MF's ruling of 2026-12-29 changes point (4) on this: a completed record with no
    counts.empty_documents is refused under every rule, not read as no empty document."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise SystemExit(COUNT_MESSAGE) from None
    if not isinstance(data, dict) or data.get("outcome") != "completed":
        raise SystemExit(COUNT_MESSAGE)
    counts = data.get("counts")
    empty = counts.get("empty_documents") if isinstance(counts, dict) else None
    if isinstance(empty, bool) or not isinstance(empty, int) or empty < 0:
        raise SystemExit(COUNT_MESSAGE)
    return empty


_CODE_DIR = Path(__file__).resolve().parent

MANIFEST_REASON = "the corpus manifest is missing or unreadable"
TOKENIZER_REASON = "the tokenizer file is absent"
TOKENIZER_LOAD_REASON = "the tokenizer could not be loaded"
CORPUS_TEXT_REASON = "a corpus text is not valid UTF-8"
UNEXPECTED_REASON = "an unexpected error"
UNEXPECTED_MESSAGE = "failed: an unexpected error"
INTERRUPTED_REASON = "the run was interrupted"

CHECKS_BEFORE_CLAIM = {
    "count": ("run_id_pattern", "no_reachable_provider_key", "no_existing_record"),
    "prep": ("run_id_pattern", "no_reachable_provider_key", "no_existing_record",
             "count_record_completed", "empty_document_rule_built",
             "no_existing_window_directory"),
}


class _Refusal(Exception):
    """A fixed refusal after the claim: an outcome, an exception type and a reason, never
    an exception message."""

    def __init__(self, outcome: str, exception_type: str, reason: str) -> None:
        super().__init__(reason)
        self.outcome = outcome
        self.exception_type = exception_type
        self.reason = reason


def _git(*args: str) -> str:
    """git against this script's own checkout, which the tests do not patch."""
    return subprocess.run(["git", "-C", str(_CODE_DIR), *args], capture_output=True,
                          text=True, check=True).stdout


def _repo_relative(path: Path) -> str | None:
    """Relative to REPO_ROOT, looked up at call time; None outside the repo, or where the
    path could match the document-id pattern (prep entry item 11)."""
    import stage2_rebuild

    try:
        value = Path(path).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return None
    return None if stage2_rebuild._DOC_ID.search(value) else value


def _new_record(args) -> dict:
    record = {"run_id": args.run_id, "outcome": None, "exception_type": None, "reason": None,
              "checks_run": list(CHECKS_BEFORE_CLAIM[args.sub]), "reads": {},
              "tokenizer_sha256": None, "window_plan": None, "counts": None,
              "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
              "code_commit": None, "code_dirty": None, "cost": None}
    if args.sub == "prep":
        record.update(price_check=None, projected_cost_usd=None, ceiling_usd=None,
                      empty_document_rule=None, windows_file=None)
    return record


def _claim(args):
    """Claim docs/windows/<run-id>/<sub>.json by exclusive create, after every refusal
    that writes no record (2026-11-10 annotation, point (6))."""
    directory = WINDOWS_RECORD_DIR / args.run_id
    directory.mkdir(parents=True, exist_ok=True)
    try:
        return (directory / f"{args.sub}.json").open("x", encoding="ascii")
    except FileExistsError:
        raise SystemExit(EXISTING_RECORD_MESSAGE) from None


def _run(args) -> int:
    pre_claim_reads = _refuse_before_claim(args)
    record = _new_record(args)
    handle = _claim(args)
    try:
        try:
            for label, path in pre_claim_reads.items():
                record["reads"][label] = _repo_relative(path)
            record["code_commit"] = _git("rev-parse", "HEAD").strip()
            record["code_dirty"] = bool(_git("status", "--porcelain", "--", ".").strip())
            cut_docs = _count(args, record)
            if args.sub == "prep":
                _prep(args, record, cut_docs)
            record["outcome"] = "completed"
        except _Refusal as exc:
            record.update(outcome=exc.outcome, exception_type=exc.exception_type,
                          reason=exc.reason)
            raise SystemExit(f"refused: {exc.reason}") from None
        except (Exception, SystemExit) as exc:
            record.update(outcome="failed", exception_type=type(exc).__name__,
                          reason=UNEXPECTED_REASON)
            raise SystemExit(UNEXPECTED_MESSAGE) from None
        except BaseException as exc:
            record.update(outcome="failed", exception_type=type(exc).__name__,
                          reason=INTERRUPTED_REASON)
            raise
        finally:
            import score_retrieval
            import stage2_rebuild

            record["cost"] = {"model_calls": 0,
                              "network_attempts": score_retrieval.NETWORK_ATTEMPTS,
                              "spend_usd": 0.0}
            stage2_rebuild.check_record(record)
            handle.write(json.dumps(record, indent=2) + "\n")
    finally:
        handle.close()
    counts = record["counts"]
    print(f"{args.sub} completed: {counts['documents']} documents, {counts['windows']} windows,"
          f" {counts['tokens']} tokens, {counts['empty_documents']} empty documents")
    return 0


def _load_tokenizer(args, record: dict):
    """The tokenizer, for all three stages. An absent file has its own reason and every other
    failure to load it has one, with the exception type recorded and never its message (MF's
    rulings of 2026-12-29)."""
    import embeddings

    record["reads"]["tokenizer"] = _repo_relative(Path(args.tokenizer))
    failure = reason = None
    try:
        tokenizer = embeddings.LocalVoyageTokenizer(args.tokenizer)
    except FileNotFoundError:
        failure, reason = "FileNotFoundError", TOKENIZER_REASON
    except Exception as exc:
        failure, reason = type(exc).__name__, TOKENIZER_LOAD_REASON
    if failure is not None:
        # Raised outside the handlers, so no __context__ keeps the error or its message.
        raise _Refusal(TOKENIZER_OUTCOME, failure, reason)
    record["tokenizer_sha256"] = tokenizer.tokenizer_sha256
    return tokenizer


def _count(args, record: dict) -> list[tuple[str, str, list]]:
    """Shared by the count and the prep: the manifest, the tokenizer, the verified texts
    as strict UTF-8, passage_windows.cut through the module, tokens over window texts."""
    import passage_windows
    import pool_candidates

    record["reads"]["corpus_manifest"] = _repo_relative(pool_candidates.MANIFEST_PATH)
    try:
        manifest = pool_candidates.load_manifest()
    except SystemExit:
        raise _Refusal("refused: corpus manifest", "SystemExit", MANIFEST_REASON) from None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise _Refusal("refused: corpus manifest", type(exc).__name__, MANIFEST_REASON) from None
    doc_ids = [entry["id"] for entry in manifest["documents"]]

    tokenizer = _load_tokenizer(args, record)
    record["window_plan"] = {"window_words": passage_windows.WINDOW_WORDS,
                             "window_stride": passage_windows.WINDOW_STRIDE}

    record["reads"]["corpus_texts"] = _repo_relative(VERIFIED_CORPUS_DIR)
    cut_docs = []
    windows = tokens = empty = 0
    for doc_id in doc_ids:
        raw = (VERIFIED_CORPUS_DIR / f"{doc_id}.txt").read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        if text is None:
            # Raised outside the handler, so no __context__ keeps the file's bytes.
            raise _Refusal("refused: corpus text", "UnicodeDecodeError", CORPUS_TEXT_REASON)
        cut = passage_windows.cut(text)
        windows += len(cut)
        empty += len(cut) == 1 and cut[0].end_word == 0
        tokens += sum(tokenizer.count(w.text(text)) for w in cut)
        cut_docs.append((doc_id, text, cut))
    record["counts"] = {"documents": len(doc_ids), "windows": windows, "tokens": tokens,
                        "empty_documents": empty}
    return cut_docs


PRICE_OUTCOME = "refused: price check"
PRICE_AGE_REASON = "the price check is older than the allowed age"
PRICE_FUTURE_REASON = "the price check is dated after the run date"
PRICE_RATE_REASON = "the price per million tokens differs from the recorded rate"
CEILING_OUTCOME = "refused by the preflight"
CEILING_REASON = "the projected cost passes the ceiling"
EMPTY_FOUND_OUTCOME = "refused: empty documents"
EMPTY_FOUND_REASON = "the corpus has an empty document that the count record does not show"


def _prep(args, record: dict, cut_docs: list[tuple[str, str, list]]) -> None:
    """The prep's additions after the count: the dated price check, the projected cost
    and the ceiling, the empty-document rule, and the window texts with their digest."""
    import embed_corpus

    record["empty_document_rule"] = args.empty_documents
    if args.empty_documents in ("skip", "refuse"):
        if record["counts"]["empty_documents"] > 0:
            # _refuse_before_claim refused any that count.json shows, so it did not show this one.
            raise _Refusal(EMPTY_FOUND_OUTCOME, "SystemExit", EMPTY_FOUND_REASON)
        record["checks_run"].append("no_empty_document_missed")
    age = (_today() - args.price_checked).days
    record["price_check"] = {"checked": args.price_checked.isoformat(),
                             "price_per_mtok": args.price_per_mtok, "age_days": age,
                             "max_age_days": args.max_price_age_days}
    if age < 0:
        raise _Refusal(PRICE_OUTCOME, "SystemExit", PRICE_FUTURE_REASON)
    if age > args.max_price_age_days:
        raise _Refusal(PRICE_OUTCOME, "SystemExit", PRICE_AGE_REASON)
    if args.price_per_mtok != embed_corpus.VOYAGE_PRICE_PER_MTOK_USD:
        raise _Refusal(PRICE_OUTCOME, "SystemExit", PRICE_RATE_REASON)
    record["checks_run"].append("price_check")

    projected = embed_corpus.estimate_usd([record["counts"]["tokens"]])
    record["projected_cost_usd"] = projected
    record["ceiling_usd"] = WINDOW_STORE_CEILING_USD
    try:
        embed_corpus.preflight(projected, WINDOW_STORE_CEILING_USD)
    except embed_corpus.EmbedBudgetExceeded:
        over = True
    else:
        over = False
    if over:
        # Raised outside the handler, so preflight's dollar-figure message is not kept.
        raise _Refusal(CEILING_OUTCOME, "EmbedBudgetExceeded", CEILING_REASON)
    record["checks_run"].append("ceiling")

    record["windows_file"] = _write_windows(args.run_id, cut_docs)


def _write_windows(run_id: str, cut_docs: list[tuple[str, str, list]]) -> dict:
    """data/windows/<run-id>/windows.jsonl: one UTF-8 JSON object per window, in manifest
    order and then window index (second 2026-11-10 annotation, point (2)). The digest is
    of the bytes written."""
    directory = WINDOWS_DATA_DIR / run_id
    directory.mkdir(parents=True)
    digest = hashlib.sha256()
    lines = 0
    with (directory / "windows.jsonl").open("xb") as handle:
        for doc_id, text, cut in cut_docs:
            for w in cut:
                row = {"doc_id": doc_id, "index": w.index, "start_word": w.start_word,
                       "end_word": w.end_word, "start_char": w.start_char,
                       "end_char": w.end_char, "text": w.text(text)}
                data = (json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                        + "\n").encode("utf-8")
                handle.write(data)
                digest.update(data)
                lines += 1
    return {"sha256": digest.hexdigest(), "lines": lines}


# --- the keyed build (entry headed "2026-11-13 - Project 4: the keyed window-store build")
BUILD_RUN_ID_PATTERN = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}-windows-build(-[0-9]+)?$")
# score_retrieval.PROVIDER_KEYS, restated: the build must not import score_retrieval, which
# installs a network guard (entry items 4 and 9(f)); a test pins this copy to the original.
PROVIDER_KEYS = ("VOYAGE_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY")
BUILD_MODEL = "voyage-4-lite"
BUILD_DIMENSION = 1024
BUILD_INPUT_TYPE = "document"
EARLIER_BUILD_PATTERN = "docs/windows/*-windows-build*/build.json"
VECTORS_NAME = "vectors.f32"
STORE_MANIFEST_NAME = "store-manifest.json"
ROW_ORDER_RULE = "vector row i is windows.jsonl line i"
COMPLETED_BUILD_LINE = ("build completed: {windows} windows, {tokens} tokens, "
                        "{requests} requests, {billed} billed tokens")
BUILD_CHECKS_BEFORE_CLAIM = ("run_id_pattern", "no_existing_record", "prep_record_readable",
                             "no_blocking_earlier_record", "no_existing_window_directory")

PREP_RECORD_MESSAGE = ("refused: the prep record is missing, empty, unreadable"
                       " or not completed")
EARLIER_BUILD_MESSAGE = "refused: an earlier build record shows spend or cannot be classified"
READBACK_MESSAGE = "failed: the vector file differs on read-back"
READBACK_REASON = "the vector file differs on read-back"

PRICE_PREP_RATE_REASON = "the price per million tokens differs from the prep record's price"
WINDOWS_OUTCOME = "refused: window texts"
NO_WINDOWS_REASON = "the prep record counts no windows"
TOKENIZER_OUTCOME = "refused: tokenizer"
TOKENIZER_DIGEST_REASON = "the tokenizer digest differs from the prep record's"
WINDOWS_DIGEST_REASON = "the window texts digest differs from the prep record's"
WINDOWS_PARSE_REASON = "the window texts are not valid UTF-8 JSON lines"
WINDOWS_COUNT_REASON = "the window count differs from the prep record's"
WINDOWS_EMPTY_REASON = "the window texts hold no windows"
WINDOWS_TOKENS_REASON = "the token count differs from the prep record's"
KEY_OUTCOME = "refused: provider key"
DOTENV_READ_REASON = "the .env file is unreadable"
DOTENV_KEY_REASON = "a provider key is in the .env file"
NO_KEY_REASON = "no provider key is set"
# Entry item 11: one outcome per phase, as embed_corpus's _BUDGET_OUTCOMES, each with a
# fixed reason.
BUDGET_STOPS = {
    "preflight": (CEILING_OUTCOME, CEILING_REASON),
    "billed_tokens": ("refused: embedder cannot report billed tokens",
                      "the embedder cannot report billed tokens"),
    "embed": ("stopped by the ceiling", "the next request would pass the ceiling"),
}


def _read_back_bytes(path: Path) -> bytes:
    """vectors.f32 as read back from disk (2026-11-16 annotation, point (2)). Module-level
    and looked up by name at call time, so the tests can patch it."""
    return Path(path).read_bytes()


def _build(args) -> int:
    """The keyed build: entry item 5's refusals, the claim, item 9's checks, the embed and
    the store, with build.json filled in finally (items 8, 11, 12 and 15)."""
    # Entry item 4: the build's project imports come first, before any refusal, so a fresh
    # process refused on its run id has embed_corpus loaded and no guard. Never
    # score_retrieval.
    import embed_corpus
    import embeddings  # noqa: F401  (item 4; every use goes through the module)
    import stage2_rebuild

    prep, reads = _build_refuse_before_claim(args)
    record = _new_build_record(args, reads)
    state = {"phase": None, "embedder": None, "attempts": 0, "sent": [0]}
    exit_message = None
    handle = _claim(args)
    try:
        try:
            record["code_commit"] = _git("rev-parse", "HEAD").strip()
            record["code_dirty"] = bool(_git("status", "--porcelain", "--", ".").strip())
            texts, token_counts = _build_checks(args, record, prep, state)
            record["store_manifest_sha256"] = _embed_and_store(args, prep, texts,
                                                               token_counts, state)
            record["outcome"] = "completed"
        except embed_corpus.EmbedBudgetExceeded as exc:
            # Item 11: ahead of the generic branches; the phase's outcome, never the message.
            outcome, reason = BUDGET_STOPS[state["phase"]]
            record.update(outcome=outcome, exception_type=type(exc).__name__, reason=reason)
            exit_message = "refused: " + reason
        except _Refusal as exc:
            record.update(outcome=exc.outcome, exception_type=exc.exception_type,
                          reason=exc.reason)
            exit_message = "refused: " + exc.reason
        except (Exception, SystemExit) as exc:
            # Item 12, and the 2026-11-16 annotation's point (2) for the read-back mismatch.
            read_back = isinstance(exc, SystemExit) and exc.code == READBACK_MESSAGE
            record.update(outcome="failed", exception_type=type(exc).__name__,
                          reason=READBACK_REASON if read_back else UNEXPECTED_REASON)
            exit_message = READBACK_MESSAGE if read_back else UNEXPECTED_MESSAGE
        except BaseException as exc:
            record.update(outcome="failed", exception_type=type(exc).__name__,
                          reason=INTERRUPTED_REASON)
            raise
        finally:
            _finish_build_record(record, state)
            stage2_rebuild.check_record(record)
            handle.write(json.dumps(record, indent=2) + "\n")
    finally:
        handle.close()
    if exit_message is not None:
        # Raised after the handlers, so no __context__ keeps an exception or its message.
        raise SystemExit(exit_message)
    print(COMPLETED_BUILD_LINE.format(windows=len(texts), tokens=sum(token_counts),
                                      requests=record["cost"]["requests_sent"],
                                      billed=record["billed_tokens"]))
    return 0


def _build_refuse_before_claim(args) -> tuple[dict, dict]:
    """Entry item 5's refusals that write no record, in order, with the 2026-11-16
    annotation's point (1), and item 6's two reads before the claim. Returns the prep
    record and the reads to record. The prep-run-id pattern check (MF's ruling of
    2026-11-17) has no test: every test passes a prep run id that matches."""
    if BUILD_RUN_ID_PATTERN.fullmatch(args.run_id) is None:
        raise SystemExit(RUN_ID_MESSAGE)
    if os.path.lexists(WINDOWS_RECORD_DIR / args.run_id / "build.json"):
        raise SystemExit(EXISTING_RECORD_MESSAGE)
    # A prep run id that fails the prep's pattern names no prep record; refused before
    # anything is read, so no path component from the command line leaves docs/windows/.
    if RUN_ID_PATTERN.fullmatch(args.prep_run_id) is None:
        raise SystemExit(PREP_RECORD_MESSAGE)
    prep_path = WINDOWS_RECORD_DIR / args.prep_run_id / "prep.json"
    try:
        prep = json.loads(prep_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise SystemExit(PREP_RECORD_MESSAGE) from None
    if not isinstance(prep, dict) or prep.get("outcome") != "completed":
        raise SystemExit(PREP_RECORD_MESSAGE)
    earlier = sorted(REPO_ROOT.glob(EARLIER_BUILD_PATTERN))
    if any(_earlier_build_blocks(path) for path in earlier):
        raise SystemExit(EARLIER_BUILD_MESSAGE)
    if os.path.lexists(WINDOWS_DATA_DIR / args.run_id):
        raise SystemExit(EXISTING_DATA_DIR_MESSAGE)
    reads = {"prep_record": _repo_relative(prep_path),
             "earlier_build_records": {"pattern": EARLIER_BUILD_PATTERN,
                                       "found": len(earlier)}}
    return prep, reads


def _is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _earlier_build_blocks(path: Path) -> bool:
    """Entry item 7, as amended on 2026-11-13: an earlier record blocks if it is empty or
    unreadable, shows billed spend, has billed_tokens missing or null, lacks
    network_attempts or requests_sent, or counts more attempts than requests sent. A
    record it cannot classify blocks."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    if not isinstance(data, dict) or not isinstance(data.get("cost"), dict):
        return True
    billed = data.get("billed_tokens")
    attempts = data["cost"].get("network_attempts")
    sent = data["cost"].get("requests_sent")
    if not (_is_count(billed) and _is_count(attempts) and _is_count(sent)):
        return True
    return billed > 0 or attempts > sent


def _new_build_record(args, reads: dict) -> dict:
    """Entry item 15's frame: the prep's frame without its count fields, billed_tokens 0
    until the embedder exists, the cost block filled in finally, and the store manifest's
    digest."""
    return {"run_id": args.run_id, "outcome": None, "exception_type": None, "reason": None,
            "checks_run": list(BUILD_CHECKS_BEFORE_CLAIM), "reads": dict(reads),
            "tokenizer_sha256": None,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "code_commit": None, "code_dirty": None, "cost": None, "billed_tokens": 0,
            "store_manifest_sha256": None}


def _build_checks(args, record: dict, prep: dict, state: dict) -> tuple[list[str], list[int]]:
    """Entry item 9 (a) to (g) in order, then the billed-tokens phase (2026-11-16
    annotation, point (3)), all before the first request. Returns the window texts and
    their token counts."""
    import embed_corpus
    import embeddings

    # (a) Price: the check date and N from prep.json, the run date from _today(), in the
    # prep's order.
    price = prep["price_check"]
    age = (_today() - dt.date.fromisoformat(price["checked"])).days
    if age < 0:
        raise _Refusal(PRICE_OUTCOME, "SystemExit", PRICE_FUTURE_REASON)
    if age > price["max_age_days"]:
        raise _Refusal(PRICE_OUTCOME, "SystemExit", PRICE_AGE_REASON)
    if args.price_per_mtok != embed_corpus.VOYAGE_PRICE_PER_MTOK_USD:
        raise _Refusal(PRICE_OUTCOME, "SystemExit", PRICE_RATE_REASON)
    if args.price_per_mtok != price["price_per_mtok"]:
        raise _Refusal(PRICE_OUTCOME, "SystemExit", PRICE_PREP_RATE_REASON)
    record["checks_run"].append("price_check")

    # (b) Ceiling: strict preflight on the prep's token count; a stop is the preflight phase.
    state["phase"] = "preflight"
    embed_corpus.preflight(embed_corpus.estimate_usd([prep["counts"]["tokens"]]),
                           WINDOW_STORE_CEILING_USD)
    record["checks_run"].append("ceiling")

    # (c) Window count.
    if prep["counts"]["windows"] == 0:
        raise _Refusal(WINDOWS_OUTCOME, "SystemExit", NO_WINDOWS_REASON)
    record["checks_run"].append("window_count")

    # (d) Tokenizer.
    tokenizer = _load_tokenizer(args, record)
    if tokenizer.tokenizer_sha256 != prep["tokenizer_sha256"]:
        raise _Refusal(TOKENIZER_OUTCOME, "SystemExit", TOKENIZER_DIGEST_REASON)
    record["checks_run"].append("tokenizer_digest")

    # (e) Window texts, then their token sum with the tokenizer of (d).
    texts = _read_window_texts(args, record, prep)
    token_counts = [tokenizer.count(text) for text in texts]
    if sum(token_counts) != prep["counts"]["tokens"]:
        raise _Refusal(WINDOWS_OUTCOME, "SystemExit", WINDOWS_TOKENS_REASON)
    record["checks_run"].append("window_texts")

    # (f) No provider key in the .env that from_env reads.
    _refuse_dotenv_key(record)
    record["checks_run"].append("no_provider_key_in_dotenv")

    # (g) Key, named by label only.
    record["reads"]["provider_key"] = "VOYAGE_API_KEY"
    try:
        state["embedder"] = embeddings.VoyageEmbedder.from_env(model=BUILD_MODEL)
    except RuntimeError:
        raise _Refusal(KEY_OUTCOME, "RuntimeError", NO_KEY_REASON) from None
    record["checks_run"].append("provider_key")

    # 2026-11-16 annotation, point (3): billed_tokens once, as its own phase.
    state["phase"] = "billed_tokens"
    embed_corpus.billed_tokens(state["embedder"])
    record["checks_run"].append("billed_tokens")
    return texts, token_counts


def _read_window_texts(args, record: dict, prep: dict) -> list[str]:
    """Entry item 9(e): windows.jsonl read once and its digest checked against prep.json,
    then the same bytes parsed as strict UTF-8 JSON lines and their count checked. The
    empty-list refusal has no test: it is unreachable behind (c) and the count check."""
    path = WINDOWS_DATA_DIR / args.prep_run_id / "windows.jsonl"
    record["reads"]["window_texts"] = _repo_relative(path)
    raw = path.read_bytes()
    windows_file = prep["windows_file"]
    if hashlib.sha256(raw).hexdigest() != windows_file["sha256"]:
        raise _Refusal(WINDOWS_OUTCOME, "SystemExit", WINDOWS_DIGEST_REASON)
    try:
        # Split on "\n" only: str.splitlines would also split on U+2028 inside a text.
        lines = raw.decode("utf-8").split("\n")
        if lines[-1] == "":
            lines.pop()
        rows = [json.loads(line) for line in lines]
    except ValueError:
        rows = None
    if rows is None:
        # Raised outside the handler, so no __context__ keeps the file's bytes or a line.
        raise _Refusal(WINDOWS_OUTCOME, "SystemExit", WINDOWS_PARSE_REASON)
    if len(rows) != windows_file["lines"] or len(rows) != prep["counts"]["windows"]:
        raise _Refusal(WINDOWS_OUTCOME, "SystemExit", WINDOWS_COUNT_REASON)
    if not rows:
        raise _Refusal(WINDOWS_OUTCOME, "SystemExit", WINDOWS_EMPTY_REASON)
    return [row["text"] for row in rows]


def _refuse_dotenv_key(record: dict) -> None:
    """Entry item 9(f): embeddings.REPO_ROOT / ".env", the file VoyageEmbedder.from_env
    reads, looked up at call time and read strictly as UTF-8, refused if it holds a
    provider key under score_retrieval.reachable_keys' parse rule, restated line for line.
    The environment is not checked: the keyed run's key belongs there."""
    import embeddings

    env_file = embeddings.REPO_ROOT / ".env"
    if not env_file.exists():
        return
    record["reads"]["env_file"] = _repo_relative(env_file)
    try:
        text = env_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        failure, text = type(exc).__name__, None
    if text is None:
        # Raised outside the handler, so no __context__ keeps the file's bytes.
        raise _Refusal(KEY_OUTCOME, failure, DOTENV_READ_REASON)
    for line in text.splitlines():
        name, sep, value = line.partition("=")
        name = re.sub(r"^\s*export\s+", "", name).strip()
        if sep and name in PROVIDER_KEYS and value.strip().strip("'\""):
            raise _Refusal(KEY_OUTCOME, "SystemExit", DOTENV_KEY_REASON)


def _embed_and_store(args, prep: dict, texts: list[str], token_counts: list[int],
                     state: dict) -> str:
    """Entry items 10, 13 and 14 with the 2026-11-16 annotation's point (2): one attempt
    and one request per planned slice, the vectors held in memory, checked for shape,
    written, read back and re-hashed, then the store manifest, last. Returns the manifest's
    sha256. The shape check (MF's ruling of 2026-11-17) has no test: the fake embedder
    always returns the shape the manifest states."""
    import embed_corpus
    import embeddings
    import numpy as np

    data_dir = WINDOWS_DATA_DIR / args.run_id
    data_dir.mkdir(parents=True)  # immediately before the first request (ruling of 2026-11-13)
    state["phase"] = "embed"
    parts = []
    for start, stop in embeddings.plan_batches(token_counts):
        # Item 10: the build's own count, made before the call, so an attempt whose response
        # never comes back is counted. A slice the ceiling stops is counted but never sent,
        # so an embed-phase stop after one request records network_attempts 2 and
        # requests_sent 1 (MF's ruling of 2026-11-16; test_build_budget_stops' docstring).
        state["attempts"] += 1
        parts.append(embed_corpus.embed_within_ceiling(
            state["embedder"], texts[start:stop], BUILD_INPUT_TYPE, token_counts[start:stop],
            ceiling_usd=WINDOW_STORE_CEILING_USD, counter=state["sent"]))
    matrix = np.concatenate(parts)
    # No store whose shape differs from the manifest's claim: a failure, before any write.
    if matrix.shape != (len(texts), BUILD_DIMENSION):
        raise RuntimeError("the vector matrix has an unexpected shape")
    vectors = np.ascontiguousarray(matrix, dtype=np.float32).tobytes()
    vectors_path = data_dir / VECTORS_NAME
    embeddings._atomic_write_bytes(vectors_path, vectors)
    vectors_sha256 = hashlib.sha256(vectors).hexdigest()
    if hashlib.sha256(_read_back_bytes(vectors_path)).hexdigest() != vectors_sha256:
        raise SystemExit(READBACK_MESSAGE)
    manifest = {
        "prep_run_id": args.prep_run_id,
        "windows_sha256": prep["windows_file"]["sha256"],
        "windows_lines": len(texts),
        "window_plan": prep["window_plan"],
        "empty_document_rule": prep["empty_document_rule"],
        "model": BUILD_MODEL,
        "dimension": BUILD_DIMENSION,
        "input_type": BUILD_INPUT_TYPE,
        "vectors_file": VECTORS_NAME,
        "dtype": "float32",
        "shape": [len(texts), BUILD_DIMENSION],
        "vectors_sha256": vectors_sha256,
        "row_order": ROW_ORDER_RULE,
    }
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    embeddings._atomic_write_bytes(data_dir / STORE_MANIFEST_NAME, manifest_bytes)
    return hashlib.sha256(manifest_bytes).hexdigest()


def _finish_build_record(record: dict, state: dict) -> None:
    """Entry items 15 and 18 (v): every record leaves with its cost block filled.
    billed_tokens stays 0 before the embedder exists; after that it is int(tokens_used),
    or null only if reading it fails. spend_usd follows it through estimate_usd."""
    import embed_corpus

    embedder = state["embedder"]
    spend = 0.0
    if embedder is not None:
        try:
            record["billed_tokens"] = int(embedder.tokens_used)
        except (AttributeError, TypeError, ValueError):
            record["billed_tokens"] = None
        billed = record["billed_tokens"]
        spend = None if billed is None else embed_corpus.estimate_usd([billed])
    sent = state["sent"][0]
    record["cost"] = {"model_calls": sent, "network_attempts": state["attempts"],
                      "requests_sent": sent, "spend_usd": spend}


if __name__ == "__main__":
    sys.exit(main())
