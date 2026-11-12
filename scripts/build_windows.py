"""The count and prep stages of the window-store build, and a stub for the keyed build.

count  counts the documents, windows, tokens and empty documents of the verified corpus
       copy and writes docs/windows/<prep-run-id>/count.json.
prep   repeats the count, checks the dated price and the ceiling, writes the window texts
       to data/windows/<prep-run-id>/windows.jsonl and writes docs/windows/<prep-run-id>/prep.json.
build  refuses: it is not built yet.

The vault's decisions/portfolio.md governs this script: the entry of 2026-11-06 headed
"Project 4: the window-build prep stage and the dated price check", and its annotations
of 2026-11-10 and 2026-11-12. Output is counts only: no query id, document id or BIRD
task key is printed or recorded. No project module is imported at the top: score_retrieval
installs a network guard, and the build must not have one.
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
BUILD_STUB_MESSAGE = "refused: build is not built yet"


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
    subs.add_parser("build")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.sub == "build":
        raise SystemExit(BUILD_STUB_MESSAGE)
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
    field. A completed record with no counts.empty_documents records no empty document."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise SystemExit(COUNT_MESSAGE) from None
    if not isinstance(data, dict) or data.get("outcome") != "completed":
        raise SystemExit(COUNT_MESSAGE)
    counts = data.get("counts", {})
    empty = counts.get("empty_documents", 0) if isinstance(counts, dict) else None
    if isinstance(empty, bool) or not isinstance(empty, int) or empty < 0:
        raise SystemExit(COUNT_MESSAGE)
    return empty


_CODE_DIR = Path(__file__).resolve().parent

MANIFEST_REASON = "the corpus manifest is missing or unreadable"
TOKENIZER_REASON = "the tokenizer file is absent"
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


def _count(args, record: dict) -> list[tuple[str, str, list]]:
    """Shared by the count and the prep: the manifest, the tokenizer, the verified texts
    as strict UTF-8, passage_windows.cut through the module, tokens over window texts."""
    import embeddings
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

    record["reads"]["tokenizer"] = _repo_relative(Path(args.tokenizer))
    try:
        tokenizer = embeddings.LocalVoyageTokenizer(args.tokenizer)
    except FileNotFoundError:
        raise _Refusal("refused: tokenizer", "FileNotFoundError", TOKENIZER_REASON) from None
    record["tokenizer_sha256"] = tokenizer.tokenizer_sha256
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


def _prep(args, record: dict, cut_docs: list[tuple[str, str, list]]) -> None:
    """The prep's additions after the count: the dated price check, the projected cost
    and the ceiling, the empty-document rule, and the window texts with their digest."""
    import embed_corpus

    record["empty_document_rule"] = args.empty_documents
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


if __name__ == "__main__":
    sys.exit(main())
