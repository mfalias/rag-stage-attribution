#!/usr/bin/env python3
"""Fetch the Federal Register corpus from the govinfo Bulk Data Repository.

Two subcommands:

    fetch    download the slice, extract text-only documents, write the manifest
    verify   re-derive every checksum from the local corpus and compare to the
             committed manifest, exiting non-zero on any drift

Why the Bulk Data Repository and not the govinfo API
----------------------------------------------------
`api.govinfo.gov` returns HTTP 401 `API_KEY_MISSING` without a registered
api.data.gov key. The Bulk Data Repository at www.govinfo.gov/bulkdata serves
the same material over plain anonymous HTTPS. This project's data-source rule
requires licence *and* anonymous-script fetchability, so a stranger with a
clean checkout must be able to run this file with no credentials of any kind.

**Do not port this script to api.govinfo.gov.** Doing so would silently break
that guarantee: the code would still work for whoever holds a key, and fail
for everyone else.

Text-only extraction
--------------------
Federal Register issues are US Government works and therefore not copyrightable
(17 U.S.C. 105). Two carve-outs sit inside otherwise-public-domain documents:
publications may embed third-party material included by permission, and GPO
licenses many images non-exclusively, so those images are not public domain.

This script extracts text only. `<GPH>` and `<GID>` graphic elements are
dropped, and the count of dropped elements is recorded per document in the
manifest, so the exclusion is a number a reader can check rather than a claim
in prose.

No dependencies outside the standard library, deliberately.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path

# --- configuration ----------------------------------------------------------

BULKDATA_ROOT = "https://www.govinfo.gov/bulkdata"
COLLECTION = "FR"

# The frozen slice. A historical quarter, chosen so the corpus cannot drift
# under the relevance labels: these issues are published and will not change.
# Widening this list is a recorded change, not a tweak -- it invalidates
# corpus_sha256 and every relevance judgement keyed to the old membership.
SLICE = ["2024-01", "2024-02", "2024-03"]

# Document-level elements in the Federal Register DTD.
DOC_TAGS = ("RULE", "PRORULE", "NOTICE", "PRESDOCU")

# Graphic elements: dropped by text-only extraction, counted in the manifest.
GRAPHIC_TAGS = {"GPH", "GID"}

USER_AGENT = "rag-stage-attribution/0.1 (corpus fetch; stdlib urllib)"

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = REPO_ROOT / "data" / "corpus"
CACHE_DIR = REPO_ROOT / "data" / "cache"
MANIFEST_PATH = REPO_ROOT / "manifests" / "corpus-manifest.json"

SCHEMA = "rag-stage-attribution/corpus-manifest/v1"


# --- helpers ----------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_text(text: str) -> str:
    """Collapse all whitespace to single spaces.

    Checksums are taken over this normalized form so that reflowing or
    re-indentation upstream does not read as a content change.
    """
    return re.sub(r"\s+", " ", text).strip()


def extract_text(elem: ET.Element) -> tuple[str, int]:
    """Return (normalized text, count of graphic elements dropped).

    Walks the tree rather than using itertext() so that GPH/GID subtrees can be
    skipped and counted. Tail text of a dropped element is kept: the tail
    belongs to the parent's flow, not to the graphic.
    """
    parts: list[str] = []
    dropped = 0

    def walk(node: ET.Element) -> None:
        nonlocal dropped
        if node.tag in GRAPHIC_TAGS:
            dropped += 1
            if node.tail:
                parts.append(node.tail)
            return
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child)
        if node.tail:
            parts.append(node.tail)

    walk(elem)
    return normalize_text(" ".join(parts)), dropped


def field(parent: ET.Element | None, tag: str) -> str | None:
    if parent is None:
        return None
    node = parent.find(tag)
    if node is None:
        return None
    value = normalize_text("".join(node.itertext()))
    return value or None


FRDOC_RE = re.compile(r"FR Doc\.?\s+([A-Za-z0-9][A-Za-z0-9\-]*)")


def document_id(doc: ET.Element, issue: str, ordinal: int) -> tuple[str, bool]:
    """Stable per-document id, plus whether it had to be synthesized.

    Prefers the FR Doc number, which is the Federal Register's own identifier.
    Falls back to issue+ordinal when FRDOC is absent or unparseable; the
    manifest records which ids were synthesized so the fallback rate is visible
    rather than silent.
    """
    frdoc = field(doc, "FRDOC")
    if frdoc:
        match = FRDOC_RE.search(frdoc)
        if match:
            return match.group(1), False
    return f"{issue}-{doc.tag}-{ordinal:04d}", True


def http_get(url: str, timeout: int = 180) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"{url} returned HTTP {response.status}")
        return response.read()


# --- corpus construction ----------------------------------------------------


def parse_issue(xml_bytes: bytes, issue: str) -> list[dict]:
    """Split one daily issue into text-only documents."""
    root = ET.fromstring(xml_bytes)
    documents = []
    for ordinal, doc in enumerate(
        (e for e in root.iter() if e.tag in DOC_TAGS), start=1
    ):
        text, graphics_dropped = extract_text(doc)
        if not text:
            continue
        doc_id, synthesized = document_id(doc, issue, ordinal)
        preamble = doc.find("PREAMB")
        documents.append(
            {
                "id": doc_id,
                "issue": issue,
                "type": doc.tag,
                "agency": field(preamble, "AGENCY"),
                "subject": field(preamble, "SUBJECT"),
                "sha256": sha256_bytes(text.encode("utf-8")),
                "words": len(text.split()),
                "chars": len(text),
                "graphics_excluded": graphics_dropped,
                "id_synthesized": synthesized,
                "_text": text,
            }
        )
    return documents


def corpus_digest(documents: list[dict]) -> str:
    """Hash over (id, sha256) pairs, sorted.

    Deterministic and order-independent: a rebuild that retrieves the same
    documents produces the same digest regardless of fetch order. Fetch
    timestamps are deliberately excluded -- they are metadata about the run,
    not about the corpus.
    """
    lines = "".join(f"{d['id']}\t{d['sha256']}\n" for d in sorted(documents, key=lambda d: d["id"]))
    return sha256_bytes(lines.encode("utf-8"))


def do_fetch(args: argparse.Namespace) -> int:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    sources = []
    documents: list[dict] = []
    duplicate_ids = 0
    seen: dict[str, int] = {}

    for month in SLICE:
        year, mm = month.split("-")
        url = f"{BULKDATA_ROOT}/{COLLECTION}/{year}/{mm}/{COLLECTION}-{month}.zip"
        cached = CACHE_DIR / f"{COLLECTION}-{month}.zip"

        if cached.exists() and not args.refresh:
            print(f"  cached  {url}", file=sys.stderr)
            payload = cached.read_bytes()
        else:
            print(f"  GET     {url}", file=sys.stderr)
            try:
                payload = http_get(url)
            except (urllib.error.URLError, RuntimeError) as exc:
                print(f"FAILED to fetch {url}: {exc}", file=sys.stderr)
                return 2
            cached.write_bytes(payload)

        issue_count = 0
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for name in sorted(archive.namelist()):
                if not name.endswith(".xml"):
                    continue
                issue = Path(name).stem.replace(f"{COLLECTION}-", "")
                for doc in parse_issue(archive.read(name), issue):
                    # Disambiguate rather than drop: a collision means two
                    # documents share an FR Doc number, which is real and
                    # should stay visible in the corpus.
                    if doc["id"] in seen:
                        seen[doc["id"]] += 1
                        duplicate_ids += 1
                        doc["id"] = f"{doc['id']}--{seen[doc['id']]}"
                        doc["id_synthesized"] = True
                    else:
                        seen[doc["id"]] = 0
                    documents.append(doc)
                issue_count += 1

        sources.append(
            {
                "month": month,
                "url": url,
                "sha256": sha256_bytes(payload),
                "bytes": len(payload),
                "issues": issue_count,
            }
        )
        print(f"          {issue_count} issues", file=sys.stderr)

    if not documents:
        print("No documents extracted -- refusing to write a manifest.", file=sys.stderr)
        return 2

    for doc in documents:
        (CORPUS_DIR / f"{doc['id']}.txt").write_text(doc.pop("_text"), encoding="utf-8")

    documents.sort(key=lambda d: d["id"])

    manifest = {
        "schema": SCHEMA,
        "corpus": {
            "collection": COLLECTION,
            "collection_name": "Federal Register",
            "source": "govinfo Bulk Data Repository",
            "slice": SLICE,
            "slice_note": (
                "A frozen historical quarter. These issues are published and will not "
                "change, so the corpus cannot drift under the relevance labels."
            ),
            "document_count": len(documents),
            "word_count": sum(d["words"] for d in documents),
            "corpus_sha256": corpus_digest(documents),
            "corpus_sha256_covers": (
                "sorted (id, sha256) pairs only -- not fetch timestamps, not file order"
            ),
        },
        "licence": {
            "status": "public domain (work of the US Government)",
            "basis": "17 U.S.C. 105, as stated at https://www.govinfo.gov/about/policies",
            "checked": "2026-08-11",
            "carve_outs": [
                "Publications may embed third-party copyrighted material included by permission.",
                "GPO licenses many images non-exclusively; those images are not public domain.",
            ],
        },
        "extraction": {
            "scope": "TEXT ONLY",
            "why": (
                "The public-domain claim is true of the source. Text-only extraction is what "
                "makes it true of what this repository actually holds, given the carve-outs above."
            ),
            "graphic_elements_dropped": sorted(GRAPHIC_TAGS),
            "graphics_excluded_total": sum(d["graphics_excluded"] for d in documents),
            "documents_with_graphics": sum(1 for d in documents if d["graphics_excluded"]),
            "normalization": "all whitespace runs collapsed to a single space, then stripped",
            "document_elements": list(DOC_TAGS),
        },
        "integrity": {
            "ids_synthesized": sum(1 for d in documents if d["id_synthesized"]),
            "ids_synthesized_note": (
                "Documents whose FR Doc number was absent or unparseable, plus any "
                "disambiguated collisions. Recorded so the fallback rate is visible."
            ),
            "duplicate_frdoc_numbers": duplicate_ids,
        },
        "sources": sources,
        "documents": documents,
    }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(
        f"\n{len(documents)} documents, {manifest['corpus']['word_count']:,} words\n"
        f"corpus_sha256 {manifest['corpus']['corpus_sha256']}\n"
        f"manifest      {MANIFEST_PATH.relative_to(REPO_ROOT)}\n"
        f"fetched at    {stamp} (not part of corpus_sha256)",
        file=sys.stderr,
    )
    return 0


def do_verify(args: argparse.Namespace) -> int:
    """Re-derive every checksum from the local corpus and compare.

    This is the criterion made executable. A manifest that asserts checksums
    nobody re-computes is a claim, not a check.
    """
    if not MANIFEST_PATH.exists():
        print(f"No manifest at {MANIFEST_PATH}", file=sys.stderr)
        return 2
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    missing, mismatched, checked = [], [], 0
    for doc in manifest["documents"]:
        path = CORPUS_DIR / f"{doc['id']}.txt"
        if not path.exists():
            missing.append(doc["id"])
            continue
        actual = sha256_bytes(path.read_text(encoding="utf-8").encode("utf-8"))
        if actual != doc["sha256"]:
            mismatched.append(doc["id"])
        checked += 1

    recomputed = corpus_digest(manifest["documents"])
    digest_ok = recomputed == manifest["corpus"]["corpus_sha256"]

    print(f"documents in manifest : {len(manifest['documents'])}")
    print(f"checksums re-derived  : {checked}")
    print(f"missing from disk     : {len(missing)}")
    print(f"checksum mismatches   : {len(mismatched)}")
    print(f"corpus_sha256         : {'OK' if digest_ok else 'MISMATCH'}")

    for label, items in (("missing", missing), ("mismatched", mismatched)):
        for item in items[:10]:
            print(f"  {label}: {item}")
        if len(items) > 10:
            print(f"  ... and {len(items) - 10} more {label}")

    if missing or mismatched or not digest_ok:
        return 1
    print("\nAll checksums re-derived and matching.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download the slice and write the manifest")
    fetch.add_argument(
        "--refresh",
        action="store_true",
        help="re-download source archives even if cached locally",
    )
    fetch.set_defaults(func=do_fetch)

    verify = sub.add_parser("verify", help="re-derive checksums and compare to the manifest")
    verify.set_defaults(func=do_verify)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
