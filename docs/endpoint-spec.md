# Containerised endpoint — specification (Now #3)

**Status: approved by MF, 2026-12-03. Nothing here is built.** Approval comes before any
build, as it did for `docs/attribution-spec.md`. Structured request logging has a
reserved section (§8) and is not specified here.

## 1. The criterion, and where it comes from

The plan's Now #3, "Stage attribution, and the endpoint", sets the criterion: a
containerised endpoint, with prediction identical between host and container, verified
by a committed transcript. **This spec adapts project 1's criterion.**

The only text held for project 1 is in the vault's `projects/portfolio/PLAN.md`, under
Context notes:

- The note "Verification method belongs inside the criterion" quotes project 1's
  criterion as "container prediction pixel-identical to host".
- The note "A green result on a degenerate input does not count", added 2026-07-28,
  records that project 1's first host-against-container comparison used an input on
  which two empty outputs matched trivially. The check became evidence only once it was
  re-run on inputs that could have differed.

**§4 and §5.1 narrow "pixel-identical" deliberately, to identical ordered ids.** Scores
are reported and do not gate. §5.2 carries the 2026-07-28 lesson.

## 2. What the endpoint serves

One HTTP endpoint, FastAPI served by uvicorn, run from the same code on the host and in
a container.

- **A request** carries query text and, optionally, a dev query id. When it carries
  both, the text must match that query's stored text exactly, or the request is refused.
- **BM25** serves the text. For each k (5, 10) it returns the ordered top-k document
  ids, with their scores in a separate field.
- **Dense** needs a dev query id with a stored query vector, and refuses anything else.
  The endpoint makes no query-embedding call.
- **Dev only.** The endpoint loads dev query ids, texts and vectors only, from the
  dev-only files of §3: query texts from `data/stage2/dev-queries.jsonl`, and query
  vectors from the stage 2 dev-only query-vector file. Any query id outside the dev
  suite gets one identical error, so a refusal does not show whether an id is a holdout
  id.
- **Generation** serves the text. The path exists and runs only when a provider key is
  present in the environment at run time; with no key it refuses. It goes through
  `scripts/generate.py`'s price table, preflight, ceiling and run records, so its spend
  is recorded where `recorded_spend()` reads it. That wiring is specified before the
  generation path is built. **No live call is made without MF's own spend go.**

*Annotation, 2026-12-05, MF's ruling of 2026-12-05: generation until the addendum.* Until the generation addendum is written, the endpoint's entry point refuses to start when a provider key is reachable, and the keyed generation path described here and in §3 is not built in build step 5. The addendum settles how a keyed generation run starts.

## 3. Image, mounts, keys and startup

- **The image** holds code and the dependencies of `requirements.txt` only, installed
  exactly. It uses the same Python minor version as the host's `.venv`. FastAPI and
  uvicorn are pinned exactly in `requirements.txt`, and the base image is pinned by
  digest.
- **Versions.** Host and container print their interpreter and library versions, patch
  versions included. A difference is reported and does not refuse. The manifest fields
  that record versions are named at the build stage.
- **Mounts.** Mounted read-only at run time, with paths from run-time configuration and
  no absolute path committed:
  - the stage 2 dev-only query-vector file, which holds dev query vectors only;
  - the stage 2 document matrix, which holds the document-side vectors;
  - `data/stage2/dev-queries.jsonl`, the dev query texts. It is the dev-only file that
    stage 2's `dev-queries` step writes, under ruling (10) of the "eleven rulings"
    annotation to the vault's `decisions/portfolio.md` entry headed "2026-10-05 —
    Project 4: stage 2 comparison build, design written down";
  - the window store;
  - the corpus tree the window store was built from. The tree carrying the
    `2024-00340` drift is never mounted;
  - the BM25 index source, named at the build stage.
- **Startup checks.** Host and container each run these and refuse on any failure:
  1. every mounted artefact's sha256 against the committed manifests. For
     `data/stage2/dev-queries.jsonl`, the check is against the sha256 that ruling (10)
     places in the `dev-queries` step record. The hashes are printed into the
     transcript, and an artefact outside the repo is printed under a fixed label with no
     path;
  2. the mounted query-vector rows against the dev suite's ids, read in-process from
     the `query_ids` list in `suites/dev.json`. They must match exactly, and only counts
     are printed.
- **No key is ever in the image**, in any layer or at build. A key reaches the
  generation path only through the run-time environment.

*Annotation, 2026-12-04, MF's ruling 6a: the version fields.* Each run writes
`docs/endpoint/<run-id>/manifest.json` beside `transcript.md`, never overwritten. It holds
versions and hashes only, never a document id or a query id. For each side, `host` and
`container`, it records:

- `python`: implementation, version and build, from `platform.python_implementation()`,
  `platform.python_version()` and `platform.python_build()`;
- `platform`: system, release and machine, from `platform.system()`, `platform.release()`
  and `platform.machine()`;
- `packages`: every distribution named in `requirements.txt`, with its installed version
  from `importlib.metadata.version()`;
- `blas` and `lapack`: the name and version of the backend numpy reports, with no library
  path;
- `requirements_sha256`: the sha256 of the `requirements.txt` that was installed;
- `code_commit`: the commit the code ran from. The container has no `.git`, so the
  container side gets it as a build argument when the image is built.

The container side also records `base_image_digest`, the digest §3 pins. The transcript
prints the same values. A difference is reported and does not refuse, as above. MF runs
and sweeps the manifest, and Claude Code never opens it, as with the transcript.

*Annotation, 2026-12-04, MF's ruling 19a: text encoding.* `pool_candidates.py` reads each
corpus text with `read_text(errors="replace")` and the corpus manifest with `read_text()`,
neither with an encoding argument, so both decode with the locale's preferred encoding.
Host and container both run with `PYTHONUTF8=1`: an `ENV` line in the image sets it in the
container, and the host run command sets it on the host. Each side's entry in
`manifest.json` adds two fields:

- `preferred_encoding`: from `locale.getpreferredencoding(False)`;
- `utf8_mode`: from `sys.flags.utf8_mode`.

The transcript prints both. A difference is reported and does not refuse, as for the
other version fields.

*Annotation, 2026-12-04, MF's rulings 53a and 49a: the BM25 index source, and paths inside
the container.* The BM25 index source named in the mounts above is the verified corpus
tree itself. BM25 builds no index: `pool_candidates.score_corpus` scores the mounted tree
in-process on each request, with `pool_candidates.CORPUS_DIR` pointed at the tree at
startup and the document ids taken from the corpus manifest (rulings 5c and 17a). "No
absolute path committed" applies to paths on the host. The fixed paths inside the
container, where the mounts and the run-time configuration sit, name no host location and
fall outside it.

*Annotation, 2026-12-04, MF's rulings 47a, 48b, 54c, 59a, 66a and 67a: check 1's committed
values, and what "exactly" means in check 2.* Check 1 verifies file bytes, and recomputes
two bound digests with `embeddings.matrix_sha256`, which hashes a matrix's shape, its row
keys and its bytes:

- the corpus tree, against the corpus manifest. Every manifest id must be present in the
  mounted tree with a matching sha256, and a missing or mismatched document refuses. Extra
  `.txt` files are counted and reported, and do not refuse. The `corpus_tree` digest is the
  sha256 of the UTF-8 bytes of `json.dumps(pairs, separators=(",", ":"),
  ensure_ascii=False)`, where `pairs` is the manifest's ordered list of `[id, sha256]`
  pairs;
- the stage 2 query-vector file and document matrix, by the sha256 of their bytes, against
  `matrices.new_query.sha256` in the `compare-queries` step record and
  `matrices.new.sha256` in the `compare-manifest` step record;
- the window store as a chain: `store-manifest.json` against `store_manifest_sha256` in the
  window build record, then the vectors and windows files against the `vectors_sha256` and
  `windows_sha256` the store manifest holds;
- the document bound digest, over the mounted document matrix and the stage 2 manifest's
  chunk keys, against `embedding_matrix_sha256` in `manifests/embedding-manifest.json`;
- the query bound digest, over the mounted query-vector file and the stage 2 manifest's
  `query_ids`, against `query_source.bound_sha256` in
  `runs/2026-11-19-dense-dev-selections/selections.json`.

The stage 2 embedding manifest has no committed sha256. The endpoint relies only on its
`query_ids` and chunk keys, and both are bound to committed values through the two bound
digests. Each committed file is mounted read-only and read in-process, and its own sha256
is printed under a fixed label (46c). Only match results are printed, never an id or a
chunk key. In check 2, "must match exactly" means the stage 2 manifest's `query_ids` and
the dev suite's `query_ids` hold the same ids, with no duplicates on either side and the
same count. Row order is bound by the query bound digest, not by the order of
`suites/dev.json`. Only counts are printed.

*Annotation, 2026-12-05, MF's ruling of 2026-12-05: dense aggregation.* The dense path scores through an adapter built from the two mounted matrices and the stage 2 manifest's chunk keys and `query_ids`, which the two bound digests cover, with chunk aggregation fixed to max in code (`embeddings.CHUNK_AGGREGATION`), so the stage 2 manifest's own aggregation field is not read.

*Annotation, 2026-12-08, MF's ruling of 2026-12-08: the gap between check and load.* `endpoint_startup.run_startup_checks` returns labels, hashes and counts, not paths, and `scripts/endpoint_startup.py` is unchanged in build step 5. The entry point therefore reads the config a second time with `endpoint_startup.load_config` once the checks pass, and loads the corpus manifest, the dev queries, the two matrices and the stage 2 manifest from those paths. Each of those files is read twice, once by the checks and once by the load, and nothing re-verifies the bytes the second read returns. BM25 also reads the corpus tree on every request, after the checks. A file changed after its check would be served unchecked. The gap is accepted for step 5 and stated here, not closed.

*Annotation, 2026-12-09, MF's ruling of 2026-12-08: the code commit gate.* The compare program aborts with exit code 2, writing nothing, when either side's `code_commit` is null or the two sides' values differ, so a pass cannot compare two different builds of the code. This is the one exception to "a difference is reported and does not refuse" above. Every other field of 6a and 19a is still reported only, through `endpoint_versions.compare_versions`. The host run sets `CODE_COMMIT`; the container's value comes from the build argument baked into the image.

## 4. The prediction

For each transcript query, per system and per k, the prediction is the ordered list of
top-k document ids. Host and container must return identical ordered lists. The same
ids in a different order is a mismatch.

## 5. The check

### 5.1 Primary check, and scores

The primary check is identical ordered ids for every (query, system, k). This is the
reading of "reproduces" in the vault's `decisions/portfolio.md` entry headed
"2026-10-05 — Project 4: stage 2 comparison build, design written down", item 5:
"ordered top-k document ids are identical … scores ignored".

Scores are reported separately and **do not gate**. That is the pattern of the entry
headed "2026-09-29 — Project 4: "byte-identical" for the embedding manifest excludes the
four fields that carry vector bytes…" ("The tolerance is measured and reported, and it
does not gate"), and of the 2026-10-05 entry's item 3 ("Nothing gates").

**Reporting thresholds, fixed here before any run.** For each system, over every
(query, k) score pair:

- the largest absolute difference between host and container scores;
- the count of differences above **1e-9 for BM25** and above **1e-6 for dense cosine**;
- the median, 95th and 99th percentiles of the absolute differences, nearest-rank, as
  in the 2026-10-05 entry's annotation of 2026-10-20 on compare-manifest's checks.

Stage 2 reported the minimum, 1st, 5th and 50th percentiles because it measured a cosine
similarity, which goes wrong in its low tail. This spec measures an absolute difference,
which goes wrong in its high tail, so it reports the upper percentiles instead.

The two thresholds are Claude Code's proposal of 2026-12-03, ruled by MF. They do not
come from any earlier entry. Changing them after a run needs a dated annotation here.

*Annotation, 2026-12-08, MF's ruling of 2026-12-08: one score report per system and k.* The score report of §5.1 is computed once for each (system, k), over the host and container score pairs of every selected query at that k, so a difference confined to ranks 6 to 10 is not averaged into the top-5 figures. That gives four reports: BM25 at k 5 and 10, and dense at k 5 and 10. The thresholds and the nearest-rank percentiles are unchanged; `score_report` is called with one (system, k)'s pairs at a time.

### 5.2 Against a pass that proves nothing

- **Selection.** A dev query enters the transcript only if, measured on the host, for
  each system and each k: its scores are strictly decreasing across ranks 1 to k+1, its
  top-k scores are all positive, and its BM25 and dense top-k lists differ. Selection
  runs in-process and prints counts only: dev queries considered, queries excluded by
  each condition, and queries selected.
- **Negative controls.** The compare step runs two deliberately mismatched pairs, and
  each must be reported as a mismatch:
  1. host BM25 against container dense, for the same query and k;
  2. a host list against a copy of itself with two ranks swapped.
  If either control reports a match, the check fails, whatever the real pairs show.
  Each control's result is printed.

### 5.3 Keyless, at $0

The transcript runs with no provider key, at $0, behind the network guard, enforced as
attribution-spec §7.1 enforces it for attribution and scoring: no provider key reachable
in the environment or `.env`, and a recorded call count of zero. No key is in the
container's environment. **The transcript does not cover the generation path.**

*Annotation, 2026-12-05, MF's rulings of 2026-12-04 and 2026-12-05: the endpoint's network guard.* The endpoint installs its own network guard in its entry point, before FastAPI and uvicorn are imported. `scripts/score_retrieval.py` is unchanged, and the endpoint never imports it: its guard blocks every connection, and uvicorn cannot serve under it. The endpoint's guard allows a connect only to a literal loopback address, 127.0.0.1 or ::1, on the port given at the entry point, and allows getaddrinfo only for a literal loopback address and the literal bind address. A host name, localhost included, is refused. Every other connect, connect_ex, create_connection and getaddrinfo is blocked before it reaches the network and counted, and the count is printed in the transcript (§6). The container's port is published on the host's 127.0.0.1 only. Until the generation addendum is written, the entry point refuses to start when a provider key is reachable; the addendum must settle how a keyed generation run starts under this refusal and the guard.

## 6. The transcript

**Dev queries can retrieve holdout-only documents.** The vault's `decisions/portfolio.md`
entry headed "2026-10-28 — Project 4: in-process reads for the window-store work, named
one by one" records pre-fix dev records that "hold holdout-only document ids at their
rank positions". The transcript therefore prints hashes and counts, never a document id.

- **Location.** `docs/endpoint/<run-id>/transcript.md`, never overwritten. The run id is
  checked by the rule of `check_run_id` in `scripts/attribute.py`, as for the other
  record directories.
- **Comparison.** The compare program sends each request to the host endpoint and the
  container endpoint and compares the two ordered id lists in memory.
- **What it prints, for each (query id, system, k):** the match flag, the list length
  on each side, and the sha256 of each side's ordered id list.
- **The hash encoding.** The sha256 is taken over the UTF-8 bytes of
  `json.dumps(ids, separators=(",", ":"), ensure_ascii=False)`, where `ids` is the
  ordered list of document ids, so a reader can reproduce it.
- **What else it prints:** n, the startup artefact hashes and version report of §3, the
  score report of §5.1, the selection counts and negative-control results of §5.2, and
  the network-guard call count of §5.3.
- **Which queries.** Every dev query with a stored query vector that passes §5.2's
  selection rule. n is stated, computed from the data and not written into the code.
  Each query id is checked as dev or holdout, under the plan's 2026-09-28 standing rule,
  before it is printed.
- **Who handles it.** MF runs the transcript in his own terminal and sweeps it. Claude
  Code never opens it, as with `judging/hand-check/` and `runs/`.
- **Backstop.** Before the commit, the filter must still clear whether anything in the
  transcript could name a holdout-only document.
- **Order.** The compare program is committed, with fixture tests, before any real run.

*Annotation, 2026-12-09, MF's rulings of 2026-12-08 and 2026-12-09: exit codes, and a write that fails part way.* The compare program exits 0 on a pass, 1 on a fail with both files written, and 2 on an abort with nothing written. Among the aborts, a refused run id, an existing `docs/endpoint/<run-id>/` and an unreadable dev suite are caught before any request, and a printed query id outside the dev suite or a value outside the transcript's field whitelist is caught before the run directory is made. Exit code 3 means a write failed after the run directory was made: the directory and whatever was written into it stay in place, and nothing is removed. The directory is created exclusively and each file is opened with mode "x", so "never overwritten" holds in every case, and a rerun under the same run id aborts because the directory exists.

## 7. Limits

- **The live query-embedding call is not checked.** Dense is checked on stored query
  vectors only.
- The generation path is not covered by the transcript (§5.3).
- Score differences are reported, not gated (§5.1).
- Interpreter and library version differences are reported, not gated (§3).
- Agreement shows that host and container compute the same rankings. It says nothing
  about whether the rankings are good; that is Now #2's measurement.
- The criterion is adapted from project 1's (§1).

## 8. Structured request logging

Reserved. Specified for the plan's request-logging criterion before that build starts.

## 9. What this spec does not cover

- Autoscaling, SLOs or a live dashboard, per the plan's "Explicitly out of scope".
- A chat UI or any frontend.
- A holdout pass (attribution-spec §8).
- **Changing `PLAN.md`.** The plan's Now #3 criterion wording gets a dated annotation at
  the plan refresh (task 12), not an edit.
