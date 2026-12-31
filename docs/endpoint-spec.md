# Containerised endpoint — specification (Now #3)

**Status: approved by MF, 2026-12-03. Nothing here is built.** Approval comes before any
build, as it did for `docs/attribution-spec.md`. Structured request logging has a
reserved section (§8) and is not specified here.

*Annotation, 2026-12-11, MF's ruling D2c of 2026-12-11: request logging specified.* §8 now specifies structured request logging, under its "Reserved" line. The text above is not edited.

*Annotation, 2026-12-23 (ruled by MF): "Nothing here is built" no longer holds.* The endpoint and its container, the compare program and its transcript, request logging (§8) and the generation client (§10) are built. The text above is not edited.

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

*Annotation, 2026-12-10, MF's plan ruling 1b of 2026-12-10: generation, after the addendum.* §10 is the generation addendum. In this section, "the endpoint's generation path" and "Generation serves the text" mean a separate keyed client, `scripts/endpoint_generate.py`, which takes rankings from the keyless endpoint and generates through `scripts/generate.py`'s functions. The endpoint has no generation route. Its entry point keeps refusing to start when a provider key is reachable, now with no end date rather than until the addendum. The annotation above is not edited.

*Annotation, 2026-12-22, MF's ruling of 2026-12-22: length limits on /rank.* `text` is limited to 1 to 4,000 characters and `query_id` to at most 64. A request over either limit gets the fixed 422, "request is not valid", which repeats neither value, and its log record carries the common fields only (§8.3). The limit is checked before any id is looked up, so an id over 64 characters gets the 422 whether or not it is a dev or holdout id. Every id of 64 characters or fewer outside the dev suite still gets the one identical error. The limits apply after the request body has been read and do not cap its size. The text above is not edited.

*Annotation, 2026-12-24, MF's rulings of 2026-12-23 and 2026-12-24: a cap on the /rank request body.* The body of a POST /rank request is limited to 65,536 bytes, counted as received. A larger body gets a fixed 413, `{"error": "request body is too large"}`. A request whose Content-Length is over the cap is refused before any of its body is read. A body sent without a Content-Length is refused at the first chunk that passes the cap. The cap is checked before the body is parsed and before any id is looked up, so a 413 does not show whether an id is a dev or holdout id. It applies to POST /rank only. The largest request the length limits allow, with every character written as a JSON escape and one space after each colon and comma, is 48,930 bytes. The annotation of 2026-12-22 says that its limits do not cap the body's size; that is still true of those limits, and this cap is separate. The text above is not edited.

*Annotation, 2026-12-24, MF's ruling of 2026-12-24: a body that cannot be parsed.* A POST /rank body within the cap that cannot be read or parsed gets the same fixed 422 as any other invalid request, "request is not valid", and its record carries the common fields only (§8.3). Four cases were seen: bytes that are not UTF-8, very deeply nested JSON, a number of 5,000 digits, and a client that leaves before its body is complete. Before this change FastAPI answered with its own 400, and the record failed its check and was counted in `log_dropped`. 404 and 405 answers are unchanged. The text above is not edited.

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

*Annotation, 2026-12-11, MF's ruling D2c of 2026-12-11: a writable mount for the log.* Every mount listed above is read-only. §8.6 adds one writable bind mount, the log directory at `/logs` in the container, named by `ENDPOINT_LOG_DIR` at run time and writable by uid 65534. Every data mount above stays read-only. The startup checks of this section do not cover the log directory; §8.6's own refusals do. The text above is not edited.

*Annotation, 2026-12-21 (ruled by MF): the committed start.* `scripts/endpoint_container.py` holds the build and the run of this image: `build` refuses unless the tree is clean and passes the full HEAD as `CODE_COMMIT`, and `run` mounts every artefact read-only from a host config file given at run time, with `/logs` the one writable bind mount when a log directory is given, and passes no provider key. The text above is not edited.

*Annotation, 2026-12-30, MF's ruling of 2026-12-30: limits on docker run.* `scripts/endpoint_container.py` now starts every container with `--cap-drop ALL`, `--security-opt no-new-privileges`, `--pids-limit 256`, `--memory 3072m` and `--memory-swap 3072m`, with no option to change them. The image built from 6c3bc1a was first measured without limits: `memory.peak` was 703,209,472 bytes after startup and 2,675,773,440 bytes after the load, with at most 54 processes. The load was one largest-size BM25 request and one dense request sent alone, then 80 largest-size BM25 requests and 35 dense dev-query requests sent 40 at once. Forty was taken as the most the server runs in parallel, which was not checked against the installed version. The ruled limit had been twice the measured peak, but that is more than the 4,106,539,008 bytes Docker had on the measuring machine, so it could not have applied; 3072 MiB was chosen instead. Under the limits the same load returned 200 for every request with the same response hashes, `memory.peak` was 2,694,488,064 bytes, `memory.events` showed max 0 and oom_kill 0, and there were at most 54 processes. The text above is not edited.

*Annotation, 2026-12-30, MF's ruling of 2026-12-30: run requires --log-dir.* `run` in `scripts/endpoint_container.py` now refuses without `--log-dir`, before any docker call and before `container-config.json` is written, so `/logs` is always mounted. The reason: a container started without it exited with "refusing to start: ENDPOINT_LOG_DIR is not set", seen 2026-12-30. The text above is not edited.

*Annotation, 2026-12-31, MF's rulings of 2026-12-31: the hash lock.* `requirements.txt` is now a hash lock, compiled from `requirements.in` by `pip-compile` (pip-tools 7.7.0). It holds the runtime packages only, 33 pins, with the runtime versions unchanged. The image installs it with `--require-hashes --no-deps --only-binary=:all:`. The test tools moved to `requirements-test.txt`, pinned exactly and without hashes. The tests for this were committed at `f0dc052` and the lock at `77851f1`. The latest host-against-container transcript (§6, annotation of 2026-12-23) predates the lock, and its rerun is pending. The text above is not edited.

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

*Annotation, 2026-12-10, MF's plan rulings 1b and 4a of 2026-12-10: the key refusal and the guard, after the addendum.* §10 settles how a keyed generation run starts: in a separate client process under its own guard (§10.5), never in the endpoint's process. The endpoint's key refusal and its guard stay as the 2026-12-05 annotation describes them, with no end date, and test 15 is unchanged. The transcript stays keyless at $0 and still does not cover the generation path. The annotation above is not edited.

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

*Annotation, 2026-12-22, MF's ruling of 2026-12-22: what the committed transcript covers.* The transcript in `docs/endpoint/2026-12-09-endpoint-step9/` was made before request logging, the 2026-12-22 pins and the /rank length limits, and is evidence for the commit it records only. The text above is not edited.

*Annotation, 2026-12-23, MF's ruling of 2026-12-23: the rerun transcript.* `docs/endpoint/2026-12-23-endpoint-ship/`, committed at `9c9d942`, holds a second host-against-container transcript. It was made at `ba8c3e4`, after request logging, the 2026-12-22 pins and the /rank length limits, and is evidence for that commit only. It selected 35 of 35 dev queries, and its verdict is pass. The text above is not edited.

*Annotation, 2026-12-31, MF's rulings of 2026-12-31: the transcript on the hash lock.* `docs/endpoint/2026-12-31-endpoint-hashlock/`, committed at `56038a5`, holds a third host-against-container transcript. It was made at `db4a643`, with both sides on the 33 pins of the hash lock and the same `requirements_sha256`, and is evidence for that commit only. It selected 35 of 35 dev queries, refused none of the 70 requests to each side, and its verdict is pass. The two sides differ in `blas`, `lapack`, `platform` and `python`, which do not decide the verdict; `base_image_digest` is recorded for the container only and is not compared. The text above is not edited.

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

*Specified 2026-12-11, under MF's rulings of 2026-12-11 on the logging plan (1a to 13, cited
here as logging 1a and so on). The line above is not edited.*

### 8.1 The criterion, and where this departs from it

The plan's request-logging criterion, in the vault's `projects/rag-retrieval/PLAN.md`, under
"3. Stage attribution, and the endpoint" in the Now section: "Structured request logging on
the endpoint: query, retrieved IDs, latency per stage, token usage. Verified by a committed
sample log from a real request." This section departs from its wording in three places,
each for a reason stated here:

- **Query.** A record carries a dev query id, and a text hash only when the text matched
  the stored dev text. It never carries query text (§8.3, logging 2b).
- **Retrieved IDs.** A record carries, for each k, the §6 sha256 of the ordered id list
  and its length, never an id. Dev queries can retrieve holdout-only documents (§6), and
  a committed log is held to the transcript's rule (logging 3a).
- **Token usage.** The endpoint has no generation route, so its log has no token field.
  Token usage is recorded per answer in the generation client's `run.json` (§8.8,
  logging 5a).

The plan's criterion wording gets a dated annotation at the plan refresh (task 12), not an
edit, as §9 sets out (logging 12b).

### 8.2 What is logged

One JSON Lines record per request to POST /rank, GET /report and GET /versions, whatever
the outcome: a 200, a refusal (400), an invalid request (422) or an internal error (500).
uvicorn's access log stays off (logging 1a).

*Annotation, 2026-12-24, MF's ruling C1 of 2026-12-24: the 413.* A POST /rank refused for the size of its body (413, §2's annotation of 2026-12-24) also writes one record. The text above is not edited.

### 8.3 The record

Every record:

- `schema`: 1.
- `ts`: the UTC time the request arrived, ISO 8601 with milliseconds and a `Z`.
- `seq`: a counter per process, from 1.
- `side`: `container` when `BASE_IMAGE_DIGEST` is set, otherwise `host`.
- `code_commit`: `CODE_COMMIT` when it is 40 lowercase hex characters, otherwise null.
- `route` and `status`.
- `outcome`: `ok`, or the response body's fixed label.
- `total_us`: whole microseconds, from the request's arrival to the response's start.
- `log_dropped`: records this process dropped or failed to write before this one (§8.7).

A /rank record whose body validated also carries:

- `system`: `bm25` or `dense`.
- `query_id_present`: whether the body named an id.
- `query_id`: the id, only when it is in the endpoint's dev texts; otherwise null. An id
  refused under the unknown-query label is never logged, so a record cannot show that
  a holdout id was sent (§2).
- `text_chars`: the text's length in characters, null when the id was refused as unknown.
- `text_sha256`: the sha256 of the text's UTF-8 bytes, only when the text equals the
  stored dev text for the named id; otherwise null.
- `free_text`: true when the body named no id.
- `ids`: on a 200, for each k, `{"n": <length>, "sha256": <§6 hash of the ordered ids>}`,
  in the encoding of `endpoint_compare.ids_sha256`, so a log hash can be checked against a
  transcript hash; otherwise null.
- `stages`: `check_us`, `score_us`, `select_us` and `serialise_us`, each in whole
  microseconds, or null for a stage the request did not reach (§8.5).

A 422 record carries the common fields only.

*Annotation, 2026-12-11, MF's ruling of 2026-12-11 on the round 1 draft (gap 1a): the outcome value.* `outcome` stores the known label a response body starts with, matched against `ok`, the seven labels of `endpoint_ranking`, and the /rank labels of `endpoint_app`: the text mismatch, dense needing a dev query id, an invalid request and an internal error. A count that a label carries is not stored. A body that matches none of them is stored as the fixed value `unlisted`. The text above is not edited.

*Annotation, 2026-12-24, MF's ruling C1 of 2026-12-24: a 413 record.* A 413 record carries the common fields only, like a 422 record, because its body was never parsed. Its `outcome` is `request body is too large`, which joins the /rank labels of `endpoint_app` in the annotation above. `schema` stays 1. The text above is not edited.

### 8.4 What never enters a record

No query text, document id, score, path, header, client address, exception message or
environment value other than `CODE_COMMIT` and `BASE_IMAGE_DIGEST`'s presence. Each record
is checked when written, against a fixed field whitelist and a pattern per field: fixed
label sets, 64-character lowercase hex, 40-character lowercase hex, ISO timestamps,
non-negative integers, booleans, and dev query ids. A record that fails the check is not
written and is counted in `log_dropped` (logging 10a).

### 8.5 Stage timings

`rank()` takes an optional timer argument, None by default, so its return value and every
existing caller are unchanged (logging 4a as ruled). The stages are the dev-id and text
check, scoring (`bm25_ranking` or `dense_ranking`), top-k selection, and building the
response. Each is timed with `time.perf_counter_ns`. Validation runs before the route, so
only `total_us`, timed by an ASGI middleware, covers it. Timings are reported per side and
never compared between host and container.

### 8.6 Where the log is written

The directory is named by the environment variable `ENDPOINT_LOG_DIR`, which must be an
absolute path. After the key refusal and before `ENDPOINT_CONFIG` is read, the entry point
refuses to start, under a fixed label naming no path, when the variable is unset, is not
absolute, does not name a writable directory, or the file it would open exists
(logging 7a, 8a). `load_config` and its fixed label set are unchanged. The labels (MF's
ruling D3a of 2026-12-11):

- "refusing to start: ENDPOINT_LOG_DIR is not set"
- "refusing to start: ENDPOINT_LOG_DIR is not an absolute path"
- "refusing to start: the log directory is not writable"
- "refusing to start: the log file already exists"

Each process start opens one file, `<UTC start, %Y%m%dT%H%M%SZ>-<side>.jsonl`, with mode
"x". On the host the directory is outside the repo. In the container it is a writable bind
mount at `/logs`, writable by uid 65534, with `ENDPOINT_LOG_DIR` set at run time, never in
the image (MF's ruling D4a of 2026-12-11). Every data mount of §3 stays read-only.

### 8.7 Size, writes and failures

No rotation: a file is never overwritten or rolled. A record that would take the file past
64 MiB (67,108,864 bytes) is dropped and counted. Records are appended and flushed one at a
time under a lock, since sync routes run in a thread pool. A failed write never changes the
response, and is counted the same way. /report and its body are unchanged (logging 9a).

### 8.8 Generation and spend

The generation client's POST /rank calls are logged like any request. No run id passes to
the endpoint, and the client is unchanged (logging 6a). Token usage lives per answer in the
client's `runs/<run-id>/run.json`, as `generate.answer_one` builds each answer:
`usage.input_tokens`, `usage.output_tokens`, `spend_usd`, `from_cache` and
`request_sha256`. The record's `cost` block holds run totals only. A replayed answer
carries its stored response's usage with `spend_usd` 0.

### 8.9 The committed sample

The criterion's sample comes from a keyless run at $0, from a fresh container with an
empty log directory, so the file holds four requests only: POST /rank for BM25 and for
dense on one dev query, with its id and stored text; one POST /rank naming an id that is
neither a dev nor a holdout id, refused as unknown; and one GET /versions. MF runs it and
sweeps it. Claude Code never opens it, as with the transcript (logging 11).

`scripts/check_endpoint_log.py` is committed with fixture tests before any real run. It
reads the file in-process, prints counts only, and checks each record against §8.3's
whitelist and patterns, that no string holds an absolute-path prefix or a key prefix,
that every `query_id` is in the dev suite's `query_ids`, and that the file holds exactly
the four requests above, with their routes, statuses and outcomes. It exits 0 on a pass,
1 on a failed check, and 2 when the file cannot be read. MF's codepoint sweep follows,
then the commit to `docs/endpoint/<run-id>/request-log.jsonl`, under the run-id rule of
`check_run_id`. The file's path joins criterion 3's history-scan list (logging 10a).

### 8.10 Build order and tests

Round 1 is failing tests with a stub module, `scripts/endpoint_log.py`: tests for the
record, the checks of §8.4, the writer, the cap and the startup refusals; app-level tests
through `build_app`, which takes an optional log argument, None by default, so the
existing app tests are unchanged; the checker's fixture tests; and the Dockerfile's COPY
line with test 71's list. Existing tests that call the entry point past the key refusal
need `ENDPOINT_LOG_DIR` set, and the tests-stage draft names each one. Round 2 is the
logic. Each round is its own go, with its red or green counts stated before the run.

*Annotation, 2026-12-11, MF's rulings of 2026-12-11 on the round 1 draft (gaps 2a and 8a): test 71.* Test 71 holds no list of its own. It compares the Dockerfile's COPY list with the import closure of `endpoint_app`, computed when it runs, and test 71a checks each copied script's imports. Round 1 therefore changes the COPY line only, in the same commit as `endpoint_app`'s import of `endpoint_log`, and tests 71 and 71a are not edited. The text above is not edited.

### 8.11 Limits

- Latency differs by machine and load. It is reported, never gated.
- The provider calls are not in the endpoint log. Their usage and spend are in `run.json`
  (§8.8).
- The gap between check and load (§3 annotation of 2026-12-08) applies to what a logged
  request was served from.
- A dropped record leaves a gap in `seq`, and `log_dropped` counts it.
- The log shows which requests were served and how fast, not whether the rankings are good.
- Requests to any other path or method (404, 405) are not logged, so no request path string can enter a record.

*Annotation, 2026-12-11, MF's ruling 1a of 2026-12-11 on the round 2 logic: a /rank 500 outside the route.* A /rank 500 raised outside the route's own handling, by Starlette's error middleware, carries none of the /rank fields, because the route never handed them over. Its record fails `check_record` for want of those fields and is counted in `log_dropped`, not recorded. The route catches every exception it can see, so only an error outside it reaches this case. The text above is not edited.

## 9. What this spec does not cover

- Autoscaling, SLOs or a live dashboard, per the plan's "Explicitly out of scope".
- A chat UI or any frontend.
- A holdout pass (attribution-spec §8).
- **Changing `PLAN.md`.** The plan's Now #3 criterion wording gets a dated annotation at
  the plan refresh (task 12), not an edit.

## 10. Addendum, 2026-12-10: generation

*MF's rulings of 2026-12-10, in three rounds: on the build step 10 plan (1b to 11a, cited here as plan 1b and so on), on the addendum draft (1a, 2a, 3, 4a to 9a and 10b, cited as draft 2a and so on), and on the revised draft (1a to 6a, cited as revision 1a and so on).*

### 10.1 What this amends

§2's generation path is a separate keyed client, `scripts/endpoint_generate.py`, not a route of the endpoint (plan 1b, plan 3a). The endpoint is unchanged: it serves POST /rank, GET /report and GET /versions, refuses to start when a provider key is reachable, and runs under the guard of the §5.3 annotation of 2026-12-05. `scripts/endpoint_run.py` and `scripts/generate.py` are unchanged (plan 2b, plan 3a). Test 15 is unchanged.

### 10.2 Two processes

The endpoint runs keyless, on the host or in the container, published on 127.0.0.1 only. The client runs on the host, in its own process, and is the only process given a provider key, through its run-time environment. No key is in the image (§3), and the container never receives one. The client takes its rankings from either side, on the port it is given, and records which side through the endpoint's GET /versions (plan 7a).

### 10.3 The order of a run

The client refuses at the first failure, with nothing written, exit 2 (§10.8):

1. no `ANTHROPIC_API_KEY` in its environment, `ANTHROPIC_AUTH_TOKEN` also set, or `ANTHROPIC_BASE_URL` set (draft 4a, draft 5a);
2. the generation config is unset, not an absolute path, or missing a key (§10.11);
3. the run id fails the run-id rule, copied from `attribute.check_run_id` with a pinning test (draft 6a), or `runs/<run-id>/` exists;
4. `generate.check_frozen()` refuses;
5. the selections record's system differs from `--system`, or it ranks to fewer than `--k`;
6. the dev query texts. The client reads the dev query file named in config, `data/stage2/dev-queries.jsonl`, and checks its sha256 in-process against `output.sha256` in the dev-queries step record named in config, as the endpoint does at startup. It prints only the match result, and refuses on a mismatch before contacting the endpoint (draft 2a). A query in the selections record with no text in that file refuses (revision 5a);
7. the client installs its guard (§10.5);
8. it reads GET /versions, then sends POST /rank for each query in the selections record, with the query's id and its text from step 6. Any refusal from the endpoint refuses the whole run. Any query whose top-k ids, in order, differ from the selections record's top-k refuses the whole run (plan 5a);
9. the shown documents. For each document in any query's top-k, the client reads `<doc_id>.txt` from the verified corpus tree named in config and checks its bytes' sha256 against that id's entry in the corpus manifest named in config. A document missing from the tree, absent from the manifest, or failing its hash refuses before the estimate (draft 3). Text comes from the client's own `doc_text` (§10.12), never from `answering_passages` (draft 10b);
10. it builds items with `generate.items_from_selections`, passing the client's `doc_text`. The k = 5 context is the first five windows of the k = 10 record.

With `--estimate-only`, it then runs `generate.estimate_pass`, prints the estimate, the ceiling and the verdict, writes no record, and stops. Otherwise it runs `generate.generate_pass` and writes the record.

*Annotation, 2026-12-10, MF's rulings of 2026-12-10 on the logic plan (3a, widened, and 7b): further refusals at steps 1 and 2.* Step 1 also refuses, with nothing written and exit 2, when `ANTHROPIC_CUSTOM_HEADERS` or `ANTHROPIC_LOG` is set. The SDK reads the first even when `api_key=` and `base_url=` are passed, and merges it into every request's headers; it reads the second when it is imported, and at `debug` or `info` it logs requests to stderr. Step 1 runs before `anthropic` is imported, so on a run refused for `ANTHROPIC_LOG` the SDK sets up no logging. Step 2 also refuses when the config file cannot be read or is not valid JSON. The text above is not edited.

*Annotation, 2026-12-10, MF's rulings of 2026-12-10 on the logic draft (1a) and on its follow-up (1a): a further refusal at step 5.* Step 5 also refuses, with nothing written and exit 2, when the selections record cannot be read, is not valid JSON, or has a row missing or mistyping a field, under "abort: the selections record could not be read". The text above is not edited.

### 10.4 Spend

Unchanged from `scripts/generate.py` and attribution-spec §7.1:

- a ceiling above $0 and at most $8.00 per pass;
- a worst-case `count_tokens` estimate before the first call;
- a preflight against the ceiling and against the $60.00 total, counting `recorded_spend()`;
- the live tracker stops the run at 1.2 times the ceiling;
- the replay cache at `data/replay`, keyed on (model id, request hash). A cached answer costs $0 and makes no call.

A live pass follows MF's ruling of 2026-09-29: an estimate-only run, its report, then a separate spend go that names the estimate. Build step 10 makes no `count_tokens` and no `create` call (plan 9a). Every estimate-only or live run is its own go.

The replay cache key covers the full request, window text included. A window cut from a document whose text differs from the text an earlier run used will not hash-match that run's cache entry, so its call is new spend. The estimate counts it, because `estimate_pass` estimates every uncached request.

### 10.5 The client's guard

A new `endpoint_guard` function, for the client's process only (plan 4a). It allows a connect, connect_ex or create_connection only to a literal loopback address, 127.0.0.1 or ::1, on the endpoint's port, and to the addresses getaddrinfo returned for the one provider host, on port 443. It allows getaddrinfo only for a literal loopback address and that host name. Every other attempt is blocked before it reaches the network and counted, and `blocked_count()` goes in the record. `install` and `install_client` are unchanged.

*Annotation, 2026-12-10, MF's rulings of 2026-12-10 on the tests-stage draft (1c, then a) and on its follow-up (1b, 2a): create_connection by host name.* httpcore's sync connection (`httpcore/_sync/connection.py`, `_connect`) calls its backend's `connect_tcp` with `host` set to the connection origin's host, and the sync backend (`httpcore/_backends/sync.py`, `connect_tcp`) passes `(host, port)` to `socket.create_connection`. The endpoint's guard checks a create_connection target for a literal loopback address on the entry port before calling the original, so it would block a target given as a host name. The client's guard therefore lets a create_connection proceed when its target is the provider host on port 443, and blocks and counts every other target that is not a literal loopback address on the given port. The standard library's `create_connection`, in the `socket.py` of the Python the repo's `.venv` runs (3.13.9), resolves its target with the module's `getaddrinfo` and connects with the module's `socket` class, both of which the guard replaces, so the lookup and each connect still meet the rule above: only an address getaddrinfo returned for the provider host, on port 443, is connected. Tests 38i and 38j pin both cases. The text above is not edited.

*Annotation, 2026-12-10, MF's rulings of 2026-12-10 on the logic plan (1a): the provider client's transport.* The provider client's transport is `httpx2.HTTPTransport` (`httpx2/_transports/default.py`), which opens connections through `httpcore2.ConnectionPool`, not through `httpcore`; the annotation above reasons from httpcore's files. httpcore2's sync connection (`httpcore2/_sync/connection.py`, `_connect`) calls its backend's `connect_tcp` with `host` set to the connection origin's host, and the sync backend (`httpcore2/_backends/sync.py`, `connect_tcp`) passes `(host, port)` to `socket.create_connection`, as httpcore's does. httpcore2 and httpx2 import `socket` only as a module and bind no socket function by name, so the guard's replacements are the functions called, and the annotation above holds for the provider client. The text above is not edited.

*Annotation, 2026-12-30, MF's ruling of 2026-12-30 (5a): create_connection on Python 3.14.11.* The repo's `.venv` and the image's base moved from Python 3.13.9 to 3.14.11 on 2026-12-30. The source of `socket.create_connection` on 3.14.11, in the `.venv` and in an image built on the new base, hashes the same as in the 3.13.9 `.venv` it replaced: it resolves its target with the module's `getaddrinfo` and connects with the module's `socket` class. What the first 2026-12-10 annotation in this section says about `create_connection` therefore still holds. The text above is not edited.

### 10.6 The record

`runs/<run-id>/run.json`, where `recorded_spend()` reads it. The directory is created exclusively and the file is opened with mode "x", so a record is never overwritten. The record is written whenever `generate_pass` returns, a tracker stop included, so every recorded spend reaches `recorded_spend()`. It carries every field of `generate.main()`'s record, with `spec` naming this section, plus `endpoint_port`, `endpoint_versions` (the GET /versions body, which names the side), `ranking_check` (queries compared and matched, as counts) and `guard_blocked`. The client builds the record itself, and `generate.py` is not changed (plan 2b). It also carries `checks`: the dev query file's hash match result, the corpus manifest's sha256 (printed under a fixed label, as the endpoint prints a committed file's sha256 under MF's ruling 46c of 2026-12-04), and the count of shown documents checked.

### 10.7 Run id

`<date>-endpoint-gen-<system>-k<k>-dev`, with the date in UTC as `generate.py` takes it (plan 8a).

### 10.8 Exit codes

- 0: the pass completed, or an estimate-only preflight passed.
- 1: the tracker stopped the run with the record written, or an estimate-only preflight refused.
- 2: an abort with nothing written. This covers every refusal in §10.3, and a live preflight refusal.
- 3: a write failed after the run directory was made. The directory and whatever was written stay in place, and nothing is removed.

### 10.9 Output and the holdout

The client's printed output carries labels and counts only: no query id, document id, query text or answer text. The record carries ids and answers, as `generate.py`'s does. Dev only: the endpoint refuses any id outside the dev suite with one identical error (§2), and under §10.3 step 8 that refusal refuses the whole run.

Every refusal prints a fixed label, with a count where one applies, and never a path, a document id, a query id or text. The labels this addendum adds are below. Every other refusal (the keys, the run id, the run directory, check_frozen, the selections record, the ceiling and the preflight) follows the same rule.

- "refusing to start: the generation config is not set"
- "refusing to start: the generation config is not an absolute path"
- "refusing to start: the generation config is missing a key"
- "abort: the dev query texts do not match their recorded hash"
- "abort: a selected query has no dev query text"
- "abort: the endpoint refused a query"
- "abort: an endpoint ranking differs from the selections record"
- "abort: a shown document is missing from the verified tree"
- "abort: a shown document is not in the corpus manifest"
- "abort: a shown document does not match the corpus manifest"
- "abort: a shown document is not valid UTF-8"

*Annotation, 2026-12-10, MF's rulings of 2026-12-10 on the logic plan (3a, 7b): labels added.*

- "abort: ANTHROPIC_CUSTOM_HEADERS is set"
- "abort: ANTHROPIC_LOG is set"
- "refusing to start: the generation config could not be read"

*Annotation, 2026-12-10, MF's rulings of 2026-12-10 on the logic draft (1a, 2a, widened): labels added.*

- "abort: the selections record could not be read"
- "abort: the run failed unexpectedly; any spend before the failure is not recorded"

### 10.10 Known and left open

- `endpoint_guard.PROVIDER_KEYS` does not name `ANTHROPIC_AUTH_TOKEN`, which `generate.py` treats as a key. This is recorded as known and left for task 11 (plan 6b). The client itself refuses when that variable is set (draft 4a).
- The client does not import `scripts/answering_passages.py` (draft 10b). That module's `doc_text` reads `ROOT / "data" / "corpus"`, the live tree, from a module global at call time, and a missing file there raises `SystemExit` with a message naming the path. The client's `doc_text` (§10.12) reads the verified tree from config, with the same read semantics, and its missing-file refusal names no path and no id.
- The gap between check and load (§3 annotation of 2026-12-08) carries over to the rankings the client receives. It does not apply to the shown documents' text, which is read once.
- Not covered: any live run itself (its own go) and request logging (§8).

*Annotation, 2026-12-10, MF's rulings of 2026-12-10 on the logic plan (5a, 8a) and on its follow-up (1b): spend that reaches no record, and the SDK's shadow warning.* `generate.generate_pass` returns its spend only when it returns. An exception other than `BudgetExceeded` (a provider error, `NetworkBlocked` mid-pass, or a replay-cache collision) escapes it, and the spend made before it reaches no record and no `recorded_spend()`. `generate.main` has the same gap, and `scripts/generate.py` is not changed (plan 2b). If the run directory cannot be created after `generate_pass` has returned, the client exits 3 under "abort: a write failed after the run directory was made", though no directory was made, because the spend is real and its record failed. When a profile, a config directory, the federation variables or an on-disk active config is present, the SDK logs a one-shot warning (`log.warning` on the `anthropic.lib.credentials._auth` logger) that names `ANTHROPIC_API_KEY` and says it takes precedence over the SDK's profile and federation auto-discovery; the warning carries no key, path or id, and the client neither refuses nor silences it. The text above is not edited.

*Annotation, 2026-12-10, MF's rulings of 2026-12-10 on the logic draft (2a, widened): an unexpected failure.* After step 1, any exception the client does not expect, including `NetworkBlocked` from the endpoint calls and anything `generate.generate_pass` raises other than `BudgetExceeded`, is caught and reported under one fixed label, "abort: the run failed unexpectedly; any spend before the failure is not recorded", with exit 2. Nothing from the exception is printed and no traceback is shown, because either can carry a query id. Spend made before such a failure still reaches no record and no `recorded_spend()`, as the annotation above states. Unlike §10.8's other exit-2 refusals, this one can follow spend, which is why its label says so. The text above is not edited.

*Annotation, 2026-12-11, MF's ruling D2c of 2026-12-11: request logging.* §8 now specifies request logging. The endpoint logs the client's POST /rank calls like any request, and token usage stays per answer in the client's `run.json` (§8.8). The client is unchanged. The text above is not edited.

*Annotation, 2026-12-17, MF's ruling of 2026-12-17: the first bullet's gap is closed.* `PROVIDER_KEYS` in `scripts/endpoint_guard.py`, `scripts/score_retrieval.py` and `scripts/build_windows.py` name `ANTHROPIC_AUTH_TOKEN` from `1823309`. The endpoint's entry point and every $0.00 process that calls `score_retrieval.reachable_keys()` now refuse when it is reachable, and the keyed window build refuses it in `.env`, as each does for the other provider keys. Test 15 still compares the endpoint's copy with score_retrieval's, and test 15b pins the new name. The text above is not edited.

### 10.11 The generation config

The client reads its config from the file named by the environment variable `ENDPOINT_GENERATE_CONFIG`, which must be an absolute path. The file is JSON with exactly four keys, each an absolute path:

- `corpus_tree`, the verified corpus tree;
- `corpus_manifest`;
- `dev_queries`, `data/stage2/dev-queries.jsonl`;
- `dev_queries_step_record`, the dev-queries step record holding `output.sha256`.

No absolute path is committed. The config lives outside the repo, beside the endpoint's run configs.

### 10.12 The client's `doc_text`

`doc_text(doc_id)` reads `<doc_id>.txt` from the configured `corpus_tree` with the semantics of `Path.read_text(encoding="utf-8")`: strict UTF-8 decoding and the newline translation of text mode. It reads the file's bytes once. It hashes those bytes for the check in §10.3 step 9, then decodes the same bytes through `io.TextIOWrapper(io.BytesIO(data), encoding="utf-8")`, which gives the result `read_text` would. Two things differ from `answering_passages.doc_text` (draft 10b): a missing file refuses under a fixed label naming no path and no id (§10.9), and its exit code follows §10.8. Tests on synthetic files pin the semantics.
