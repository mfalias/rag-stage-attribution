# Labelling protocol

**Written 2026-08-12, before any query exists and before any label is written.**
That ordering is the criterion, not a courtesy: a protocol written after
labelling describes what was done rather than constraining it, and the relevance
set is the artefact every number in this project rests on.

This document satisfies Now #1's third acceptance criterion. It gates the
second — no labelling starts until this is committed.

---

## 1. What is being labelled

A **judgement** is a `(query, document, label)` triple. The corpus is the frozen
Federal Register 2024 Q1 slice: 6,835 documents, `corpus_sha256` recorded in
`manifests/corpus-manifest.json`. A judgement is only valid against that
corpus digest; if the corpus changes, every judgement is void.

**Bars, both of which must be met:**

| | Bar | Why this number |
|---|---|---|
| Judgements | **≥150** query–document pairs | The plan's original bar |
| Queries | **≥50** distinct hand-written queries | Amended 2026-08-12. Queries, not pairs, are the denominator of recall@k, nDCG@k and the McNemar comparison in Now #2. At pool depth 10 the pair bar alone is satisfiable with 15 queries, which cannot support any of those statistics |

At 50 queries and pool depth 10 the phase-1 sheet holds **up to 500 rows**. That
is the real labelling effort, stated here so it is sized before it is started
rather than discovered halfway.

## 2. Who writes the queries, and who labels

**Every query is hand-written by MF.** Not drafted by a model and adjudicated,
not lifted from corpus text, not taken from a benchmark. The standing rule in
`CLAUDE.md` gives three independent reasons; this section records the operational
consequence and the precedent behind it.

**The precedent is a paid-for one, not a hypothetical.** In
`text-to-sql-eval-harness`, 114 failure labels were model-drafted and
human-adjudicated. That project's criterion 3 closed **NOT MET on provenance
independently of its number** — the labels missed the *hand-labelled* wording,
and a separate 30-row genuinely hand-labelled set had to be built afterwards to
get a single provenance-clean figure. Repeating that shortcut here would close
this criterion NOT MET on exactly the same ground.

**Claude's role is bounded and stated:** the pooling machinery, this protocol,
the blank sheet, the component read under §3c's standing default, and the
analysis of completed labels. Claude does not author queries, does not assign
labels, and does not see a draft query before it is committed. That last clause
matters — a model-authored specimen query cannot be un-seen by whoever writes
the real ones, so the contamination would be irreversible rather than merely
recorded.

- *2026-09-02: **the component read is the fourth item and was added today** (the
  vault's `decisions/portfolio.md`, 2026-09-02 entry). The four-item list —
  *"the pooling machinery, this protocol, the blank sheet, and the analysis of
  completed labels"* — was **correct when written** and is overtaken, not wrong:
  §3c did not exist until 2026-08-31 and its standing default until today.
  **The read sits outside label assignment, which stays exclusively MF's under
  this section** — reading a committed query's structure is not judging a
  document against it. Named here rather than left to sit under "this protocol",
  because a role described as bounded and stated is neither if a task has to be
  inferred from another section.*

**Labelling is single-rater.** MF is the only labeller. Section 7's agreement
check is therefore **intra-rater and must never be reported as inter-rater** —
the same distinction that `text-to-sql-eval-harness` recorded when its 90.0%
convergence figure turned out to measure one person against themselves.

## 2a. What may be consulted when writing a query

*Added 2026-08-12, after the protocol's first version said only "written before
you look at any document" and was silent on **metadata** — which is the line
someone actually crosses by accident.*

The rule is about **derivation, not ignorance**. Writing 50 queries with no idea
what the corpus contains produces 50 queries with no relevant documents, which
measures nothing. Standard IR practice — TREC included — has topic authors who
know the collection. What is forbidden is deriving a query from a *document*.

**Permitted:**

- **Your own knowledge** of US federal regulatory activity: what agencies do,
  what kinds of action the Federal Register carries, what a person might want to
  know about early 2024.
- **[docs/corpus-overview.md](corpus-overview.md)** — aggregate only. Agency
  names with document counts, type counts, the date range, the length
  distribution. It exists precisely so scope can be calibrated without opening a
  document, and it is generated to contain no per-document description.

**Not permitted:**

- **The manifest's per-document `subject` lines.** A subject line is a one-line
  summary of one document. A query written from it is a query that document is
  guaranteed to answer — the same failure as lifting body text, weaker in form
  and identical in effect. This is why `corpus-overview.md` omits them.
- **Document text**, in whole or in part.
- **Searching the corpus for a topic and then writing the query.** The query is
  document-derived even when every word of it is yours, because the document
  selected the topic. If you want to know whether a topic is represented, that
  is what the pool tells you *after* the query is written and committed.

**A query that turns out to have no relevant document is kept, not deleted.** It
is a real retrieval case, and deleting it after seeing the pool is editing the
set to improve a number — the one thing this protocol exists to prevent.

**What enforcement reaches, stated plainly.** `scripts/validate_queries.py`
flags any run of 6+ consecutive tokens appearing verbatim in the corpus, which
catches literal lifting and nothing else. It cannot detect paraphrase, and it
cannot detect read-then-write, which leaves no lexical trace at all. Those two
rest on the author's discipline, and the protocol says so rather than implying
the check covers them.

## 3. The relevance scale

Three grades, because Now #2 commits to **nDCG@k**, which is a graded metric and
collapses to a near-duplicate of recall ordering under binary labels.

| Label | Name | Definition |
|---|---|---|
| **2** | Fully relevant | The document contains the passage that answers the query. A reader could answer from this document alone |
| **1** | Partially relevant | On-topic and bearing on the query, but a reader could **not** answer from this document alone — background, a cross-reference, a related action, or part of the answer |
| **0** | Not relevant | Off-topic, or the query's terms appear only incidentally |

**Decision rules, applied in order:**

1. **Judge the document, not the retriever.** Whether a document *should* have
   been retrieved is not the question. Whether it answers the query is.
2. **Judge on content, not on prominence.** A document that answers the query in
   one paragraph of forty pages is a **2**. Length, agency, and document type
   carry no weight.
3. **Term overlap is not relevance.** A document that repeats the query's words
   while addressing a different matter is a **0**. This is the failure mode a
   lexical pool actively selects for, so expect it and label it honestly.
4. **A document listing the topic only as a cross-reference is a 1, never a 2** —
   it points at the answer, it does not contain it.
5. **When torn between 1 and 2, ask whether a reader could stop here.** If yes,
   2. If they would need another document, 1.
6. **When genuinely undecidable, label it and say why in `notes`.** Do not skip
   the row. A skipped row is an unrecorded judgement; a noted one is evidence.

### Every label of 2 records its answering passage

The `answering_passage` column takes a short verbatim quote — one sentence is
enough — locating the text that answers the query. **Required for every 2,
optional for 1, left empty for 0.**

This is not bookkeeping. Now #3 defines `retrieval_miss` as *"the answering
passage was not in the retrieved set"*, so without a recorded passage that rule
has no ground truth to compute against. Captured now it costs a copy-paste;
reconstructed later it costs re-reading every judged document.

## 3a. Judging a long document — searching it is not derivation

*Added 2026-08-12, raised by MF before labelling began. The protocol addressed
where a query may come from and said nothing about how a document may be read.*

**The short answer: search it freely. That is not derivation, and it cannot
become derivation.**

**Derivation is temporally closed, and git proves it.** The 50 queries were
committed at `ca11c06` **before** the pool ran at `24749da`. No query can be
derived from a document that had not been selected when the query was written.
§2a governs where a query comes from; once the queries are frozen and the
ordering is on record, nothing done while labelling can reach back and
contaminate them. This is the same structure that makes a pre-registered
analysis plan safe to execute against data.

**But the question exposed three real risks that are not derivation**, and they
matter more than the one it was asked about. 124 of the 334 pooled documents run
over 5,000 words, accounting for **214 of the 500 judgements** — so this is not
an edge case about one 232k-word outlier.

### The one that damages the measurement: search-term bias

**If you search a document using the query's own words, you find lexical matches
— which is exactly what BM25 already found.** A document that answers the query
in *different* words gets labelled 0, and the label set then agrees with the
lexical baseline by construction. That **inflates the baseline and understates
the dense retriever**, which is precisely the comparison this project exists to
make. It compounds the pool's length skew rather than sitting beside it.

**Rule: for each key concept in the query, try at least one alternative
phrasing** before concluding the document does not answer it. Regulatory prose
is unusually prone to this — agencies write *"issuance"* for *"publication"*,
*"person"* for *"company"*, and name a statute where a reader would name a topic.
**When the answering passage uses words the query does not, say so in `notes`.**
Those cases are the most valuable rows in the set: they are exactly where a
lexical retriever fails and a dense one should not.

- *2026-08-31 — **a full-document comprehension read satisfies this rule too.**
  Alternative-phrasing search is **one** way to meet the requirement, not the only
  one. A full read of the document, confirmed by the labeller, satisfies it
  equally: the rule exists so that a 0 is not an artefact of having searched in the
  query's own vocabulary, and a labeller who has read the whole document has not
  searched in any vocabulary at all. The original sentence describes the search
  method because that was the only method contemplated when it was written; it is
  refined here rather than replaced, and searching remains fully sufficient.*
  - *Note convention for this method — a **closed** specification, not a
    description. Record the phrase **`Full-document read performed`** in `notes`.
    **Accepted exactly as follows and in no other form**, matching
    `scripts/check_stopping_rule_notes.py`'s Part C, which is decisive and fails
    the run on a note that claims a read in any other shape:*
    - *the phrase may appear **anywhere in the note**, before or after other text —
      it need not be the whole note;*
    - *matching is **case-insensitive**;*
    - *between `full` and `document` a **single hyphen, a single space, or nothing
      at all** is accepted (`Full-document`, `Full document`, `Fulldocument`) — a
      double hyphen is **not**;*
      - *2026-08-31, later the same day — **this line is superseded; read the
        rule as follows.** Between `full` and `document` **a single hyphen or a
        single space is required**: `Full-document` and `Full document` are
        accepted, and **`Fulldocument` is now rejected**, as is a double hyphen.
        The line above was correct when written — the matcher's separator was
        optional — and is overtaken by the tightening of that matcher, so it is
        annotated rather than struck. **The zero-separator form was a tolerance
        nobody sanctioned**: it entered through an optional quantifier, not a
        decision, and the specification is closed precisely so that a tolerance
        has to be chosen rather than inherited.*
    - *between the three words any **run of whitespace** is accepted, but the words
      must be **adjacent and in this order**: `Full-document read was performed`
      is rejected;*
    - *a note that **also** carries a `Search terms:`-style list is treated as a
      term-list note, not a comprehension read — the term list takes precedence.*

    *Earlier wording here said "**or equivalent**". That is **withdrawn 2026-08-31**:
    it described a latitude the guard does not honour, so a note the writer judged
    equivalent would have failed the run rather than passed advisory. **The rule
    names what is mechanically accepted, and nothing wider.** Beyond format, the
    reason for the note is unchanged — the stopping rule requires one on every
    long-document 0, the note is what makes the negative auditable, and a
    comprehension read that records nothing is exactly the unauditable assertion
    §3a exists to prevent. This follows the time-box note's existing shape, which
    likewise records **what kind of judgement was made** rather than a list of
    terms.*
  - *Known limitation, stated rather than discovered later:
    `scripts/check_stopping_rule_notes.py` **Part B cannot see a comprehension-read
    note.** It extracts terms from a `search terms:`-style list, and a note carrying
    no such list is skipped rather than raised or passed. Part A still applies in
    full — the note must exist. Whether Part B should count and report the rows it
    skips for this reason is **open, and deliberately not settled here**, because it
    is a change to a guard rather than to the protocol.*
    - *2026-08-31, later the same day — **implemented, and the open question is
      closed.** Part B now reports **raised, passed and skipped separately, and
      prints the skipped count even when it is zero**, so coverage is never
      inferred from an absent line; **Part C** was added to check the format of a
      note claiming a read. The paragraph above was correct when written and is
      overtaken by that change, not wrong. **What Part C still cannot do is
      unchanged and is the part worth carrying: it verifies note format only —
      never that a read happened, nor that it was thorough.** A fabricated note in
      the sanctioned form passes. The **classification** of this gap against the
      certifies-absence pattern remains open for the 2026-09-05 review.*

### Use the document's own structure first

~~**305 of 334 pooled documents (91%) carry a `SUMMARY` header near the top**, and
114 of the 124 long ones (92%) do~~ **→ CORRECTED 2026-08-13: 304 of 334 (91.0%)
and 113 of 124 (91.1%).** Read it before searching. ~~`ACTION`
(91%) and `DATES` (87%) are similarly reliable.~~ **→ RE-DERIVED 2026-08-13
under the same predicate: `ACTION:` 304 of 334 (91.0%), unchanged; `DATES:` 283
of 334 (84.7%), down from 87%** — still reliable, and all three rates are now
printed by `pool_document_stats.py` on every run rather than quoted from a
check nobody can repeat. For a long rule the summary usually settles grade 0
versus not-0 on its own.

**Why the figure moved by one, and why that is the smaller half of the
correction.** The original check was run ad hoc and **its predicate was never
written down**, so the number was not re-derivable — no matcher tried on
2026-08-13 reproduces both original figures. It is now computed by
`scripts/pool_document_stats.py` under a stated predicate: the literal uppercase
`SUMMARY:` within the first 2,000 characters. Both halves of that matter.
Extraction flows each document into a **single line**, so a line-anchored
`^SUMMARY` matches nothing and would report zero; a **case-insensitive** match
counts prose like *"provides summary descriptions"* as a header, which is how
the count reaches 307 and 315. Each is pinned by a test. **The guidance is
unchanged under every variant tried** (113–119 of 124 long documents, ≥91%) —
what changed is that the number can now be recomputed instead of trusted.

### A stopping rule, because "not found" means different things

Without one, *"I searched and did not find it"* is near-exhaustive on a
600-word notice and a thin sample on a 232,000-word rule — **the same label
carrying two different claims, silently.**

For any document **over 5,000 words** labelled **0**, record in `notes` the
search terms you actually tried. That makes the negative auditable rather than
an assertion, it is the same discipline as counting the excluded graphics rather
than asserting text-only extraction, and it is scoped to the 214 judgements
where it carries information. Below 5,000 words, no note is needed.

- *2026-08-27: as of phase 2, the note rule's actual scope is 274 of 1,000
  judgements (214 phase-1 + 60 phase-2), not 214. Original sentence describes
  phase-1-only scope, correct at time of writing.*

**Which rows those are: look the `doc_id` up in `labels/doc-lengths.csv`**
(`over_5000_words`, plus `has_summary_header` and the word count itself). Added
2026-08-13, because until then this rule was **scoped to a threshold the
labeller had no way to evaluate** — the sheet carries no length, so "over 5,000
words" would have been judged by eye, applied unevenly, and with no way to tell
afterwards which rows had been assessed against the real bar. The table is
generated and re-checked by `scripts/pool_document_stats.py`; word counts come
from the committed manifest rather than being recounted, so it cannot disagree
with the corpus figures derived from it.

**Time-box: if a single judgement exceeds roughly ten minutes, label it on best
available evidence and note that the judgement was time-boxed.** A rushed label
that says it was rushed is usable evidence. A rushed label indistinguishable
from a careful one is not.

### Effort asymmetry, named so it can be resisted

A long document is expensive to judge, which creates quiet pressure to label it
0 and move on. **That would bias long documents toward non-relevant — the
opposite direction to the pool's length skew, which means it partially masks the
skew and makes it harder to detect.** No mechanism can prevent this; naming it
is the mitigation, and the search-term notes above are what make it visible
afterwards.

### Every evidence pass states its §3a exposure

*Standing on MF's ruling of 2026-09-09. It **codifies what was already being done
unprompted** across q038, q043 and q044 rather than introducing a new step.*

Every evidence pass states, **per query**, whether it is exposed to the §3a
note-format problem.

- **Not exposed** — every document is short enough that the term sweep is
  **exhaustive in fact**. Show the word counts that support it.
- **Exposed** — one or more documents are long enough that the sweep **rests on an
  assertion that cannot be demonstrated**. Name the rows and their word counts, and
  say so **for the query**, rather than letting the scope note read as complete.

**This documents the exposure; it does not fix it.** The underlying problem —
the certifies-absence register's instance 9 in MF's vault — the note
reading identically whether or not the search was exhaustive — **is unfixed, and
this statement does not address it.**

## 3b. A document may answer a query in mechanism language, without repeating the query's terms

*Drafted 2026-08-28 after MF ruled phase 2's reading of q001's 2s correct. The reading was
ruled 2026-08-30 — that §3b resolves a genuine ambiguity in §3 rather than restating
something already settled (the vault's `decisions/portfolio.md`, 2026-08-28 entry) — but the
text was never committed and lived only in session scratch space,
where it was destroyed and recovered from transcript. Written into this file 2026-08-31,
verified byte-identical to the recovered draft: 4,435 bytes, 4,410 characters, `sha256
c04919a421ed29d9808e078fbd75c7725480b9ec1c4c687b8852f7a407a3372b`, five headings, four open
questions.*

**3b. A document may answer a query in mechanism language, without repeating the query's
terms.** Where a query asks what an organisation *is doing* about something — an effort, a
programme, an activity — a passage describing the mechanism through which that effort
operates can be the answering passage, even when the query's own nouns appear nowhere in the
document. A notice that a body will meet to solicit input from a named community, and what it
will solicit input on, describes an effort being conducted. Judge whether the passage tells
the reader how the effort works, not whether it echoes the question.

**This is the mirror of rule 3, not an exception to it.** Rule 3 refuses a label where the
query's *terms* are present and the *substance* is absent. 3b admits a label where the
substance is present and the terms are absent. Both say the same thing from opposite sides:
the label tracks what the document does, never which words it contains. A protocol that held
rule 3 without 3b would be biased in exactly one direction — against the dense retriever,
whose whole purpose is to surface documents that answer in other words — and that bias would
land on the comparison this project exists to make.

### The boundary, because without one this rule cannot be applied twice the same way

3b widens what can be a 2, so it needs a limit that a labeller can actually check. Proposed:

**3b applies only where the document describes the mechanism operating, not where it merely
belongs to the same subject area.** The test is §3's existing one, unchanged: could a reader
answer the query from this document alone? A meeting notice answers *"how does this body
gather input"* — it does not answer *"what did the body conclude"*. Where the query asks for
an outcome, a finding or a position, mechanism language is a **1**: it points at where the
answer is produced without containing it, which is rule 4's cross-reference case.

### Worked example, from the rows that produced the ruling

Kept because §3a's existing subsections each carry one, and because a rule stated without its
instance is re-derived differently by the next reader.

- **q001** — *"What is NASA now doing regarding communication efforts and ethics?"*
- **Seven phase-2 documents**, NASA advisory-committee meeting notices, each recording: *"The
  meeting will be held for the purpose of soliciting, from the scientific community and other
  persons, scientific and technical information relevant to program planning."* Neither
  *communication* nor *ethics* appears in any of the seven. **Labelled 2** — the passage
  describes NASA conducting a communication effort, which is what the query asks about.
  - *2026-08-31: these seven no longer qualify for a 2, on §3c rather than on anything in
    3b. q001 names two components and this passage carries one. The seven are flagged
    pending MF's review and are **not** relabelled here; §2 keeps label assignment with him.
    The sentence above was correct when written — 3b's reading of the communication half
    still holds — and has been overtaken by the compound-query rule.*
- **`2024-03620`**, phase 1, same query, carrying the same sentence with *"aeronautics
  community"* and *"research and technical information"*. **Labelled 1, and under-labelled**
  under this reading.
  - *2026-08-31: the under-labelling does not survive §3c, which holds the row at 1 for the
    same reason it reaches the seven. 3b pushes 1 → 2 and 3c holds at 1; the two cancel, the
    row stays at **1**, and the correction held since 2026-08-28 was withdrawn rather than
    applied. Correct when written, overtaken since.*

### Open questions this draft does not settle

1. **Does 3b apply retroactively to all of phase 1, or from the ruling forward?** Phase 1 was
   labelled without it. Only one phase-1 row is known to turn on it today, but the sweep that
   found that used the boilerplate sentence as its test, and a document answering in mechanism
   language *without* that sentence would not have been found.
   - *2026-08-31: still open. The 2026-08-31 sweep bounded the boilerplate's reach — the
     solicitation clause occurs in exactly 8 of 6,835 corpus documents — but that measures the
     clause, not mechanism language generally, so the gap this question names is unclosed.*
   - *2026-09-25 — **settled: forward-only.** MF ruled on **2026-09-25** that 3b does not apply retroactively to phase 1 (the vault's `decisions/portfolio.md`, 2026-09-25 entry). Phase 1 keeps its original readings, including the one row this question names, q001 / `2024-03620`, which stays at **1**. No row is relabelled and no broader mechanism-language sweep is commissioned. **Phase 2 stands as labelled**: it was labelled with 3b already in this file, so retroactivity is a phase-1 question only. **The question above is not reworded**, and the gap it names, mechanism language without the boilerplate sentence, is left unswept by this ruling rather than closed by it.*
2. **Does the answering-passage requirement change?** A 2 under 3b records a passage that does
   not contain the query's terms, so `retrieval_miss` in Now #3 will be computed against
   passages that no lexical check can tie back to the query.
   - *2026-08-31: still open, and untouched by §3c.*
   - *2026-09-25 — **settled: no change.** MF ruled on **2026-09-25** that the answering-passage requirement stays exactly as written in §3's *"Every label of 2 records its answering passage"* (the vault's `decisions/portfolio.md`, 2026-09-25 entry). **The question's premise, a lexical tie between passage and query, has no counterpart anywhere in the files**: no rule in this protocol or in `attribution-spec.md` requires an answering passage to share the query's terms, and no script checks for it. §5 of `attribution-spec.md` tests whether the passage appears in the context, by exact match, and never compares it with the query. The only place query terms decide anything is BM25's own window selection, which is the system under test, not a ground-truth requirement. §3's rule 3, §3a and §3c point the same way. **The question above is not reworded**; it was open when written.*
3. **Which correction convention applies** to the phase-1 correction 3b implies —
   struck-text-with-marker or dated sub-bullet. That is `index.md` item 11, open on the
   2026-08-29 docket, and is why nothing has been corrected yet.
   - *2026-08-30: resolved. §10 of this file states the test, and the 2026-08-28 decision
     entry ruled this particular correction takes the dated sub-bullet form. Moot in the event
     — §3c cancelled the correction, so none was filed.*
4. **Whether 3b changes the intra-rater agreement figure's meaning.** Phase 1 was judged under
   §3 without 3b; the re-judge would be under §3 with it. That is a rule change between the two
   readings, which is not what §7 sets out to measure.
   - *2026-08-30: ruled, not closed. §7's figure, for phase-1 rows affected by this reading,
     reflects a protocol change rather than pure intra-rater consistency; §9 already states the
     figure is intra-rater and this narrows it further for those rows. Narrowed a second time
     2026-08-31 for rows affected by §3c, on the same reasoning.*
   - *2026-09-11: narrowed a third time, for §3c's level read at `3f096ef`, and written before
     the phase-1 §7 re-judge rather than after — MF's ruling, on the reasoning that a
     narrowing written once thirty judgements are visible is written by someone who knows
     what the disagreement looks like, which is the shape §7's no-threshold rule bars.
     **`3f096ef` carries two changes and only one of them can move a label.** It adds a
     recording duty — every evidence pass states, per query, which level the read was taken
     at — and it carries a reading widening, that §3c reads at both levels and either
     satisfies. The recording duty binds passes from q045 forward and cannot change a
     judgement; the widening can. Only the widening is narrowed here. **The structure matches
     the first two narrowings.** Phase 1 was judged 2026-08-14 to 2026-08-21 under §3 and
     §3a, with §3c not yet in existence and no level read available to it; a re-judge today
     is under §3c as amended. The two readings therefore differ by a rule change and not by
     the labeller, which is not what §7 sets out to measure. **The affected set is not
     derivable, so this narrows the whole phase-1 pool and not a subset — the scope is ruled
     by MF on 2026-09-11 and is not inferred from the two reasons that follow.** Docket item
     30 records that no grade-2 row in q001–q044 states a level read at all, every one
     carrying an empty `notes`, so no row can be shown to have been judged at one level
     rather than the other; and because the widening makes a component easier to satisfy, it
     reaches rows at every grade under a multi-component query rather than the twos alone. A
     narrowing scoped to rows that cannot be identified cannot be applied by a later reader,
     so the scope is the pool. **The asymmetry is new and neither earlier narrowing carried
     it.** The widening is recorded as one that can only widen and cannot contradict an
     existing label, so a re-judge under it can move a label up and not down. **Both §7
     figures are affected, and they are narrowed unequally rather than merely both
     narrowed.** The exact three-way figure absorbs the whole of the effect, every upward
     move counting as disagreement, so its meaning is narrowed the further of the two. The
     {1,2} → relevant figure is blind to a 1 → 2 move — the move the widening most enables, a
     row already partly satisfying being the one a wider component test lifts — so it absorbs
     less and is narrowed the less. **The consequence is that the gap between the two figures
     is widened by the protocol change**: exact agreement falls while collapsed agreement
     does not. §7 reads that gap as saying whether disagreement is about relevance at all or
     only about degree, so part of it will be neither, and a reader comparing the two must
     not treat the narrowing as cancelling out between them. **Whether §3c's
     non-retroactivity reaches a §7 re-judge: the record supports neither answer, and that is
     flagged here rather than settled.** The 2026-09-10 ruling closed reach-back and states
     that q001–q044 are not revisited; its `Revisit if` names a q001–q044 row re-opened for
     some other reason whose §3c reading has to be stated to settle it. A §7 re-judge states
     a reading on such a row and settles nothing — it produces a second independent judgement
     and leaves the original label standing — so it falls outside both the closure and the
     condition. Nothing in this file or in the vault distinguishes the two cases, and this
     narrowing does not decide it.*
   - *2026-09-21 — **settled.** MF ruled on **2026-09-21** that §3c's non-retroactivity does **not** reach a §7 re-judge, and that a re-judge of a q001–q044 row proceeds under current rules, §3c included (the vault's `decisions/portfolio.md`, 2026-09-21 entry). **The sentence above is not reworded**: it recorded correctly that the record supported neither answer on 2026-09-11, and a ruling is what changed that rather than a rereading. **The three narrowings stand unchanged** — they characterise the contamination this ruling accepts.*

## 3c. A multi-part query — every named component must be addressed for a 2

*Added 2026-08-31. §3's scale is written in the singular — "the query" — and says
nothing about a query naming two or more things. The silence went unnoticed until
q001, whose seven phase-2 2s all rest on a passage addressing at most half of what
the query asks.*

**Numbered 3c, not 3b.** **§3b is reserved** for the mechanism-language restatement
whose reading was ruled 2026-08-30 and which is not yet written into this file.
Taking 3b here would collide with a draft already referred to by that name in the
vault's decision record. The gap between 3a and 3c is deliberate and points at held
work; it is not a numbering error to be tidied away.

- *2026-08-31, later the same day: §3b was written into this file, so there is no longer a
  gap and the slot is no longer reserved. The paragraph above was correct when written —
  it is why this section is 3c and not 3b, which remains the reason — and is overtaken only
  as to the gap. The numbering stands.*

**The rule.** Where a query names **more than one component**, a document earns a
**2** only if it addresses **every** component. A document that answers one
component fully and is silent on another is a **1** — it is on-topic and bears on
the query, and the reader must go elsewhere to finish, which is precisely what §3's
grade 1 describes and what its decision rule 5 asks.

**This rule restricts; 3b widens. They pull opposite ways on purpose.** 3b admits a
2 where the substance is present and the query's terms are absent. 3c refuses one
where a whole component is absent however it is phrased. Neither turns on
vocabulary — both turn on whether the substance is there.

### What counts as a component

**Two verbs on one object are one component.** *"How does the EPA define **and**
regulate Waters of the United States"* names one subject. A document setting out the
regulatory regime is not docked for saying little about the definition.

**Two subjects are two components.** *"...applicant eligibility **and** veterans
preference..."* names two things a document can address separately. So does
*"chemical substances **and** pesticides"* — different statutes, different documents.

**The test: could a document address one and not the other?** If yes, they are
separate components. If the second follows from the first as a matter of course, it
is one.

**Counting conjunctions is not the test, and must not be substituted for it.**
Measured 2026-08-31 over the 50-query suite: a regex for `and|or|,` flags **37 of
50** queries, while a hand read of the 23 queries carrying phase-1 2s finds **9**
genuinely multi-part, 10 single-concept, and 4 that the rule does not resolve. The
proxy overstates by roughly a third and it overstates in the direction that reopens
labels, so it must not stand in for the read.

**When the reading is genuinely unclear, say so in `notes` and label under §3's rule
6.** *"Weather research and forecasting"* may name one thing or two. This rule does
not resolve it. A labeller who guesses silently is worse than one who records which
reading they used.

### Worked example — q001

*"What is NASA now doing regarding communication efforts and ethics?"* names two
components. The seven phase-2 documents labelled 2 all record the same passage —
*"The meeting will be held for the purpose of soliciting, from the scientific
community and other persons, scientific and technical information relevant to
program planning."* Under 3b that passage carries the **communication** component
without using the word. It carries nothing on **ethics**, and a sweep of all twenty
q001 pooled documents on 2026-08-31 found no ethics-side content in any of the seven
under seventeen alternative phrasings. Two components, one addressed: a **1** under
this rule.

The same sweep found the ethics component present in two documents — the FAR part 3
notices `2024-00761` and `2024-06222`, both naming NASA — which are in phase 1 and
were **already labelled 1**. No q001 document addresses both components.

### Worked example — q008

*"How are commercial weather data and satellite systems regulated by NWS?"* names
**two components**. Commercial weather data and satellite systems are two subjects,
the *"chemical substances and pesticides"* shape rather than the *"define and
regulate"* one: a notice can set out data-purchase or information-collection
requirements while saying nothing about satellite licensing, and the reverse. The test
— *could a document address one and not the other* — returns yes. A q008 document
earns a **2** only by addressing both; one addressed and the other silent is a **1**.

Ruled 2026-09-02 (the vault's `decisions/portfolio.md`, 2026-09-02 entry), before any
q008 row carried a 2. q008 was fully labelled the same day — **8×0 / 2×1, no row at
2** — so no row moves under this reading and §10's dated sub-bullet does not apply.

**q003 and q005 are not worked examples and are not precedent.** Both were read as
multi-component in session on 2026-09-01 and **never recorded in this repo**; they stay
that way. Neither carries a live 2, so nothing turns on the read. **q003 is
specifically left open** — *"define **and** distinguish"* is the one-component
carve-out's shape on the verb side, while *Grant / Cooperative Agreement / Contract*
are three separately addressable subjects. This section does not resolve it.

### What this rule does not do

- **It does not fire on every conjunction.** The unit is the concept, not the word
  *and*.
- **It does not make a component-complete document a 2 on its own.** §3's bars still
  apply: term overlap is still not relevance, a cross-reference is still a 1.
- **It does not resolve whether a query with no component-complete document is a
  defect.** §2a keeps such a query, and q001 now appears to be one. Whether the
  evaluation reports that as a property of the query set is a separate question this
  rule leaves open.
- **It is not retroactive of its own force.** Rows labelled before 2026-08-31 were
  correct under the protocol as it then stood. Any that move take §10's **dated
  sub-bullet** form, never struck text — the text was correct when written and has
  been overtaken.

### Standing application

**Added 2026-09-02** (the vault's `decisions/portfolio.md`, 2026-09-02 entry).

**This test applies by default to every query from here on.** Reading whether a given
query names one component or more is made under this section as labelling reaches the
query. It is **not** a per-query decision referred back before §3c can be used.

**§2 is unchanged as to label assignment, which remains exclusively MF's.** §2's
bounded-role list names the component read as of today, so the boundary is stated in
both places rather than inferred from one. This section governs only how the
component-count read gets made, which is a reading of an already-committed query, not
a judgement about a document.

**The unclear case is unchanged and still routes to MF.** Where the reading is
genuinely unclear, the rule above already requires it be stated in `notes` and the row
labelled under §3's rule 6. `notes` is written at label time. **The default settles
clear reads and does not make an unclear one clear** — *"weather research and
forecasting"* in **q007** remains this section's named unresolved case.

**A read stands until a mistake is found.** Reopening a specific application happens
on an incident that triggers an investigation, not as a recurring question asked again
each session.

### Every evidence pass states its §3c level read

*Standing on MF's ruling of 2026-09-10. **In force from q045; not retroactive.**
No level read is recorded for any query in q001–q044 and none is reconstructed
— the vault's `decisions/portfolio.md`, 2026-09-10 entry.*

Every evidence pass states, **per query**, which level the §3c read was taken at.

- **Document level** — the component's substance is in the document's own text.
- **Statute level** — the component is addressed by the statute or regime the
  document is issued under. The basis may include the document's own text where
  that text states what the regime covers. **Statute level is not a residual**
  — it is not conditioned on document level having found nothing.
- **Where the readings answer differently** on the same component, **either
  satisfies** under the 2026-09-09 ruling. Name the component, say which
  reading finds it, and say what the other returns. Where both readings find
  it, say so.

**State it even where the levels cannot diverge.** A single-component query and
a query whose components are all met at document level both get the sentence.
**A statement made only when something turns on it is a statement whose absence
is ambiguous** — the failure §3a's note format already carries, one section
over.

**The level read does not reach agency scope.** Whether a document issued by
another agency is in scope for an agency-named query is ruled separately
(`decisions/portfolio.md`, `## 2026-08-17 — Project 4: agency-scoped relevance
for queries that name an agency`). A statute-level finding establishes
that a component has evidence; it does not establish that a non-FDA or non-FAA
document is within the query's scope.

**This records the read; it does not make it.** Label assignment stays with MF
under §2. The level read is a reading of an already-committed query against a
document, not a judgement about the label.

### Silence no longer records a clear reading — an explicit note is required

*Added 2026-09-22, on MF's ruling (the vault's `decisions/portfolio.md`). **In force
from the next batch labelled after this date; not retroactive.** Nothing in q001–q044
is re-noted, and the reading of that stretch's empty `notes` fields is stipulated in
that entry rather than discovered here.*

The rule above requires an unclear reading to be stated in `notes`. It left the
clear case silent, so an empty `notes` field on a grade-2 row carried **two
meanings that cannot be told apart**: *the reading was clear*, and *the reading
was never asked*. All 31 grade-2 rows in q001–q044 carry an empty `notes`, and
nothing in the sheet distinguishes which of the two each one is.

**So a grade-2 row now records its reading either way.** Where the reading is
unclear, the existing rule applies unchanged — say so in `notes`, label under §3's
rule 6. Where it is clear, `notes` carries **`Reading: clear`**, optionally with
the component read that was taken.

**This is the same failure the level-read rule above names**, and the fix is the
same one: *"A statement made only when something turns on it is a statement whose
absence is ambiguous."* A field that is empty for two opposite reasons measures
neither.

**It does not reach the label.** Recording that a reading was clear is not a
second judgement of the row, and a row whose note says `Reading: clear` is not
thereby better evidenced than one judged before this rule existed. What changes is
that the next reader can tell silence from clarity.

### Every grade-2 label gets a write-up

*Added 2026-09-22, on MF's ruling (the vault's `decisions/portfolio.md`), as a
**standing rule going forward**. Whether the five q029 and q042 rows that prompted
it are written up retrospectively is a separate question, open at the time this was
written.*

**Every row labelled 2 gets a per-query write-up recording the component read, the
level, and the evidence.** Not only the rows that raise a question.

The rule exists because the alternative could not be audited. `q029` and `q042`
carry one and four grade-2 rows respectively, and **neither query is named anywhere
in the vault** — their batch records state a grade-2 count and name no query
(`daily/2026-09-07.md`, `daily/2026-09-09.md`). The rows exist, their
`answering_passage` cells exist, and no reasoning survives. A write-up owed only
where something seemed worth saying is a write-up whose absence proves nothing:
it reads identically whether the pass found the row straightforward or never
considered it.

**Distinct from the `notes` rule above.** That governs a field in the sheet and is
the labeller's. This governs the evidence pass's own record, and is owed per query
carrying a grade 2, wherever those passes are written up.


## 4. How candidates are chosen — two phases, declared before either runs

The corpus holds 6,835 documents. Exhaustive judgement is unreachable by hand,
and the standing rule forbids the cheap shortcut of writing a query from a
document. So candidates are **pooled by retriever**, as TREC does.

**The cost of pooling, stated up front: a relevant document that no pooling
system surfaces can never be labelled relevant, so measured recall is bounded by
the pool rather than by the corpus.** Every recall figure this project publishes
inherits that ceiling.

**Phase 1 — BM25, depth 10.** `scripts/pool_candidates.py pool`. Lexical,
deterministic, $0, and needs no embedding model — so labelling starts without
waiting on a choice that is still open.

**Phase 2 — dense retriever, depth 10, newly-surfaced documents only.** Run once
the embedding model is chosen, with `--exclude` pointing at the completed phase-1
labels so no pair is judged twice.

**Both phases are declared here, before either has run, and the freeze happens
after phase 2.** A BM25-only pool would bias every later baseline-versus-dense
comparison toward the lexical side, because the dense retriever would be scored
against candidates BM25 chose. Declaring phase 2 in advance is what keeps the
top-up from looking like a set edited after seeing a number.

### Measured property of the phase-1 pool: it leans long

*Recorded 2026-08-12, after the pool was built and before any label was written.*

| | Median words |
|---|---|
| Corpus (6,835 documents) | **829** |
| Pooled documents (334 distinct) | **3,000** |

**A 3.6× skew.** BM25's `b=0.75` normalizes for length partially, and this corpus
spans 51 to 648,112 words, so partial is not enough. One 232,314-word proposed
rule appears in **7 of 50** query pools. 500 pairs draw on 334 distinct
documents; 239 of those appear in exactly one pool.

**The parameters were not changed in response.** `b=0.75` is the standard default
and was fixed blind, before any query existed. Re-tuning it having seen the pool
it produced would be tuning against observed output — the *"before the first
label"* window exists to correct decisions made blind, not to react to results.
Depth 10 was likewise kept (MF, 2026-08-12) with the effort cost accepted.

**Consequences, both stated rather than left to surface later:**

- **The label set will lean lexically long**, which compounds the pool ceiling
  above rather than sitting beside it. Any recall figure carries both.
- **This is a further argument for phase 2, not merely a caveat.** A dense
  retriever has different length behaviour, so the top-up will surface documents
  this pool structurally under-reaches — which is exactly what a second pooling
  system is for.

**Parameters are pinned in the script, not passed at the call site**:
BM25 `k1=1.2`, `b=0.75`, depth 10, shuffle seed 20260812. Changing any of them
changes which documents get labelled. Treat a change as a recorded decision and
a re-pool, never as a tweak — and note that **depth may only be changed before
the first label is written**. Reducing depth to 5 halves the effort and lowers
the recall ceiling by the same act; that trade is the reason the number is fixed
in advance rather than settled once the numbers are in view.

## 5. The sheet, and what it withholds

`labels/labelling-sheet-*.csv`, one row per candidate pair, with:

- **Rank and score removed**, and rows **shuffled within each query** under seed
  20260812. Showing the retriever's ordering to the person judging relevance
  anchors the judgement to the thing being measured. Same reasoning as
  `text-to-sql-eval-harness`, whose review file withheld the engine's label.
- Document `agency`, `type`, `issue` and `subject` from the manifest, plus the
  path to the text, so a judgement is made against the document rather than
  against its title.

Fill `label`, `answering_passage` and `notes`. Change nothing else — `query_id`
and `doc_id` are the join keys.

**Document length is deliberately *not* a column here.** It lives in
`labels/doc-lengths.csv`, joined on `doc_id` (added 2026-08-13). **It covers the
334 pooled documents only, not the corpus** — `labels/doc-token-counts.csv` is the
6,835-row corpus-wide file, and the two are not interchangeable; see
`labels/README.md`. Two reasons.

- *2026-08-27: `doc-lengths.csv` now holds 637 rows, the union of both pools —
  the 334 phase-1 pooled documents plus the 303 phase-2 documents not already in
  it. The sentence above describes its phase-1-only population, correct at time
  of writing. What it says about `doc-token-counts.csv` is unchanged: that file
  is still the 6,835-row corpus-wide one, and the two are still not
  interchangeable.*
The blank sheet is committed as the state the labeller was presented with, and
editing it after the fact destroys that record. And length is correlated with
BM25's length normalisation — a weaker case than rank or score, since anyone
opening the document can see how long it is, but weak enough to keep out of the
per-row eyeline. Consulting it makes §3a's threshold exact; it does not put a
number beside every judgement.

## 6. Freezing

Once phase 2 labelling is complete **and §7's agreement check has run**:

*The ordering was ruled 2026-09-14 (the vault's `decisions/portfolio.md`, 2026-09-14
entry); neither section had stated it before. The dependency is recorded here and not
in §7, so that it cannot be read as a threshold gating the freeze — §7's closing
paragraph says no threshold does, and that is unchanged.*

1. Labels are consolidated into `labels/relevance-labels.jsonl`.
2. Queries are split into **`dev`** and **`holdout`**, disjoint by construction,
   each committed with its content hash.
3. The split is by **query**, never by pair — splitting pairs would put the same
   query on both sides and leak the tuning set into the held-out one.
4. `holdout` is untouched during tuning. Every use is logged with date and reason
   in `docs/holdout-log.md`, on project 2's pattern.

**After the freeze, membership is fixed.** A label that turns out wrong is
corrected in `docs/label-corrections.md` with the date, the old label, the new
one and the reason — never silently, and never because it improved a number.

### Reading the frozen labels: corrections are an override layer, never a re-freeze

*Added 2026-09-22, on MF's ruling (the vault's `decisions/portfolio.md`).*

**`labels/relevance-labels.jsonl` is never rewritten to absorb a correction.** It was
frozen at `d9d3429` on 2026-09-22 and stays byte-identical to that state. A correction
logged after the freeze does **not** move it.

**So every downstream reader of the frozen labels must apply
[`label-corrections.md`](label-corrections.md) as an override layer on top of the file.**
That means Now #2's retrieval scoring and Now #3's attribution, neither of which is built
yet — this is written before they exist so it is a requirement they are designed against
rather than a repair made once a number has been computed the wrong way. It is the same
pattern corrections take everywhere else here: the original record stands, the correction
sits beside it, and the reader composes the two.

**This creates a known and expected divergence.** For any pair later corrected, the frozen
file and the current corrected understanding **disagree**, and reading the frozen file alone
gives the superseded grade. **That is by design and is not a defect.** The frozen file
answers *what was judged, when the set was frozen*; the corrections file answers *what is
believed now*. Collapsing them would destroy the first answer, which is the one §7's
agreement figures and every provenance claim in this project rest on.

**Re-freezing must never silently resolve it.** If the set is ever re-frozen — which §6
does not provide for — that is a deliberate act needing its own ruling, its own record and
its own hash, and it must say which corrections it absorbed and from what date. A re-freeze
that quietly makes the divergence disappear would erase the evidence that any label ever
moved, which is precisely what the correction conventions in §10 exist to prevent.

## 7. The agreement check

**≥30 pairs re-labelled**, per Now #1's criterion — **the floor applies to each draw,
not to the draws combined** (the vault's `decisions/portfolio.md`, 2026-09-11 entry).

- **Selection:** random sample of the judged pairs **of the phase being drawn**, the two
  phases drawn separately (2026-09-11 entry). **Seed fixed and recorded before the draw**,
  on project 3's hand-check precedent — recorded in that phase's own provenance file under
  `labels/`, as phase 1's was, and **committed as its own commit, before the draw commit**,
  so the ordering holds by two commit timestamps rather than by the file's account of
  itself (2026-09-14 entry).
- **Exclusions:** a row whose label was corrected is ineligible — the original label was
  necessarily visible when it was corrected, so a blind re-judge of it would measure recall
  of the correction. **§7 has no exclusion mechanism in code.**
  `docs/label-corrections.md` is that mechanism until one exists, in its own words:
  *"whoever draws the sample removes these rows first, and any future entry in this file
  joins the list unless its entry says otherwise."*
- **`holdout` is in scope.** The draw may reach `holdout` rows, and a check that reads one
  **is a use** of `holdout` — so it owes an entry in `docs/holdout-log.md` under §6 step 4
  (2026-09-14 entry).
- **Blind:** the re-labelling sheet withholds the original label. A visible prior
  label measures memory, not agreement. The sheet is **committed before any re-judgement is
  made**, and the re-judgements go to **their own file** — *"**nothing is written back to
  `labels/labelling-sheet-*.csv`**"* (2026-09-14 entry). Phase 1 did both.
- **Washout:** at least 7 days after the original judgement — **per row, measured from the
  commit in which that row first carries a label** (2026-09-14 entry). No per-row timestamp
  is in the sheets; one is in the history for every row.
- **One draw per phase**, each with its own seed, fixed and recorded before it. §7 is
  satisfied by two draws of 30 — one over phase 1, one over phase 2 — and every figure
  below is computed and reported **within a phase**, never averaged across them, because
  the phases were judged under different rule sets. **So this section yields two figures
  for each phase, four in all.** Ruled 2026-09-11, and the four named 2026-09-12 (the
  vault's `decisions/portfolio.md`, those two entries). Both are readings of §7; neither
  amends it, and the bullet below is unchanged.
- **Reported as two figures, not one:** exact three-way agreement, *and*
  agreement after collapsing {1,2} → relevant. The gap between them is the
  measurement — it says whether disagreement is about relevance at all or only
  about degree. Reporting only the exact figure repeats
  `text-to-sql-eval-harness`'s single-primary-label trap, where co-occurring
  structure was invisible until the labels were re-cut.
- **Intra-rater**, and labelled as such wherever **any of the figures** appears.

**No agreement threshold gates the freeze.** The criterion requires the rate be
*computed and committed*, not that it clear a bar. A threshold here would create
pressure to relabel toward agreement, which is precisely the quiet corruption
this protocol exists to prevent.

## 8. Provenance record

`labels/provenance.md`, written when labelling completes, stating: who wrote the
queries, who assigned the labels, the dates, what Claude did and did not touch,
and the pooling systems used. Written as a record rather than an attestation of
quality.

## 9. What this protocol cannot establish

Stated so no later reader has to infer it:

- **It cannot establish that the relevance judgements are correct**, only that
  they were made under stated rules by a stated person and are reproducible.
- **The agreement figure is intra-rater**, so it measures consistency, not
  validity. A consistently wrong labeller scores well on it.
- **Recall is bounded by the pool**, per section 4, in a way no amount of
  labelling effort inside the pool can fix.
- **Fifty queries is a small evaluation set.** Per-query statistics will have
  wide intervals, which is why Now #2 commits to paired comparison with named
  moved queries rather than to an aggregate delta.

## 10. Correction conventions — which mark applies, and when

Added 2026-08-30. This document already used **two** correction marks with no stated rule
for choosing between them, so the rule held only for as long as the next editor inferred it
from precedent. Both marks stay; what follows is the test. It governs this whole file, not
only the sections that currently carry a mark.

The distinction is not new here — it is the one defined in the vault's
`decisions/second-brain.md`, 2026-08-03, and it turns on a single question: **was the text
wrong when it was written, or correct when written and overtaken since?** The two are
indistinguishable at the moment someone edits, because both look like *"this is not right."*

| The text was… | Mark | Where it is already used |
|---|---|---|
| **wrong when written** — a figure that never held, since re-derived | struck text with an inline `→ CORRECTED` marker | §3a, *"use the document's own structure first"* |
| **correct when written, overtaken since** — a sentence true of the state it described, which then changed | a dated sub-bullet appended below it | §3a's stopping rule, and §5 |

Neither mark ever overwrites. A correction that removes the original text destroys the
evidence that the change happened, which is the whole reason both marks exist.

**Why this is worth stating rather than leaving to precedent.** The two marks record
different facts about the protocol's history — one says a number was never right, the other
says the protocol moved. A reader who cannot tell them apart cannot tell whether an earlier
judgement was a mistake or a different rule correctly applied, and that is exactly the
question §7's agreement figure turns on. `labels/README.md` had no correction precedent of
any kind on the day it first needed one, so precedent was never a reliable carrier.
