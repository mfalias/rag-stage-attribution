# Label corrections

**Corrections are logged the session they happen — not batched, and not
reconstructed later.** The sheet diff records that a label moved; it cannot
record why. A reason recalled a week on is a reconstruction, and this project
does not treat reconstructions as evidence.

**This file was opened 2026-08-15, before the suite freeze.** §6 of
[`labelling-protocol.md`](labelling-protocol.md) scopes the correction record to
*after* the freeze, so nothing recorded here is required by the letter of the
protocol yet. It is kept anyway, on the same decay argument that produced §3a's
search-term notes the same morning: the reasoning exists now and will not later.

Line numbers are 1-indexed into `labels/labelling-sheet-bm25.csv`, counting the
header, and are given as a locator only — the `(query_id, doc_id)` pair is the
identity.

**Amended 2026-08-27, when phase-2 labelling opened a second sheet.** Every entry
must now **name the sheet** it indexes, beside the line number:

```
- **q001, doc 2024-02869 (labelling-sheet-dense.csv line 2): 0 → 1.** ...
```

Nothing above changes. The entries dated 2026-08-15 predate the second sheet and
index `labelling-sheet-bm25.csv`, which is what the sentence above said when they
were written; they are correct as they stand and are not being rewritten.

**Why this is a small change rather than a renumbering.** The line number was
only ever a human shortcut for finding the row — the `(query_id, doc_id)` pair is
the declared identity and is unambiguous across both sheets, because the two
pools share no pair. So a bare line number is now ambiguous about *which file*,
but never about *which judgement*. Naming the sheet restores the shortcut; it
does not change what identifies a correction.

---

## 2026-08-15

Four rows re-judged **0 → 1**, found while backfilling §3a's stopping-rule notes
rather than by a scheduled re-judge.

- **q001, doc `2024-00461` (line 2): 0 → 1.** Document references NASA-relevant
  communications content — relevant to the query, not a complete match.
- **q001, doc `2024-06222` (line 3): 0 → 1.** Same reason.
- **q001, doc `2024-00761` (line 6): 0 → 1.** Same reason.
- **q003, doc `2024-00461` (line 24): 0 → 1.** Document references
  contract-related content relevant to the query — relevant, not a complete
  match.

`2024-00461` appears twice because it was pooled under both q001 and q003; one
re-read produced both corrections.

**Two of the four — lines 2 and 24 — were among the 13 rows carrying the §3a
stopping-rule gap.** Their note obligation lapsed as a consequence of the
correction rather than being discharged by it: §3a's rule is scoped to label 0,
so a row moving 0 → 1 leaves that rule's scope without a note ever being
written. Recorded so the gap's closure is not read as 13 rows documented. Eleven
were documented; these two were re-judged.

### Excluded from the §7 agreement-check draw

**Lines 2, 3, 6 and 24 are ineligible for the ≥30-pair agreement-check sample.**

§7 requires the re-labelling sheet to withhold the original label, because *"a
visible prior label measures memory, not agreement"*
([`labelling-protocol.md:348-349`](labelling-protocol.md)). The original label
was necessarily visible when these four were corrected — the correction was made
in the sheet that carries it. A later blind re-judge of these rows would
therefore measure recall of the correction, not independent agreement.

- *2026-09-12: the citation above — `labelling-protocol.md:348-349` — was correct when
  written and no longer resolves. It named the Blind bullet as the protocol stood at
  `2b40da6`; that file has since grown from 383 to 814 lines, principally at `d96fc3c`
  when §3b and §3c added 175 between them, and line 348 now falls inside §3b. **The rule
  quoted above is unchanged, and nothing about this exclusion moves.** The rule is **§7
  (`736c36e`)** — "**Blind:** the re-labelling sheet withholds the original label. A
  visible prior label measures memory, not agreement." — and §7's text has not changed
  since the protocol's first commit, while its line numbers have moved under four. **The
  locator decayed; the rule did not.** Recorded here rather than in the vault, on the
  convention this repo already follows at `b7f04a3` — a repo-side record stays repo-side
  and refers to the vault in prose. The vault's `decisions/second-brain.md` carries the
  general rule, dated 2026-09-12: a prose citation names the section symbol or heading,
  the commit, and the quoted text, never a line number.*

§7's selection step draws a random sample of judged pairs and has **no built-in
exclusion mechanism**. This list is that mechanism until one exists in code:
whoever draws the sample removes these rows first, and any future entry in this
file joins the list unless its entry says otherwise.

---

## 2026-08-31

Seven q001 phase-2 rows re-judged **2 → 1** under §3c's compound-query rule.
Committed at **`fa95700`**, 2026-08-31 12:49:46 +0800, 58 minutes after §3b and
§3c entered the protocol at `d96fc3c` (2026-08-31 11:51:31). All seven were
first judged the previous day at `77a9f3a`, 2026-08-30 15:56:37, before either
section existed.

- **q001, doc `2024-02869` (labelling-sheet-dense.csv line 2): 2 → 1.**
- **q001, doc `2024-06418` (labelling-sheet-dense.csv line 3): 2 → 1.**
- **q001, doc `2024-05129` (labelling-sheet-dense.csv line 4): 2 → 1.**
- **q001, doc `2024-03163` (labelling-sheet-dense.csv line 5): 2 → 1.**
- **q001, doc `2024-03167` (labelling-sheet-dense.csv line 7): 2 → 1.**
- **q001, doc `2024-01347` (labelling-sheet-dense.csv line 8): 2 → 1.**
- **q001, doc `2024-03660` (labelling-sheet-dense.csv line 9): 2 → 1.**

**The reason was not recorded in session, and none is reconstructed here.**
This file's opening rule bars it: *"Corrections are logged the session they
happen — not batched, and not reconstructed later … A reason recalled a week
on is a reconstruction, and this project does not treat reconstructions as
evidence."* **The only contemporaneous statement of why is `fa95700`'s own
subject line**, *"seven q001 phase-2 rows 2 to 1 under §3c's compound-query
rule"*, which names the rule and not the reading applied to each row. That
sentence is reproduced above and nothing is added to it.

**Logged 2026-09-11, eleven days after the correction.** The entry records the
fact, the date, the commit and the movement, which are all recoverable from
history; it does not record a reason, which is not. **The delay is the finding,
not a formality** — this file is the only mechanism that identifies rows as
ineligible for the §7 draw, so a correction that goes unlogged is a correction
the draw cannot see.

**The `2024-02869` in the 2026-08-27 preamble above is a format example, not a
record of this correction.** It shows `0 → 1`, entered at `c78b0e1` on
2026-08-27 13:14:51 when the dense sheet carried zero labels, and uses that
sheet's first data row as a locator. It predates this correction by four days
and describes a different movement. Noted because the id collides.

### Excluded from the §7 agreement-check draw — phase-2 sheet

**All seven rows above are ineligible for the phase-2 ≥30-pair
agreement-check sample**, joining the list under this file's standing rule that
any entry joins it unless the entry says otherwise. The reasoning is the same
as the 2026-08-15 four: the original label was necessarily visible when these
were corrected, because the correction was made in the sheet that carries it,
so a blind re-judge would measure recall of the correction rather than
independent agreement.

**This is the first exclusion to reach `labels/labelling-sheet-dense.csv`**, and
the eligible phase-2 pool is therefore **493 of 500**. The four 2026-08-15
exclusions index `labels/labelling-sheet-bm25.csv` and are unaffected; the two
pools share no pair. **Neither list is in code** —
`scripts/draw_agreement_sample.py`'s `EXCLUDED` constant carries the phase-1
four only, and a phase-2 draw needs its own.

---

## 2026-09-22

Three q042 rows re-judged **2 → 1** on doubt A, ruled by MF on 2026-09-22: **a proposed
rule does not satisfy "enforced"**. q042 asks *"What are the primary safety regulations
and certification standards enforced by the FAA?"*, and a PRORULE describes what the FAA
**proposes**, not what it enforces. The grade falls to 1 under §3's scale — *"On-topic and
bearing on the query, but a reader could not answer from this document alone … a related
action"* — and under §3's rule 5, a reader could not stop at a proposal.

**The ground is the document's status, not its component coverage.** This is worth stating
because two of the three would also fail §3c's component test, and the third would not; the
ruling reaches all three the same way regardless.

- **q042, doc `2024-05400` (labelling-sheet-dense.csv line 420): 2 → 1.** PRORULE,
  *Disclosure of Safety Critical Information*. **Both components are addressed** — type
  certificates and the Aircraft Certification, Safety, and Accountability Act of 2020 — so
  §3c is satisfied here and doubt A alone moves the row. Its passage says the FAA
  *"proposed"* the requirement.
- **q042, doc `2024-00872` (labelling-sheet-dense.csv line 421): 2 → 1.** PRORULE,
  *Falsification, Reproduction, Alteration, Omission, or Incorrect Statements*. Moves on
  doubt A; **also fails §3c** on the strict two-component read, its passage reaching
  certificates only through *"certificate action or civil penalty action"*, which is
  enforcement against holders rather than a certification standard.
- **q042, doc `2024-00763` (labelling-sheet-dense.csv line 414): 2 → 1.** PRORULE,
  *Inspection Programs for Single-Engine Turbine-Powered Airplanes and Unmanned Aircraft*.
  Moves on doubt A; **also fails §3c**, its passage addressing maintenance regulations and
  reporting requirements with no certification standard present.

**§3c's subset question is NOT the ground for any of these and was not ruled.** Whether
q042's two components stand in the q015 subset relation was left open on 2026-09-22 and is
not needed: doubt A decides all three on its own.

**The sheet's `label` column still reads 2 for all three, deliberately.** It is not edited,
on item 30's no-backfill pattern — the historical label is what was judged on 2026-09-09,
and this file is where the correction lives. Each row's `write_up` field states both grades
and points here.

**`labels/relevance-labels.jsonl` is not re-frozen**, and these three pairs therefore read
at **2** in the frozen set against **1** here. That divergence is expected and is specified
in [`labelling-protocol.md`](labelling-protocol.md) §6, *Reading the frozen labels*: every
downstream reader applies this file as an override layer.

### Excluded from the §7 agreement-check draw — phase-2 sheet

**All three rows above are ineligible for the phase-2 ≥30-pair agreement-check sample**,
joining the list under this file's standing rule that any entry joins it unless the entry
says otherwise. The reasoning is the same as the eleven before them: the original label was
necessarily visible when these were corrected, so a blind re-judge would measure recall of
the correction rather than independent agreement.

**The phase-2 exclusion list is now ten of 500 eligible at 490**, up from the seven q001
rows that left it at 493. **The phase-2 draw of 2026-09-21 has already run** against the
493-row pool at `7bc1262`, so this does not change that draw or the figures computed from
it at `6874681`; it binds any future phase-2 draw. **Neither list is in code** —
`scripts/draw_agreement_sample.py`'s phase-2 `EXCLUDED` constant carries the seven q001
rows only, and these three are not in it.

## 2026-09-23

One answering passage corrected, re-judged by MF on 2026-09-23. **No grade moved.** The
error surfaced when [`attribution-spec.md`](attribution-spec.md) §5.1's exact-match check
found this row's recorded passage nowhere in its own document.

- **q032, doc `2023-28384` (labelling-sheet-dense.csv line 317): answering passage corrected, grade unchanged at 2.**
  **Cause: a copy error.** The passage recorded on this row was copied from the row for
  q032, doc `2024-02427` (labelling-sheet-dense.csv line 316): the two are byte-identical,
  the text appears verbatim in `2024-02427`, and it does not appear in `2023-28384`
  (checked 2026-09-23). The recorded passage is identified here by its source row and its
  sha256, `02fb78ec161281f03f2be8a2b1b38b1092bd572fd2c81d23da1e70d5794b5d20`, and is not
  quoted a third time. **The corrected passage**, verified 2026-09-23 as one contiguous,
  byte-for-byte span of `2023-28384`, occurring once:

  > The Environmental Protection Agency (EPA) is proposing to disapprove a revision to Kansas's State Implementation Plan (SIP) submitted on July 28, 2021, to satisfy applicable requirements under the Clean Air Act (CAA) and EPA's Regional Haze Rule (RHR) for the program's second planning period. As required by section 169A of the Clean Air Act, the federal Regional Haze Rule calls for state and federal agencies to work together to improve visibility, including Regional Haze, in 156 national parks and wilderness areas. The rule requires the states, in coordination with the EPA, the National Park Service (NPS), U.S. Fish and Wildlife Service (FWS), the U.S. Forest Service (FS), and other interested parties, to develop and implement air quality protection plans in which states revise their long-term strategies (LTS) for making reasonable progress towards the national goal of preventing any future, and remedying any existing, anthropogenic impairment of visibility in these mandatory Class I Federal Areas.

  **The sheet is not edited**, on the pattern of the 2026-09-22 entry above: the row's
  `answering_passage` still carries the copied text. The correction lives here and in
  `../labels/answering-passage-corrections.jsonl`, which `scripts/answering_passages.py`
  reads as an override on the passage field. The grade is 2 before and after, so nothing
  enters `../labels/label-corrections-post-freeze.jsonl`.

### Excluded from the §7 agreement-check draw — phase-2 sheet

**This row joins the list** under this file's standing rule that any entry joins it unless
the entry says otherwise, and the rule's reasoning applies: the grade was visible when the
row was re-judged. **The phase-2 exclusion list is now eleven of 500 eligible at 489**, up
from ten at 490. The completed phase-2 draw of 2026-09-21 at `7bc1262` is unaffected. The
row is added to `scripts/draw_agreement_sample.py`'s `EXCLUDED_AS_OF`, which binds any
future phase-2 draw; `EXCLUDED`, the draw-time list, does not move.
