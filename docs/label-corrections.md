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

§7's selection step draws a random sample of judged pairs and has **no built-in
exclusion mechanism**. This list is that mechanism until one exists in code:
whoever draws the sample removes these rows first, and any future entry in this
file joins the list unless its entry says otherwise.
