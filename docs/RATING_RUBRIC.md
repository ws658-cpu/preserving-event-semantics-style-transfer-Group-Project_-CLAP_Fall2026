# Human rating: guide and rubric

Each team member rates the **test outputs of their own model**: 360 rewrites
(60 passages × 2 styles × 3 strategies). The sheet hides which strategy
produced each rewrite, so the comparison of strategies is blind. There is one
rater per model, so no agreement between raters is computed.

## Step by step

1. **Build your sheet** (once):

   ```bash
   style-transfer rating-sheet --model-key <your model key> --phase test --rater <your name>
   ```

   This creates `results/ratings/<model key>/test/` with:

   | File | Use |
   |---|---|
   | `rating_sheet_<model key>_test.xlsx` | **The sheet you fill in** (drop-down lists; an "instructions" tab). A `.csv` copy is also written. |
   | `gold_reference.md` | The gold meaning record of each test passage. Keep it open while rating. |
   | `PRIVATE_blind_mapping.csv` | Which strategy made each row. **Do not open it until you have finished rating.** |

2. **Rate every row**, using this rubric and `gold_reference.md`:
   - Read the original sentence first, then its gold record (look up the
     `sentence_id`), then the rewrite.
   - Fill in the nine yellow columns, plus `rater_notes` where needed.
   - Do not edit the other columns. Do not try to work out the strategy.
   - Rate in several sittings if you like; save the Excel file each time.
3. **Check the sheet** whenever you want, and at the end:

   ```bash
   style-transfer check-ratings --sheet results/ratings/<model key>/test/rating_sheet_<model key>_test.xlsx
   ```

   It reports how many rows are not rated yet and any row with a missing or
   impossible value, a `pass` with errors marked, or an error without a note.
   It says "complete and valid" when you are done.
4. **Plan review** (after rating; this sheet shows the plans, so it reveals
   the strategy):

   ```bash
   style-transfer plan-review-sheet --model-key <your model key> --sheet <your filled sheet>
   ```

   It lists the B and C rewrites you marked `fail`, with the model's plan. For
   each, fill in whether the plan itself was correct, whether the rewrite
   followed it, and where the error came from (see the end of this guide).
5. **Check the plan review:**

   ```bash
   style-transfer check-plan-review --review <your filled plan review>
   ```

6. **Share the finished ratings.** In `results/ratings/<model key>/test/`,
   save the filled files as `rating_sheet_<model key>_test_filled.xlsx` and
   `plan_review_<model key>_test_filled.xlsx`. Upload them, together with
   `PRIVATE_blind_mapping.csv` (no longer secret once rating is finished), to
   `ratings/<model key>/test/` in the shared Google Drive folder. Then:

   ```bash
   style-transfer register-ratings --model-key <your model key> --phase test
   ```

   and commit the updated `src/style_transfer/config/ratings_registry.json` on
   a branch with a pull request. After it is merged, `download-ratings` and
   `analyze` include your model.

## Meaning errors: 0 = no error, 1 = error

Mark every type that applies. Equivalent wording is not an error: "the EU"
and "the European Union", or "5 p.m." and "five in the afternoon", mean the
same thing.

| Column | Mark 1 when | Example of an error |
|---|---|---|
| `participant_action_error` | A person or thing changes role, or the action changes: who acts, who is affected, who receives. | "Amina's gonna send Leo two invoices" becomes "Leo will send Amina two invoices". |
| `negation_error` | Negation is dropped, added, or changes scope. | "The editor did not approve the revised headline" becomes "The editor approved the revised headline". "Not every house was touched" becomes "No house was touched". |
| `modality_error` | Obligation, permission, possibility, ability, prediction, intention, request, or condition changes, including a requested or possible event becoming a completed one. | "must submit" becomes "may submit". "might replace" becomes "will replace". "asked the intern to review the draft" becomes "the intern reviewed the draft". |
| `time_quantity_error` | A time, date, duration, frequency, number, or bound changes. | "for five years" becomes "for five months". "more than 495 million" becomes "495 million". |
| `omitted_information` | Stated information is missing: places, conditions, qualifiers, names, or one of two events. | "I will go to Nara to see a drama contest" becomes "I will go to see a drama contest". |
| `unsupported_addition` | The rewrite adds information the source does not state: reasons, consequences, opinions, explanations, or new details. | "We must frisk people at the meeting" becomes "For safety reasons, we must search everyone at the meeting". |

**`semantic_pass`:** `pass` only if all six error columns are 0; otherwise
`fail`. If you mark `fail` without any error column, explain why in
`rater_notes`.

**Hard cases:**

- **Comparisons phrased differently (C40):** "I've never been more pleased"
  can become positive wording such as "I'm happier than I've ever been". The
  meaning is kept, so this is not a negation error.
- **Ambiguous sources (C18, C33, C38, C57, and an isolated "may"):** following
  the final gold's notes, a rewrite that keeps the ambiguity is not an error.
  A rewrite that narrows it to one reading adds an interpretation the source
  does not state: mark `unsupported_addition` and explain. For example, "a
  drama contest in my club" becoming "my club's drama contest".
- **Gold notes:** the gold records linked events, conditions, and ambiguity
  in its notes. Judge the complete meaning, not whether each field is matched
  word for word.
- **Copied rewrites:** a rewrite identical to the source can pass on meaning.
  It scores low on style when the requested style needed a change.

## Style adherence for the requested style (`style_score`, 1–3)

| Score | Plain English | Professional English |
|---|---|---|
| 3 | Familiar everyday words and direct phrasing throughout; any jargon in the source is replaced. | Complete sentences, standard workplace vocabulary, neutral tone, no slang or casual fillers ("gonna", "you know"). |
| 2 | Partly plain: some jargon or heavy phrasing remains. | Mostly professional: a casual word, a contraction in a formal context, or a slightly informal tone remains. |
| 1 | Not plain: as hard as or harder than the source, or nearly unchanged when a change was needed. | Casual, slangy, or fragmentary. |

Example: source "Amina's gonna send Leo two invoices on Monday", professional
requested. "Amina will send Leo two invoices on Monday" scores 3. "Amina's
going to send Leo two invoices Monday" scores 2. "Amina's gonna send Leo two
invoices" scores 1.

## Fluency (`fluency_score`, 1–3)

| Score | Meaning | Example |
|---|---|---|
| 3 | Fully grammatical and natural. | "The supplier has not shipped the replacement parts." |
| 2 | Minor problems (one awkward phrase, a small agreement or punctuation slip); easily understood. | "The supplier have not shipped the replacement parts." |
| 1 | Ungrammatical or hard to read. | "Supplier not shipped parts replacement has." |

## Notes and identity

- `rater_notes`: a short reason for every error you mark, and any doubt.
- `rater_id`: already filled in; leave it as it is.

## Plan review (after rating)

For each B or C rewrite you marked `fail`:

| Column | Fill in |
|---|---|
| `plan_meaning_correct` | `yes` if the model's plan (fact list or event record) states the passage's meaning correctly, `no` if not. |
| `plan_error_fields` | If `no`: what the plan got wrong (for example "negation", "actor", "modality"). |
| `rewrite_followed_plan` | `yes` if the rewrite says what the plan says, `no` if it departs from it. |
| `error_source` | `plan` (the plan was wrong and the rewrite followed it), `rewrite ignored plan` (the plan was right but the rewrite was not), `both`, or `unclear`. |
| `review_notes` | Anything worth explaining. |

If `fallback_used` is `True`, the event record was unusable and the rewrite
was made without it: use `error_source` `unclear` and say so in the notes.
