# Automatic diagnostics

```bash
style-transfer diagnostics --phase test            # every model with a test run
style-transfer diagnostics --phase dev --models gemini_api
```

The command writes three tables to `results/diagnostics/` and prints the two
summaries:

| File | Contents |
|---|---|
| `diagnostics_<phase>.csv` | One row per output (plus copy controls) with every measure below |
| `diagnostics_summary_<phase>.csv` | Averages and rates by model, strategy, and target style |
| `copy_rates_by_source_type_<phase>.csv` | Exact-copy rate by model, strategy, and kind of passage (CoEdIT or challenge pair) |

**These are warning lights, not results.** They find dropped names or
numbers and unchanged copies. They cannot see a dropped "not", a swapped
role, or "must" turned into "may"; whether the meaning was kept is decided by
the human ratings.

## Measures per output

| Column | Meaning |
|---|---|
| `tfidf_cosine` | Similarity (0 to 1) of the word and two-word-sequence profiles of source and rewrite. Words rare in the 80 source passages weigh more, so keeping "Tchalinko" counts more than keeping "the". |
| `jaccard_words` | Distinct words in both texts divided by distinct words in either (0 to 1). |
| `char_similarity` | Letter-by-letter similarity (0 to 1). |
| `exact_copy` | `True` if the rewrite is the source unchanged (ignoring case, quote style, number words versus digits, spacing, and final punctuation). |
| `names_in_source` | How many names the source has. |
| `names_all_preserved` | `True` if every name of the source appears in the rewrite (`NA` without names). |
| `names_preserved_share` | Share of the source's names kept. |
| `names_missing` / `names_added` | Names dropped, or names that appear only in the rewrite. |
| `numbers_in_source` | How many numbers the source has (digits and number words). |
| `numbers_all_preserved` | `True` if every number is kept ("five" and "5" count as the same). |
| `numbers_missing` / `numbers_added` | Numbers dropped or added. |
| `rewrite_word_count` / `source_word_count` | Lengths in words. |

The table also repeats each output's identifiers, its collection status,
whether the fallback was used, the plan status, and the plan length.

## How names and numbers are found

- **Names:** capitalized words that are not at the start of a sentence, plus
  sentence-initial words known to be names because they appear later in a
  sentence somewhere in the 80 passages (and "Alice" and "Philadelphia",
  listed by hand). Titles (Mr, Dr, ...) are ignored. Limits: lower-case names
  are missed, words such as "Commission" or "Monday" count as names, and
  "the EU" and "the European Union" do not match.
- **Numbers:** digits ("10", "225,000", "2.5", "5:00", "3rd"), number words up
  to the billions ("twenty-five", "two million", "one hundred and five"), and
  digits with scale words ("495 million"). Not handled: vague amounts
  (several, a couple), "a" meaning one, fractions in words, roman numerals.

## The copy control

For every collected passage and style, the unchanged source is added as an
output of the pseudo-model `control` with strategy `COPY`. Its scores (all
1.0) show what perfect content preservation without any change of style looks
like, which makes clear that a high similarity is not success by itself.

## Reference collection

The TF-IDF weights and the list of known names come from the 80 source
passages, fixed before any evaluation. The TF-IDF settings: words and
two-word sequences, number words turned into digits, sublinear term
frequency.
