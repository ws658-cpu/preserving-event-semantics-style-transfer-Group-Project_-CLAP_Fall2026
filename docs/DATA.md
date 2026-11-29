# Data

The data files are stored in a shared Google Drive folder, not in this
repository:
https://drive.google.com/drive/folders/18czxn6mX67qf-tmNS1UV3iO47o18Xxpg

```bash
style-transfer download-data   # fetch the files into data/raw/ and verify them
style-transfer prepare-data    # validate them and export the gold to data/processed/
```

`download-data` checks every file against a SHA-256 fingerprint stored in
`src/style_transfer/download.py`, so everyone works with identical files.
Files that are already present and verified are not downloaded again.

| File | Contents |
|---|---|
| `data/raw/inputs_80.jsonl` | The 80 source passages |
| `data/raw/Final_Gold_Annotations_2026-11-22.xlsx` | The gold event annotations (sheet "Final gold") |
| `data/processed/final_gold_annotations.csv` | Gold exported by `prepare-data`, one row per event |
| `data/processed/final_gold_annotations.jsonl` | The same, as JSON Lines |

## Source passages

80 English passages of one or two sentences (12 words on average, 22 at
most), each rewritten into both target styles.

| Group | Passages | Split |
|---|---|---|
| CoEdIT | 20 | development |
| CoEdIT | 40 | test |
| Challenge pairs (P01A–P10B) | 20 | test |

**CoEdIT passages (C01–C60).** Taken from the training file of the public
CoEdIT release (Raheja et al., 2023),
https://huggingface.co/datasets/grammarly/coedit (`train.jsonl`, accessed
2026-11-06, 69,071 rows, SHA-256
`2913249158d6a178dc638e870212ff8a432d128eb6b4bdbe969ee805e6063ce3`). The
`src` field was used with its editing instruction removed and the remaining
text unchanged. The passages come from three CoEdIT tasks: paraphrase (34),
grammatical error correction (14), and simplification (12). Selection used
random seed 5400. The dataset card lists the Apache-2.0 license; the public
release omits some licensed data, which was not reconstructed.

**Challenge pairs (P01A–P10B).** Ten pairs written by the team. The two
passages of a pair share almost all their words and differ in one meaning
feature:

| Contrast | Pairs | Example |
|---|---|---|
| Participant roles | P01–P04 | The manager asked the intern to review the draft. / The intern asked the manager to review the draft. |
| Negation | P05–P07 | The coordinator told Maya to share the draft. / The coordinator told Maya not to share the draft. |
| Modality | P08–P10 | The analyst must submit the report by 5 p.m. / The analyst may submit the report by 5 p.m. |

**Split rules** (checked by `validate_sources`): the development set contains
CoEdIT passages only; all challenge pairs are in the test set; the two
passages of a pair (a "source family") are never split between development
and test.

Each record in `inputs_80.jsonl` holds the passage (`input_text`), its ID,
type, split, family, and provenance fields (the CoEdIT row ID and task, or the
pair's contrast type).

## Gold annotations

For every passage, the gold records the events a correct rewrite must keep:
101 events for the 80 passages (21 passages have two events). Each event has
these fields; an unstated field is `null`:

| Field | Meaning |
|---|---|
| action | What happens |
| actor | Who does it |
| affected_entity | Who or what it is done to |
| recipient | Who receives something, when stated |
| negation | Any negation (for example "not", "not every") |
| modality | Must, may, might, will, should, a request, ... |
| time | Any stated time |
| quantity | Any stated amount |
| notes | Meaning the fields cannot hold: conditions, linked events, scope, ambiguity |

The annotations were made, reviewed, and resolved by the team; the final
version is dated 2026-11-22. Only the "Final gold" sheet is read; the
workbook's other sheets document the review.

**The gold is used for evaluation only.** It is never part of a prompt, a
model-generated plan, or a retry.

`prepare-data` checks that the gold covers exactly the 80 passages with the
same text, split, and family as `inputs_80.jsonl`, that there are 101 events
with unique IDs, and that every event has an action.

## Reference

Raheja, V., D. Kumar, R. Koo, and D. Kang. 2023. CoEdIT: Text Editing by
Task-Specific Instruction Tuning. Findings of EMNLP, 5274–5291.
https://aclanthology.org/2023.findings-emnlp.350/
