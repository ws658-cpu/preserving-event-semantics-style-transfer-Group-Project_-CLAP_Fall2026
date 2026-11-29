# Preserving Event Meaning in English Text Style Transfer

**Team:** Bailasan Zaina, Christabel Ekeocha, Whitney Syriaque
(DSAN 5400, Georgetown University)

## Aim

Style rewriting tools make text plainer or more professional, but a fluent
rewrite can change the meaning: a dropped "not", a swapped participant, or
"must" turned into "may". This package does two things:

1. **A tool:** give it a short English passage and a target style (plain or
   professional) and it returns a rewrite that keeps every stated event,
   participant, negation, modality, time, and quantity.
2. **An experiment:** it compares three ways of producing the rewrite with
   large language models:
   - **A, direct:** rewrite in one step.
   - **B, fact list:** list the facts in prose, then rewrite from the list.
   - **C, event record:** extract a structured JSON event record, then rewrite
     from the record.

**Research question:** does a structured event plan (C) reduce meaning errors
compared with direct rewriting (A) and an equally budgeted prose plan (B)?

## Installation

```bash
git clone <repository URL>
cd <repository folder>
conda env create -f environment.yml
conda activate style-transfer
```

Qwen and Llama runs also need the Hugging Face extras (a GPU is recommended):

```bash
pip install -e ".[hf]"
```

## Usage

```bash
style-transfer --version
style-transfer --verbose --log-file logs/run.log <command>
```

### The tool

Give it a passage and a target style; it returns the rewrite:

```bash
style-transfer rewrite --text "Omar mustn't send Nina the report before Friday." --style professional
# Omar must not send the report to Nina before Friday.

style-transfer rewrite --text "u guys cant skip the safety training unless ur manager says ok" --style professional
# You cannot skip the safety training unless your manager approves.

style-transfer rewrite --text "The lessee shall not sublet the premises without the prior written consent of the lessor." --style plain
# The tenant must not sublet the property without getting the landlord's written permission first.
```

| Option | Meaning |
|---|---|
| `--style plain` / `--style professional` | Target style (required) |
| `--strategy C` (default), `B`, or `A` | C: event record first; B: fact list first; A: direct |
| `--backend gemini` (default) or `hf` | Gemini API (needs a key, see [docs/RUNNING_MODELS.md](docs/RUNNING_MODELS.md)) or a Hugging Face model with `--hf-model-id` |
| `--show-plan` | Also print the internal plan |
| `--json` | Print every detail (plan, fallback, each model call) as JSON |
| no `--text` | Type passages one after another; an empty line stops |

The tool uses the frozen prompts and the experiment's rules: a step that
fails technically is tried once more, and an unusable event record falls back
to direct rewriting (the tool says so). It was designed and evaluated for one
or two sentences; longer passages are rewritten with a note. It never writes
to the experiment's runs.

### Data

The data is stored on Google Drive, not in this repository. Two commands fetch
and check it:

```bash
style-transfer download-data   # download into data/raw/ and verify each file's fingerprint
style-transfer prepare-data    # validate the passages and gold, export the gold to data/processed/
```

`prepare-data` prints a short report:

```
sources: 80 passages (20 dev, 60 test; 60 CoEdIT, 20 challenge)
gold: 101 events; 21 sentences have two events
gold sentence texts, splits, and families match the inputs
```

See [docs/DATA.md](docs/DATA.md) for where the passages come from, the
challenge pairs, and the gold annotation fields.

### Prompts

Every model receives the same prompt templates (version v2, frozen before the
test run):

```bash
style-transfer show-prompt --strategy C --stage plan --text "Omar mustn't send Nina the report before Friday."
style-transfer show-prompt --strategy B --style plain --text "..." --plan-file facts.txt
style-transfer verify-prompts          # v2 is frozen and unchanged
style-transfer check-plan --file plan_response.txt   # is a strategy-C plan usable?
```

See [docs/PROMPTS.md](docs/PROMPTS.md) for the strategies, the templates, the
v1 to v2 change, freezing, and the plan check.

### Collection runs

Each model's outputs are collected phase by phase (pilot: 6 rewrites, dev:
120, test: 360) into `runs/<model>/<phase>__<prompt version>/`. Every prompt
and response is saved the moment it happens, failed calls are retried once,
unusable strategy-C plans fall back to direct rewriting, and a stopped run
resumes where it ended.

```bash
style-transfer download-runs                                  # the collected runs, from Google Drive
style-transfer status --model-key gemini_api --phase test     # progress of a run

style-transfer run --backend gemini --phase pilot             # collect with Gemini (needs an API key)
style-transfer run --backend hf --phase pilot \
    --hf-model-id Qwen/Qwen2.5-7B-Instruct --model-key qwen2.5-7b-instruct   # Qwen or Llama
```

See [docs/COLLECTION.md](docs/COLLECTION.md) for the rules, the files in a run
folder, and every column of `outputs.csv`, and
[docs/RUNNING_MODELS.md](docs/RUNNING_MODELS.md) for the Gemini key, the model
settings, running Qwen or Llama on Colab, and sharing finished runs.
Notes on each model's runs are in [docs/models/](docs/models/).

### Diagnostics

Automatic checks of every output: similarity to the source, names and
numbers kept, unchanged copies, and a copy control (the source itself) for
comparison. They are warning lights, not measures of meaning.

```bash
style-transfer diagnostics --phase test     # tables in results/diagnostics/
```

See [docs/DIAGNOSTICS.md](docs/DIAGNOSTICS.md) for every measure and its limits.

### Human ratings

Each member rates the 360 test outputs of their own model on a blind sheet
(the strategy is hidden): six meaning-error types, an overall meaning
pass/fail, style (1–3), and fluency (1–3), checked against the gold meaning
records.

```bash
style-transfer rating-sheet --model-key gemini_api --phase test --rater <name>   # sheet, gold reference, private mapping
style-transfer check-ratings --sheet results/ratings/gemini_api/test/rating_sheet_gemini_api_test.xlsx
style-transfer plan-review-sheet --model-key gemini_api --sheet <filled sheet>     # after rating
```

See [docs/RATING_RUBRIC.md](docs/RATING_RUBRIC.md) for the step-by-step guide and the rubric.

### Analysis

Semantic pass and joint success per model, strategy, and style with 95%
cluster-bootstrap intervals, paired strategy differences, error types, plan
failures, the plan review, three figures, and a readable report:

```bash
style-transfer download-ratings              # the finished ratings, from Google Drive
style-transfer analyze --phase test          # results/analysis/RESULTS.md and figures
```

See [docs/ANALYSIS.md](docs/ANALYSIS.md) for the definitions and the bootstrap.

## Development

```bash
pytest                 # run the test suite
ruff check .           # lint
ruff format .          # format
```
