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

## Architecture

![Architecture of the package](docs/architecture/architecture.png)

Every step is one `style-transfer` command (`cli.py`), and every module logs
what it does (`logging_setup.py`).

1. **Data and prompts.** `download.py` fetches the passages, the gold
   annotations, the collected runs, and the finished ratings from Google Drive
   and checks each file's SHA-256 fingerprint. `data.py` validates the 80
   passages and the gold. `prompts.py` fills the frozen v2 templates.
2. **Generation.** `collection.py` sends every (passage, style, strategy)
   task to a model through `backends.py` (Gemini API or Hugging Face), saves
   every response at once, applies the retry and fallback rules, and writes
   the run folder. `plans.py` checks strategy-C event records; `responses.py`
   classifies and cleans answers. `tool.py` is the user-facing rewrite tool
   built from the same parts; `app/streamlit_app.py` is its web front end.
3. **Evaluation.** `diagnostics.py` computes automatic checks;
   `rating.py` builds blind rating sheets for the human rater and checks the
   filled sheets; `analysis.py` computes the results, intervals, and figures.

The diagram source is [docs/architecture/architecture.drawio](docs/architecture/architecture.drawio)
(open it in draw.io); both files are produced by
[docs/architecture/make_diagram.py](docs/architecture/make_diagram.py).

## Installation

```bash
git clone https://github.com/ws658-cpu/preserving-event-semantics-style-transfer-Group-Project_-CLAP_Fall2026.git
cd preserving-event-semantics-style-transfer-Group-Project_-CLAP_Fall2026
conda env create -f environment.yml
conda activate style-transfer
```

Collecting Qwen or Llama outputs also needs the Hugging Face extras (a GPU is
recommended): `pip install -e ".[hf]"`.

## Reproducing the results

No API key or GPU is needed: the collected outputs and the ratings are
downloaded from Google Drive, and every file is checked against its
fingerprint.

```bash
style-transfer download-data            # 80 passages + gold annotations
style-transfer prepare-data             # validate them; export the gold
style-transfer verify-prompts           # prompts v2 are frozen and unchanged
style-transfer download-runs            # every collected model run
style-transfer status --model-key gemini_api --phase test
style-transfer diagnostics --phase test # automatic checks -> results/diagnostics/
style-transfer download-ratings         # the finished human ratings
style-transfer analyze --phase test     # results, figures, report -> results/analysis/RESULTS.md
pytest                                  # the test suite
```

## Usage

```bash
style-transfer --help                   # every command
style-transfer <command> --help         # its options
style-transfer --verbose --log-file logs/run.log <command>   # debug messages, saved to a log file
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

### The web app

The same tool in the browser, for demonstrations (Gemini only; the command
line stays available):

```bash
pip install -e ".[app]"
streamlit run app/streamlit_app.py      # opens http://localhost:8501
```

Type or pick a passage, choose the target style and the strategy, and press
Rewrite. "How it was made" shows the model's plan, any fallback, and each
model call. The app uses your saved Gemini key (see
[docs/RUNNING_MODELS.md](docs/RUNNING_MODELS.md)); a key can also be pasted in
the sidebar, where it is used only while the page is open and never saved.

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

## Command reference

| Command | What it does |
|---|---|
| `download-data`, `prepare-data` | Get and validate the passages and gold annotations |
| `show-prompt`, `verify-prompts`, `freeze-prompts`, `check-plan` | Inspect, verify, or freeze the prompts; check a strategy-C plan |
| `run`, `status` | Collect a phase with a model; show a run's progress |
| `download-runs`, `register-runs` | Get every collected run; record a newly uploaded one |
| `rewrite` | The tool: rewrite a passage in plain or professional English |
| `diagnostics` | Automatic checks of a phase's outputs |
| `rating-sheet`, `check-ratings`, `plan-review-sheet`, `check-plan-review` | Human rating materials and checks |
| `download-ratings`, `register-ratings` | Get every finished rating; record a newly uploaded one |
| `analyze` | Results, figures, and report |

## Repository layout

```
src/style_transfer/
  cli.py, logging_setup.py              command line and logging
  download.py, data.py                  data from Google Drive, validation
  prompts.py, plans.py, templates/      prompt templates (v1, v2), plan check
  config/                               experiment settings; registries of runs and ratings on Drive
  collection.py, backends.py,           collection engine, model connections,
  responses.py                          response cleanup
  tool.py                               the rewrite tool
  diagnostics.py, rating.py,            evaluation
  analysis.py
app/streamlit_app.py                    the web app (front end for the rewrite tool)
colab/run_qwen_colab.ipynb              the Colab notebook that collected the Qwen runs (with outputs)
tests/                                  pytest suite (fake models and data; no network needed)
docs/                                   documentation (data, prompts, collection, models,
                                        diagnostics, rating rubric, analysis, architecture)
data/, runs/, results/                  created by the commands; not in the repository
```

## Documentation

| File | Contents |
|---|---|
| [docs/DATA.md](docs/DATA.md) | Passages, challenge pairs, gold annotations |
| [docs/PROMPTS.md](docs/PROMPTS.md) | Strategies, templates, freezing, plan check |
| [docs/COLLECTION.md](docs/COLLECTION.md) | Collection rules, run files, every output column |
| [docs/RUNNING_MODELS.md](docs/RUNNING_MODELS.md) | Gemini key, model settings, Qwen/Llama on Colab, sharing runs |
| [docs/models/](docs/models/) | Notes on each model's runs |
| [docs/DIAGNOSTICS.md](docs/DIAGNOSTICS.md) | Automatic measures and their limits |
| [docs/RATING_RUBRIC.md](docs/RATING_RUBRIC.md) | Rating guide and rubric |
| [docs/ANALYSIS.md](docs/ANALYSIS.md) | Results, definitions, bootstrap |

## Development

```bash
pip install -e ".[dev]"
pytest                                   # test suite
ruff check . && ruff format --check .    # lint (including docstrings) and format
python docs/architecture/make_diagram.py # redraw the architecture diagram
```

## Use of AI tools

AI assistants were used in two parts of this project:

- **Test sentences.** AI was used to help generate the ten challenge pairs
  (P01A–P10B) in the test set. The development passages and the other test
  passages are taken unchanged from the public CoEdIT dataset (see
  [docs/DATA.md](docs/DATA.md)).
- **Code development.** AI coding assistants helped write, test, and document
  the package, the command line, the web app, and the Colab notebook. The code
  is checked by the pytest suite and by ruff's lint and docstring rules.

The large language models compared in the experiment (Gemini, Qwen, Llama)
are the subject of the study, not development tools; how each was run is
described in [docs/models/](docs/models/).
