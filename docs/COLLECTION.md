# Collecting model outputs

Every model is run through the same collection engine
(`src/style_transfer/collection.py`). It decides which prompt to send next,
saves every response the moment it arrives, applies the retry and fallback
rules, and builds the output tables.

## Vocabulary

| Term | Meaning | Example ID |
|---|---|---|
| Run | One model, one phase, one prompt version; one folder | `runs/gemini_api/test__v2/` |
| Task | One requested rewrite: (passage, style, strategy) | `gemini_api-test-P07B-professional-C` |
| Stage | One model call inside a task | `plan`, `rewrite`, `fallback_rewrite` |
| Attempt | One prompt sent and the response received | random 12-character ID, e.g. `d9a9a56339cc` |
| Prompt ID | Task + stage + attempt number | `gemini_api-test-P07B-professional-C\|plan\|a1` |
| Session | One sitting, with the model settings used | random 12-character ID |

## Phases

| Phase | Passages | Tasks (rewrites) | Prompts without retries |
|---|---|---|---|
| pilot | C38 | 6 | 10 |
| dev | 20 development passages | 120 | 200 |
| test | 60 test passages | 360 | 600 |

Each passage gets both styles and all three strategies. A needs one prompt;
B and C need two. The test phase only starts when the prompt version is frozen
and unchanged.

Tasks are shuffled with the experiment seed (5400), the model name, and the
phase, so the order is the same every time but strategies and styles are mixed
over the run.

## Rules

- **Retry rule.** A stage is sent again only after a collection failure:
  `empty` (no text), `refusal`, `truncated` (cut off at the length limit), or
  `interface_error` (for example a dropped connection). At most 2 attempts per
  stage; after 2 failures the task is recorded as failed. The content of an
  answer is never a reason to retry.
- **Fallback rule.** A strategy-C plan that fails the plan check (see
  [PROMPTS.md](PROMPTS.md)) is saved with status `invalid_plan` and is not
  retried. The task continues with a `fallback_rewrite`, which uses the
  strategy-A prompt, and the row is marked `fallback_used`.
- **Order.** A task that is in progress (a plan waiting for its rewrite, or a
  retry) is finished before a new task starts.
- **Nothing is lost or doubled.** Every attempt is appended to
  `attempts.jsonl` and forced onto the disk before the next prompt is sent.
  The state of each task is rebuilt from this file, so a run that stops for
  any reason continues exactly where it ended, and a response can only be
  saved for the prompt that is currently pending.
- **Pausing.** A model connection can stop the run without saving anything
  (for example when a daily quota is used up); the run resumes later.

## Files in a run folder

| File | Contents |
|---|---|
| `attempts.jsonl` | The record: one line per attempt with the exact prompt, the raw response, its status, the cleaned rewrite or plan check, fingerprints of prompt and response, time, session, and model details. Lines are never edited. |
| `sessions.jsonl` | One line per sitting: model name, connection, and settings (decoding, limits, library versions). |
| `run_manifest.json` | Fingerprint of the task list and of the prompt files. A run folder refuses to continue with a different task list or changed prompts. |
| `outputs.csv` | One row per task, rebuilt from the attempts after every response (columns below). |
| `attempts.csv` | The attempts as a table, for reading in a spreadsheet. |

## Columns of outputs.csv

| Column | Meaning |
|---|---|
| `output_id` | Task ID plus the ID of the attempt whose rewrite is used |
| `task_id`, `model_key`, `phase` | Which task, model, and phase |
| `sentence_id`, `split`, `source_family`, `source_type`, `original_text` | The passage |
| `target_style`, `strategy` | What was requested |
| `collection_status` | `complete`, `failed`, `in_progress`, or `not_collected` |
| `failure_reason` | For a failed task: which stage failed and how |
| `model_label_visible` | The model name recorded for the session |
| `prompt_version` | For example `v2` |
| `planning_prompt`, `plan_raw_response`, `plan_text_used` | The plan prompt, the model's plan, and the plan inserted into the rewrite prompt (B and C) |
| `plan_status` | `ok` or `invalid_plan` |
| `plan_json_syntax_valid`, `plan_json_structure_valid`, `plan_json_location`, `plan_validation_errors`, `plan_validation_warnings`, `plan_n_events` | The plan check (C only) |
| `plan_word_count` | Length of the plan response in words |
| `fallback_used` | Whether the C plan was unusable and the rewrite used the strategy-A prompt |
| `rewriting_prompt`, `raw_response` | The rewrite prompt and the model's full answer |
| `extracted_rewrite` | The rewrite after removing formatting (this is what is evaluated) |
| `extraction_steps`, `extraction_flags` | What cleanup was applied, and anything a person should check |
| `plan_collected_at_utc`, `collected_at_utc` | When the plan and the rewrite were received |
| `rewrite_attempt_no`, `n_attempts_total`, `n_failed_attempts` | Attempt counts |
| `session_ids`, `backend`, `notes` | Sessions, connection used, and notes (for example error messages) |

## Cleaning a rewrite

The prompt asks for the rewrite only, but models sometimes add wrappers. The
cleanup removes only these: a code fence, a one-line introduction ending in a
colon ("Here is the rewritten passage:"), a label ("Rewrite:"), bold or
underline markers, enclosing quotation marks, and line breaks. The words of
the rewrite are never changed. Every step applied is listed in
`extraction_steps`, and answers that may contain an explanation or
alternatives are flagged in `extraction_flags`. The raw response is always kept.

## Checking a run

```bash
style-transfer status --model-key gemini_api --phase test
```

This reports how many tasks are complete, failed, in progress, or not started,
and rebuilds `outputs.csv` and `attempts.csv` from `attempts.jsonl`.
