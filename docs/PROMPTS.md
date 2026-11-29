# Prompts and strategies

All three models receive exactly the same prompts. The templates are in
`src/style_transfer/templates/<version>/`; the active version is **v2**, frozen
on 2026-11-22 before any test-set request.

## The three strategies

| Strategy | Model calls | What the model is given |
|---|---|---|
| A, direct | 1 | Rewrite prompt: passage + target style |
| B, fact list | 2 | 1. Plan prompt: passage → facts in ordinary prose. 2. Rewrite prompt: passage + style + the model's fact list |
| C, event record | 2 | 1. Plan prompt: passage → JSON event record. 2. Rewrite prompt: passage + style + the model's record |

Design choices that keep the comparison fair:

- **Same rewrite instructions.** A, B, and C rewrite prompts share the style
  definition, the preservation rule, and the output rule (`shared.json`). B
  and C add only the plan, with one sentence saying that the passage wins if
  the plan and the passage differ.
- **Same plan budget.** Both plan prompts ask for about 120 words or fewer
  (`plan_length_instruction_words` in `config/experiment.json`).
- **Plans ignore the target style.** Plan prompts contain only the passage, so
  a plan describes meaning, not style.
- **Plans are used unchanged.** The model's own plan is inserted into the
  rewrite prompt as it is; nobody corrects it.
- **No gold.** Prompts contain only the passage, the style, and the model's
  own plan.

## Template files

| File | Used for |
|---|---|
| `A_rewrite.txt` | Strategy A, and the fallback for strategy C |
| `B_plan.txt`, `B_rewrite.txt` | Strategy B |
| `C_plan.txt`, `C_rewrite.txt` | Strategy C |
| `shared.json` | Style names and definitions, preservation rule, output rule |
| `CHANGELOG.md` | What changed in each version and why |
| `FROZEN.json` | The freeze record (v2 only) |

The two styles:

- **Plain English** uses familiar everyday words, direct phrasing, and as
  little jargon as possible.
- **Professional English** uses complete sentences, standard workplace
  vocabulary, a neutral tone, and no slang.

To see any prompt exactly as a model receives it:

```bash
style-transfer show-prompt --strategy C --stage plan --text "Omar mustn't send Nina the report before Friday."
style-transfer show-prompt --strategy A --style professional --text "Omar mustn't send Nina the report before Friday."
```

## Versions

- **v1** (draft): the first templates, written from the proposal.
- **v2**: after the one-sentence pilot (C38), both strategy-C plans failed the
  plan check because the model named the relation keys `source`/`target`; v1
  asked for relations without naming their keys. v2 changes only
  `C_plan.txt`: it names the keys (`from`, `to`, `type`, `description`) and
  shows one relation in the example. Everything else is identical to v1.

## Freezing

`FROZEN.json` stores the SHA-256 fingerprint of every template,
`shared.json`, and `config/experiment.json`. Collecting test-set outputs
requires a frozen version whose files still match these fingerprints, so the
prompts cannot change during the experiment. A frozen version is never edited;
a change means a new version.

```bash
style-transfer verify-prompts                  # check v2 is frozen and unchanged
style-transfer freeze-prompts --prompt-version v3 --note "..."   # for a future version
```

The v2 record also lists the fingerprints of the Gemini collection documents
and model settings as they were at freeze time. They are part of the Gemini
collection record; only the files that determine the prompts are re-checked.

## Checking strategy-C plans

A plan response is usable when it holds one JSON object with:

- a non-empty `events` list, where every event has all 13 requested fields
  (`id`, `action`, `actor`, `affected_entity`, `recipient`, `negation`,
  `modality`, `time`, `quantity`, `location`, `condition`, `factuality`,
  `notes`), a non-empty `action`, and only text, numbers, or null as values;
- a `relations` list (possibly empty) whose items have `from`, `to`, and `type`.

The JSON may be the whole response, inside a markdown code fence, or a single
object with text around it; the JSON itself is never edited. Problems such as
an unexpected `factuality` value, extra fields, or a list value are recorded as
warnings and do not make the plan unusable.

An unusable plan is **not retried**: the rewrite falls back to the strategy-A
prompt and the plan failure is counted. Passing the check means the plan is
well-formed, not that it is correct; correctness is judged by people.

```bash
style-transfer check-plan --file plan_response.txt
```
