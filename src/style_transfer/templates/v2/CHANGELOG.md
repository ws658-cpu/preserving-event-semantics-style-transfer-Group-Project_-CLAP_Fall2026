# Prompt changelog

## v1 (draft, 2026-11-22)
- Initial templates written from the submitted proposal (Deliverable 2) and the updated three-model plan.
- A, B-rewrite, and C-rewrite share the same style definition, preservation rule, and output rule. B and C add only the plan block.
- B and C plans both request "about 120 words or fewer" (approximate; the website enforces no token limit).
- Status: DRAFT. Revise only on development outputs. Record every revision here as a new version folder (v2, ...), then freeze before the test run.

## v2 (draft, 2026-11-22, after the C38 pilot)
- Reason: in the pilot, Gemini wrote both strategy-C plans with relation keys "source"/"target". The v1 prompt asked for "relations" but never named their keys, so two otherwise well-formed plans failed validation and fell back to direct rewriting. The fault was the prompt, not the model.
- Change (C_plan.txt only): state the relation keys ("from", "to", "type", "description") and show one relation in the JSON shape example.
- Unchanged: A, B, rewrite templates, shared rules, validator, retry rule.
- Status: ACTIVE draft from 2026-11-22 (config/experiment.json prompt_version = v2); pilot re-run under v2. The v1 pilot stays in runs/gemini_web/pilot__v1 as a record.
