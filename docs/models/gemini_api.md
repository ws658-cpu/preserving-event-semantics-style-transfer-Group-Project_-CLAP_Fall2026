# Gemini (gemini_api)

| | |
|---|---|
| Model | `gemini-4-hydrogen`, through the Gemini API (Interactions API, `google-genai` 3.6.1) |
| Collected by | Bailasan Zaina |
| Settings | thinking level low, output limit 2048 tokens for every stage, seed 5400, no tools, `store=False` |
| Model that answered | `gemini-4-hydrogen` for every request (recorded from each response) |
| Prompt version | v2 (frozen 2026-11-22 22:48 UTC, before the test run) |

## Runs (2026-11-22, UTC)

| Phase | Time | Rewrites | Prompts | Notes |
|---|---|---|---|---|
| pilot | 22:25 | 6/6 | 10 | |
| dev | 22:26–22:44 | 120/120 | 201 | one dropped connection ("connection reset by peer") recorded as an interface error; the retry succeeded |
| test | 22:48–23:18 | 360/360 | 600 | no failures, no plan fallbacks |

- Every strategy-C plan (40 dev, 120 test) passed the plan check; 2 test
  plans came inside a code fence, which the check allows.
- The largest request used 1,933 tokens in total (limit 2,048 for the output);
  no answer was cut off.

## Before the API

The C38 pilot was first run by hand on the Gemini website. Under prompt v1,
both strategy-C plans named the relation keys `source`/`target` and failed
the plan check, which led to prompt v2 (see `docs/PROMPTS.md`). Collection
then moved to the API, which records the exact model and settings. The
website records are not part of the results.

## Diagnostics (test)

- No name or number was lost or added in any rewrite.
- 109 of 360 rewrites (30%) are unchanged copies of the source. On CoEdIT
  passages: A 7.5%, B 16.2%, C 22.5%. On the challenge pairs, which are short
  and already neutral: A 57.5%, B 57.5%, C 65.0%.
- Plan length (words in the response): B about 19, C about 56.

## Limitations

Gemini 4 ignores temperature and similar sampling settings, thinking cannot
be switched off, the seed does not guarantee identical outputs, and the
provider can update the model behind the model code (collection times are
recorded).
