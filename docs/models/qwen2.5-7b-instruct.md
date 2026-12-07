# Qwen 2.5 7B Instruct (qwen2.5-7b-instruct)

| | |
|---|---|
| Model | `Qwen/Qwen2.5-7B-Instruct`, through Hugging Face Transformers in Google Colab |
| Collected by | Christabel Ekeocha |
| Settings | Greedy decoding (`do_sample=False`), maximum 1024 new tokens per generation, `dtype="auto"` (bfloat16), `device_map="auto"` |
| Model that answered | `Qwen/Qwen2.5-7B-Instruct` (recorded model identifier in every session) |
| Backend | `hf_transformers` |
| Software | Transformers 5.24.0 (5.23.0 in the two 2026-12-03 sessions, see below), PyTorch 2.14.1+cu130 |
| Device | CUDA (`cuda:0`); NVIDIA L4 (24 GB) for the 2026-12-05 sessions, as shown by `nvidia-smi` in the notebook |
| Prompt version | v2 (frozen; the same template fingerprints in all three run manifests) |
| Model revision | `a09a35458c702b33eeacc393d103063234e8bc28`, requested in every session (`revision_loaded` is empty, because Transformers 5.23/5.24 did not report the loaded commit) |
| Code | commit `6d3af2d`, run from a zip of the repository (the repository is private) |
| Notebook | `colab/run_qwen_colab.ipynb` |

## Runs (UTC)

| Phase | Time | Rewrites | Prompts | Notes |
|---|---|---|---|---|
| pilot | 2026-12-03 14:16–14:19; 2026-12-05 15:04–15:05 | 6/6 | 10 | started on 12-03, finished on 12-05 |
| dev | 2026-12-03 14:19; 2026-12-05 15:05–15:15 | 120/120 | 200 | 1 rewrite on 12-03, the other 119 on 12-05 |
| test | 2026-12-05 15:15–15:40 | 360/360 | 600 | one session; 10 invalid strategy-C plans, all completed through fallback |

- Collection times are the first and last recorded prompt attempts in each
  session.
- All 486 expected rewrites were collected (810 prompt attempts).
- Sessions:
  - pilot: 3 sessions (7 prompts on 12-03, 3 on 12-05, then a session that
    only reopened the finished run)
  - dev: 3 sessions (1 prompt on 12-03, 199 on 12-05, then a reopen)
  - test: 2 sessions (all 600 prompts in the first, then a reopen)
- The pilot and dev runs were stopped on 2026-12-03 and resumed on 2026-12-05.
  The 12-03 sessions used Transformers 5.23.0; the 12-05 sessions used 5.24.0.
  Model, revision, decoding, token limit, and PyTorch were the same in every
  session.
- The whole test phase ran in one session with the same software and GPU.
- No retries or interface errors were recorded.
- No generation reached the 1024-token limit. The largest was 273 new tokens
  (dev); the largest in the test phase was 271.
- The test phase took about 24 minutes for 600 prompts.

## Plan validation and fallback

| Phase | Strategy B accepted | Strategy C accepted | Strategy C fallbacks |
|---|---|---|---|
| pilot | 2/2 (100%) | 2/2 (100%) | 0/2 (0%) |
| dev | 40/40 (100%) | 40/40 (100%) | 0/40 (0%) |
| test | 120/120 (100%) | 110/120 (91.7%) | 10/120 (8.3%) |

- All 10 invalid test plans were valid JSON with one event whose `action` was
  `null`; the plan check rejects an event without an action ("event 1 has no
  action"). All 10 were completed through the fallback rewrite.
- Plan acceptance means the plan passed the technical check, not that it is
  semantically correct.
- The original outputs were kept; nothing was rerun or replaced.

## Diagnostics (test)

- All 360 test rewrites were completed: 120 for each strategy.
- The diagnostics evaluated 480 records: 360 Qwen rewrites and 120 COPY
  control records.
- 70 of 360 rewrites (19.4%) were unchanged copies of the source.
- All source names were kept in 106 of the 108 rewrites with detected source
  names (98.1%). Both discrepancies are the same: `Europeans` missing and
  `Europe` added (one A rewrite, one B rewrite, both plain style).
- All source numbers were kept in the 96 rewrites with detected source
  numbers. An added number (`1`) was detected in two rewrites (one A, one B).
- These name and number checks are surface-level warning lights; they do not
  establish that the event meaning was preserved.

### Exact copy rates

| Strategy | Overall | CoEdIT | Original challenge |
|---|---|---|---|
| A | 15.0% (18/120) | 5.0% (4/80) | 35.0% (14/40) |
| B | 20.8% (25/120) | 10.0% (8/80) | 42.5% (17/40) |
| C | 22.5% (27/120) | 12.5% (10/80) | 42.5% (17/40) |

### Plan lengths (words)

| Plan category | Count | Mean | Minimum | Maximum |
|---|---|---|---|---|
| B: accepted plans | 120 | 14.23 | 4 | 33 |
| C: accepted plans | 110 | 45.51 | 36 | 96 |
| C: invalid plans with fallback | 10 | 43.20 | 41 | 46 |

The mean strategy-C plan length was 45.32 words, including the accepted and
the invalid plans. Lengths are the `plan_word_count` column of the diagnostics
table.

## Limitations

- `revision_loaded` was not recorded, so the run shows which revision was
  requested, not a confirmation of the loaded commit. The revision was pinned
  in every session.
- Pilot and dev were collected in two sittings with different Transformers
  versions (5.23.0, then 5.24.0). The GPU used on 2026-12-03 is not recorded
  (the session record names only `cuda:0`). 8 of 210 pilot and dev prompts
  were answered on 2026-12-03; the test phase is unaffected.
- Greedy decoding reduces sampling variability but does not guarantee
  identical outputs across hardware, software versions, or model revisions.
- Automated similarity, copy, name, and number checks do not measure
  event-meaning preservation or target-style quality. Human ratings and the
  plan review are evaluated separately.
