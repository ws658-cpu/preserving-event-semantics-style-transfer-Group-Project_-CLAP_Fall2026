# Llama 3.1 8B Instruct (llama3.1-8b-instruct-colab)

| | |
|---|---|
| Model | `meta-llama/Llama-3.1-8B-Instruct`, through Hugging Face Transformers in Google Colab |
| Collected by | Whitney Syriaque |
| Settings | Greedy decoding (`do_sample=False`), maximum 1024 new tokens per generation |
| Model that answered | `meta-llama/Llama-3.1-8B-Instruct` (recorded model identifier across all sessions) |
| Backend | `hf_transformers` |
| Software | Transformers 5.22.1, PyTorch 2.14.1+cu130 |
| Device | CUDA (`cuda:0`) |
| Prompt version | v2 (frozen; consistent recorded prompt hashes across all three phases) |
| Model revision | Exact revision not recorded |

## Runs (2026-11-26, UTC)

| Phase | Time | Rewrites | Prompts | Notes |
|---|---|---|---|---|
| pilot | 00:33-00:39 | 6/6 | 10 | 2 invalid strategy-C plans; both completed through fallback |
| dev | 00:57-03:25 | 120/120 | 200 | 34 invalid strategy-C plans; all completed through fallback |
| test | 03:42-14:52 | 360/360 | 600 | 106 invalid strategy-C plans; all completed through fallback |

- Collection times are based on the first and last recorded prompt attempts for each phase.
- All 486 expected rewrites were collected across the pilot, development and test phases.
- A total of 810 prompt attempts were recorded across 16 collection sessions: 1 pilot, 1 development and 14 test sessions.
- The recorded model identifier, decoding settings, software versions and generation limits were consistent across all sessions.
- No retries or interface errors were recorded.
- No generation reached the maximum limit of 1024 new tokens.
- The largest recorded generation contained 536 new tokens during the development phase.
- The largest recorded test generation contained 252 new tokens.

## Plan validation and fallback

| Phase | Strategy B accepted | Strategy C accepted | Strategy C fallbacks |
|---|---|---|---|
| pilot | 2/2 (100%) | 0/2 (0%) | 2/2 (100%) |
| dev | 40/40 (100%) | 6/40 (15%) | 34/40 (85%) |
| test | 120/120 (100%) | 14/120 (11.7%) | 106/120 (88.3%) |

- All strategy-B plans passed the applicable plan check.
- Strategy C frequently failed the structured plan check, triggering the configured fallback rewrite mechanism.
- All fallback rewrites were successfully collected.
- Plan acceptance indicates compliance with the applicable technical plan check, not necessarily semantic correctness.
- The original experimental outputs were retained without rerunning or selectively replacing failed plans.

## Diagnostics (test)

- All 360 Llama test rewrites were completed: 120 for each strategy.
- The official diagnostics evaluated 480 records, consisting of 360 Llama rewrites and 120 COPY control records.
- 18 of 360 Llama rewrites (5.0%) were unchanged copies of the source.
- All source names were preserved in 107 of 108 rewrites containing detected source names (99.1%).
- One automated name-preservation discrepancy was detected: `Europeans` was missing and `Europe` was added.
- All source numbers were preserved in the 96 rewrites containing detected source numbers.
- Additional numbers were detected in five rewrites.
- These automated name and number checks are surface-level diagnostics and do not independently establish event-semantic preservation.

### Exact copy rates

| Strategy | Overall | CoEdIT | Original challenge |
|---|---|---|---|
| A | 3.3% (4/120) | 1.25% (1/80) | 7.5% (3/40) |
| B | 7.5% (9/120) | 3.75% (3/80) | 15.0% (6/40) |
| C | 4.2% (5/120) | 2.5% (2/80) | 7.5% (3/40) |

### Plan lengths (words)

| Plan category | Count | Mean | Minimum | Maximum |
|---|---|---|---|---|
| B: accepted plans | 120 | 42.57 | 10 | 109 |
| C: accepted plans | 14 | 50.57 | 33 | 86 |
| C: invalid plans with fallback | 106 | 37.49 | 23 | 83 |

The overall mean recorded strategy-C plan length was 39.02 words, including both accepted and invalid plans.

## Limitations

- The exact Hugging Face model revision was not recorded, limiting strict reproducibility.
- Greedy decoding reduces sampling variability but does not guarantee identical outputs across different hardware, software versions or model revisions.
- Test collection occurred across 14 sessions. The recorded CUDA device identifier does not establish that the same physical GPU was used throughout collection.
- Strategy C had an 88.3% fallback rate during the test phase. Consequently, comparisons involving strategy C reflect the implemented strategy, including its fallback mechanism, rather than exclusively successful structured-plan-conditioned rewriting.
- Automated lexical similarity, exact-copy, name-preservation and number-preservation metrics do not independently measure event-semantic preservation or target-style quality.
- Human semantic ratings and plan reviews are evaluated separately from these automated diagnostics.
