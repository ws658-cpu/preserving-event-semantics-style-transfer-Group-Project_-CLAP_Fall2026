# Analysis

```bash
style-transfer download-data && style-transfer prepare-data
style-transfer download-runs
style-transfer download-ratings
style-transfer analyze --phase test
```

`analyze` uses every model whose filled rating sheet is present (or those
named with `--models`) and writes to `results/analysis/`:

| File | Contents |
|---|---|
| `RESULTS.md` | Readable report: every table below plus the figures |
| `rated_outputs.csv` | One row per rated output: model, strategy, style, passage, the six error indicators, semantic pass, joint success, style and fluency |
| `by_model_strategy.csv` | Main results per model and strategy |
| `by_model_strategy_style.csv` | The same, split by target style |
| `by_source_type.csv` | The same, split by kind of passage (CoEdIT or challenge pair) |
| `strategy_contrasts.csv` | Paired differences C − A, C − B, B − A within each model |
| `model_contrasts.csv` | Paired differences between models within each strategy (two or more models) |
| `error_counts.csv` | Number of rewrites with each error type |
| `plan_failures.csv` | Unusable strategy-C plans (fallbacks), from the collection records |
| `plan_review.csv` | Where failed B and C rewrites went wrong (from the plan reviews) |
| `pass_and_joint_success.png`, `error_types.png`, `strategy_differences.png` | Figures |

## Definitions

- **Semantic pass:** the rater found none of the six meaning errors
  (participant/action, negation, modality, time/quantity, omission,
  addition).
- **Joint success:** semantic pass, style score 3, and fluency score 3.
- **Collection failures** (outputs a model never delivered after two tries)
  count as failures for both measures, so a strategy cannot gain by losing
  outputs; they are marked `collected = False` in `rated_outputs.csv`.

## Uncertainty

Every rate has a 95% interval from a **cluster bootstrap**: the analysis
redraws the source families (a CoEdIT passage, or both sentences of a
challenge pair) with replacement 10,000 times (seed 5400) and recomputes the
rate each time; the interval spans the middle 95% of those values. Redrawing
whole families keeps related rewrites together, so the interval is not
narrower than the data justify.

**Strategy differences are paired:** each passage and style is compared with
itself under two strategies, and the difference is bootstrapped the same
way. `first_better` and `second_better` count the pairs where only one of the
two strategies succeeded. With 60 test passages, only moderate-to-large
differences can be detected; smaller ones are exploratory.

**Raters:** one rater per model rated that model's outputs, so no agreement
between raters is reported.
