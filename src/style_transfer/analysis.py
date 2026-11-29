"""Results from the human ratings: pass rates, strategy comparisons, and figures.

Definitions (from the proposal):

- **Semantic pass:** the rewrite keeps every required fact and adds nothing
  (all six error types absent).
- **Joint success:** semantic pass, style score 3, and fluency score 3.

Each output is one rated rewrite. Outputs that failed collection count as
failures (not passed, no joint success), so a strategy cannot gain by losing
outputs; they are flagged in the ``collected`` column.

Uncertainty: 95% intervals come from a cluster bootstrap that resamples whole
source families (a CoEdIT passage, or both sentences of a challenge pair), so
related rewrites always stay together. Strategy comparisons are paired: the
same passage and style under two strategies.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Source
from .rating import ERROR_FIELDS, read_table

logger = logging.getLogger(__name__)

ERROR_LABELS = {
    "participant_action_error": "Participant/action",
    "negation_error": "Negation",
    "modality_error": "Modality",
    "time_quantity_error": "Time/quantity",
    "omitted_information": "Omission",
    "unsupported_addition": "Addition",
}
METRIC_LABELS = {"semantic_pass": "Semantic pass", "joint_success": "Joint success"}
STRATEGY_LABELS = {"A": "A: direct", "B": "B: fact list", "C": "C: event record"}
STRATEGY_COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}
CONTRASTS = (("C", "A"), ("C", "B"), ("B", "A"))


def rating_files(ratings_dir: Path, model_key: str, phase: str) -> dict[str, Path]:
    """Name the rating files of one model and phase.

    Args:
        ratings_dir: The ratings folder (``results/ratings``).
        model_key: The model.
        phase: The phase.

    Returns:
        Paths of the filled rating sheet, the private mapping, and the filled plan review.
    """
    folder = ratings_dir / model_key / phase
    return {
        "sheet": folder / f"rating_sheet_{model_key}_{phase}_filled.xlsx",
        "mapping": folder / "PRIVATE_blind_mapping.csv",
        "plan_review": folder / f"plan_review_{model_key}_{phase}_filled.xlsx",
    }


def rated_models(ratings_dir: Path, phase: str) -> list[str]:
    """Find the models whose filled rating sheet is present.

    Args:
        ratings_dir: The ratings folder.
        phase: The phase.

    Returns:
        Model keys, sorted.
    """
    return sorted(
        p.parent.parent.name for p in ratings_dir.glob(f"*/{phase}/rating_sheet_*_{phase}_filled.xlsx")
    )


def load_results(ratings_dir: Path, model_keys: list[str], phase: str, sources: list[Source]) -> pd.DataFrame:
    """Join each model's filled ratings with the private mapping.

    Args:
        ratings_dir: The ratings folder.
        model_keys: The models to include.
        phase: The phase.
        sources: The source passages (for passage type and contrast type).

    Returns:
        One row per output with its model, strategy, style, passage details,
        the six error indicators (0/1), semantic pass and joint success (0/1),
        style and fluency scores, and whether it was collected.

    Raises:
        FileNotFoundError: If a model's filled sheet or mapping is missing.
    """
    by_id = {s.source_id: s for s in sources}
    frames = []
    for model_key in model_keys:
        files = rating_files(ratings_dir, model_key, phase)
        for name in ("sheet", "mapping"):
            if not files[name].exists():
                raise FileNotFoundError(f"{files[name]} not found; run `style-transfer download-ratings`")
        sheet = pd.DataFrame(read_table(files["sheet"]))
        mapping = pd.DataFrame(read_table(files["mapping"]))
        rated = mapping[mapping["blind_id"] != ""].merge(
            sheet.drop(columns=["sentence_id"]), on="blind_id", how="left", validate="one_to_one"
        )
        rated["collected"] = True
        failed = mapping[mapping["blind_id"] == ""].copy()
        failed["collected"] = False
        frames.append(pd.concat([rated, failed], ignore_index=True))
    df = pd.concat(frames, ignore_index=True)
    for field in ERROR_FIELDS:
        df[field] = pd.to_numeric(df[field], errors="coerce").fillna(0).astype(int)
    df["semantic_pass"] = (df["semantic_pass"] == "pass").astype(int)
    df["style_score"] = pd.to_numeric(df["style_score"], errors="coerce")
    df["fluency_score"] = pd.to_numeric(df["fluency_score"], errors="coerce")
    df["joint_success"] = (
        (df["semantic_pass"] == 1) & (df["style_score"] == 3) & (df["fluency_score"] == 3)
    ).astype(int)
    df["source_type"] = df["sentence_id"].map(lambda s: by_id[s].source_type)
    df["contrast_type"] = df["sentence_id"].map(lambda s: by_id[s].contrast_type or "")
    logger.info("loaded %d rated outputs for %s", len(df), ", ".join(model_keys))
    return df


def bootstrap_rate(
    df: pd.DataFrame, metric: str, n_boot: int = 10000, seed: int = 5400
) -> tuple[float, float, float]:
    """A rate with a 95% family-cluster bootstrap interval.

    Args:
        df: Outputs, with ``source_family`` and the metric (0/1).
        metric: The column.
        n_boot: Number of bootstrap samples.
        seed: Random seed.

    Returns:
        The rate, and the lower and upper interval bounds.
    """
    if df.empty:
        return np.nan, np.nan, np.nan
    groups = df.groupby("source_family")[metric]
    sums, counts = groups.sum().to_numpy(dtype=float), groups.count().to_numpy(dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(counts), size=(n_boot, len(counts)))
    boots = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(boots, [2.5, 97.5])
    return float(sums.sum() / counts.sum()), float(low), float(high)


def bootstrap_difference(
    df: pd.DataFrame, metric: str, column: str, first: str, second: str, n_boot: int = 10000, seed: int = 5400
) -> dict:
    """Paired difference of a rate between two arms, with a 95% family-cluster interval.

    Outputs are paired on passage and style; only pairs observed under both
    arms are used.

    Args:
        df: Outputs.
        metric: The 0/1 column compared.
        column: The column that holds the arms (``strategy`` or ``model_key``).
        first: The first arm.
        second: The arm subtracted.
        n_boot: Number of bootstrap samples.
        seed: Random seed.

    Returns:
        The estimate (first minus second), its interval, the number of pairs
        and families, and how many pairs favour each arm.
    """
    wide = df.pivot_table(
        index=["source_family", "sentence_id", "target_style"], columns=column, values=metric, aggfunc="mean"
    )
    empty = {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_pairs": 0, "n_families": 0}
    if first not in wide or second not in wide:
        return {**empty, "first_better": 0, "second_better": 0}
    wide = wide[[first, second]].dropna()
    if wide.empty:
        return {**empty, "first_better": 0, "second_better": 0}
    diffs = (wide[first] - wide[second]).groupby(level="source_family")
    sums, counts = diffs.sum().to_numpy(dtype=float), diffs.count().to_numpy(dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(counts), size=(n_boot, len(counts)))
    boots = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(boots, [2.5, 97.5])
    return {
        "estimate": round(float(sums.sum() / counts.sum()), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "n_pairs": int(counts.sum()),
        "n_families": len(counts),
        "first_better": int((wide[first] > wide[second]).sum()),
        "second_better": int((wide[first] < wide[second]).sum()),
    }


def summarize(results: pd.DataFrame, by: list[str], n_boot: int = 10000) -> pd.DataFrame:
    """Rates and scores by group.

    Args:
        results: Outputs from ``load_results``.
        by: Grouping columns, for example ``["model_key", "strategy"]``.
        n_boot: Number of bootstrap samples for the intervals.

    Returns:
        Per group: the number of outputs; semantic pass and joint success
        rates with 95% intervals; the rate of each error type; the mean
        style and fluency scores and the share scored 3.
    """
    rows = []
    for keys, group in results.groupby(by):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(by, keys, strict=True))
        row["n"] = len(group)
        for metric in ("semantic_pass", "joint_success"):
            rate, low, high = bootstrap_rate(group, metric, n_boot)
            row.update({f"{metric}_rate": rate, f"{metric}_ci_low": low, f"{metric}_ci_high": high})
        for field in ERROR_FIELDS:
            row[f"{field}_rate"] = group[field].mean()
        row["style_mean"] = group["style_score"].mean()
        row["style_3_share"] = (group["style_score"] == 3).mean()
        row["fluency_mean"] = group["fluency_score"].mean()
        row["fluency_3_share"] = (group["fluency_score"] == 3).mean()
        rows.append(row)
    return pd.DataFrame(rows).round(3)


def strategy_contrasts(results: pd.DataFrame, n_boot: int = 10000) -> pd.DataFrame:
    """Compare strategies within each model: C − A, C − B, and B − A.

    Args:
        results: Outputs from ``load_results``.
        n_boot: Number of bootstrap samples.

    Returns:
        One row per model, metric, contrast, and style (``both`` plus each style).
    """
    rows = []
    for model_key, model_df in results.groupby("model_key"):
        for metric in ("semantic_pass", "joint_success"):
            for first, second in CONTRASTS:
                for style in ["both", *sorted(model_df["target_style"].unique())]:
                    subset = model_df if style == "both" else model_df[model_df["target_style"] == style]
                    rows.append(
                        {
                            "model_key": model_key,
                            "metric": metric,
                            "contrast": f"{first} - {second}",
                            "target_style": style,
                            **bootstrap_difference(subset, metric, "strategy", first, second, n_boot),
                        }
                    )
    return pd.DataFrame(rows)


def model_contrasts(results: pd.DataFrame, n_boot: int = 10000) -> pd.DataFrame:
    """Compare every pair of models within each strategy.

    Args:
        results: Outputs from ``load_results``.
        n_boot: Number of bootstrap samples.

    Returns:
        One row per strategy, metric, and model pair; empty with fewer than two models.
    """
    models = sorted(results["model_key"].unique())
    rows = []
    for strategy, strategy_df in results.groupby("strategy"):
        for metric in ("semantic_pass", "joint_success"):
            for i, first in enumerate(models):
                for second in models[i + 1 :]:
                    rows.append(
                        {
                            "strategy": strategy,
                            "metric": metric,
                            "contrast": f"{first} - {second}",
                            **bootstrap_difference(strategy_df, metric, "model_key", first, second, n_boot),
                        }
                    )
    return pd.DataFrame(rows)


def error_counts(results: pd.DataFrame) -> pd.DataFrame:
    """Count each error type by model, strategy, and style.

    Args:
        results: Outputs from ``load_results``.

    Returns:
        One row per model, strategy, and style with the number of outputs and
        the count of each error type.
    """
    keys = ["model_key", "strategy", "target_style"]
    counts = results.groupby(keys)[ERROR_FIELDS].sum()
    counts.insert(0, "n", results.groupby(keys).size())
    return counts.reset_index()


def plan_failures(outputs_csvs: list[Path]) -> pd.DataFrame:
    """Strategy-C plan failures and fallbacks, from the collection records.

    Args:
        outputs_csvs: The runs' ``outputs.csv`` files.

    Returns:
        Per model and style: C tasks with a plan, unusable plans, and the fallback rate.
    """
    df = pd.concat([pd.DataFrame(read_table(p)) for p in outputs_csvs], ignore_index=True)
    df = df[(df["strategy"] == "C") & df["plan_status"].isin(["ok", "invalid_plan"])].copy()
    df["fallback"] = df["fallback_used"].str.lower().eq("true").astype(int)
    table = df.groupby(["model_key", "target_style"]).agg(
        c_tasks=("task_id", "count"), unusable_plans=("fallback", "sum")
    )
    table["fallback_rate"] = (table["unusable_plans"] / table["c_tasks"]).round(3)
    return table.reset_index()


def plan_review_summary(ratings_dir: Path, model_keys: list[str], phase: str) -> pd.DataFrame:
    """Where the failed B and C rewrites went wrong, from the filled plan reviews.

    Args:
        ratings_dir: The ratings folder.
        model_keys: The models.
        phase: The phase.

    Returns:
        Per model and strategy: failed rewrites reviewed, wrong plans, rewrites
        that ignored a correct plan, both, and unclear. Models without a filled
        plan review are skipped.
    """
    rows = []
    for model_key in model_keys:
        path = rating_files(ratings_dir, model_key, phase)["plan_review"]
        if not path.exists():
            logger.warning("no filled plan review for %s", model_key)
            continue
        review = pd.DataFrame(read_table(path))
        for strategy in ("B", "C"):
            part = review[review["strategy"] == strategy] if not review.empty else review
            sources = part["error_source"].value_counts() if not part.empty else pd.Series(dtype=int)
            rows.append(
                {
                    "model_key": model_key,
                    "strategy": strategy,
                    "failed_rewrites_reviewed": len(part),
                    "plan_wrong": int(sources.get("plan", 0)),
                    "rewrite_ignored_correct_plan": int(sources.get("rewrite ignored plan", 0)),
                    "both": int(sources.get("both", 0)),
                    "unclear": int(sources.get("unclear", 0)),
                }
            )
    return pd.DataFrame(rows)


def _style_axes(ax) -> None:
    """Apply the shared figure style: recessive grid and axes.

    Args:
        ax: A matplotlib axes.
    """
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#a3a29b")
    ax.tick_params(colors="#52514e", labelsize=9)


def plot_rates(summary: pd.DataFrame, out_path: Path) -> Path:
    """Bar chart of semantic pass and joint success by strategy, per model, with 95% intervals.

    Args:
        summary: ``summarize`` by model and strategy.
        out_path: The PNG file to write.

    Returns:
        The path written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted(summary["model_key"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(4.2 + 2.2 * len(models), 4.2), sharey=True)
    width = 0.26
    for ax, metric in zip(axes, ("semantic_pass", "joint_success"), strict=True):
        for j, strategy in enumerate("ABC"):
            part = summary[summary["strategy"] == strategy].set_index("model_key").reindex(models)
            x = np.arange(len(models)) + (j - 1) * (width + 0.02)
            rate = part[f"{metric}_rate"].to_numpy()
            errors = [rate - part[f"{metric}_ci_low"].to_numpy(), part[f"{metric}_ci_high"].to_numpy() - rate]
            ax.bar(
                x,
                rate,
                width,
                color=STRATEGY_COLORS[strategy],
                label=STRATEGY_LABELS[strategy],
                edgecolor="white",
            )
            ax.errorbar(x, rate, yerr=errors, fmt="none", ecolor="#52514e", elinewidth=1, capsize=3)
            for xi, value in zip(x, rate, strict=True):
                if not np.isnan(value):
                    ax.text(xi, 0.03, f"{value:.1%}", ha="center", va="bottom", fontsize=8, color="#0b0b0b")
        ax.set_xticks(np.arange(len(models)), models)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(METRIC_LABELS[metric], fontsize=11, color="#0b0b0b", loc="left")
        _style_axes(ax)
    axes[0].set_ylabel("Share of rewrites (95% interval)", color="#52514e")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
    return out_path


def plot_errors(counts: pd.DataFrame, out_path: Path) -> Path:
    """Bar chart of how many rewrites had each error type, by strategy, per model.

    Args:
        counts: ``error_counts`` output.
        out_path: The PNG file to write.

    Returns:
        The path written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    totals = counts.groupby(["model_key", "strategy"])[ERROR_FIELDS].sum()
    models = sorted(counts["model_key"].unique())
    fig, axes = plt.subplots(len(models), 1, figsize=(8, 3.2 * len(models)), squeeze=False)
    width = 0.26
    for ax, model_key in zip(axes[:, 0], models, strict=True):
        for j, strategy in enumerate("ABC"):
            values = (
                totals.loc[(model_key, strategy)]
                if (model_key, strategy) in totals.index
                else pd.Series(0, ERROR_FIELDS)
            )
            x = np.arange(len(ERROR_FIELDS)) + (j - 1) * (width + 0.02)
            ax.bar(
                x,
                values.to_numpy(),
                width,
                color=STRATEGY_COLORS[strategy],
                label=STRATEGY_LABELS[strategy],
                edgecolor="white",
            )
            for xi, value in zip(x, values.to_numpy(), strict=True):
                if value:
                    ax.text(xi, value, str(int(value)), ha="center", va="bottom", fontsize=8, color="#0b0b0b")
        ax.set_xticks(np.arange(len(ERROR_FIELDS)), [ERROR_LABELS[f] for f in ERROR_FIELDS])
        ax.set_ylabel("Rewrites with this error", color="#52514e")
        ax.set_title(f"Meaning errors by type: {model_key}", fontsize=11, color="#0b0b0b", loc="left")
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        _style_axes(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
    return out_path


def plot_contrasts(contrasts: pd.DataFrame, out_path: Path) -> Path:
    """Dot-and-interval chart of the paired strategy differences (both styles).

    Args:
        contrasts: ``strategy_contrasts`` output.
        out_path: The PNG file to write.

    Returns:
        The path written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = contrasts[contrasts["target_style"] == "both"]
    models = sorted(data["model_key"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(9, 1.2 + 0.9 * len(models) * len(CONTRASTS) / 2), sharey=True)
    labels = [f"{m}: {a} − {b}" for m in models for a, b in CONTRASTS]
    for ax, metric in zip(axes, ("semantic_pass", "joint_success"), strict=True):
        part = data[data["metric"] == metric].set_index(["model_key", "contrast"])
        y = np.arange(len(labels))[::-1]
        for yi, (model_key, (a, b)) in zip(y, [(m, c) for m in models for c in CONTRASTS], strict=True):
            row = part.loc[(model_key, f"{a} - {b}")]
            ax.plot([row["ci_low"], row["ci_high"]], [yi, yi], color="#52514e", linewidth=2)
            ax.plot(row["estimate"], yi, "o", color=STRATEGY_COLORS[a], markersize=8, markeredgecolor="white")
            ax.annotate(
                f"{row['estimate']:+.1%}",
                (row["estimate"], yi),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="#0b0b0b",
            )
        ax.axvline(0, color="#a3a29b", linewidth=1)
        ax.set_ylim(-0.6, len(labels) - 0.2)
        ax.set_yticks(y, labels)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(f"{METRIC_LABELS[metric]}: difference", fontsize=11, color="#0b0b0b", loc="left")
        ax.set_xlabel("Percentage points (95% interval)", color="#52514e")
        _style_axes(ax)
        ax.grid(axis="x", color="#e4e3df", linewidth=0.8)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
    return out_path


def markdown_table(df: pd.DataFrame, percent: tuple[str, ...] = ()) -> str:
    """Format a table as Markdown.

    Args:
        df: The table.
        percent: Columns to show as percentages.

    Returns:
        The Markdown text.
    """

    def cell(column: str, value: object) -> str:
        """Format one cell: blank for missing, percentages where asked, three significant digits."""
        if isinstance(value, float) and np.isnan(value):
            return ""
        if column in percent and isinstance(value, (int, float)):
            return f"{value:.1%}"
        if isinstance(value, float):
            return f"{value:.3g}"
        return str(value)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(cell(c, row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def with_interval(summary: pd.DataFrame, metric: str) -> pd.Series:
    """Write a rate and its interval as text, for example ``95.0% [91.7%, 97.5%]``.

    Args:
        summary: A ``summarize`` table.
        metric: ``semantic_pass`` or ``joint_success``.

    Returns:
        One text value per row.
    """
    return summary.apply(
        lambda r: f"{r[f'{metric}_rate']:.1%} [{r[f'{metric}_ci_low']:.1%}, {r[f'{metric}_ci_high']:.1%}]",
        axis=1,
    )


def write_report(tables: dict[str, pd.DataFrame], figures: list[Path], out_path: Path, phase: str) -> Path:
    """Write a readable Markdown report of the main results.

    Args:
        tables: The result tables by name.
        figures: The figure files.
        out_path: The report file.
        phase: The phase analysed.

    Returns:
        The path written.
    """
    main = tables["by_model_strategy"].copy()
    main_view = main[["model_key", "strategy", "n"]].copy()
    main_view["semantic pass [95% CI]"] = with_interval(main, "semantic_pass")
    main_view["joint success [95% CI]"] = with_interval(main, "joint_success")
    main_view["style mean"] = main["style_mean"]
    main_view["fluency mean"] = main["fluency_mean"]

    styled = tables["by_model_strategy_style"].copy()
    styled_view = styled[["model_key", "strategy", "target_style", "n"]].copy()
    styled_view["semantic pass [95% CI]"] = with_interval(styled, "semantic_pass")
    styled_view["joint success [95% CI]"] = with_interval(styled, "joint_success")

    contrasts = tables["strategy_contrasts"]
    both = contrasts[contrasts["target_style"] == "both"].copy()
    both["difference [95% CI]"] = both.apply(
        lambda r: f"{r['estimate']:+.1%} [{r['ci_low']:+.1%}, {r['ci_high']:+.1%}]", axis=1
    )
    contrast_view = both[
        ["model_key", "metric", "contrast", "difference [95% CI]", "n_pairs", "first_better", "second_better"]
    ]

    errors = tables["error_counts"].groupby(["model_key", "strategy"])[ERROR_FIELDS].sum().reset_index()
    errors.columns = ["model_key", "strategy", *[ERROR_LABELS[f] for f in ERROR_FIELDS]]

    sections = [
        f"# Results ({phase} set)",
        "",
        "Semantic pass: every required fact kept, nothing added. Joint success: semantic pass, style 3, "
        "and fluency 3. Intervals: 95% cluster bootstrap over source families. One rater per model.",
        "",
        "## Semantic pass and joint success by strategy",
        "",
        markdown_table(main_view),
        "",
        "## By target style",
        "",
        markdown_table(styled_view),
        "",
        "## Strategy differences (paired by passage and style)",
        "",
        "`first_better` / `second_better`: pairs where only the first / second strategy succeeded.",
        "",
        markdown_table(contrast_view),
        "",
        "## Meaning errors (number of rewrites)",
        "",
        markdown_table(errors),
        "",
        "## By kind of passage",
        "",
        markdown_table(
            tables["by_source_type"][
                ["model_key", "strategy", "source_type", "n", "semantic_pass_rate", "joint_success_rate"]
            ],
            percent=("semantic_pass_rate", "joint_success_rate"),
        ),
        "",
        "## Strategy-C plan failures (collection records)",
        "",
        markdown_table(tables["plan_failures"], percent=("fallback_rate",)),
        "",
    ]
    if not tables["plan_review"].empty:
        sections += [
            "## Plan review: where failed B and C rewrites went wrong",
            "",
            markdown_table(tables["plan_review"]),
            "",
        ]
    if not tables["model_contrasts"].empty:
        sections += [
            "## Model differences (paired by passage and style)",
            "",
            markdown_table(tables["model_contrasts"]),
            "",
        ]
    sections += ["## Figures", ""] + [f"![{p.stem}]({p.name})" for p in figures] + [""]
    out_path.write_text("\n".join(sections), encoding="utf-8")
    return out_path


def run_analysis(
    ratings_dir: Path,
    outputs_csvs: list[Path],
    model_keys: list[str],
    phase: str,
    sources: list[Source],
    out_dir: Path,
    n_boot: int = 10000,
) -> dict[str, pd.DataFrame]:
    """Compute every result table and figure and write them to ``out_dir``.

    Args:
        ratings_dir: The ratings folder.
        outputs_csvs: The runs' ``outputs.csv`` files (for plan failures).
        model_keys: The models.
        phase: The phase.
        sources: The source passages.
        out_dir: The output folder.
        n_boot: Number of bootstrap samples.

    Returns:
        The tables by name.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(ratings_dir, model_keys, phase, sources)
    results.to_csv(out_dir / "rated_outputs.csv", index=False)
    tables = {
        "by_model_strategy": summarize(results, ["model_key", "strategy"], n_boot),
        "by_model_strategy_style": summarize(results, ["model_key", "strategy", "target_style"], n_boot),
        "by_source_type": summarize(results, ["model_key", "strategy", "source_type"], n_boot),
        "strategy_contrasts": strategy_contrasts(results, n_boot),
        "model_contrasts": model_contrasts(results, n_boot),
        "error_counts": error_counts(results),
        "plan_failures": plan_failures(outputs_csvs),
        "plan_review": plan_review_summary(ratings_dir, model_keys, phase),
    }
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    figures = [
        plot_rates(tables["by_model_strategy"], out_dir / "pass_and_joint_success.png"),
        plot_errors(tables["error_counts"], out_dir / "error_types.png"),
        plot_contrasts(tables["strategy_contrasts"], out_dir / "strategy_differences.png"),
    ]
    write_report(tables, figures, out_dir / "RESULTS.md", phase)
    logger.info("analysis written to %s", out_dir)
    return tables
