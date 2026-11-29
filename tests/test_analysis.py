"""Tests for the analysis of the ratings."""

import pandas as pd
import pytest

from style_transfer import cli
from style_transfer.analysis import (
    bootstrap_difference,
    bootstrap_rate,
    error_counts,
    load_results,
    markdown_table,
    rated_models,
    rating_files,
    run_analysis,
    strategy_contrasts,
    summarize,
)
from style_transfer.collection import CollectionRun, run_with_backend
from style_transfer.data import load_sources, prepare_data
from style_transfer.rating import (
    ERROR_FIELDS,
    PLAN_REVIEW_FIELDS,
    PLAN_REVIEW_VALUES,
    SHEET_COLUMNS,
    build_plan_review_sheet,
    build_rating_sheet,
    check_plan_review,
    read_table,
    write_xlsx,
)


def copying_model(prompt):
    """A fake model that returns valid plans and copies every passage."""
    if prompt.startswith("Extract a structured event record"):
        keys = ["id", "action", "actor", "affected_entity", "recipient", "negation", "modality", "time"]
        keys += ["quantity", "location", "condition", "factuality", "notes"]
        return '{"events": [{' + ", ".join(f'"{k}": "x"' for k in keys) + '}], "relations": []}'
    return prompt.rsplit("Passage:\n", 1)[-1].split("\n\n")[0].strip()


@pytest.fixture
def rated(data_paths, tmp_path):
    """A fake dev run with filled ratings: A always fails (omission), B and C always pass.

    Plain rewrites get style 2, so their joint success is 0.
    """
    sources = load_sources(data_paths.sources)
    run = CollectionRun("fake", "dev", sources, runs_dir=tmp_path / "runs")
    run.start_session("fake-model", backend="fake")
    run_with_backend(run, copying_model, "fake")
    ratings_dir = tmp_path / "ratings"
    folder = ratings_dir / "fake" / "dev"
    paths = build_rating_sheet(run.dir / "outputs.csv", folder, "tester")
    strategy = {r["blind_id"]: r["strategy"] for r in read_table(paths["mapping"])}
    rows = read_table(paths["csv"])
    for row in rows:
        fails = strategy[row["blind_id"]] == "A"
        row.update(dict.fromkeys(ERROR_FIELDS, "0"))
        row.update(
            omitted_information="1" if fails else "0",
            semantic_pass="fail" if fails else "pass",
            style_score="2" if row["requested_style"] == "plain" else "3",
            fluency_score="3",
            rater_notes="missing detail" if fails else "",
        )
    files = rating_files(ratings_dir, "fake", "dev")
    write_xlsx(files["sheet"], rows, SHEET_COLUMNS, {}, [])
    return {
        "sources": sources,
        "ratings_dir": ratings_dir,
        "outputs": run.dir / "outputs.csv",
        "files": files,
    }


def test_rated_models_finds_filled_sheets(rated):
    """Rated models finds filled sheets."""
    assert rated_models(rated["ratings_dir"], "dev") == ["fake"]
    assert rated_models(rated["ratings_dir"], "test") == []


def test_results_join_ratings_with_strategies(rated):
    """Results join ratings with strategies."""
    results = load_results(rated["ratings_dir"], ["fake"], "dev", rated["sources"])
    assert len(results) == 120 and results["collected"].all()
    by_strategy = results.groupby("strategy")["semantic_pass"].mean()
    assert by_strategy.to_dict() == {"A": 0.0, "B": 1.0, "C": 1.0}
    plain = results[results["target_style"] == "plain"]
    assert plain["joint_success"].sum() == 0
    assert set(results["source_type"]) == {"coedit"}


def test_missing_rating_files_are_reported(rated):
    """Missing rating files are reported."""
    with pytest.raises(FileNotFoundError, match="download-ratings"):
        load_results(rated["ratings_dir"], ["other"], "dev", rated["sources"])


def test_collection_failures_count_as_failures(rated, tmp_path):
    """Collection failures count as failures."""
    mapping = read_table(rated["files"]["mapping"])
    mapping.append({**mapping[0], "blind_id": "", "output_id": "lost", "collection_status": "failed"})
    pd.DataFrame(mapping).to_csv(rated["files"]["mapping"], index=False)
    results = load_results(rated["ratings_dir"], ["fake"], "dev", rated["sources"])
    lost = results[~results["collected"]]
    assert len(lost) == 1 and lost["semantic_pass"].iloc[0] == 0 and lost["joint_success"].iloc[0] == 0


def test_summary_rates_and_scores(rated):
    """Summary rates and scores."""
    results = load_results(rated["ratings_dir"], ["fake"], "dev", rated["sources"])
    table = summarize(results, ["model_key", "strategy"], n_boot=200).set_index("strategy")
    assert table.loc["A", "semantic_pass_rate"] == 0.0 and table.loc["B", "semantic_pass_rate"] == 1.0
    assert table.loc["B", "joint_success_rate"] == 0.5
    assert table.loc["A", "omitted_information_rate"] == 1.0
    assert table.loc["C", "style_mean"] == 2.5 and table.loc["C", "fluency_3_share"] == 1.0


def test_strategy_contrasts_are_paired(rated):
    """Strategy contrasts are paired."""
    results = load_results(rated["ratings_dir"], ["fake"], "dev", rated["sources"])
    contrasts = strategy_contrasts(results, n_boot=200)
    c_minus_a = contrasts.query(
        "metric == 'semantic_pass' and contrast == 'C - A' and target_style == 'both'"
    )
    row = c_minus_a.iloc[0]
    assert (row["estimate"], row["ci_low"], row["ci_high"]) == (1.0, 1.0, 1.0)
    assert row["n_pairs"] == 40 and row["first_better"] == 40 and row["second_better"] == 0
    c_minus_b = contrasts.query(
        "metric == 'semantic_pass' and contrast == 'C - B' and target_style == 'both'"
    )
    assert c_minus_b.iloc[0]["estimate"] == 0.0


def test_bootstrap_keeps_families_together():
    """Bootstrap keeps families together."""
    df = pd.DataFrame(
        {
            "source_family": ["f1", "f1", "f2", "f2"],
            "metric": [1, 1, 0, 0],
            "sentence_id": ["a", "b", "c", "d"],
        }
    )
    rate, low, high = bootstrap_rate(df, "metric", n_boot=500)
    assert rate == 0.5 and low == 0.0 and high == 1.0
    assert bootstrap_rate(df.iloc[0:0], "metric")[0] != bootstrap_rate(df.iloc[0:0], "metric")[0]


def test_bootstrap_difference_without_both_arms():
    """Bootstrap difference without both arms."""
    df = pd.DataFrame(
        {"source_family": ["f"], "sentence_id": ["a"], "target_style": ["plain"], "strategy": ["A"], "m": [1]}
    )
    result = bootstrap_difference(df, "m", "strategy", "C", "A")
    assert result["n_pairs"] == 0


def test_error_counts(rated):
    """Error counts."""
    results = load_results(rated["ratings_dir"], ["fake"], "dev", rated["sources"])
    counts = error_counts(results).set_index(["strategy", "target_style"])
    assert counts.loc[("A", "plain"), "omitted_information"] == 20 and counts.loc[("B", "plain"), "n"] == 20


def test_markdown_table():
    """Markdown table."""
    text = markdown_table(pd.DataFrame({"a": ["x"], "rate": [0.5]}), percent=("rate",))
    assert text.splitlines() == ["| a | rate |", "|---|---|", "| x | 50.0% |"]


def test_full_analysis_writes_tables_figures_and_report(rated, tmp_path):
    """Full analysis writes tables figures and report."""
    out = tmp_path / "analysis"
    tables = run_analysis(
        rated["ratings_dir"], [rated["outputs"]], ["fake"], "dev", rated["sources"], out, 200
    )
    for name in ("by_model_strategy", "strategy_contrasts", "plan_failures", "error_counts"):
        assert (out / f"{name}.csv").exists()
    for figure in ("pass_and_joint_success.png", "error_types.png", "strategy_differences.png"):
        assert (out / figure).stat().st_size > 10_000
    report = (out / "RESULTS.md").read_text(encoding="utf-8")
    assert "| fake | A | 120 |" not in report and "0.0% [0.0%, 0.0%]" in report
    assert tables["model_contrasts"].empty and tables["plan_review"].empty


def test_plan_review_check(rated, tmp_path):
    """Plan review check."""
    rows = [
        {"blind_id": "R1", **dict.fromkeys(PLAN_REVIEW_FIELDS, "")},
    ]
    review = tmp_path / "review.xlsx"
    rows[0].update(
        plan_meaning_correct="no", plan_error_fields="", rewrite_followed_plan="yes", error_source="plan"
    )
    write_xlsx(review, rows, ["blind_id", *PLAN_REVIEW_FIELDS], PLAN_REVIEW_VALUES, PLAN_REVIEW_FIELDS)
    assert any("plan_error_fields" in p for p in check_plan_review(review))
    rows[0].update(plan_meaning_correct="yes", error_source="both")
    write_xlsx(review, rows, ["blind_id", *PLAN_REVIEW_FIELDS], PLAN_REVIEW_VALUES, PLAN_REVIEW_FIELDS)
    assert any("blames the plan" in p for p in check_plan_review(review))
    rows[0].update(
        plan_meaning_correct="no", plan_error_fields="negation", error_source="rewrite ignored plan"
    )
    write_xlsx(review, rows, ["blind_id", *PLAN_REVIEW_FIELDS], PLAN_REVIEW_VALUES, PLAN_REVIEW_FIELDS)
    assert any("rewrite ignored it" in p for p in check_plan_review(review))
    rows[0].update(error_source="plan", rewrite_followed_plan="maybe")
    write_xlsx(review, rows, ["blind_id", *PLAN_REVIEW_FIELDS], PLAN_REVIEW_VALUES, PLAN_REVIEW_FIELDS)
    assert any("rewrite_followed_plan" in p for p in check_plan_review(review))
    rows[0].update(rewrite_followed_plan="yes")
    write_xlsx(review, rows, ["blind_id", *PLAN_REVIEW_FIELDS], PLAN_REVIEW_VALUES, PLAN_REVIEW_FIELDS)
    assert check_plan_review(review) == []


def test_analysis_includes_a_filled_plan_review(rated, tmp_path):
    """Analysis includes a filled plan review."""
    review_csv = tmp_path / "review.csv"
    assert (
        build_plan_review_sheet(
            rated["files"]["sheet"], rated["files"]["mapping"], rated["outputs"], review_csv
        )
        == 0
    )
    rows = [{"blind_id": "R1", "strategy": "C", "error_source": "rewrite ignored plan"}]
    write_xlsx(rated["files"]["plan_review"], rows, ["blind_id", "strategy", "error_source"], {}, [])
    tables = run_analysis(
        rated["ratings_dir"], [rated["outputs"]], ["fake"], "dev", rated["sources"], tmp_path / "a", 100
    )
    review = tables["plan_review"].set_index("strategy")
    assert (
        review.loc["C", "rewrite_ignored_correct_plan"] == 1
        and review.loc["B", "failed_rewrites_reviewed"] == 0
    )


def test_cli_analyze(rated, data_paths, tmp_path):
    """CLI analyze."""
    prepare_data(data_paths)
    args = ["analyze", "--phase", "dev", "--ratings-dir", str(rated["ratings_dir"]), "--n-boot", "100"]
    args += ["--runs-dir", str(rated["outputs"].parents[2]), "--data-dir", str(data_paths.root)]
    assert cli.main([*args, "--out-dir", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "RESULTS.md").exists()
    assert cli.main(["analyze", "--phase", "test", "--ratings-dir", str(tmp_path / "none")]) == 1
