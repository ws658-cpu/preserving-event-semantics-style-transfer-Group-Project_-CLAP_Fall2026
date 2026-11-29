"""Tests for the rating sheets, the sheet check, and the plan review."""

import csv

import pytest
from openpyxl import load_workbook

from style_transfer import cli
from style_transfer.collection import CollectionRun, run_with_backend
from style_transfer.data import load_gold, load_sources, prepare_data
from style_transfer.rating import (
    ERROR_FIELDS,
    SHEET_COLUMNS,
    build_plan_review_sheet,
    build_rating_sheet,
    check_rating_sheet,
    export_gold_reference,
    read_table,
    write_csv,
)


def copying_model(prompt):
    """A fake model that returns valid plans and copies every passage."""
    if prompt.startswith("Extract a structured event record"):
        keys = ["id", "action", "actor", "affected_entity", "recipient", "negation", "modality", "time"]
        keys += ["quantity", "location", "condition", "factuality", "notes"]
        event = ", ".join(f'"{k}": "x"' for k in keys)
        return '{"events": [{' + event + '}], "relations": []}'
    return prompt.rsplit("Passage:\n", 1)[-1].split("\n\n")[0].strip()


@pytest.fixture
def pilot_outputs(data_paths, tmp_path):
    """outputs.csv of a complete fake pilot run (6 outputs)."""
    run = CollectionRun("fake", "pilot", load_sources(data_paths.sources), runs_dir=tmp_path / "runs")
    run.start_session("fake-model", backend="fake")
    run_with_backend(run, copying_model, "fake")
    return run.dir / "outputs.csv"


@pytest.fixture
def sheet(pilot_outputs, tmp_path):
    """The rating files built from the fake pilot."""
    return build_rating_sheet(pilot_outputs, tmp_path / "ratings", "tester")


def fill(sheet_rows, semantic="pass", errors=(), notes="", style="3", fluency="3"):
    """Fill every row of a sheet with the same judgments."""
    for row in sheet_rows:
        row.update(dict.fromkeys(ERROR_FIELDS, "0"))
        row.update(dict.fromkeys(errors, "1"))
        row.update(semantic_pass=semantic, style_score=style, fluency_score=fluency, rater_notes=notes)
    return sheet_rows


def save(rows, path):
    """Write a filled sheet as CSV."""
    write_csv(path, rows, SHEET_COLUMNS)
    return path


def test_sheet_hides_the_strategy_and_mapping_reveals_it(sheet):
    """Sheet hides the strategy and mapping reveals it."""
    rows = read_table(sheet["csv"])
    assert len(rows) == 6 and set(rows[0]) == set(SHEET_COLUMNS)
    assert "strategy" not in rows[0] and all(r["rater_id"] == "tester" for r in rows)
    mapping = read_table(sheet["mapping"])
    assert {m["strategy"] for m in mapping} == {"A", "B", "C"}
    assert {r["blind_id"] for r in rows} == {m["blind_id"] for m in mapping}


def test_sheet_is_reproducible_and_shuffled(sheet, pilot_outputs, tmp_path):
    """Sheet is reproducible and shuffled."""
    again = build_rating_sheet(pilot_outputs, tmp_path / "again", "tester")
    assert sheet["csv"].read_text(encoding="utf-8") == again["csv"].read_text(encoding="utf-8")
    ids = [r["blind_id"] for r in read_table(sheet["csv"])]
    assert all(i.startswith("R") and len(i) == 6 for i in ids)


def test_excel_sheet_has_drop_downs_and_instructions(sheet):
    """Excel sheet has drop downs and instructions."""
    workbook = load_workbook(sheet["xlsx"])
    ratings = workbook["ratings"]
    assert [c.value for c in ratings[1]] == SHEET_COLUMNS
    assert len(ratings.data_validations.dataValidation) == 9
    assert "How to rate" in workbook["instructions"]["A1"].value


def test_outputs_not_collected_are_listed_in_the_mapping_only(pilot_outputs, tmp_path):
    """Outputs not collected are listed in the mapping only."""
    rows = read_table(pilot_outputs)
    rows[0]["collection_status"] = "failed"
    edited = tmp_path / "edited.csv"
    write_csv(edited, rows, list(rows[0]))
    paths = build_rating_sheet(edited, tmp_path / "r", "tester")
    assert len(read_table(paths["csv"])) == 5
    assert sum(m["blind_id"] == "" for m in read_table(paths["mapping"])) == 1


def test_sheet_covers_one_model_and_phase(pilot_outputs, tmp_path):
    """Sheet covers one model and phase."""
    rows = read_table(pilot_outputs)
    rows[0]["model_key"] = "other"
    mixed = tmp_path / "mixed.csv"
    write_csv(mixed, rows, list(rows[0]))
    with pytest.raises(ValueError, match="one model and one phase"):
        build_rating_sheet(mixed, tmp_path / "r", "tester")


def test_empty_sheet_reports_rows_not_rated(sheet):
    """Empty sheet reports rows not rated."""
    assert check_rating_sheet(sheet["csv"], sheet["mapping"]) == ["6 of 6 outputs are not rated yet"]


def test_complete_valid_sheet_has_no_problems(sheet, tmp_path):
    """Complete valid sheet has no problems."""
    rows = fill(read_table(sheet["csv"]))
    assert check_rating_sheet(save(rows, tmp_path / "filled.csv"), sheet["mapping"]) == []


@pytest.mark.parametrize(
    "change, problem",
    [
        (lambda r: r.update(style_score="4"), "style_score is '4'"),
        (lambda r: r.update(negation_error=""), "negation_error is empty"),
        (lambda r: r.update(negation_error="1", rater_notes="dropped not"), "pass but errors are marked"),
        (lambda r: r.update(semantic_pass="fail"), "fail with no error marked"),
        (lambda r: r.update(semantic_pass="fail", modality_error="1"), "add a short reason"),
    ],
)
def test_sheet_problems_are_reported(sheet, tmp_path, change, problem):
    """Sheet problems are reported."""
    rows = fill(read_table(sheet["csv"]))
    change(rows[0])
    problems = check_rating_sheet(save(rows, tmp_path / "filled.csv"), sheet["mapping"])
    assert any(problem in p for p in problems)


def test_changed_or_duplicated_blind_ids_are_reported(sheet, tmp_path):
    """Changed or duplicated blind IDs are reported."""
    rows = fill(read_table(sheet["csv"]))
    rows[1]["blind_id"] = rows[0]["blind_id"]
    problems = check_rating_sheet(save(rows, tmp_path / "filled.csv"), sheet["mapping"])
    assert any("duplicate" in p for p in problems) and any("differ from the mapping" in p for p in problems)


def test_filled_excel_sheet_reads_like_csv(sheet):
    """Filled excel sheet reads like CSV."""
    workbook = load_workbook(sheet["xlsx"])
    ratings = workbook["ratings"]
    columns = [c.value for c in ratings[1]]
    for row in ratings.iter_rows(min_row=2):
        for field in ERROR_FIELDS:
            row[columns.index(field)].value = 0
        row[columns.index("semantic_pass")].value = "pass"
        row[columns.index("style_score")].value = 3
        row[columns.index("fluency_score")].value = 2
    workbook.save(sheet["xlsx"])
    assert check_rating_sheet(sheet["xlsx"], sheet["mapping"]) == []
    assert read_table(sheet["xlsx"])[0]["style_score"] == "3"


def test_plan_review_with_no_failures_is_empty(sheet, pilot_outputs, tmp_path):
    """Plan review with no failures is empty."""
    filled = save(fill(read_table(sheet["csv"])), tmp_path / "filled.csv")
    assert build_plan_review_sheet(filled, sheet["mapping"], pilot_outputs, tmp_path / "review.csv") == 0
    assert (tmp_path / "review.xlsx").exists()


def test_plan_review_lists_failed_b_and_c_outputs_only(sheet, pilot_outputs, tmp_path):
    """Plan review lists failed B and C outputs only."""
    rows = fill(read_table(sheet["csv"]), semantic="fail", errors=["negation_error"], notes="dropped not")
    filled = save(rows, tmp_path / "filled.csv")
    out = tmp_path / "plan_review.csv"
    assert build_plan_review_sheet(filled, sheet["mapping"], pilot_outputs, out) == 4
    with open(out, encoding="utf-8") as fp:
        review = list(csv.DictReader(fp))
    assert {r["strategy"] for r in review} == {"B", "C"} and review[0]["errors_marked"] == "negation_error"
    assert out.with_suffix(".xlsx").exists()


def test_gold_reference_lists_only_the_chosen_passages(data_paths, tmp_path):
    """Gold reference lists only the chosen passages."""
    prepare_data(data_paths)
    path = export_gold_reference(load_gold(data_paths.gold_csv), tmp_path, {"C38", "C21"})
    text = path.read_text(encoding="utf-8")
    assert text.count("\n## ") == 2 and "## C21" in text and "never paste these into a model" in text
    assert len(read_table(tmp_path / "gold_reference.csv")) == 3


def test_cli_rating_workflow(data_paths, pilot_outputs, tmp_path):
    """CLI rating workflow."""
    prepare_data(data_paths)
    base = ["--data-dir", str(data_paths.root), "--runs-dir", str(tmp_path / "runs")]
    base += ["--out-dir", str(tmp_path / "ratings")]
    create = ["rating-sheet", "--model-key", "fake", "--phase", "pilot", "--rater", "tester", *base]
    assert cli.main(create) == 0
    assert cli.main(create) == 1
    folder = tmp_path / "ratings" / "fake" / "pilot"
    sheet_path = folder / "rating_sheet_fake_pilot.csv"
    assert cli.main(["check-ratings", "--sheet", str(sheet_path)]) == 1
    review = ["plan-review-sheet", "--model-key", "fake", "--phase", "pilot", "--sheet", str(sheet_path)]
    review += ["--runs-dir", str(tmp_path / "runs"), "--out-dir", str(tmp_path / "ratings")]
    assert cli.main(review) == 1
    save(fill(read_table(sheet_path)), sheet_path)
    assert cli.main(["check-ratings", "--sheet", str(sheet_path)]) == 0
    assert cli.main(review) == 0
