"""Tests for loading and validating the source passages and the gold annotations."""

import json

import pytest
from conftest import gold_rows, write_gold, write_sources

from style_transfer.data import (
    DataPaths,
    load_gold,
    load_sources,
    prepare_data,
    read_gold,
)


def test_valid_sources_load_in_order_with_dev_test_split(data_paths):
    """Valid sources load in order with dev test split."""
    sources = load_sources(data_paths.sources)
    assert len(sources) == 80
    assert sources[0].source_id == "C01" and sources[0].split == "test"
    assert sources[37].source_id == "C38" and sources[37].split == "dev"
    assert sources[-1].source_id == "P10B" and sources[-1].contrast_type == "negation"
    assert sum(s.split == "dev" for s in sources) == 20


def test_missing_sources_file_tells_the_user_to_download(tmp_path):
    """Missing sources file tells the user to download."""
    with pytest.raises(FileNotFoundError, match="download-data"):
        load_sources(tmp_path / "missing.jsonl")


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda rows: rows.pop(), "expected 80 unique source IDs"),
        (lambda rows: rows[1].update(source_id="C01"), "expected 80 unique source IDs"),
        (lambda rows: rows[50].update(proposed_split="development"), "expected 20 dev / 60 test"),
        (
            lambda rows: rows[60].update(proposed_split="development"),
            "challenge passages must be in the test set",
        ),
        (lambda rows: rows[61].update(proposed_split="development"), "families split across dev and test"),
        (lambda rows: rows[5].update(input_text="  "), "empty source text"),
    ],
)
def test_sources_breaking_the_design_are_rejected(tmp_path, source_rows, change, message):
    """Sources breaking the design are rejected."""
    change(source_rows)
    path = tmp_path / "inputs.jsonl"
    write_sources(path, source_rows)
    with pytest.raises(ValueError, match=message):
        load_sources(path)


def test_unknown_split_is_rejected(tmp_path, source_rows):
    """Unknown split is rejected."""
    source_rows[0]["proposed_split"] = "validation"
    path = tmp_path / "inputs.jsonl"
    write_sources(path, source_rows)
    with pytest.raises(ValueError, match="unknown split"):
        load_sources(path)


def test_source_text_is_not_modified(tmp_path, source_rows):
    """Source text is not modified."""
    source_rows[0]["input_text"] = "  Spaces  stay   as   they are. "
    path = tmp_path / "inputs.jsonl"
    write_sources(path, source_rows)
    assert load_sources(path)[0].text == "  Spaces  stay   as   they are. "


def test_gold_reads_events_and_unstated_fields(data_paths):
    """Gold reads events and unstated fields."""
    events = read_gold(data_paths.gold_xlsx, load_sources(data_paths.sources))
    assert len(events) == 101
    first = events[0]
    assert first["event_id"] == "C01_E01" and first["event_no"] == 1 and first["n_events_in_sentence"] == 2
    assert first["recipient"] is None and first["actor"] == "Ana"


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda rows: rows.pop(), "expected 101 events"),
        (lambda rows: rows[1].__setitem__(10, "C01_E01"), "event IDs are not unique"),
        (lambda rows: rows[0].__setitem__(11, "A different sentence."), "sentence text differs"),
        (lambda rows: rows[0].__setitem__(12, "development"), "split differs"),
        (lambda rows: rows[0].__setitem__(13, "coedit-99"), "source family differs"),
        (lambda rows: rows[0].__setitem__(1, "null"), "no action"),
        (lambda rows: rows.__setitem__(slice(-1, None), []), "sentence IDs differ from the inputs"),
    ],
)
def test_gold_problems_are_reported(data_paths, source_rows, change, message):
    """Gold problems are reported."""
    rows = gold_rows(source_rows)
    change(rows)
    write_gold(data_paths.gold_xlsx, rows)
    with pytest.raises(ValueError, match=message):
        read_gold(data_paths.gold_xlsx, load_sources(data_paths.sources))


def test_gold_needs_the_final_gold_sheet(data_paths, source_rows):
    """Gold needs the final gold sheet."""
    write_gold(data_paths.gold_xlsx, gold_rows(source_rows), sheet="Review trail")
    with pytest.raises(ValueError, match="no sheet 'Final gold'"):
        read_gold(data_paths.gold_xlsx, load_sources(data_paths.sources))


def test_prepare_data_exports_csv_and_jsonl_that_load_back(data_paths):
    """Prepare data exports CSV and JSON Lines that load back."""
    report = prepare_data(data_paths)
    assert report[0].startswith("sources: 80 passages (20 dev, 60 test; 60 CoEdIT, 20 challenge)")
    assert "21 sentences have two events" in report[1]
    gold = load_gold(data_paths.gold_csv)
    assert len(gold) == 80 and sum(len(v) for v in gold.values()) == 101
    assert gold["C01"][0]["recipient"] is None
    lines = data_paths.gold_jsonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 101 and json.loads(lines[0])["recipient"] is None


def test_load_gold_before_prepare_tells_the_user_what_to_run(tmp_path):
    """Load gold before prepare tells the user what to run."""
    with pytest.raises(FileNotFoundError, match="prepare-data"):
        load_gold(DataPaths(tmp_path).gold_csv)


@pytest.mark.skipif(not DataPaths().sources.exists(), reason="real data not downloaded")
def test_real_data_follows_the_design():
    """Real data follows the design."""
    report = prepare_data(DataPaths())
    assert report[0].startswith("sources: 80 passages")
    assert "101 events" in report[1]
