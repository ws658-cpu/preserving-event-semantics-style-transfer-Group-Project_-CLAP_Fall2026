"""Tests for the automatic diagnostics."""

import csv

import pytest

from style_transfer.collection import CollectionRun, run_with_backend
from style_transfer.data import Source, load_sources
from style_transfer.diagnostics import (
    Diagnostician,
    compare_numbers,
    copy_rates_by_source_type,
    extract_numbers,
    is_exact_copy,
    jaccard_words,
    normalize_text,
    summarize_diagnostics,
)

REFERENCE = [
    Source("S1", "Nina borrowed three notebooks from Omar yesterday.", "test", "coedit", "f1"),
    Source("S2", "Alice met the Commission in Philadelphia on Monday.", "test", "coedit", "f2"),
    Source("S3", "The editor did not approve the headline.", "dev", "coedit", "f3"),
    Source("S4", "Omar thanked Nina for the notes.", "dev", "coedit", "f4"),
]


@pytest.fixture
def diagnostician():
    """Diagnostics fitted on a small reference collection."""
    return Diagnostician(REFERENCE)


@pytest.mark.parametrize(
    "text, values",
    [
        ("more than 495 million phones and two million readers", [495e6, 2e6]),
        ("twenty-five people at 5:30 on the 3rd", [25.0, 5.5, 3.0]),
        ("one hundred and five days", [105.0]),
        ("225,000 euros and 2.5 percent", [225000.0, 2.5]),
        ("several people and a couple of days", []),
    ],
)
def test_extract_numbers(text, values):
    """Extract numbers."""
    assert extract_numbers(text) == values


def test_number_words_and_digits_count_as_the_same_number():
    """Number words and digits count as the same number."""
    assert compare_numbers("for five years", "for 5 years")["numbers_all_preserved"] is True
    missing = compare_numbers("three notebooks", "notebooks")
    assert missing["numbers_missing"] == "3" and missing["numbers_all_preserved"] is False
    assert compare_numbers("no numbers", "4 added")["numbers_added"] == "4"
    assert compare_numbers("no numbers", "none")["numbers_all_preserved"] == "NA"


def test_normalize_text():
    """Normalize text."""
    assert normalize_text("  It’s FIVE — Done ") == "it's 5 - done"


@pytest.mark.parametrize(
    "rewrite, copy",
    [
        ("The supplier has shipped the parts", True),
        ("the supplier has shipped the parts!", True),
        ('"The supplier has shipped the parts."', True),
        ("The supplier has sent the parts.", False),
    ],
)
def test_exact_copy_ignores_case_quotes_and_final_punctuation(rewrite, copy):
    """Exact copy ignores case quotes and final punctuation."""
    assert is_exact_copy("The supplier has shipped the parts.", rewrite) is copy


def test_names_found_after_and_at_the_start_of_sentences(diagnostician):
    """Names found after and at the start of sentences."""
    assert diagnostician.extract_names("Nina thanked Omar.") == ["Nina", "Omar"]
    assert diagnostician.extract_names("Zara thanked Omar.") == ["Omar"]
    assert diagnostician.extract_names("Alice called. Bob left.") == ["Alice"]
    assert diagnostician.extract_names("Mr Smith said I could go.") == ["Smith"]


def test_role_swap_keeps_every_name_and_is_not_detected(diagnostician):
    """Role swap keeps every name and is not detected."""
    names = diagnostician.compare_names(
        "Nina borrowed three notebooks from Omar.", "Omar borrowed three notebooks from Nina."
    )
    assert names["names_all_preserved"] is True


def test_missing_and_added_names(diagnostician):
    """Missing and added names."""
    names = diagnostician.compare_names("Nina thanked Omar.", "Nina thanked Leila.")
    assert names["names_missing"] == "Omar" and names["names_added"] == "Leila"
    assert names["names_preserved_share"] == 0.5
    assert diagnostician.compare_names("the editor", "the editor")["names_all_preserved"] == "NA"


def test_similarity_measures(diagnostician):
    """Similarity measures."""
    text = "The editor did not approve the headline."
    assert diagnostician.tfidf_cosine(text, text) == 1.0
    assert diagnostician.tfidf_cosine(text, "Omar borrowed notebooks.") < 0.2
    assert jaccard_words("a b c", "a b d") == 0.5
    assert jaccard_words("", "") == 1.0


def test_incomplete_outputs_get_no_measures(diagnostician):
    """Incomplete outputs get no measures."""
    row = {
        "original_text": "Text.",
        "extracted_rewrite": None,
        "collection_status": "failed",
        "model_key": "m",
    }
    result = diagnostician.diagnose(row)
    assert "tfidf_cosine" not in result and result["is_control"] is False


def test_copy_controls_only_for_collected_passages(diagnostician):
    """Copy controls only for collected passages."""
    rows = diagnostician.copy_control_rows("test", {"S1"})
    assert [r["output_id"] for r in rows] == [
        "control-test-S1-plain-COPY",
        "control-test-S1-professional-COPY",
    ]
    assert len(diagnostician.copy_control_rows("pilot")) == 4


def scripted(prompt):
    """A fake model that copies every passage, so every rewrite is an exact copy."""
    if prompt.startswith("Extract a structured event record"):
        return '{"events": [], "relations": []}'
    return prompt.rsplit("Passage:\n", 1)[-1].split("\n\n")[0].strip()


def test_full_run_summary_and_copy_rates(data_paths, tmp_path):
    """Full run summary and copy rates."""
    sources = load_sources(data_paths.sources)
    run = CollectionRun("fake", "pilot", sources, runs_dir=tmp_path / "runs")
    run.start_session("fake-model", backend="fake")
    run_with_backend(run, scripted, "fake")
    table = tmp_path / "diag.csv"
    rows = Diagnostician(sources).run([run.dir / "outputs.csv"], table)
    assert len(rows) == 6 + 2
    with open(table, encoding="utf-8") as fp:
        assert all(r["exact_copy"] == "True" for r in csv.DictReader(fp))
    summary = summarize_diagnostics(table)
    fake_c = summary[(summary.model_key == "fake") & (summary.strategy == "C")]
    assert fake_c["fallback_rate"].tolist() == [1.0, 1.0] and fake_c["exact_copy_rate"].tolist() == [1.0, 1.0]
    copies = copy_rates_by_source_type(table, sources)
    assert set(copies.model_key) == {"fake"} and copies.exact_copy_rate.eq(1.0).all()
