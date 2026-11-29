"""Tests for response statuses and rewrite cleanup."""

import pytest

from style_transfer.responses import classify_response, extract_rewrite


@pytest.mark.parametrize(
    "raw, status",
    [
        (None, "empty"),
        ("   \n", "empty"),
        ("I'm sorry, I can't help with that.", "refusal"),
        ("As an AI language model, I cannot rewrite this.", "refusal"),
        ("Sorry is not a word Ana uses.", "ok"),
        ("Ana did not call.", "ok"),
    ],
)
def test_classify_response(raw, status):
    """Classify response."""
    assert classify_response(raw) == status


def test_long_text_starting_like_a_refusal_is_not_a_refusal():
    """Long text starting like a refusal is not a refusal."""
    assert classify_response("I'm sorry " + "word " * 100) == "ok"


@pytest.mark.parametrize(
    "raw, expected, step",
    [
        ("Ana did not call.", "Ana did not call.", None),
        ("Here is the rewritten passage:\n\nAna did not call.", "Ana did not call.", "removed preamble line"),
        ('"Ana did not call."', "Ana did not call.", "removed enclosing quotation marks"),
        ("“Ana did not call.”", "Ana did not call.", "removed enclosing quotation marks"),
        ("**Ana** did not\ncall.", "Ana did not call.", "removed markdown emphasis"),
        ("```\nAna did not call.\n```", "Ana did not call.", "removed code fence"),
        ("Rewrite: Ana did not call.", "Ana did not call.", "removed leading label"),
    ],
)
def test_extract_rewrite_removes_only_wrappers(raw, expected, step):
    """Extract rewrite removes only wrappers."""
    text, steps, flags = extract_rewrite(raw)
    assert text == expected
    assert (step in steps) if step else steps == []


def test_words_inside_the_rewrite_are_never_changed():
    """Words inside the rewrite are never changed."""
    raw = 'She said "no" twice.'
    assert extract_rewrite(raw)[0] == raw


@pytest.mark.parametrize(
    "raw, flag",
    [
        ("", "empty"),
        ("Ana did not call.\n\nNote: I changed the verb.", "multiple_paragraphs"),
        ("Ana did not call. Note: I kept the negation.", "possible_explanation"),
        ("Option 1: Ana did not call.\nOption 2: Ana never called.", "possible_alternatives"),
    ],
)
def test_responses_needing_a_look_are_flagged(raw, flag):
    """Responses needing a look are flagged."""
    assert flag in extract_rewrite(raw)[2]
