"""Tests for filling, fingerprinting, and freezing the prompt templates."""

import inspect
import shutil

import pytest

import style_transfer.prompts as prompts_module
from style_transfer.data import DataPaths, load_gold, load_sources, prepare_data
from style_transfer.prompts import (
    CONFIG_PATH,
    STRATEGY_STAGES,
    TEMPLATES_DIR,
    PromptSet,
    freeze_version,
)

PASSAGE = "Omar mustn't send Nina the report before Friday."


@pytest.fixture
def prompts():
    """The active prompt version."""
    return PromptSet()


@pytest.fixture
def scratch_version(tmp_path):
    """A copy of the v1 templates that tests may freeze and edit."""
    shutil.copytree(TEMPLATES_DIR / "v1", tmp_path / "vtest")
    return tmp_path


def test_active_version_is_v2_and_frozen_unchanged(prompts):
    """Active version is v2 and frozen unchanged."""
    assert prompts.version == "v2"
    prompts.verify_frozen()


def test_every_strategy_stage_renders_with_the_passage_verbatim(prompts):
    """Every strategy stage renders with the passage verbatim."""
    for strategy, stages in STRATEGY_STAGES.items():
        for stage in stages:
            text = prompts.render(strategy, stage, PASSAGE, "plain", plan="PLAN")
            assert PASSAGE in text and "{{" not in text


def test_plan_prompts_never_mention_the_target_style(prompts):
    """Plan prompts never mention the target style."""
    for strategy in ("B", "C"):
        text = prompts.render(strategy, "plan", PASSAGE)
        assert "plain English" not in text and "professional English" not in text


def test_rewrite_prompts_share_instructions_and_differ_only_by_the_plan(prompts):
    """Rewrite prompts share instructions and differ only by the plan."""
    direct = prompts.render("A", "rewrite", PASSAGE, "professional")
    instructions = direct.split("Passage:")[0].strip().split("\n\n")
    for strategy in ("B", "C"):
        planned = prompts.render(strategy, "rewrite", PASSAGE, "professional", plan="PLAN")
        assert all(block in planned for block in instructions)
        assert planned.rstrip().endswith("PLAN")


def test_fallback_uses_the_direct_rewriting_prompt(prompts):
    """Fallback uses the direct rewriting prompt."""
    fallback = prompts.render("C", "fallback_rewrite", PASSAGE, "plain")
    assert fallback == prompts.render("A", "rewrite", PASSAGE, "plain")
    assert prompts.template_id("C", "fallback_rewrite") == "v2/A_rewrite.txt"


def test_v2_names_the_relation_keys_that_v1_left_out(prompts):
    """V2 names the relation keys that v1 left out."""
    v1 = PromptSet("v1").render("C", "plan", PASSAGE)
    v2 = prompts.render("C", "plan", PASSAGE)
    assert '"from" (an event id)' in v2 and '"from"' not in v1


@pytest.mark.parametrize(
    "strategy, stage, style, plan, message",
    [
        ("A", "plan", "plain", None, "no template"),
        ("A", "rewrite", "casual", None, "style must be one of"),
        ("B", "rewrite", "plain", None, "needs the model's plan"),
        ("C", "rewrite", "plain", "   ", "needs the model's plan"),
    ],
)
def test_invalid_requests_are_rejected(prompts, strategy, stage, style, plan, message):
    """Invalid requests are rejected."""
    with pytest.raises(ValueError, match=message):
        prompts.render(strategy, stage, PASSAGE, style, plan)


def test_unknown_version_is_reported():
    """Unknown version is reported."""
    with pytest.raises(FileNotFoundError):
        PromptSet("v99")


def test_unfrozen_version_cannot_be_verified(scratch_version):
    """Unfrozen version cannot be verified."""
    with pytest.raises(RuntimeError, match="not frozen"):
        PromptSet("vtest", scratch_version).verify_frozen()


def test_freezing_then_editing_a_template_is_detected(scratch_version):
    """Freezing then editing a template is detected."""
    freeze_version("vtest", "test freeze", scratch_version, CONFIG_PATH)
    PromptSet("vtest", scratch_version).verify_frozen()
    (scratch_version / "vtest" / "A_rewrite.txt").write_text("changed {{passage}}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="A_rewrite.txt"):
        PromptSet("vtest", scratch_version).verify_frozen()


def test_freezing_twice_keeps_the_original_record(scratch_version):
    """Freezing twice keeps the original record."""
    path = freeze_version("vtest", "first", scratch_version, CONFIG_PATH)
    first = path.read_text(encoding="utf-8")
    freeze_version("vtest", "second", scratch_version, CONFIG_PATH)
    assert path.read_text(encoding="utf-8") == first


def test_prompt_code_does_not_use_the_gold():
    """Prompt code does not use the gold."""
    source = inspect.getsource(prompts_module)
    assert "gold" not in source.replace("from .data", "").lower()


@pytest.mark.skipif(not DataPaths().sources.exists(), reason="real data not downloaded")
def test_real_prompts_never_contain_gold_annotations(prompts):
    """Real prompts never contain gold annotations."""
    paths = DataPaths()
    prepare_data(paths)
    gold = load_gold(paths.gold_csv)
    for source in load_sources(paths.sources):
        notes = [
            e["notes"]
            for e in gold[source.source_id]
            if e["notes"] and len(e["notes"]) > 25 and e["notes"] not in source.text
        ]
        for strategy, stage, plan in (("A", "rewrite", None), ("B", "plan", None), ("C", "plan", None)):
            text = prompts.render(strategy, stage, source.text, "plain", plan)
            assert source.text in text
            assert not any(note in text for note in notes)
