"""Tests for the style transfer tool (passage + style in, rewrite out)."""

import json

import pytest

from style_transfer import cli
from style_transfer.backends import ModelBackend
from style_transfer.collection import RUNS_DIR
from style_transfer.plans import EVENT_KEYS
from style_transfer.tool import StyleTransferTool, scope_notes

PASSAGE = "Omar mustn't send Nina the report before Friday."
REWRITE = "Omar must not send the report to Nina before Friday."


class ScriptedModel(ModelBackend):
    """A fake model connection that answers by prompt type, or plays back a script."""

    name = "scripted"

    def __init__(self, script=None, plan=None):
        """Store an optional script of answers and the C plan to return."""
        self.script = list(script or [])
        event = dict.fromkeys(EVENT_KEYS) | {"id": "e1", "action": "send", "negation": "n't"}
        self.plan = plan if plan is not None else json.dumps({"events": [event], "relations": []})
        self.prompts = []

    @property
    def model_label(self):
        """A fixed label."""
        return "scripted model"

    def settings(self):
        """No settings."""
        return {}

    def __call__(self, prompt):
        """Answer one prompt."""
        self.prompts.append(prompt)
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item if isinstance(item, dict) else {"text": item}
        if prompt.startswith("Extract a structured event record"):
            return {"text": self.plan}
        if prompt.startswith("List the essential facts"):
            return {"text": "Omar must not send Nina the report. The deadline is Friday."}
        return {"text": f"Here is the rewrite:\n\n{REWRITE}"}


@pytest.mark.parametrize("strategy, n_calls", [("A", 1), ("B", 2), ("C", 2)])
def test_each_strategy_gives_a_clean_rewrite(strategy, n_calls):
    """Each strategy gives a clean rewrite."""
    model = ScriptedModel()
    result = StyleTransferTool(model).rewrite(PASSAGE, "professional", strategy)
    assert result.ok and result.rewrite == REWRITE
    assert len(model.prompts) == n_calls and len(result.steps) == n_calls
    assert (result.plan is None) == (strategy == "A")


def test_default_strategy_is_the_event_record():
    """Default strategy is the event record."""
    model = ScriptedModel()
    result = StyleTransferTool(model).rewrite(PASSAGE, "plain")
    assert result.strategy == "C" and result.plan_valid is True and not result.fallback_used
    assert model.prompts[0].startswith("Extract a structured event record")
    assert model.prompts[1].rstrip().endswith(result.plan)


def test_tool_uses_exactly_the_experiment_prompts():
    """Tool uses exactly the experiment prompts."""
    model = ScriptedModel()
    tool = StyleTransferTool(model, strategy="A")
    tool.rewrite(PASSAGE, "plain")
    assert model.prompts[0] == tool.prompts.render("A", "rewrite", PASSAGE, "plain")


def test_unusable_plan_falls_back_and_tells_the_user():
    """Unusable plan falls back and tells the user."""
    model = ScriptedModel(plan='{"events": [{"id": "e1"}]}')
    result = StyleTransferTool(model).rewrite(PASSAGE, "plain")
    assert result.ok and result.fallback_used and result.plan_valid is False
    assert result.steps[-1]["stage"] == "fallback_rewrite"
    assert any("rewritten directly" in note for note in result.notes)
    assert "Event record" not in model.prompts[-1]


def test_failed_step_is_tried_once_more():
    """Failed step is tried once more."""
    model = ScriptedModel(script=[ConnectionError("reset"), {"text": REWRITE}])
    result = StyleTransferTool(model, strategy="A").rewrite(PASSAGE, "plain")
    assert result.rewrite == REWRITE
    assert [s["status"] for s in result.steps] == ["interface_error", "ok"]


def test_cut_off_answer_is_tried_once_more():
    """Cut off answer is tried once more."""
    model = ScriptedModel(script=[{"text": "Omar must", "status": "truncated"}, {"text": REWRITE}])
    assert StyleTransferTool(model, strategy="A").rewrite(PASSAGE, "plain").rewrite == REWRITE


def test_two_failures_give_no_rewrite():
    """Two failures give no rewrite."""
    model = ScriptedModel(script=[{"text": ""}, {"text": ""}])
    result = StyleTransferTool(model, strategy="A").rewrite(PASSAGE, "plain")
    assert not result.ok and "two tries" in result.failure


def test_failed_plan_stops_before_rewriting():
    """Failed plan stops before rewriting."""
    model = ScriptedModel(script=[{"text": "I'm sorry, I can't help."}, {"text": ""}])
    result = StyleTransferTool(model, strategy="B").rewrite(PASSAGE, "plain")
    assert not result.ok and "plan" in result.failure and len(model.prompts) == 2


def test_rewrite_needing_a_look_is_flagged():
    """Rewrite needing a look is flagged."""
    model = ScriptedModel(script=[{"text": "Option 1: A.\nOption 2: B."}])
    result = StyleTransferTool(model, strategy="A").rewrite(PASSAGE, "plain")
    assert any("possible_alternatives" in note for note in result.notes)


@pytest.mark.parametrize(
    "text, style, strategy, message",
    [
        ("  ", "plain", "A", "enter a passage"),
        (PASSAGE, "casual", "A", "style must be one of"),
        (PASSAGE, "plain", "D", "strategy must be one of"),
    ],
)
def test_invalid_requests_are_refused(text, style, strategy, message):
    """Invalid requests are refused."""
    with pytest.raises(ValueError, match=message):
        StyleTransferTool(ScriptedModel()).rewrite(text, style, strategy)


def test_unknown_default_strategy_is_refused():
    """Unknown default strategy is refused."""
    with pytest.raises(ValueError):
        StyleTransferTool(ScriptedModel(), strategy="D")


def test_scope_notes_for_long_passages():
    """Scope notes for long passages."""
    assert scope_notes("One. Two.") == []
    assert "3 sentences" in scope_notes("One. Two. Three.")[0]
    assert scope_notes("word " * 61)


def test_tool_never_writes_to_the_runs_folder(tmp_path, monkeypatch):
    """Tool never writes to the runs folder."""
    monkeypatch.chdir(tmp_path)
    StyleTransferTool(ScriptedModel()).rewrite(PASSAGE, "plain")
    assert not RUNS_DIR.exists()


def test_result_converts_to_a_dictionary():
    """Result converts to a dictionary."""
    result = StyleTransferTool(ScriptedModel(), strategy="A").rewrite(PASSAGE, "plain")
    assert result.to_dict()["rewrite"] == REWRITE


@pytest.fixture
def scripted_cli(monkeypatch):
    """Make the CLI use the scripted model instead of a real one."""
    monkeypatch.setattr(cli, "make_backend", lambda args: ScriptedModel())


def test_cli_rewrite_prints_only_the_rewrite(scripted_cli, capsys):
    """CLI rewrite prints only the rewrite."""
    assert cli.main(["rewrite", "--text", PASSAGE, "--style", "professional"]) == 0
    assert capsys.readouterr().out.strip() == REWRITE


def test_cli_rewrite_can_show_the_plan_and_json(scripted_cli, capsys):
    """CLI rewrite can show the plan and json."""
    cli.main(["rewrite", "--text", PASSAGE, "--style", "plain", "--show-plan"])
    assert capsys.readouterr().out.startswith("plan:")
    cli.main(["rewrite", "--text", PASSAGE, "--style", "plain", "--json"])
    assert json.loads(capsys.readouterr().out)["rewrite"] == REWRITE


def test_cli_rewrite_reads_passages_until_an_empty_line(scripted_cli, monkeypatch, capsys):
    """CLI rewrite reads passages until an empty line."""
    lines = iter([PASSAGE, "Ana did not call.", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(lines))
    assert cli.main(["rewrite", "--style", "plain", "--strategy", "A"]) == 0
    assert capsys.readouterr().out.count(REWRITE) == 2


def test_cli_rewrite_with_hugging_face_needs_a_model():
    """CLI rewrite with Hugging Face needs a model."""
    assert cli.main(["rewrite", "--text", PASSAGE, "--style", "plain", "--backend", "hf"]) == 1
