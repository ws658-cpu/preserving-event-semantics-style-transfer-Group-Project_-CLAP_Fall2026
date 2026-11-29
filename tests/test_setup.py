"""Tests for the package foundation: version, logging, and the CLI entry point."""

import json
import logging

import pytest

import style_transfer
from style_transfer.cli import main
from style_transfer.logging_setup import configure_logging


def test_version_is_defined():
    """Version is defined."""
    assert style_transfer.__version__ == "0.1.0"


def test_logging_writes_to_file(tmp_path):
    """Logging writes to file."""
    log_file = tmp_path / "logs" / "run.log"
    logger = configure_logging(verbose=True, log_file=log_file)
    logging.getLogger("style_transfer.example").debug("hello from a module")
    for handler in logger.handlers:
        handler.flush()
    text = log_file.read_text(encoding="utf-8")
    assert "DEBUG" in text and "style_transfer.example: hello from a module" in text


def test_logging_hides_debug_unless_verbose(tmp_path):
    """Logging hides debug unless verbose."""
    log_file = tmp_path / "run.log"
    configure_logging(verbose=False, log_file=log_file)
    logging.getLogger("style_transfer.example").debug("hidden")
    logging.getLogger("style_transfer.example").info("shown")
    text = log_file.read_text(encoding="utf-8")
    assert "shown" in text and "hidden" not in text


def test_configuring_twice_does_not_duplicate_handlers(tmp_path):
    """Configuring twice does not duplicate handlers."""
    configure_logging(log_file=tmp_path / "a.log")
    logger = configure_logging(log_file=tmp_path / "b.log")
    assert len(logger.handlers) == 2


def test_cli_version(capsys):
    """CLI version."""
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert "0.1.0" in capsys.readouterr().out


def test_cli_without_command_prints_help(capsys):
    """CLI without command prints help."""
    assert main([]) == 0
    assert "usage: style-transfer" in capsys.readouterr().out


def test_cli_reports_missing_data_as_an_error(tmp_path):
    """CLI reports missing data as an error."""
    assert main(["prepare-data", "--data-dir", str(tmp_path)]) == 1


def test_cli_show_prompt_prints_the_filled_template(capsys):
    """CLI show prompt prints the filled template."""
    assert main(["show-prompt", "--strategy", "A", "--style", "plain", "--text", "Ana did not call."]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Rewrite the passage below in plain English.") and "Ana did not call." in out


def test_cli_verify_prompts_accepts_the_frozen_version():
    """CLI verify prompts accepts the frozen version."""
    assert main(["verify-prompts"]) == 0


def test_cli_check_plan_exit_code_follows_validity(tmp_path):
    """CLI check plan exit code follows validity."""
    keys = ["id", "action", "actor", "affected_entity", "recipient", "negation", "modality", "time"]
    keys += ["quantity", "location", "condition", "factuality", "notes"]
    event = dict.fromkeys(keys) | {"id": "e1", "action": "call"}
    good = tmp_path / "good.txt"
    good.write_text(json.dumps({"events": [event], "relations": []}), encoding="utf-8")
    assert main(["check-plan", "--file", str(good)]) == 0
    bad = tmp_path / "bad.txt"
    bad.write_text("no plan here", encoding="utf-8")
    assert main(["check-plan", "--file", str(bad)]) == 1


def test_cli_status_reports_a_run(data_paths, tmp_path):
    """CLI status reports a run."""
    args = ["status", "--model-key", "fake", "--phase", "pilot"]
    args += ["--data-dir", str(data_paths.root), "--runs-dir", str(tmp_path / "runs")]
    assert main(args) == 0
    assert (tmp_path / "runs" / "fake" / "pilot__v2" / "outputs.csv").exists()


def test_cli_run_with_hugging_face_needs_a_model(data_paths, tmp_path):
    """CLI run with Hugging Face needs a model."""
    args = ["run", "--backend", "hf", "--phase", "pilot", "--data-dir", str(data_paths.root)]
    assert main([*args, "--runs-dir", str(tmp_path)]) == 1


def test_cli_diagnostics_needs_collected_runs(data_paths, tmp_path):
    """CLI diagnostics needs collected runs."""
    args = ["diagnostics", "--phase", "test", "--data-dir", str(data_paths.root), "--runs-dir", str(tmp_path)]
    assert main(args) == 1
