"""Tests for the package foundation: version, logging, and the CLI entry point."""

import logging

import pytest

import style_transfer
from style_transfer.cli import main
from style_transfer.logging_setup import configure_logging


def test_version_is_defined():
    assert style_transfer.__version__ == "0.1.0"


def test_logging_writes_to_file(tmp_path):
    log_file = tmp_path / "logs" / "run.log"
    logger = configure_logging(verbose=True, log_file=log_file)
    logging.getLogger("style_transfer.example").debug("hello from a module")
    for handler in logger.handlers:
        handler.flush()
    text = log_file.read_text(encoding="utf-8")
    assert "DEBUG" in text and "style_transfer.example: hello from a module" in text


def test_logging_hides_debug_unless_verbose(tmp_path):
    log_file = tmp_path / "run.log"
    configure_logging(verbose=False, log_file=log_file)
    logging.getLogger("style_transfer.example").debug("hidden")
    logging.getLogger("style_transfer.example").info("shown")
    text = log_file.read_text(encoding="utf-8")
    assert "shown" in text and "hidden" not in text


def test_configuring_twice_does_not_duplicate_handlers(tmp_path):
    configure_logging(log_file=tmp_path / "a.log")
    logger = configure_logging(log_file=tmp_path / "b.log")
    assert len(logger.handlers) == 2


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert "0.1.0" in capsys.readouterr().out


def test_cli_without_command_prints_help(capsys):
    assert main([]) == 0
    assert "usage: style-transfer" in capsys.readouterr().out


def test_cli_reports_missing_data_as_an_error(tmp_path):
    assert main(["prepare-data", "--data-dir", str(tmp_path)]) == 1
