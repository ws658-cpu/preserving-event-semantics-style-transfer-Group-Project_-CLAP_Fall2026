"""Command-line interface: ``style-transfer <command> [options]``.

Commands are registered in ``build_parser`` and carried out by the matching
``cmd_*`` function.
"""

import argparse
import logging
import sys
from pathlib import Path

from . import __version__
from .logging_setup import configure_logging

logger = logging.getLogger(__name__)


def cmd_download_data(args: argparse.Namespace) -> int:
    """Download the data files from Google Drive and verify them.

    Args:
        args: Parsed arguments (``data_dir``, ``force``).

    Returns:
        The exit code.
    """
    from .data import DataPaths
    from .download import download_data

    paths = DataPaths(Path(args.data_dir))
    download_data(paths.raw_dir, force=args.force)
    logger.info("data ready in %s", paths.raw_dir)
    return 0


def cmd_prepare_data(args: argparse.Namespace) -> int:
    """Validate the downloaded data and export the gold annotations.

    Args:
        args: Parsed arguments (``data_dir``).

    Returns:
        The exit code.
    """
    from .data import DataPaths, prepare_data

    for line in prepare_data(DataPaths(Path(args.data_dir))):
        logger.info(line)
    return 0


def cmd_show_prompt(args: argparse.Namespace) -> int:
    """Print the exact prompt for a passage, strategy, and stage.

    Args:
        args: Parsed arguments (``text``, ``strategy``, ``stage``, ``style``,
            ``plan_file``, ``prompt_version``).

    Returns:
        The exit code.
    """
    from .prompts import PromptSet

    plan = Path(args.plan_file).read_text(encoding="utf-8") if args.plan_file else None
    prompts = PromptSet(args.prompt_version)
    print(prompts.render(args.strategy, args.stage, args.text, args.style, plan), end="")
    return 0


def cmd_verify_prompts(args: argparse.Namespace) -> int:
    """Check that a prompt version is frozen and unchanged.

    Args:
        args: Parsed arguments (``prompt_version``).

    Returns:
        The exit code.
    """
    from .prompts import PromptSet

    PromptSet(args.prompt_version).verify_frozen()
    return 0


def cmd_freeze_prompts(args: argparse.Namespace) -> int:
    """Freeze a prompt version.

    Args:
        args: Parsed arguments (``prompt_version``, ``note``).

    Returns:
        The exit code.
    """
    from .prompts import freeze_version

    logger.info("freeze record: %s", freeze_version(args.prompt_version, args.note))
    return 0


def cmd_check_plan(args: argparse.Namespace) -> int:
    """Check a saved strategy-C plan response and report the result.

    Args:
        args: Parsed arguments (``file``).

    Returns:
        0 if the plan is usable, 1 if it would trigger the fallback.
    """
    from .plans import validate_plan

    check = validate_plan(Path(args.file).read_text(encoding="utf-8"))
    logger.info(
        "valid: %s (JSON found in %s, %d events)", check.structure_valid, check.json_location, check.n_events
    )
    for error in check.errors:
        logger.error("%s", error)
    for warning in check.warnings:
        logger.warning("%s", warning)
    return 0 if check.structure_valid else 1


def cmd_status(args: argparse.Namespace) -> int:
    """Report the progress of a collection run and refresh its tables.

    Args:
        args: Parsed arguments (``model_key``, ``phase``, ``runs_dir``,
            ``data_dir``, ``prompt_version``).

    Returns:
        The exit code.
    """
    from .collection import CollectionRun
    from .data import DataPaths, load_sources

    sources = load_sources(DataPaths(Path(args.data_dir)).sources)
    run = CollectionRun(args.model_key, args.phase, sources, Path(args.runs_dir), args.prompt_version)
    run.log_summary()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with the global options and all commands.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="style-transfer",
        description="Meaning-preserving text style transfer: the tool and the experiment.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug messages")
    parser.add_argument("--log-file", help="also write log messages to this file")
    commands = parser.add_subparsers(dest="command", metavar="<command>")

    data_dir = argparse.ArgumentParser(add_help=False)
    data_dir.add_argument("--data-dir", default="data", help="data folder (default: data)")

    p = commands.add_parser(
        "download-data", parents=[data_dir], help="download the data from Google Drive and verify it"
    )
    p.add_argument("--force", action="store_true", help="download again even if verified copies exist")
    p.set_defaults(func=cmd_download_data)

    p = commands.add_parser(
        "prepare-data", parents=[data_dir], help="validate the data and export the gold annotations"
    )
    p.set_defaults(func=cmd_prepare_data)

    version = argparse.ArgumentParser(add_help=False)
    version.add_argument("--prompt-version", help="prompt version (default: the active one, v2)")

    p = commands.add_parser("show-prompt", parents=[version], help="print the exact prompt for a passage")
    p.add_argument("--text", required=True, help="the passage")
    p.add_argument("--strategy", choices=["A", "B", "C"], required=True)
    p.add_argument("--stage", choices=["plan", "rewrite", "fallback_rewrite"], default="rewrite")
    p.add_argument("--style", choices=["plain", "professional"], help="target style (rewrite stages)")
    p.add_argument("--plan-file", help="file holding the plan (B and C rewrite stages)")
    p.set_defaults(func=cmd_show_prompt)

    p = commands.add_parser(
        "verify-prompts", parents=[version], help="check that a prompt version is frozen and unchanged"
    )
    p.set_defaults(func=cmd_verify_prompts)

    p = commands.add_parser("freeze-prompts", help="freeze a prompt version before a test run")
    p.add_argument("--prompt-version", required=True)
    p.add_argument("--note", default="", help="why and when the version was frozen")
    p.set_defaults(func=cmd_freeze_prompts)

    p = commands.add_parser("check-plan", help="check a saved strategy-C plan response")
    p.add_argument("--file", required=True, help="text file with the model's full plan response")
    p.set_defaults(func=cmd_check_plan)

    p = commands.add_parser(
        "status", parents=[data_dir, version], help="show the progress of a run and refresh its tables"
    )
    p.add_argument("--model-key", required=True, help="the run's model name, for example gemini_api")
    p.add_argument("--phase", choices=["pilot", "dev", "test"], required=True)
    p.add_argument("--runs-dir", default="runs", help="folder holding the runs (default: runs)")
    p.set_defaults(func=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: Arguments to parse; ``None`` means the real command line.

    Returns:
        The process exit code (0 on success, 1 on a handled error).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(verbose=args.verbose, log_file=args.log_file)
    if args.command is None:
        parser.print_help()
        return 0
    logger.debug("running command %s", args.command)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
