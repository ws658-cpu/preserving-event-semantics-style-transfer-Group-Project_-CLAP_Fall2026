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
