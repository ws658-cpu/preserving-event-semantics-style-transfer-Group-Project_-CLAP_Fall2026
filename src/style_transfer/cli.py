"""Command-line interface: ``style-transfer <command> [options]``.

Commands are registered in ``build_parser``. Each later phase of the project
adds its commands there.
"""

import argparse
import logging
import sys

from . import __version__
from .logging_setup import configure_logging

logger = logging.getLogger(__name__)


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
    parser.add_subparsers(dest="command", metavar="<command>")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: Arguments to parse; ``None`` means the real command line.

    Returns:
        The process exit code (0 on success).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(verbose=args.verbose, log_file=args.log_file)
    if args.command is None:
        parser.print_help()
        return 0
    logger.debug("running command %s", args.command)
    return 0


if __name__ == "__main__":
    sys.exit(main())
