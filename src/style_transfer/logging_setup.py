"""Logging configuration shared by the command-line interface and the modules.

Every module creates its own logger with ``logging.getLogger(__name__)``. This
module decides where those messages go: the terminal always, and a log file
when one is requested.
"""

import logging
from pathlib import Path

LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def configure_logging(verbose: bool = False, log_file: str | Path | None = None) -> logging.Logger:
    """Configure the package logger.

    Args:
        verbose: Show DEBUG messages in addition to INFO and above.
        log_file: Optional path of a file that receives a copy of every message.
            Missing parent folders are created.

    Returns:
        The configured ``style_transfer`` logger.
    """
    logger = logging.getLogger("style_transfer")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter(LOG_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
