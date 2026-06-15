"""Structured logging setup for the application."""

import logging
import sys

from deep_research.config import get_settings

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging(level: str | None = None) -> None:
    """Configure root logging once for the whole application.

    Idempotent: calling this multiple times will not add duplicate handlers.
    """
    root = logging.getLogger()
    if root.handlers:
        return

    resolved_level = level or get_settings().log_level
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))

    root.setLevel(resolved_level)
    root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger, ensuring logging is configured."""
    configure_logging()
    return logging.getLogger(name)
