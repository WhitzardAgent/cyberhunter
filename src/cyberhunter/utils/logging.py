"""Logging setup using rich + Python logging."""

import logging
import sys

from rich.logging import RichHandler


def setup_logging(level: str = "INFO", name: str = "cyberhunter") -> logging.Logger:
    """Configure rich-based logging for cyberhunter."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = RichHandler(
        rich_tracebacks=True,
        show_path=False,
        markup=True,
        console=console_if_available(),
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger


def console_if_available():
    """Get a rich Console if available, else None (uses default)."""
    try:
        from rich.console import Console
        return Console(stderr=True)
    except Exception:
        return None


def get_logger(name: str = "cyberhunter") -> logging.Logger:
    """Get or create a logger."""
    return logging.getLogger(name)
