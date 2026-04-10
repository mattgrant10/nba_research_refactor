"""Logging setup for console-first runs."""

from __future__ import annotations

import logging
from pathlib import Path

from study.config import LOGS_DIR


DEFAULT_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: int = logging.INFO,
    log_file: Path | None = None,
) -> None:
    """Configure console logging with optional file output."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format=DEFAULT_LOG_FORMAT,
        datefmt=DEFAULT_DATE_FORMAT,
        handlers=handlers,
        force=True,
    )


def setup_run_logging(
    run_name: str = "study_run",
    level: int = logging.INFO,
) -> Path:
    """Create a timestamp-free stable log file path for early development runs."""
    log_file = LOGS_DIR / f"{run_name}.log"
    setup_logging(level=level, log_file=log_file)
    return log_file


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger instance."""
    return logging.getLogger(name)
