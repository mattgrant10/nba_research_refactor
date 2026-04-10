"""Shared project paths and package-level configuration helpers."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "output"
LOGS_DIR = OUTPUT_DIR / "logs"
FIGURES_DIR = OUTPUT_DIR / "figures"
REPORTS_DIR = OUTPUT_DIR / "reports"
DEFAULT_CONSOLE_WIDTH = 100

PROJECT_DIRS = [
    CONFIG_DIR,
    DATA_DIR,
    RAW_DATA_DIR,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    OUTPUT_DIR,
    LOGS_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
]


def ensure_project_dirs() -> None:
    """Ensure expected project directories exist."""
    for path in PROJECT_DIRS:
        path.mkdir(parents=True, exist_ok=True)


ensure_project_dirs()
