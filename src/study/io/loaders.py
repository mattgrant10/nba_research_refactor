"""Dataset loading entry points."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from study.config import RAW_DATA_DIR
from study.io.schema import RAW_PLAYER_STATS_REQUIRED_COLUMNS
from study.reporting.logging_utils import get_logger


logger = get_logger(__name__)


class DataLoadError(RuntimeError):
    """Raised when a required source dataset cannot be loaded."""


@dataclass(slots=True)
class LoadedDataset:
    """Container for raw loaded datasets and source metadata."""

    path: Path
    dataframe: pd.DataFrame


def discover_player_stats_file(raw_dir: Path = RAW_DATA_DIR) -> Path | None:
    """Discover the most likely raw player-box-score source file."""
    preferred_names = [
        "raw_nba_box_score_04.2026.csv",
        "raw_nba_box_score_04.2026.xlsx",
        "PlayerStatistics_2018_2025.csv",
        "PlayerStatistics_2018_2025.xlsx",
        "PlayerStatistics_2024_2025.csv",
        "PlayerStatistics_2024_2025.xlsx",
        "PlayerStatistics_2025-2026_Feb.csv",
        "PlayerStatistics_2025-2026_Feb.xlsx",
        "PlayerStatistics.csv",
        "PlayerStatistics.xlsx",
    ]

    for name in preferred_names:
        candidate = raw_dir / name
        if candidate.exists():
            return candidate

    discovered = sorted(raw_dir.glob("PlayerStatistics*"))
    if discovered:
        return discovered[0]

    discovered = sorted(raw_dir.glob("raw_nba_box_score*"))
    return discovered[0] if discovered else None


def _read_player_stats_file(path: Path) -> pd.DataFrame:
    """Read a PlayerStatistics source file based on file extension."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise DataLoadError(f"Unsupported file type for player stats dataset: {path.suffix}")


def load_raw_player_stats(path: Path | str | None = None) -> LoadedDataset:
    """Load the raw player-box-score dataset used as the canonical study input."""
    source_path = Path(path) if path is not None else discover_player_stats_file()
    if source_path is None:
        raise DataLoadError(
            "No raw player statistics dataset found in data/raw. "
            "Expected a file such as raw_nba_box_score_04.2026.csv or PlayerStatistics_2018_2025.csv."
        )

    logger.info("Loading raw player statistics from %s", source_path)
    df = _read_player_stats_file(source_path)
    logger.info("Loaded %s rows x %s columns", f"{len(df):,}", len(df.columns))

    missing = set(RAW_PLAYER_STATS_REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise DataLoadError(
            "Raw PlayerStatistics dataset is missing required columns: "
            + ", ".join(sorted(missing))
        )

    return LoadedDataset(path=source_path, dataframe=df)
