"""Game-level cleaning for raw player-stat datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from study.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from study.prep.context_features import add_basic_context_features
from study.prep.standardize_columns import standardize_player_stats_columns


def _parse_minutes_series(series: pd.Series) -> pd.Series:
    """Parse minutes from numeric or MM:SS-style values."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    text = series.astype(str).str.strip()
    as_numeric = pd.to_numeric(text, errors="coerce")
    parsed = as_numeric.copy()

    mask = text.str.contains(":", na=False)
    if mask.any():
        parts = text[mask].str.split(":", expand=True)
        minutes = pd.to_numeric(parts[0], errors="coerce")
        seconds = pd.to_numeric(parts[1], errors="coerce")
        parsed.loc[mask] = minutes + (seconds / 60.0)

    return parsed


def _filter_regular_season(df: pd.DataFrame) -> pd.DataFrame:
    """Keep regular-season rows only when a game-type column is available."""
    if "game_type" not in df.columns:
        return df

    game_type = df["game_type"]
    if pd.api.types.is_numeric_dtype(game_type):
        return df[game_type.fillna(-1).astype(int) == 2].copy()

    lowered = game_type.astype(str).str.strip().str.lower()
    regular_values = {"2", "regular", "regular season", "reg"}
    return df[lowered.isin(regular_values)].copy()


def clean_player_stats_dataframe(
    standardized_df: pd.DataFrame,
    min_minutes: float = 5.0,
) -> pd.DataFrame:
    """Clean the standardized player dataframe and derive core study fields."""
    df = standardized_df.copy()

    df = _filter_regular_season(df)
    df = df.drop_duplicates(subset=["player_id", "game_id"]).copy()

    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce")
    df["minutes_played"] = _parse_minutes_series(df["minutes"])

    df = add_basic_context_features(df)

    if {"fgm", "fga"}.issubset(df.columns):
        df["FG_PCT"] = np.where(df["fga"] > 0, df["fgm"] / df["fga"], 0.0)
    if {"fg3m", "fg3a"}.issubset(df.columns):
        df["FG3_PCT"] = np.where(df["fg3a"] > 0, df["fg3m"] / df["fg3a"], 0.0)
    if {"ftm", "fta"}.issubset(df.columns):
        df["FT_PCT"] = np.where(df["fta"] > 0, df["ftm"] / df["fta"], 0.0)

    for stat_col, new_col in [("pts", "PTS_PER_MIN"), ("ast", "AST_PER_MIN"), ("reb", "REB_PER_MIN")]:
        if stat_col in df.columns:
            df[new_col] = np.where(df["minutes_played"] > 0, df[stat_col] / df["minutes_played"], 0.0)

    if min_minutes is not None:
        df = df[df["minutes_played"].fillna(0) >= min_minutes].copy()

    df = df.dropna(subset=["player_id", "game_id", "game_date", "player_name"]).copy()
    df = df.sort_values(["game_date", "player_name"]).reset_index(drop=True)
    return df


def build_clean_player_games(raw_df: pd.DataFrame, min_minutes: float = 5.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create both standardized and cleaned player-game datasets."""
    standardized_df = standardize_player_stats_columns(raw_df)
    cleaned_df = clean_player_stats_dataframe(standardized_df, min_minutes=min_minutes)
    return standardized_df, cleaned_df


def save_dataframe_artifact(df: pd.DataFrame, path: Path) -> Path:
    """Persist a dataframe with parquet-first output and CSV fallback."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
        return path
    except Exception:
        fallback = path.with_suffix(".csv")
        df.to_csv(fallback, index=False)
        return fallback


def save_player_game_artifacts(
    standardized_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    interim_path: Path | None = None,
    processed_path: Path | None = None,
) -> dict[str, Path]:
    """Save the first-stage standardized and cleaned player-game datasets."""
    standardized_path = interim_path or INTERIM_DATA_DIR / "player_games_standardized.parquet"
    cleaned_path = processed_path or PROCESSED_DATA_DIR / "player_games_cleaned.parquet"
    return {
        "standardized": save_dataframe_artifact(standardized_df, standardized_path),
        "cleaned": save_dataframe_artifact(cleaned_df, cleaned_path),
    }
