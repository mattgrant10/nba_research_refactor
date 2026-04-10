"""Column normalization and naming conversions."""

from __future__ import annotations

import pandas as pd

from study.io.schema import (
    RAW_PLAYER_STATS_COLUMN_MAP,
    STANDARD_BOOLEAN_COLUMNS,
    STANDARD_NUMERIC_COLUMNS,
    STANDARD_PLAYER_STATS_REQUIRED_COLUMNS,
)


def standardize_player_stats_columns(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw PlayerStatistics columns into the canonical study schema."""
    df = raw_df.copy().rename(columns=RAW_PLAYER_STATS_COLUMN_MAP)

    if "player_name" not in df.columns and {"first_name", "last_name"}.issubset(df.columns):
        df["player_name"] = (
            df["first_name"].fillna("").astype(str).str.strip()
            + " "
            + df["last_name"].fillna("").astype(str).str.strip()
        ).str.strip()

    if {"team_city", "team_name"}.issubset(df.columns):
        df["player_team"] = (
            df["team_city"].fillna("").astype(str).str.strip()
            + " "
            + df["team_name"].fillna("").astype(str).str.strip()
        ).str.strip()

    if {"opponent_team_city", "opponent_team_name"}.issubset(df.columns):
        df["opponent_team"] = (
            df["opponent_team_city"].fillna("").astype(str).str.strip()
            + " "
            + df["opponent_team_name"].fillna("").astype(str).str.strip()
        ).str.strip()

    if "game_date" in df.columns:
        df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce")

    for col in STANDARD_NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in STANDARD_BOOLEAN_COLUMNS:
        if col in df.columns:
            if pd.api.types.is_bool_dtype(df[col]):
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(0).astype(int).astype(bool)
            else:
                lowered = df[col].astype(str).str.strip().str.lower()
                df[col] = lowered.isin({"true", "1", "yes", "y", "home", "win"})

    missing = set(STANDARD_PLAYER_STATS_REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            "Standardized player dataset is missing required columns: "
            + ", ".join(sorted(missing))
        )

    return df
