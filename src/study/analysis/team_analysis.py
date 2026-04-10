"""Team-level descriptive analysis."""

from __future__ import annotations

import pandas as pd


def aggregate_by_team(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned game-level data into team-level descriptive rows."""
    aggregation_map = {
        "total_player_games": ("game_id", "count"),
        "avg_PTS": ("pts", "mean"),
        "avg_AST": ("ast", "mean"),
        "avg_REB": ("reb", "mean"),
        "avg_3PM": ("fg3m", "mean"),
        "avg_STL": ("stl", "mean"),
        "avg_BLK": ("blk", "mean"),
        "avg_TOV": ("tov", "mean"),
        "avg_FG_PCT": ("FG_PCT", "mean"),
        "avg_FG3_PCT": ("FG3_PCT", "mean"),
        "win_rate": ("win", "mean"),
        "avg_plus_minus": ("plus_minus", "mean"),
        "unique_players": ("player_id", "nunique"),
    }

    available_aggs = {
        out_col: spec
        for out_col, spec in aggregation_map.items()
        if spec[0] in df.columns
    }

    team_agg = (
        df.groupby("player_team")
        .agg(**available_aggs)
        .reset_index()
    )

    numeric_cols = team_agg.select_dtypes(include="number").columns
    team_agg[numeric_cols] = team_agg[numeric_cols].round(2)

    if "win_rate" in team_agg.columns:
        team_agg = team_agg.sort_values("win_rate", ascending=False).reset_index(drop=True)

    return team_agg


def build_team_leaderboard(team_agg: pd.DataFrame) -> pd.DataFrame:
    """Return the full team table in ranked order for console display."""
    return team_agg.reset_index(drop=True)
