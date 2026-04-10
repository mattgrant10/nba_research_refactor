"""Temporal and trend analysis."""

from __future__ import annotations

import pandas as pd


def analyze_home_away_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Compare performance splits by home and away status."""
    if df.empty or "is_home" not in df.columns:
        return pd.DataFrame()

    agg_map = {
        "Games": ("game_id", "count"),
        "Avg PTS": ("pts", "mean"),
        "Avg AST": ("ast", "mean"),
        "Avg REB": ("reb", "mean"),
        "FG_PCT": ("FG_PCT", "mean"),
        "FG3_PCT": ("FG3_PCT", "mean"),
        "Win Rate": ("win", "mean"),
        "Avg +/-": ("plus_minus", "mean"),
    }
    available = {name: spec for name, spec in agg_map.items() if spec[0] in df.columns}
    result = df.groupby("is_home").agg(**available).reset_index()
    result["location"] = result["is_home"].map({0: "Away", 1: "Home"}).fillna("Unknown")
    numeric_cols = result.select_dtypes(include="number").columns
    result[numeric_cols] = result[numeric_cols].round(3)
    cols = ["location"] + [col for col in result.columns if col not in {"location", "is_home"}]
    return result[cols]


def analyze_win_loss_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Compare performance splits by win and loss state."""
    if df.empty or "win" not in df.columns:
        return pd.DataFrame()

    agg_map = {
        "Games": ("game_id", "count"),
        "Avg PTS": ("pts", "mean"),
        "Avg AST": ("ast", "mean"),
        "Avg REB": ("reb", "mean"),
        "FG_PCT": ("FG_PCT", "mean"),
        "FG3_PCT": ("FG3_PCT", "mean"),
        "Avg TOV": ("tov", "mean"),
        "Avg +/-": ("plus_minus", "mean"),
        "Avg STL": ("stl", "mean"),
        "Avg BLK": ("blk", "mean"),
    }
    available = {name: spec for name, spec in agg_map.items() if spec[0] in df.columns}
    result = df.groupby("win").agg(**available).reset_index()
    result["result"] = result["win"].map({False: "Loss", True: "Win", 0: "Loss", 1: "Win"}).fillna("Unknown")
    numeric_cols = result.select_dtypes(include="number").columns
    result[numeric_cols] = result[numeric_cols].round(3)
    cols = ["result"] + [col for col in result.columns if col not in {"result", "win"}]
    return result[cols]


def analyze_temporal_trends(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build practical temporal summary tables."""
    outputs: dict[str, pd.DataFrame] = {}
    if df.empty:
        return outputs

    if "day_of_week" in df.columns:
        agg_map = {
            "Games": ("game_id", "count"),
            "Avg PTS": ("pts", "mean"),
            "Avg AST": ("ast", "mean"),
            "Avg REB": ("reb", "mean"),
            "Win Rate": ("win", "mean"),
        }
        available = {name: spec for name, spec in agg_map.items() if spec[0] in df.columns}
        day_stats = df.groupby("day_of_week").agg(**available).reset_index()
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        day_stats["day_order"] = day_stats["day_of_week"].apply(lambda value: day_order.index(value) if value in day_order else 99)
        day_stats = day_stats.sort_values("day_order").drop(columns=["day_order"]).reset_index(drop=True)
        numeric_cols = day_stats.select_dtypes(include="number").columns
        day_stats[numeric_cols] = day_stats[numeric_cols].round(2)
        outputs["day_of_week"] = day_stats

    if "season_phase" in df.columns:
        agg_map = {
            "Games": ("game_id", "count"),
            "Avg PTS": ("pts", "mean"),
            "Avg AST": ("ast", "mean"),
            "Avg REB": ("reb", "mean"),
            "Win Rate": ("win", "mean"),
        }
        available = {name: spec for name, spec in agg_map.items() if spec[0] in df.columns}
        phase_stats = df.groupby("season_phase").agg(**available).reset_index()
        numeric_cols = phase_stats.select_dtypes(include="number").columns
        phase_stats[numeric_cols] = phase_stats[numeric_cols].round(2)
        outputs["season_phase"] = phase_stats

    if "game_date_only" in df.columns:
        agg_map = {
            "Games": ("game_id", "count"),
            "Avg PTS": ("pts", "mean"),
            "Avg AST": ("ast", "mean"),
            "Avg REB": ("reb", "mean"),
            "Win Rate": ("win", "mean"),
        }
        available = {name: spec for name, spec in agg_map.items() if spec[0] in df.columns}
        daily_stats = df.groupby("game_date_only").agg(**available).reset_index()
        numeric_cols = daily_stats.select_dtypes(include="number").columns
        daily_stats[numeric_cols] = daily_stats[numeric_cols].round(2)
        outputs["daily"] = daily_stats

    return outputs
