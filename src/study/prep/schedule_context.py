"""Schedule-state feature engineering for cross-game and regime analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _count_prior_games_within_days(dates: pd.Series, window_days: int) -> pd.Series:
    """Count prior games within a rolling window ending before each game."""
    timestamps = pd.to_datetime(dates, errors="coerce")
    counts: list[int] = []
    for idx, current_date in enumerate(timestamps):
        if pd.isna(current_date):
            counts.append(0)
            continue
        prior_dates = timestamps.iloc[:idx]
        in_window = ((current_date - prior_dates).dt.days <= window_days) & ((current_date - prior_dates).dt.days > 0)
        counts.append(int(in_window.sum()))
    return pd.Series(counts, index=dates.index, dtype="Int64")


def _compute_streak_flags(values: pd.Series, target_value: int) -> pd.Series:
    """Count consecutive occurrences of a target flag up to the current row."""
    streak = 0
    counts: list[int] = []
    for value in values.fillna(-1):
        if int(value) == target_value:
            streak += 1
            counts.append(streak)
        else:
            streak = 0
            counts.append(0)
    return pd.Series(counts, index=values.index, dtype="Int64")


def _bucket_game_density(count: object, high_cutoff: int, medium_cutoff: int) -> str:
    if pd.isna(count):
        return "unknown"
    value = int(count)
    if value >= high_cutoff:
        return "high_density"
    if value >= medium_cutoff:
        return "medium_density"
    return "low_density"


def _bucket_rest_differential(value: object) -> str:
    if pd.isna(value):
        return "unknown"
    numeric = float(value)
    if numeric <= -1:
        return "rest_disadvantage"
    if numeric >= 1:
        return "rest_advantage"
    return "rest_neutral"


def add_schedule_state_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add player-level and team-level schedule-state features."""
    result = df.copy()
    if result.empty or "game_date" not in result.columns:
        return result

    result = result.sort_values(["player_id", "game_date"]).reset_index(drop=True)

    if "is_home" in result.columns:
        result["road_trip_phase"] = (
            result.groupby("player_id", group_keys=False)["is_home"]
            .apply(lambda series: _compute_streak_flags(1 - pd.to_numeric(series, errors="coerce").fillna(0).astype(int), 1))
            .astype("Int64")
        )
        result["home_stand_phase"] = (
            result.groupby("player_id", group_keys=False)["is_home"]
            .apply(lambda series: _compute_streak_flags(pd.to_numeric(series, errors="coerce").fillna(0).astype(int), 1))
            .astype("Int64")
        )
    else:
        result["road_trip_phase"] = pd.NA
        result["home_stand_phase"] = pd.NA

    result["workload_games_last_7d"] = (
        result.groupby("player_id", group_keys=False)["game_date"]
        .apply(lambda series: _count_prior_games_within_days(series, 7))
        .astype("Int64")
    )
    result["workload_games_last_14d"] = (
        result.groupby("player_id", group_keys=False)["game_date"]
        .apply(lambda series: _count_prior_games_within_days(series, 14))
        .astype("Int64")
    )
    result["game_density_7d_bucket"] = result["workload_games_last_7d"].apply(
        lambda value: _bucket_game_density(value, high_cutoff=4, medium_cutoff=2)
    )
    result["game_density_14d_bucket"] = result["workload_games_last_14d"].apply(
        lambda value: _bucket_game_density(value, high_cutoff=7, medium_cutoff=4)
    )

    team_game_df = (
        result.groupby(["game_id", "player_team", "opponent_team"], as_index=False)
        .agg(
            game_date=("game_date", "min"),
            team_is_home=("is_home", "median"),
            team_days_rest=("days_rest", "median"),
        )
        .sort_values(["player_team", "game_date"])
        .reset_index(drop=True)
    )

    team_game_df["team_road_trip_phase"] = (
        team_game_df.groupby("player_team", group_keys=False)["team_is_home"]
        .apply(lambda series: _compute_streak_flags(1 - pd.to_numeric(series, errors="coerce").fillna(0).astype(int), 1))
        .astype("Int64")
    )
    team_game_df["team_home_stand_phase"] = (
        team_game_df.groupby("player_team", group_keys=False)["team_is_home"]
        .apply(lambda series: _compute_streak_flags(pd.to_numeric(series, errors="coerce").fillna(0).astype(int), 1))
        .astype("Int64")
    )
    team_game_df["team_games_last_7d"] = (
        team_game_df.groupby("player_team", group_keys=False)["game_date"]
        .apply(lambda series: _count_prior_games_within_days(series, 7))
        .astype("Int64")
    )
    team_game_df["team_games_last_14d"] = (
        team_game_df.groupby("player_team", group_keys=False)["game_date"]
        .apply(lambda series: _count_prior_games_within_days(series, 14))
        .astype("Int64")
    )

    opponent_rest_df = team_game_df[["game_id", "player_team", "team_days_rest"]].rename(
        columns={
            "player_team": "opponent_team",
            "team_days_rest": "opponent_team_days_rest",
        }
    )
    team_game_df = team_game_df.merge(
        opponent_rest_df,
        on=["game_id", "opponent_team"],
        how="left",
    )
    team_game_df["rest_differential"] = team_game_df["team_days_rest"] - team_game_df["opponent_team_days_rest"]
    team_game_df["rest_differential_bucket"] = team_game_df["rest_differential"].apply(_bucket_rest_differential)

    merge_cols = [
        "game_id",
        "player_team",
        "opponent_team",
        "team_road_trip_phase",
        "team_home_stand_phase",
        "team_games_last_7d",
        "team_games_last_14d",
        "team_days_rest",
        "opponent_team_days_rest",
        "rest_differential",
        "rest_differential_bucket",
    ]
    result = result.merge(team_game_df[merge_cols], on=["game_id", "player_team", "opponent_team"], how="left")
    return result


def schedule_context_builder(df: pd.DataFrame) -> pd.DataFrame:
    """Public builder entry point for reusable schedule-context features."""
    return add_schedule_state_features(df)
