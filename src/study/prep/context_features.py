"""Context feature generation such as home/away and rest."""

from __future__ import annotations

import pandas as pd

from study.prep.schedule_context import add_schedule_state_features


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add study-friendly date breakdown columns."""
    result = df.copy()
    result["game_date_only"] = pd.to_datetime(result["game_date"], errors="coerce").dt.date
    result["day_of_week"] = pd.to_datetime(result["game_date"], errors="coerce").dt.day_name()
    result["month"] = pd.to_datetime(result["game_date"], errors="coerce").dt.month
    result["week"] = pd.to_datetime(result["game_date"], errors="coerce").dt.isocalendar().week.astype("Int64")
    return result


def add_home_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Create a consistent binary home indicator."""
    result = df.copy()
    if "home" in result.columns:
        if pd.api.types.is_bool_dtype(result["home"]):
            result["is_home"] = result["home"].astype(int)
        elif pd.api.types.is_numeric_dtype(result["home"]):
            result["is_home"] = result["home"].fillna(0).astype(int)
        else:
            lowered = result["home"].astype(str).str.strip().str.lower()
            result["is_home"] = lowered.isin({"true", "1", "yes", "y", "home", "h"}).astype(int)
    else:
        result["is_home"] = pd.NA
    return result


def add_rest_days(df: pd.DataFrame) -> pd.DataFrame:
    """Compute player rest days between appearances."""
    result = df.copy().sort_values(["player_id", "game_date"]).reset_index(drop=True)
    result["previous_game_date"] = result.groupby("player_id")["game_date"].shift(1)
    result["days_rest"] = (
        pd.to_datetime(result["game_date"]) - pd.to_datetime(result["previous_game_date"])
    ).dt.days

    median_rest = result["days_rest"].dropna().median()
    if pd.isna(median_rest):
        median_rest = 0
    result["days_rest"] = result["days_rest"].fillna(median_rest)
    result = result.drop(columns=["previous_game_date"])
    return result


def add_schedule_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add pragmatic schedule-context buckets used by later study stages."""
    result = df.copy()

    if "days_rest" in result.columns:
        result["back_to_back"] = (pd.to_numeric(result["days_rest"], errors="coerce") <= 1).astype(int)

        def _rest_bucket(value: object) -> str:
            if pd.isna(value):
                return "unknown"
            numeric = float(value)
            if numeric <= 0:
                return "0"
            if numeric <= 1:
                return "1"
            if numeric <= 2:
                return "2"
            if numeric <= 3:
                return "3"
            return "4_plus"

        result["rest_bucket"] = result["days_rest"].apply(_rest_bucket)
    else:
        result["back_to_back"] = pd.NA
        result["rest_bucket"] = "unknown"

    if "month" in result.columns:
        def _season_phase(month: object) -> str:
            if pd.isna(month):
                return "unknown"
            month_int = int(month)
            if month_int in {10, 11}:
                return "early_season"
            if month_int in {12, 1, 2}:
                return "mid_season"
            if month_int in {3, 4}:
                return "late_season"
            return "other"

        result["season_phase"] = result["month"].apply(_season_phase)
    else:
        result["season_phase"] = "unknown"

    return result


def add_basic_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the minimal context features needed for the descriptive study."""
    result = add_date_features(df)
    result = add_home_flag(result)
    result = add_rest_days(result)
    result = add_schedule_context_features(result)
    result = add_schedule_state_features(result)
    return result
