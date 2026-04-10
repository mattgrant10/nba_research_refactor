"""Tests for contextual summaries and first-pass driver analysis."""

from __future__ import annotations

import pandas as pd

from study.analysis.prop_consistency import build_threshold_hit_indicators
from study.analysis.regime_analysis import build_driver_regime_outputs
from study.prep import schedule_context_builder
from study.prep.schedule_context import add_schedule_state_features
from study.analysis.temporal_analysis import (
    analyze_home_away_performance,
    analyze_temporal_trends,
    analyze_win_loss_performance,
)


def _sample_clean_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": [1, 1, 2, 2],
            "player_name": ["Player A", "Player A", "Player B", "Player B"],
            "game_id": [101, 102, 201, 202],
            "game_date": pd.to_datetime(["2024-10-20", "2024-12-15", "2025-03-01", "2025-04-01"]),
            "game_date_only": [
                pd.Timestamp("2024-10-20").date(),
                pd.Timestamp("2024-12-15").date(),
                pd.Timestamp("2025-03-01").date(),
                pd.Timestamp("2025-04-01").date(),
            ],
            "day_of_week": ["Sunday", "Sunday", "Saturday", "Tuesday"],
            "month": [10, 12, 3, 4],
            "season_phase": ["early_season", "mid_season", "late_season", "late_season"],
            "player_team": ["Team X", "Team X", "Team Y", "Team Y"],
            "opponent_team": ["Team Z", "Team Z", "Team Q", "Team Q"],
            "is_home": [1, 0, 1, 0],
            "win": [True, False, True, True],
            "days_rest": [1, 2, 0, 3],
            "back_to_back": [1, 0, 1, 0],
            "rest_bucket": ["1", "2", "0", "3"],
            "minutes_played": [32, 34, 30, 31],
            "pts": [20, 15, 25, 18],
            "ast": [6, 4, 7, 5],
            "reb": [8, 7, 9, 6],
            "fg3m": [2, 1, 3, 2],
            "stl": [1, 0, 2, 1],
            "FG_PCT": [0.55, 0.48, 0.60, 0.50],
            "FG3_PCT": [0.40, 0.25, 0.50, 0.33],
            "FT_PCT": [0.85, 0.78, 0.88, 0.80],
            "plus_minus": [6, -3, 8, 4],
        }
    )


def test_contextual_descriptive_tables_are_built() -> None:
    df = _sample_clean_df()
    assert not analyze_home_away_performance(df).empty
    assert not analyze_win_loss_performance(df).empty
    temporal = analyze_temporal_trends(df)
    assert {"day_of_week", "season_phase", "daily"}.issubset(temporal.keys())


def test_driver_regime_outputs_include_context_and_model_tables() -> None:
    threshold_hits = build_threshold_hit_indicators(_sample_clean_df())
    outputs = build_driver_regime_outputs(threshold_hits)

    assert "context_views" in outputs
    assert "driver_coefficients" in outputs
    assert "driver_metrics" in outputs


def test_schedule_state_features_are_added() -> None:
    schedule_df = add_schedule_state_features(_sample_clean_df())

    expected_columns = {
        "road_trip_phase",
        "home_stand_phase",
        "workload_games_last_7d",
        "workload_games_last_14d",
        "game_density_7d_bucket",
        "game_density_14d_bucket",
        "team_road_trip_phase",
        "team_home_stand_phase",
        "team_games_last_7d",
        "team_games_last_14d",
        "team_days_rest",
        "opponent_team_days_rest",
        "rest_differential",
        "rest_differential_bucket",
    }

    assert expected_columns.issubset(schedule_df.columns)


def test_schedule_context_builder_matches_direct_helper() -> None:
    sample_df = _sample_clean_df()
    direct_df = add_schedule_state_features(sample_df)
    builder_df = schedule_context_builder(sample_df)

    assert list(direct_df.columns) == list(builder_df.columns)
