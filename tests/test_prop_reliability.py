"""Tests for threshold construction and reliability summaries."""

from __future__ import annotations

import pandas as pd

from study.analysis.prop_consistency import (
    build_threshold_hit_indicators,
    summarize_player_threshold_reliability,
)


def _sample_clean_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": [1, 1, 1, 2, 2, 2],
            "player_name": ["Player A", "Player A", "Player A", "Player B", "Player B", "Player B"],
            "game_id": [101, 102, 103, 201, 202, 203],
            "game_date": pd.to_datetime(
                ["2024-01-01", "2024-01-03", "2024-01-05", "2024-01-01", "2024-01-03", "2024-01-05"]
            ),
            "game_date_only": [pd.Timestamp("2024-01-01").date(), pd.Timestamp("2024-01-03").date(), pd.Timestamp("2024-01-05").date(),
                               pd.Timestamp("2024-01-01").date(), pd.Timestamp("2024-01-03").date(), pd.Timestamp("2024-01-05").date()],
            "player_team": ["Team X", "Team X", "Team X", "Team Y", "Team Y", "Team Y"],
            "opponent_team": ["Team Z", "Team Z", "Team Z", "Team Q", "Team Q", "Team Q"],
            "is_home": [1, 0, 1, 0, 1, 0],
            "days_rest": [2, 2, 2, 2, 2, 2],
            "minutes_played": [30, 31, 32, 29, 30, 31],
            "pts": [15, 20, 25, 10, 12, 14],
            "ast": [4, 6, 8, 3, 5, 7],
            "reb": [5, 7, 9, 4, 6, 8],
            "fg3m": [1, 2, 3, 0, 1, 2],
            "stl": [1, 1, 2, 0, 1, 1],
        }
    )


def test_build_threshold_hit_indicators_creates_threshold_rows() -> None:
    threshold_hits = build_threshold_hit_indicators(_sample_clean_df())

    assert not threshold_hits.empty
    assert {"stat", "threshold", "hit", "prop_family"}.issubset(threshold_hits.columns)
    assert ((threshold_hits["stat"] == "pts") & (threshold_hits["threshold"] == 15)).any()


def test_player_threshold_reliability_contains_core_metrics() -> None:
    threshold_hits = build_threshold_hit_indicators(_sample_clean_df())
    reliability = summarize_player_threshold_reliability(threshold_hits)

    assert not reliability.empty
    assert {"sample_size", "hit_count", "raw_hit_rate", "wilson_lower_bound", "support_tier"}.issubset(reliability.columns)
