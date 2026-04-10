"""Tests for player and team descriptive aggregation."""

from __future__ import annotations

import pandas as pd

from study.analysis.player_analysis import aggregate_by_player
from study.analysis.team_analysis import aggregate_by_team


def _sample_clean_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_name": ["Nikola Jokic", "Nikola Jokic", "Luka Doncic", "Luka Doncic"],
            "player_id": [1, 1, 2, 2],
            "game_id": [11, 12, 21, 22],
            "player_team": ["Denver Nuggets", "Denver Nuggets", "Dallas Mavericks", "Dallas Mavericks"],
            "game_date": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-01", "2024-01-04"]),
            "pts": [30, 28, 33, 31],
            "ast": [10, 9, 8, 11],
            "reb": [12, 11, 9, 10],
            "fg3m": [2, 1, 4, 5],
            "stl": [1, 2, 1, 1],
            "blk": [1, 1, 0, 0],
            "tov": [3, 2, 4, 5],
            "minutes_played": [35, 34, 37, 38],
            "FG_PCT": [0.60, 0.58, 0.49, 0.51],
            "FG3_PCT": [0.40, 0.25, 0.44, 0.50],
            "FT_PCT": [0.80, 0.83, 0.88, 0.90],
            "win": [True, False, True, True],
            "is_home": [1, 0, 1, 0],
            "plus_minus": [8, -2, 7, 10],
        }
    )


def test_aggregate_by_player_returns_expected_metrics() -> None:
    player_agg = aggregate_by_player(_sample_clean_df(), min_games=1)

    assert set(player_agg["player_name"]) == {"Nikola Jokic", "Luka Doncic"}
    assert "PPG" in player_agg.columns
    assert "PTS_AST_REB" in player_agg.columns


def test_aggregate_by_team_returns_ranked_rows() -> None:
    team_agg = aggregate_by_team(_sample_clean_df())

    assert set(team_agg["player_team"]) == {"Denver Nuggets", "Dallas Mavericks"}
    assert "win_rate" in team_agg.columns
