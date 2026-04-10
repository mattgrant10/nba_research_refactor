"""Tests for PlayerStatistics standardization."""

from __future__ import annotations

import pandas as pd

from study.prep.standardize_columns import standardize_player_stats_columns


def test_standardize_player_stats_columns_creates_core_fields() -> None:
    raw_df = pd.DataFrame(
        {
            "personId": [1],
            "gameId": [1001],
            "gameDateTimeEst": ["2024-01-01"],
            "firstName": ["Nikola"],
            "lastName": ["Jokic"],
            "playerteamCity": ["Denver"],
            "playerteamName": ["Nuggets"],
            "opponentteamCity": ["Boston"],
            "opponentteamName": ["Celtics"],
            "points": [30],
            "assists": [11],
            "reboundsTotal": [13],
            "threePointersMade": [2],
            "numMinutes": [35],
            "home": [True],
            "win": [True],
        }
    )

    standardized = standardize_player_stats_columns(raw_df)

    assert standardized.loc[0, "player_name"] == "Nikola Jokic"
    assert standardized.loc[0, "player_team"] == "Denver Nuggets"
    assert standardized.loc[0, "opponent_team"] == "Boston Celtics"
    assert standardized.loc[0, "pts"] == 30
