"""Tests for leakage-adjusted, time-respecting analysis outputs."""

from __future__ import annotations

import pandas as pd

from study.analysis.leakage_adjusted import (
    build_leakage_adjusted_outputs,
    historical_snapshot_builder,
)
from study.analysis.prop_consistency import build_threshold_hit_indicators


def _sample_clean_df() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for game_idx in range(1, 13):
        game_date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=game_idx)
        rows.extend(
            [
                {
                    "player_id": 1,
                    "player_name": "Player A",
                    "game_id": 3000 + game_idx,
                    "game_date": game_date,
                    "game_date_only": game_date.date(),
                    "player_team": "Team X",
                    "opponent_team": "Team Z",
                    "is_home": game_idx % 2,
                    "days_rest": 1,
                    "back_to_back": 1,
                    "rest_bucket": "1",
                    "season_phase": "mid_season",
                    "minutes_played": 35,
                    "pts": 22 + (game_idx % 2),
                    "ast": 6 + (game_idx % 2),
                    "reb": 7,
                    "fg3m": 3,
                    "stl": 1,
                },
                {
                    "player_id": 2,
                    "player_name": "Player B",
                    "game_id": 3000 + game_idx,
                    "game_date": game_date,
                    "game_date_only": game_date.date(),
                    "player_team": "Team X",
                    "opponent_team": "Team Z",
                    "is_home": game_idx % 2,
                    "days_rest": 1,
                    "back_to_back": 1,
                    "rest_bucket": "1",
                    "season_phase": "mid_season",
                    "minutes_played": 32,
                    "pts": 13,
                    "ast": 4,
                    "reb": 5,
                    "fg3m": 1,
                    "stl": 0,
                },
                {
                    "player_id": 3,
                    "player_name": "Player C",
                    "game_id": 3000 + game_idx,
                    "game_date": game_date,
                    "game_date_only": game_date.date(),
                    "player_team": "Team Z",
                    "opponent_team": "Team X",
                    "is_home": 0 if game_idx % 2 else 1,
                    "days_rest": 1,
                    "back_to_back": 1,
                    "rest_bucket": "1",
                    "season_phase": "mid_season",
                    "minutes_played": 34,
                    "pts": 18,
                    "ast": 5,
                    "reb": 8,
                    "fg3m": 2,
                    "stl": 1,
                },
            ]
        )
    return pd.DataFrame(rows)


def test_historical_snapshot_builder_excludes_cutoff_date() -> None:
    threshold_hits = build_threshold_hit_indicators(_sample_clean_df())
    cutoff = threshold_hits["game_date_only"].drop_duplicates().sort_values().iloc[5]
    snapshot = historical_snapshot_builder(threshold_hits, cutoff)

    assert not snapshot.empty
    assert snapshot["game_date_only"].max() < cutoff
    assert snapshot["game_date_only"].nunique() == 5


def test_build_leakage_adjusted_outputs_returns_practical_views() -> None:
    threshold_hits = build_threshold_hit_indicators(_sample_clean_df())
    outputs = build_leakage_adjusted_outputs(
        threshold_hits,
        top_n=5,
        max_evaluation_dates=5,
        min_history_rows=20,
    )

    assert {
        "candidate_legs_practical_view",
        "leakage_adjusted_screen_history",
        "leakage_adjusted_daily_summary",
    } == set(outputs.keys())
    assert not outputs["candidate_legs_practical_view"].empty
    assert not outputs["leakage_adjusted_daily_summary"].empty
    assert {"evaluation_date", "realized_hit_rate", "recommended_legs"}.issubset(
        outputs["leakage_adjusted_daily_summary"].columns
    )
