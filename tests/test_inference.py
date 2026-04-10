"""Tests for the inferential layer."""

from __future__ import annotations

import pandas as pd

from study.analysis.dependencies import build_dependence_outputs
from study.analysis.inference import build_inference_outputs
from study.analysis.prop_consistency import build_threshold_hit_indicators


def _sample_clean_df() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for game_idx in range(1, 9):
        game_date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=game_idx)
        rows.extend(
            [
                {
                    "player_id": 1,
                    "player_name": "Player A",
                    "game_id": 1000 + game_idx,
                    "game_date": game_date,
                    "game_date_only": game_date.date(),
                    "player_team": "Team X",
                    "opponent_team": "Team Z",
                    "is_home": game_idx % 2,
                    "days_rest": 1 if game_idx % 2 else 2,
                    "back_to_back": 1 if game_idx % 2 else 0,
                    "rest_bucket": "1" if game_idx % 2 else "2",
                    "season_phase": "mid_season",
                    "minutes_played": 34,
                    "pts": 25,
                    "ast": 7,
                    "reb": 8,
                    "fg3m": 3,
                    "stl": 2,
                },
                {
                    "player_id": 2,
                    "player_name": "Player B",
                    "game_id": 1000 + game_idx,
                    "game_date": game_date,
                    "game_date_only": game_date.date(),
                    "player_team": "Team X",
                    "opponent_team": "Team Z",
                    "is_home": game_idx % 2,
                    "days_rest": 1 if game_idx % 2 else 2,
                    "back_to_back": 1 if game_idx % 2 else 0,
                    "rest_bucket": "1" if game_idx % 2 else "2",
                    "season_phase": "mid_season",
                    "minutes_played": 32,
                    "pts": 10 + (game_idx % 3),
                    "ast": 3,
                    "reb": 5,
                    "fg3m": 1,
                    "stl": 0,
                },
                {
                    "player_id": 3,
                    "player_name": "Player C",
                    "game_id": 1000 + game_idx,
                    "game_date": game_date,
                    "game_date_only": game_date.date(),
                    "player_team": "Team Z",
                    "opponent_team": "Team X",
                    "is_home": 0 if game_idx % 2 else 1,
                    "days_rest": 1 if game_idx % 2 else 2,
                    "back_to_back": 1 if game_idx % 2 else 0,
                    "rest_bucket": "1" if game_idx % 2 else "2",
                    "season_phase": "mid_season",
                    "minutes_played": 35,
                    "pts": 18,
                    "ast": 4,
                    "reb": 7,
                    "fg3m": 2,
                    "stl": 1,
                },
            ]
        )
    return pd.DataFrame(rows)


def test_build_inference_outputs_returns_expected_tables() -> None:
    clean_df = _sample_clean_df()
    threshold_hits = build_threshold_hit_indicators(clean_df)
    dependence_outputs = build_dependence_outputs(clean_df, threshold_hits)
    outputs = build_inference_outputs(threshold_hits, dependence_outputs)

    assert {
        "player_vs_family_baseline",
        "pair_vs_independence",
        "regime_shift_tests",
    } == set(outputs.keys())
    assert not outputs["player_vs_family_baseline"].empty
    assert {"p_value", "fdr_q_value", "hit_rate_delta", "significant_at_05"}.issubset(
        outputs["player_vs_family_baseline"].columns
    )
    assert not outputs["pair_vs_independence"].empty
    assert {"p_value", "fdr_q_value", "significant_at_05"}.issubset(outputs["pair_vs_independence"].columns)
