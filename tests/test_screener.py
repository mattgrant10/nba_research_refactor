"""Tests for the probability-based screening outputs."""

from __future__ import annotations

import pandas as pd

from study.analysis.dependencies import build_dependence_outputs
from study.analysis.inference import build_inference_outputs
from study.analysis.prop_consistency import build_reliability_outputs, build_threshold_hit_indicators
from study.modeling.screener import build_screening_outputs


def _sample_clean_df() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for game_idx in range(1, 11):
        game_date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=game_idx)
        rows.extend(
            [
                {
                    "player_id": 1,
                    "player_name": "Player A",
                    "game_id": 2000 + game_idx,
                    "game_date": game_date,
                    "game_date_only": game_date.date(),
                    "player_team": "Team X",
                    "opponent_team": "Team Z",
                    "is_home": game_idx % 2,
                    "days_rest": 1 if game_idx % 2 else 2,
                    "back_to_back": 1 if game_idx % 2 else 0,
                    "rest_bucket": "1" if game_idx % 2 else "2",
                    "season_phase": "mid_season",
                    "minutes_played": 35,
                    "pts": 24,
                    "ast": 8,
                    "reb": 7,
                    "fg3m": 3,
                    "stl": 2,
                },
                {
                    "player_id": 2,
                    "player_name": "Player B",
                    "game_id": 2000 + game_idx,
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
                    "pts": 16,
                    "ast": 5,
                    "reb": 6,
                    "fg3m": 2,
                    "stl": 1,
                },
                {
                    "player_id": 3,
                    "player_name": "Player C",
                    "game_id": 2000 + game_idx,
                    "game_date": game_date,
                    "game_date_only": game_date.date(),
                    "player_team": "Team Z",
                    "opponent_team": "Team X",
                    "is_home": 0 if game_idx % 2 else 1,
                    "days_rest": 1 if game_idx % 2 else 2,
                    "back_to_back": 1 if game_idx % 2 else 0,
                    "rest_bucket": "1" if game_idx % 2 else "2",
                    "season_phase": "mid_season",
                    "minutes_played": 34,
                    "pts": 20,
                    "ast": 4,
                    "reb": 8,
                    "fg3m": 2,
                    "stl": 1,
                },
            ]
        )
    return pd.DataFrame(rows)


def test_build_screening_outputs_returns_leg_and_pair_tables() -> None:
    clean_df = _sample_clean_df()
    threshold_hits = build_threshold_hit_indicators(clean_df)
    reliability_outputs = build_reliability_outputs(threshold_hits)
    dependence_outputs = build_dependence_outputs(clean_df, threshold_hits)
    inference_outputs = build_inference_outputs(threshold_hits, dependence_outputs)

    screening_outputs = build_screening_outputs(
        reliability_outputs=reliability_outputs,
        dependence_outputs=dependence_outputs,
        inference_outputs=inference_outputs,
    )

    assert {"candidate_legs", "candidate_pairs"} == set(screening_outputs.keys())
    assert not screening_outputs["candidate_legs"].empty
    assert {"screen_rank", "leg_label", "player_team", "screen_probability", "screen_score", "Adjusted Score"}.issubset(
        screening_outputs["candidate_legs"].columns
    )
    assert not screening_outputs["candidate_pairs"].empty
    assert {"combination_rank", "screen_joint_probability", "dependence_profile", "combination_score"}.issubset(
        screening_outputs["candidate_pairs"].columns
    )
