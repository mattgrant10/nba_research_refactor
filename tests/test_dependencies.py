"""Tests for the first-pass dependence layer."""

from __future__ import annotations

import pandas as pd

from study.analysis.dependencies import (
    build_dependence_outputs,
    build_pair_events,
    build_raw_value_pair_events,
)
from study.analysis.prop_consistency import build_threshold_hit_indicators


def _sample_clean_df() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "player_id": [1, 2, 3, 4, 1, 2, 3, 4],
            "player_name": ["Player A", "Player B", "Player C", "Player D"] * 2,
            "game_id": [1001, 1001, 1001, 2001, 1002, 1002, 1002, 2002],
            "game_date": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-01",
                    "2024-01-03",
                    "2024-01-03",
                    "2024-01-03",
                    "2024-01-03",
                ]
            ),
            "game_date_only": [
                pd.Timestamp("2024-01-01").date(),
                pd.Timestamp("2024-01-01").date(),
                pd.Timestamp("2024-01-01").date(),
                pd.Timestamp("2024-01-01").date(),
                pd.Timestamp("2024-01-03").date(),
                pd.Timestamp("2024-01-03").date(),
                pd.Timestamp("2024-01-03").date(),
                pd.Timestamp("2024-01-03").date(),
            ],
            "player_team": ["Team X", "Team X", "Team Z", "Team Q", "Team X", "Team X", "Team Z", "Team Q"],
            "opponent_team": ["Team Z", "Team Z", "Team X", "Team R", "Team Z", "Team Z", "Team X", "Team R"],
            "is_home": [1, 1, 0, 1, 0, 0, 1, 0],
            "days_rest": [1, 1, 1, 1, 2, 2, 2, 2],
            "back_to_back": [1, 1, 1, 1, 0, 0, 0, 0],
            "rest_bucket": ["1", "1", "1", "1", "2", "2", "2", "2"],
            "season_phase": ["mid_season"] * 8,
            "minutes_played": [32, 31, 33, 30, 34, 32, 35, 29],
            "pts": [20, 18, 22, 15, 24, 17, 26, 13],
            "ast": [6, 5, 4, 3, 7, 6, 5, 2],
            "reb": [7, 6, 8, 5, 8, 7, 9, 4],
            "fg3m": [2, 1, 3, 1, 3, 2, 4, 0],
            "stl": [1, 1, 2, 0, 2, 1, 2, 1],
        }
    )
    return df


def test_build_pair_events_creates_multiple_relation_types() -> None:
    threshold_hits = build_threshold_hit_indicators(_sample_clean_df())
    pair_events = build_pair_events(threshold_hits)

    assert not pair_events.empty
    assert {"same_player", "teammates", "opponents", "cross_game_context"}.intersection(set(pair_events["relation_type"]))


def test_dependence_outputs_include_core_metrics() -> None:
    clean_df = _sample_clean_df()
    threshold_hits = build_threshold_hit_indicators(clean_df)
    outputs = build_dependence_outputs(clean_df, threshold_hits)

    assert {
        "pair_events",
        "broad_dependence",
        "specific_dependence",
        "raw_pair_events",
        "broad_raw_dependence",
        "specific_raw_dependence",
        "regime_dependence",
        "raw_regime_dependence",
    } == set(outputs.keys())
    assert not outputs["specific_dependence"].empty
    assert {"lift", "phi", "joint_hit_rate", "p_a_given_b", "support_tier"}.issubset(outputs["specific_dependence"].columns)
    assert not outputs["specific_raw_dependence"].empty
    assert {"pearson_corr", "spearman_corr", "upper_tail_lift", "support_tier"}.issubset(
        outputs["specific_raw_dependence"].columns
    )


def test_raw_value_pair_events_and_regime_outputs_exist() -> None:
    clean_df = _sample_clean_df()
    raw_pair_events = build_raw_value_pair_events(clean_df)

    assert not raw_pair_events.empty
    assert {"shared_is_home", "shared_rest_bucket", "shared_season_phase"}.issubset(raw_pair_events.columns)
