"""Smoke tests for the reporting plot layer."""

from __future__ import annotations

import pandas as pd

from study.reporting.plots import (
    plot_calendar_style_heatmap,
    plot_hit_rate_ci_dotplot,
    plot_lift_heatmap,
    plot_player_threshold_heatmap,
    plot_rolling_hit_rate_candidates,
    plot_sample_size_vs_hit_rate,
    plot_team_by_date_prop_panel,
)


def test_core_plot_builders_return_figures() -> None:
    reliability_df = pd.DataFrame(
        {
            "player_name": ["Player A", "Player B", "Player C"],
            "stat": ["pts", "ast", "pts"],
            "threshold": [10, 4, 15],
            "sample_size": [20, 25, 18],
            "hit_count": [15, 18, 12],
            "raw_hit_rate": [0.75, 0.72, 0.67],
            "threshold_band": ["low", "low", "medium"],
        }
    )
    dependence_df = pd.DataFrame(
        {
            "relation_type": ["same_player", "same_player", "teammates"],
            "stat_a": ["pts", "pts", "ast"],
            "stat_b": ["fg3m", "reb", "pts"],
            "lift": [1.2, 1.1, 1.15],
            "p_b_given_a": [0.55, 0.48, 0.52],
        }
    )
    threshold_hits = pd.DataFrame(
        {
            "player_team": ["Team X"] * 12,
            "player_name": [
                "Player A", "Player A", "Player A", "Player A", "Player A", "Player A",
                "Player B", "Player B", "Player B", "Player B", "Player B", "Player B",
            ],
            "stat": ["pts", "ast", "pts", "ast", "pts", "ast", "pts", "ast", "pts", "ast", "pts", "ast"],
            "threshold": [10, 4, 10, 4, 15, 6, 10, 4, 15, 6, 10, 4],
            "hit": [1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1],
            "game_id": [1, 1, 2, 2, 3, 3, 1, 1, 2, 2, 3, 3],
            "game_date": pd.to_datetime(
                [
                    "2026-01-01", "2026-01-01", "2026-01-05", "2026-01-05", "2026-01-10", "2026-01-10",
                    "2026-01-01", "2026-01-01", "2026-01-05", "2026-01-05", "2026-01-10", "2026-01-10",
                ]
            ),
            "game_date_only": pd.to_datetime(
                [
                    "2026-01-01", "2026-01-01", "2026-01-05", "2026-01-05", "2026-01-10", "2026-01-10",
                    "2026-01-01", "2026-01-01", "2026-01-05", "2026-01-05", "2026-01-10", "2026-01-10",
                ]
            ),
        }
    )
    candidate_legs = pd.DataFrame(
        {
            "player_name": ["Player A", "Player B"],
            "stat": ["pts", "pts"],
            "threshold": [10, 15],
            "screen_rank": [1, 2],
            "leg_label": ["Player A pts over 10", "Player B pts over 15"],
        }
    )

    assert plot_hit_rate_ci_dotplot(reliability_df) is not None
    assert plot_sample_size_vs_hit_rate(reliability_df) is not None
    assert plot_lift_heatmap(dependence_df, relation_type="same_player") is not None
    assert plot_player_threshold_heatmap(threshold_hits, team_name="Team X", stat="pts") is not None
    assert plot_rolling_hit_rate_candidates(threshold_hits, candidate_legs, top_n=2, window=2) is not None
    assert plot_team_by_date_prop_panel(threshold_hits, team_name="Team X") is not None
    assert plot_calendar_style_heatmap(threshold_hits, team_name="Team X", stat="pts") is not None
