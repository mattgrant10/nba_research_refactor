"""Tests for decision-facing report assembly."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from study.reporting.report_builder import save_appendix_report, save_betting_report


def test_save_betting_and_appendix_reports(tmp_path: Path) -> None:
    cleaned_df = pd.DataFrame({"player_id": [1, 2], "player_team": ["Team X", "Team Y"]})
    family_table = pd.DataFrame(
        {
            "prop_family": ["low_pts_overs"],
            "stat": ["pts"],
            "threshold_band": ["low"],
            "sample_size": [100],
            "raw_hit_rate": [0.62],
            "wilson_lower_bound": [0.57],
            "reliability_score": [0.56],
        }
    )
    candidate_legs_practical = pd.DataFrame(
        {
            "evaluation_date": ["2026-04-07", "2026-04-07"],
            "screen_rank": [1, 2],
            "leg_label": ["Player A pts over 15", "Player A pts over 20"],
            "player_name": ["Player A", "Player A"],
            "player_team": ["Team X", "Team X"],
            "stat": ["pts", "pts"],
            "threshold": [15, 20],
            "sample_size": [20, 20],
            "screen_probability": [0.68, 0.61],
            "Adjusted Score": [0.73, 0.66],
            "screen_score": [0.71, 0.64],
            "candidate_type": ["validated_candidate", "validated_candidate"],
            "support_tier": ["supported", "supported"],
        }
    )
    candidate_legs_research = pd.DataFrame(
        {
            "screen_rank": [1, 2],
            "leg_label": ["Player A pts over 15", "Player A pts over 20"],
            "player_name": ["Player A", "Player A"],
            "player_team": ["Team X", "Team X"],
            "stat": ["pts", "pts"],
            "threshold": [15, 20],
            "sample_size": [55, 55],
            "raw_hit_rate": [0.69, 0.58],
            "wilson_lower_bound": [0.61, 0.52],
            "screen_probability": [0.67, 0.59],
            "Adjusted Score": [0.72, 0.63],
            "screen_score": [0.72, 0.62],
        }
    )
    candidate_pairs_context = pd.DataFrame(
        {
            "combination_rank": [1],
            "relation_type": ["same_player"],
            "leg_label_a": ["Player A pts over 15"],
            "leg_label_b": ["Player A fg3m over 2"],
            "screen_joint_probability": [0.41],
            "lift": [1.12],
            "phi": [0.19],
            "dependence_profile": ["coordinated_positive"],
            "combination_score": [0.44],
        }
    )
    leakage_daily_summary = pd.DataFrame(
        {
            "evaluation_date": ["2026-04-07"],
            "recommended_legs": [5],
            "resolved_legs": [4],
            "realized_hit_rate": [0.5],
            "avg_screen_probability": [0.61],
            "avg_screen_score": [0.64],
            "validated_candidate_share": [0.4],
        }
    )
    regime_shift_tests = pd.DataFrame(
        {
            "relation_type": ["teammates"],
            "stat_a": ["ast"],
            "stat_b": ["pts"],
            "regime_dimension": ["shared_back_to_back"],
            "regime_value": ["back_to_back"],
            "joint_rate_delta_vs_baseline": [0.08],
            "fdr_q_value": [0.03],
            "significant_at_05": [True],
        }
    )

    betting_report = save_betting_report(
        cleaned_df=cleaned_df,
        family_table=family_table,
        candidate_legs_practical=candidate_legs_practical,
        candidate_legs_research=candidate_legs_research,
        candidate_pairs_context=candidate_pairs_context,
        leakage_daily_summary=leakage_daily_summary,
        regime_shift_tests=regime_shift_tests,
        root_dir=tmp_path,
    )
    appendix_report = save_appendix_report(
        descriptive_outputs={"team_agg": pd.DataFrame({"player_team": ["Team X"], "total_player_games": [100], "avg_PTS": [111.2], "avg_AST": [25.4], "avg_REB": [43.1], "win_rate": [0.61]})},
        contextual_outputs={"home_away": pd.DataFrame({"location": ["Home"], "Games": [50], "Avg PTS": [112.3], "Avg AST": [26.1], "Avg REB": [44.0], "Win Rate": [0.64]}), "season_phase": pd.DataFrame({"season_phase": ["mid_season"], "Games": [80], "Avg PTS": [110.1], "Avg AST": [24.9], "Avg REB": [42.8], "Win Rate": [0.58]})},
        driver_outputs={
            "driver_metrics": pd.DataFrame({"n_obs": [500], "n_features": [10], "positive_rate": [0.42], "predicted_rate": [0.42], "roc_auc": [0.69], "brier": [0.21]}),
            "driver_coefficients": pd.DataFrame({"feature": ["minutes_played"], "coefficient": [0.12], "abs_coefficient": [0.12]}),
            "context_views": {
                "road_trip_phase": pd.DataFrame(
                    {
                        "context_value": [1],
                        "prop_family": ["low_pts_overs"],
                        "stat": ["pts"],
                        "threshold_band": ["low"],
                        "sample_size": [25],
                        "hit_rate": [0.64],
                        "avg_minutes": [31.5],
                        "avg_rest_days": [1.2],
                    }
                ),
                "rest_differential_bucket": pd.DataFrame(
                    {
                        "context_value": ["rest_advantage"],
                        "prop_family": ["low_ast_overs"],
                        "stat": ["ast"],
                        "threshold_band": ["medium"],
                        "sample_size": [18],
                        "hit_rate": [0.61],
                        "avg_minutes": [33.1],
                        "avg_rest_days": [2.0],
                    }
                ),
            },
        },
        root_dir=tmp_path,
    )

    betting_text = Path(betting_report).read_text(encoding="utf-8")
    appendix_text = Path(appendix_report).read_text(encoding="utf-8")

    assert "## 1. Historical Strength" in betting_text
    assert "## 2. Practical Betting Options" in betting_text
    assert "## 3. Team Breakdown" in betting_text
    assert "### Team X" in betting_text
    assert "threshold_1" in betting_text
    assert "## 4. Dependency And Context Warnings" in betting_text
    assert "## Schedule-State Context" in appendix_text
    assert "## Driver Model Summary" in appendix_text
