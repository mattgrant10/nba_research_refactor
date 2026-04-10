"""Probability-based screening outputs for candidate legs and combinations."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _support_multiplier(label: object) -> float:
    mapping = {
        "strongly_supported": 1.0,
        "supported": 0.8,
        "exploratory": 0.5,
        "insufficient": 0.2,
    }
    return mapping.get(str(label), 0.2)


def _candidate_leg_label(df: pd.DataFrame) -> pd.Series:
    return (
        df["player_name"].astype(str)
        + " "
        + df["stat"].astype(str)
        + " over "
        + df["threshold"].astype(str)
    )


def _bookmaker_alignment_score(row: pd.Series) -> float:
    """Estimate how realistic a threshold is relative to player form and typical level."""
    threshold = float(row.get("threshold", np.nan))
    recent_avg = float(row.get("recent_avg_realized_value", np.nan))
    long_avg = float(row.get("avg_realized_value", np.nan))

    anchors = [value for value in [recent_avg, long_avg] if not np.isnan(value) and value > 0]
    if np.isnan(threshold) or not anchors:
        return 0.0

    anchor = (0.65 * recent_avg + 0.35 * long_avg) if len(anchors) == 2 else anchors[0]
    anchor = max(anchor, 1.0)
    below_gap = max(anchor - threshold, 0.0) / anchor
    above_gap = max(threshold - anchor, 0.0) / anchor
    alignment = 1.0 - (0.75 * below_gap) - (1.0 * above_gap)
    return float(np.clip(alignment, 0.0, 1.0))


def build_candidate_leg_screen(
    player_threshold_reliability: pd.DataFrame,
    player_vs_family_baseline: pd.DataFrame,
) -> pd.DataFrame:
    """Rank individual prop-over legs using conservative reliability signals."""
    if player_threshold_reliability.empty:
        return pd.DataFrame()

    candidates = player_threshold_reliability.copy()
    candidates["leg_label"] = _candidate_leg_label(candidates)

    merge_cols = [
        "player_id",
        "player_name",
        "player_team",
        "stat",
        "threshold",
        "threshold_label",
        "threshold_band",
        "prop_family",
    ]
    if not player_vs_family_baseline.empty:
        baseline_cols = merge_cols + [
            "hit_rate_delta",
            "p_value",
            "fdr_q_value",
            "significant_at_05",
        ]
        candidates = candidates.merge(
            player_vs_family_baseline[baseline_cols],
            on=merge_cols,
            how="left",
        )
    else:
        candidates["hit_rate_delta"] = np.nan
        candidates["p_value"] = np.nan
        candidates["fdr_q_value"] = np.nan
        candidates["significant_at_05"] = False

    candidates["support_multiplier"] = candidates["support_tier"].map(_support_multiplier).fillna(0.2)
    candidates["screen_probability"] = (
        0.65 * candidates["wilson_lower_bound"].fillna(0.0)
        + 0.20 * candidates["long_window_hit_rate"].fillna(0.0)
        + 0.15 * candidates["recent_hit_rate"].fillna(0.0)
    )
    candidates["screen_score"] = (
        candidates["screen_probability"]
        + 0.10 * candidates["hit_rate_delta"].clip(lower=0).fillna(0.0)
        + 0.05 * candidates["significant_at_05"].fillna(False).astype(int)
        + 0.03 * candidates["support_multiplier"]
        - 0.05 * candidates["rolling_hit_rate_std"].fillna(0.0)
    )
    candidates["bookmaker_alignment"] = candidates.apply(_bookmaker_alignment_score, axis=1)
    candidates["adjusted_score"] = (
        0.8 * candidates["screen_score"]
        + 0.2 * candidates["bookmaker_alignment"]
    )
    candidates["screen_score"] = candidates["screen_score"].round(4)
    candidates["screen_probability"] = candidates["screen_probability"].round(4)
    candidates["bookmaker_alignment"] = candidates["bookmaker_alignment"].round(4)
    candidates["adjusted_score"] = candidates["adjusted_score"].round(4)
    candidates["Adjusted Score"] = candidates["adjusted_score"]
    candidates["support_strength"] = candidates["support_multiplier"].round(2)
    candidates["candidate_type"] = np.where(
        candidates["significant_at_05"].fillna(False),
        "validated_candidate",
        "descriptive_candidate",
    )
    candidates = candidates.sort_values(
        ["adjusted_score", "screen_score", "screen_probability", "sample_size"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    candidates["screen_rank"] = np.arange(1, len(candidates) + 1)

    ordered_cols = [
        "screen_rank",
        "leg_label",
        "player_name",
        "player_team",
        "stat",
        "threshold",
        "prop_family",
        "sample_size",
        "raw_hit_rate",
        "recent_hit_rate",
        "long_window_hit_rate",
        "avg_realized_value",
        "recent_avg_realized_value",
        "wilson_lower_bound",
        "screen_probability",
        "bookmaker_alignment",
        "Adjusted Score",
        "hit_rate_delta",
        "fdr_q_value",
        "candidate_type",
        "support_tier",
        "screen_score",
    ]
    remaining_cols = [col for col in candidates.columns if col not in ordered_cols]
    return candidates[ordered_cols + remaining_cols]


def _dependence_profile(row: pd.Series) -> str:
    significant = bool(row.get("significant_at_05", False))
    lift = float(row.get("lift", np.nan))
    phi = float(row.get("phi", np.nan))

    if significant and not np.isnan(lift) and lift < 0.95:
        return "negative_dependence"
    if significant and not np.isnan(phi) and phi > 0.2:
        return "high_concentration"
    if significant and not np.isnan(lift) and lift > 1.05:
        return "coordinated_positive"
    return "near_independent"


def build_team_breakdown_tables(
    candidate_legs: pd.DataFrame,
    top_events_per_team: int = 8,
) -> dict[str, pd.DataFrame]:
    """Build team-level event tables with two thresholds per player-stat event."""
    required_cols = {
        "player_team",
        "player_name",
        "stat",
        "threshold",
        "screen_probability",
        "Adjusted Score",
        "sample_size",
    }
    if candidate_legs.empty or not required_cols.issubset(candidate_legs.columns):
        return {}

    source = candidate_legs.copy()
    source["Adjusted Score"] = pd.to_numeric(source["Adjusted Score"], errors="coerce")
    source["screen_probability"] = pd.to_numeric(source["screen_probability"], errors="coerce")
    source["threshold"] = pd.to_numeric(source["threshold"], errors="coerce")
    source = source.dropna(subset=["player_team", "player_name", "stat", "threshold", "Adjusted Score"])
    if source.empty:
        return {}

    source = source.sort_values(
        ["player_team", "player_name", "stat", "Adjusted Score", "screen_probability", "sample_size"],
        ascending=[True, True, True, False, False, False],
    )

    tables: dict[str, pd.DataFrame] = {}
    for team_name, team_df in source.groupby("player_team"):
        rows: list[dict[str, object]] = []
        for (player_name, stat), event_df in team_df.groupby(["player_name", "stat"]):
            top_two = event_df.drop_duplicates(subset=["threshold"]).head(2).reset_index(drop=True)
            if len(top_two) < 2:
                continue

            first = top_two.iloc[0]
            second = top_two.iloc[1]
            rows.append(
                {
                    "event": f"{player_name} {stat.upper()} overs",
                    "threshold_1": first["threshold"],
                    "hit_prob_1": round(float(first["screen_probability"]), 4),
                    "adjusted_score_1": round(float(first["Adjusted Score"]), 4),
                    "threshold_2": second["threshold"],
                    "hit_prob_2": round(float(second["screen_probability"]), 4),
                    "adjusted_score_2": round(float(second["Adjusted Score"]), 4),
                    "support_tier": first.get("support_tier", second.get("support_tier", "")),
                    "candidate_type": first.get("candidate_type", second.get("candidate_type", "")),
                }
            )

        if not rows:
            continue

        team_table = pd.DataFrame(rows).sort_values(
            ["adjusted_score_1", "hit_prob_1", "adjusted_score_2"],
            ascending=[False, False, False],
        ).head(top_events_per_team).reset_index(drop=True)
        tables[str(team_name)] = team_table

    return tables


def build_candidate_pair_screen(
    candidate_legs: pd.DataFrame,
    specific_dependence: pd.DataFrame,
    pair_vs_independence: pd.DataFrame,
    top_n_legs: int = 30,
) -> pd.DataFrame:
    """Create ranked two-leg combinations from screened single-leg candidates."""
    if candidate_legs.empty or specific_dependence.empty:
        return pd.DataFrame()

    top_legs = candidate_legs.head(top_n_legs).copy()
    top_labels = set(top_legs["leg_label"])
    candidate_pairs = specific_dependence[
        specific_dependence["leg_label_a"].isin(top_labels)
        & specific_dependence["leg_label_b"].isin(top_labels)
    ].copy()
    if candidate_pairs.empty:
        return pd.DataFrame()

    candidate_pairs = candidate_pairs.merge(
        top_legs[["leg_label", "screen_rank", "screen_score", "adjusted_score", "screen_probability", "candidate_type"]].rename(
            columns={
                "leg_label": "leg_label_a",
                "screen_rank": "screen_rank_a",
                "screen_score": "screen_score_a",
                "adjusted_score": "adjusted_score_a",
                "screen_probability": "screen_probability_a",
                "candidate_type": "candidate_type_a",
            }
        ),
        on="leg_label_a",
        how="left",
    )
    candidate_pairs = candidate_pairs.merge(
        top_legs[["leg_label", "screen_rank", "screen_score", "adjusted_score", "screen_probability", "candidate_type"]].rename(
            columns={
                "leg_label": "leg_label_b",
                "screen_rank": "screen_rank_b",
                "screen_score": "screen_score_b",
                "adjusted_score": "adjusted_score_b",
                "screen_probability": "screen_probability_b",
                "candidate_type": "candidate_type_b",
            }
        ),
        on="leg_label_b",
        how="left",
    )

    if not pair_vs_independence.empty:
        infer_cols = [
            "relation_type",
            "leg_label_a",
            "leg_label_b",
            "p_value",
            "fdr_q_value",
            "significant_at_05",
        ]
        candidate_pairs = candidate_pairs.merge(
            pair_vs_independence[infer_cols],
            on=["relation_type", "leg_label_a", "leg_label_b"],
            how="left",
            suffixes=("", "_infer"),
        )
    else:
        candidate_pairs["p_value"] = np.nan
        candidate_pairs["fdr_q_value"] = np.nan
        candidate_pairs["significant_at_05"] = False

    candidate_pairs["independent_joint_probability"] = (
        candidate_pairs["screen_probability_a"].fillna(0.0)
        * candidate_pairs["screen_probability_b"].fillna(0.0)
    )
    candidate_pairs["screen_joint_probability"] = np.minimum(
        candidate_pairs["independent_joint_probability"].fillna(0.0),
        candidate_pairs["joint_hit_rate"].fillna(0.0),
    )
    candidate_pairs["average_adjusted_score"] = (
        candidate_pairs["adjusted_score_a"].fillna(0.0) + candidate_pairs["adjusted_score_b"].fillna(0.0)
    ) / 2
    candidate_pairs["concentration_penalty"] = (
        candidate_pairs["phi"].fillna(0.0).abs() * 0.15
        + candidate_pairs["significant_at_05"].fillna(False).astype(int) * 0.03
    )
    candidate_pairs["combination_score"] = (
        0.75 * candidate_pairs["screen_joint_probability"]
        + 0.20 * candidate_pairs["average_adjusted_score"]
        - candidate_pairs["concentration_penalty"]
    )
    candidate_pairs["dependence_profile"] = candidate_pairs.apply(_dependence_profile, axis=1)
    candidate_pairs["combination_score"] = candidate_pairs["combination_score"].round(4)
    candidate_pairs["screen_joint_probability"] = candidate_pairs["screen_joint_probability"].round(4)
    candidate_pairs["independent_joint_probability"] = candidate_pairs["independent_joint_probability"].round(4)
    candidate_pairs = candidate_pairs.sort_values(
        ["combination_score", "screen_joint_probability", "n_obs"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    candidate_pairs["combination_rank"] = np.arange(1, len(candidate_pairs) + 1)

    ordered_cols = [
        "combination_rank",
        "relation_type",
        "leg_label_a",
        "leg_label_b",
        "screen_rank_a",
        "screen_rank_b",
        "screen_probability_a",
        "screen_probability_b",
        "adjusted_score_a",
        "adjusted_score_b",
        "independent_joint_probability",
        "joint_hit_rate",
        "screen_joint_probability",
        "lift",
        "phi",
        "fdr_q_value",
        "dependence_profile",
        "combination_score",
    ]
    remaining_cols = [col for col in candidate_pairs.columns if col not in ordered_cols]
    return candidate_pairs[ordered_cols + remaining_cols]


def build_screening_outputs(
    reliability_outputs: dict[str, pd.DataFrame],
    dependence_outputs: dict[str, pd.DataFrame],
    inference_outputs: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Build probability-based screening outputs for legs and combinations."""
    candidate_legs = build_candidate_leg_screen(
        reliability_outputs.get("player_threshold_reliability", pd.DataFrame()),
        inference_outputs.get("player_vs_family_baseline", pd.DataFrame()),
    )
    candidate_pairs = build_candidate_pair_screen(
        candidate_legs,
        dependence_outputs.get("specific_dependence", pd.DataFrame()),
        inference_outputs.get("pair_vs_independence", pd.DataFrame()),
    )
    return {
        "candidate_legs": candidate_legs,
        "candidate_pairs": candidate_pairs,
    }
