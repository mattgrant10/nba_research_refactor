"""Prop consistency and stability analysis."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class ThresholdRule:
    """Definition for a reusable threshold ladder."""

    stat: str
    start: int
    step: int


DEFAULT_THRESHOLD_RULES = [
    ThresholdRule(stat="fg3m", start=1, step=1),
    ThresholdRule(stat="ast", start=4, step=2),
    ThresholdRule(stat="reb", start=4, step=2),
    ThresholdRule(stat="pts", start=5, step=5),
    ThresholdRule(stat="stl", start=1, step=1),
]


def _build_thresholds_for_stat(max_value: float, rule: ThresholdRule) -> list[int]:
    """Create thresholds for a stat up to the observed maximum."""
    if pd.isna(max_value) or max_value < rule.start:
        return []

    max_threshold = int(math.floor(max_value / rule.step) * rule.step)
    thresholds = [value for value in range(rule.start, max_threshold + 1, rule.step)]
    return thresholds


def _assign_threshold_band(threshold: int, thresholds: list[int]) -> str:
    """Assign a low/medium/high threshold band within a stat ladder."""
    if not thresholds:
        return "unknown"

    position = thresholds.index(threshold)
    if len(thresholds) == 1:
        return "low"

    scaled_position = position / (len(thresholds) - 1)
    if scaled_position <= 1 / 3:
        return "low"
    if scaled_position <= 2 / 3:
        return "medium"
    return "high"


def build_threshold_hit_indicators(
    cleaned_df: pd.DataFrame,
    rules: list[ThresholdRule] | None = None,
) -> pd.DataFrame:
    """Expand player-game rows into player-stat-threshold hit indicators."""
    threshold_rules = rules or DEFAULT_THRESHOLD_RULES
    records: list[pd.DataFrame] = []

    id_columns = [
        col
        for col in [
            "player_id",
            "player_name",
            "game_id",
            "game_date",
            "game_date_only",
            "player_team",
            "opponent_team",
            "is_home",
            "days_rest",
            "back_to_back",
            "rest_bucket",
            "season_phase",
            "road_trip_phase",
            "home_stand_phase",
            "workload_games_last_7d",
            "workload_games_last_14d",
            "game_density_7d_bucket",
            "game_density_14d_bucket",
            "team_road_trip_phase",
            "team_home_stand_phase",
            "team_games_last_7d",
            "team_games_last_14d",
            "team_days_rest",
            "opponent_team_days_rest",
            "rest_differential",
            "rest_differential_bucket",
            "minutes_played",
        ]
        if col in cleaned_df.columns
    ]

    for rule in threshold_rules:
        if rule.stat not in cleaned_df.columns:
            continue

        stat_df = cleaned_df[id_columns + [rule.stat]].copy()
        stat_df = stat_df.rename(columns={rule.stat: "realized_value"})
        thresholds = _build_thresholds_for_stat(stat_df["realized_value"].max(), rule)

        for threshold in thresholds:
            threshold_df = stat_df.copy()
            threshold_df["stat"] = rule.stat
            threshold_df["threshold"] = threshold
            threshold_df["threshold_label"] = f"{rule.stat}_over_{threshold}"
            threshold_df["threshold_band"] = _assign_threshold_band(threshold, thresholds)
            threshold_df["prop_family"] = (
                threshold_df["threshold_band"] + "_" + threshold_df["stat"] + "_overs"
            )
            threshold_df["hit"] = (threshold_df["realized_value"] >= threshold).astype(int)
            records.append(threshold_df)

    if not records:
        return pd.DataFrame(
            columns=id_columns
            + [
                "realized_value",
                "stat",
                "threshold",
                "threshold_label",
                "threshold_band",
                "prop_family",
                "hit",
            ]
        )

    threshold_hits = pd.concat(records, ignore_index=True)
    threshold_hits = threshold_hits.sort_values(
        ["stat", "threshold", "player_name", "game_date"]
    ).reset_index(drop=True)
    return threshold_hits


def wilson_lower_bound(hit_count: int, sample_size: int, z: float = 1.96) -> float:
    """Conservative lower bound for a binomial hit rate."""
    if sample_size <= 0:
        return 0.0
    phat = hit_count / sample_size
    denominator = 1 + (z**2 / sample_size)
    center = phat + (z**2 / (2 * sample_size))
    margin = z * math.sqrt((phat * (1 - phat) / sample_size) + (z**2 / (4 * sample_size**2)))
    return max(0.0, (center - margin) / denominator)


def _support_tier(sample_size: int) -> str:
    """Assign a support label based on sample size guidance."""
    if sample_size >= 80:
        return "strongly_supported"
    if sample_size >= 40:
        return "supported"
    if sample_size >= 20:
        return "exploratory"
    return "insufficient"


def _rolling_hit_rate_std(group: pd.DataFrame, window: int = 10) -> float:
    """Estimate hit-rate stability using rolling-window variability."""
    if len(group) < window:
        return float(np.nan)
    rolling = group["hit"].rolling(window=window, min_periods=window).mean().dropna()
    if rolling.empty:
        return float(np.nan)
    return float(rolling.std(ddof=1))


def _summarize_group(
    group: pd.DataFrame,
    group_fields: dict[str, object],
    recent_window: int = 10,
    long_window: int = 30,
    rolling_window: int = 10,
) -> dict[str, object]:
    """Create reliability metrics for a grouped threshold-hit series."""
    group = group.sort_values("game_date").reset_index(drop=True)
    sample_size = len(group)
    hit_count = int(group["hit"].sum())
    raw_hit_rate = float(group["hit"].mean()) if sample_size else np.nan
    recent_hit_rate = float(group["hit"].tail(min(recent_window, sample_size)).mean()) if sample_size else np.nan
    long_window_hit_rate = float(group["hit"].tail(min(long_window, sample_size)).mean()) if sample_size else np.nan
    avg_realized_value = float(group["realized_value"].mean()) if "realized_value" in group.columns and sample_size else np.nan
    recent_avg_realized_value = (
        float(group["realized_value"].tail(min(recent_window, sample_size)).mean())
        if "realized_value" in group.columns and sample_size
        else np.nan
    )
    rolling_std = _rolling_hit_rate_std(group, window=min(rolling_window, sample_size))
    conservative_rate = wilson_lower_bound(hit_count, sample_size)

    if np.isnan(rolling_std):
        rolling_std = 0.0

    reliability_score = conservative_rate + 0.15 * (recent_hit_rate - raw_hit_rate) - 0.15 * rolling_std

    result = {
        **group_fields,
        "sample_size": sample_size,
        "hit_count": hit_count,
        "raw_hit_rate": round(raw_hit_rate, 4),
        "recent_hit_rate": round(recent_hit_rate, 4),
        "long_window_hit_rate": round(long_window_hit_rate, 4),
        "avg_realized_value": round(avg_realized_value, 4) if not np.isnan(avg_realized_value) else np.nan,
        "recent_avg_realized_value": round(recent_avg_realized_value, 4)
        if not np.isnan(recent_avg_realized_value)
        else np.nan,
        "rolling_hit_rate_std": round(float(rolling_std), 4),
        "wilson_lower_bound": round(conservative_rate, 4),
        "reliability_score": round(float(reliability_score), 4),
        "support_tier": _support_tier(sample_size),
    }
    return result


def summarize_prop_family_reliability(
    threshold_hits: pd.DataFrame,
    recent_window: int = 10,
    long_window: int = 30,
    rolling_window: int = 10,
) -> pd.DataFrame:
    """Summarize reliability by broad prop family."""
    if threshold_hits.empty:
        return pd.DataFrame()

    records: list[dict[str, object]] = []
    group_cols = ["prop_family", "stat", "threshold_band"]

    for keys, group in threshold_hits.groupby(group_cols):
        group_fields = dict(zip(group_cols, keys))
        records.append(
            _summarize_group(
                group,
                group_fields=group_fields,
                recent_window=recent_window,
                long_window=long_window,
                rolling_window=rolling_window,
            )
        )

    result = pd.DataFrame(records).sort_values(
        ["reliability_score", "wilson_lower_bound", "sample_size"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return result


def summarize_player_threshold_reliability(
    threshold_hits: pd.DataFrame,
    recent_window: int = 10,
    long_window: int = 30,
    rolling_window: int = 10,
) -> pd.DataFrame:
    """Summarize reliability by specific player-stat-threshold combination."""
    if threshold_hits.empty:
        return pd.DataFrame()

    records: list[dict[str, object]] = []
    group_cols = [
        "player_id",
        "player_name",
        "player_team",
        "stat",
        "threshold",
        "threshold_label",
        "threshold_band",
        "prop_family",
    ]

    for keys, group in threshold_hits.groupby(group_cols):
        group_fields = dict(zip(group_cols, keys))
        records.append(
            _summarize_group(
                group,
                group_fields=group_fields,
                recent_window=recent_window,
                long_window=long_window,
                rolling_window=rolling_window,
            )
        )

    result = pd.DataFrame(records).sort_values(
        ["reliability_score", "wilson_lower_bound", "sample_size"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return result


def build_reliability_outputs(threshold_hits: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build the broad and specific reliability outputs for console reporting."""
    family = summarize_prop_family_reliability(threshold_hits)
    player_specific = summarize_player_threshold_reliability(threshold_hits)
    return {
        "threshold_hits": threshold_hits,
        "prop_family_reliability": family,
        "player_threshold_reliability": player_specific,
    }
