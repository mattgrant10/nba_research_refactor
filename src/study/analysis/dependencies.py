"""Dependency, correlation, and copula analysis."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from study.analysis.prop_consistency import DEFAULT_THRESHOLD_RULES


def _rest_bucket(days_rest: object) -> str:
    """Bucket rest days for schedule-context comparisons."""
    if pd.isna(days_rest):
        return "unknown"
    value = float(days_rest)
    if value <= 0:
        return "0"
    if value <= 1:
        return "1"
    if value <= 2:
        return "2"
    if value <= 3:
        return "3"
    return "4_plus"


def _prepare_threshold_hits(threshold_hits: pd.DataFrame) -> pd.DataFrame:
    """Add reusable helper fields used by pair-construction routines."""
    prepared = threshold_hits.copy()
    prepared["rest_bucket"] = prepared["days_rest"].apply(_rest_bucket) if "days_rest" in prepared.columns else "unknown"
    prepared["leg_key"] = (
        prepared["player_name"].astype(str)
        + "|"
        + prepared["stat"].astype(str)
        + "|"
        + prepared["threshold"].astype(str)
    )
    prepared["leg_label"] = (
        prepared["player_name"].astype(str)
        + " "
        + prepared["stat"].astype(str)
        + " over "
        + prepared["threshold"].astype(str)
    )
    return prepared


def _rename_pair_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename merge suffix columns into an explicit a/b pair schema."""
    rename_map = {
        "player_id_x": "player_id_a",
        "player_name_x": "player_name_a",
        "game_id_x": "game_id_a",
        "game_date_x": "game_date_a",
        "game_date_only_x": "game_date_only_a",
        "player_team_x": "player_team_a",
        "opponent_team_x": "opponent_team_a",
        "is_home_x": "is_home_a",
        "days_rest_x": "days_rest_a",
        "back_to_back_x": "back_to_back_a",
        "road_trip_phase_x": "road_trip_phase_a",
        "home_stand_phase_x": "home_stand_phase_a",
        "workload_games_last_7d_x": "workload_games_last_7d_a",
        "workload_games_last_14d_x": "workload_games_last_14d_a",
        "game_density_7d_bucket_x": "game_density_7d_bucket_a",
        "game_density_14d_bucket_x": "game_density_14d_bucket_a",
        "minutes_played_x": "minutes_played_a",
        "season_phase_x": "season_phase_a",
        "rest_differential_x": "rest_differential_a",
        "rest_differential_bucket_x": "rest_differential_bucket_a",
        "realized_value_x": "realized_value_a",
        "stat_x": "stat_a",
        "threshold_x": "threshold_a",
        "threshold_label_x": "threshold_label_a",
        "threshold_band_x": "threshold_band_a",
        "prop_family_x": "prop_family_a",
        "hit_x": "hit_a",
        "rest_bucket_x": "rest_bucket_a",
        "leg_key_x": "leg_key_a",
        "leg_label_x": "leg_label_a",
        "player_id_y": "player_id_b",
        "player_name_y": "player_name_b",
        "game_id_y": "game_id_b",
        "game_date_y": "game_date_b",
        "game_date_only_y": "game_date_only_b",
        "player_team_y": "player_team_b",
        "opponent_team_y": "opponent_team_b",
        "is_home_y": "is_home_b",
        "days_rest_y": "days_rest_b",
        "back_to_back_y": "back_to_back_b",
        "road_trip_phase_y": "road_trip_phase_b",
        "home_stand_phase_y": "home_stand_phase_b",
        "workload_games_last_7d_y": "workload_games_last_7d_b",
        "workload_games_last_14d_y": "workload_games_last_14d_b",
        "game_density_7d_bucket_y": "game_density_7d_bucket_b",
        "game_density_14d_bucket_y": "game_density_14d_bucket_b",
        "minutes_played_y": "minutes_played_b",
        "season_phase_y": "season_phase_b",
        "rest_differential_y": "rest_differential_b",
        "rest_differential_bucket_y": "rest_differential_bucket_b",
        "realized_value_y": "realized_value_b",
        "stat_y": "stat_b",
        "threshold_y": "threshold_b",
        "threshold_label_y": "threshold_label_b",
        "threshold_band_y": "threshold_band_b",
        "prop_family_y": "prop_family_b",
        "hit_y": "hit_b",
        "rest_bucket_y": "rest_bucket_b",
        "leg_key_y": "leg_key_b",
        "leg_label_y": "leg_label_b",
    }
    available = {old: new for old, new in rename_map.items() if old in df.columns}
    return df.rename(columns=available)


def _base_pair_columns() -> list[str]:
    return [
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
        "road_trip_phase",
        "home_stand_phase",
        "workload_games_last_7d",
        "workload_games_last_14d",
        "game_density_7d_bucket",
        "game_density_14d_bucket",
        "minutes_played",
        "season_phase",
        "rest_differential",
        "rest_differential_bucket",
        "realized_value",
        "stat",
        "threshold",
        "threshold_label",
        "threshold_band",
        "prop_family",
        "hit",
        "rest_bucket",
        "leg_key",
        "leg_label",
    ]


def _attach_shared_context_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add shared-context labels that can drive regime comparisons."""
    result = df.copy()

    if {"is_home_a", "is_home_b"}.issubset(result.columns):
        home_map = {1: "home", 0: "away"}
        home_a = result["is_home_a"].map(home_map).fillna("unknown")
        home_b = result["is_home_b"].map(home_map).fillna("unknown")
        result["shared_is_home"] = np.where(home_a == home_b, home_a, "mixed")
    else:
        result["shared_is_home"] = "unknown"

    if {"back_to_back_a", "back_to_back_b"}.issubset(result.columns):
        b2b_map = {1: "back_to_back", 0: "rested"}
        b2b_a = result["back_to_back_a"].map(b2b_map).fillna("unknown")
        b2b_b = result["back_to_back_b"].map(b2b_map).fillna("unknown")
        result["shared_back_to_back"] = np.where(b2b_a == b2b_b, b2b_a, "mixed")
    else:
        result["shared_back_to_back"] = "unknown"

    if {"rest_bucket_a", "rest_bucket_b"}.issubset(result.columns):
        result["shared_rest_bucket"] = np.where(
            result["rest_bucket_a"] == result["rest_bucket_b"],
            result["rest_bucket_a"],
            "mixed",
        )
    else:
        result["shared_rest_bucket"] = "unknown"

    if {"season_phase_a", "season_phase_b"}.issubset(result.columns):
        result["shared_season_phase"] = np.where(
            result["season_phase_a"] == result["season_phase_b"],
            result["season_phase_a"],
            "mixed",
        )
    else:
        result["shared_season_phase"] = "unknown"

    if {"game_density_7d_bucket_a", "game_density_7d_bucket_b"}.issubset(result.columns):
        result["shared_game_density_7d_bucket"] = np.where(
            result["game_density_7d_bucket_a"] == result["game_density_7d_bucket_b"],
            result["game_density_7d_bucket_a"],
            "mixed",
        )
    else:
        result["shared_game_density_7d_bucket"] = "unknown"

    if {"rest_differential_bucket_a", "rest_differential_bucket_b"}.issubset(result.columns):
        result["shared_rest_differential_bucket"] = np.where(
            result["rest_differential_bucket_a"] == result["rest_differential_bucket_b"],
            result["rest_differential_bucket_a"],
            "mixed",
        )
    else:
        result["shared_rest_differential_bucket"] = "unknown"

    return result


def build_raw_stat_events(
    cleaned_df: pd.DataFrame,
    stats: list[str] | None = None,
) -> pd.DataFrame:
    """Create a long raw-stat panel for structural dependence analysis."""
    if cleaned_df.empty:
        return pd.DataFrame()

    stat_scope = stats or list(dict.fromkeys(rule.stat for rule in DEFAULT_THRESHOLD_RULES))
    available_stats = [stat for stat in stat_scope if stat in cleaned_df.columns]
    if not available_stats:
        return pd.DataFrame()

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
            "rest_differential",
            "rest_differential_bucket",
            "minutes_played",
        ]
        if col in cleaned_df.columns
    ]

    raw_events = cleaned_df[id_columns + available_stats].melt(
        id_vars=id_columns,
        value_vars=available_stats,
        var_name="stat",
        value_name="realized_value",
    )
    raw_events = raw_events.dropna(subset=["realized_value"]).copy()
    raw_events["raw_leg_key"] = raw_events["player_name"].astype(str) + "|" + raw_events["stat"].astype(str)
    raw_events["raw_leg_label"] = raw_events["player_name"].astype(str) + " " + raw_events["stat"].astype(str)
    return raw_events.sort_values(["stat", "player_name", "game_date"]).reset_index(drop=True)


def build_pair_events(threshold_hits: pd.DataFrame) -> pd.DataFrame:
    """Build interpretable pair events across key dependence scopes."""
    if threshold_hits.empty:
        return pd.DataFrame()

    base = _prepare_threshold_hits(threshold_hits)
    cols = [col for col in _base_pair_columns() if col in base.columns]
    base = base[cols].copy()
    pair_frames: list[pd.DataFrame] = []

    same_player = base.merge(
        base,
        on=["player_id", "player_name", "game_id", "game_date", "game_date_only", "player_team", "opponent_team"],
        how="inner",
    )
    same_player = same_player[same_player["leg_key_x"] < same_player["leg_key_y"]].copy()
    same_player = same_player[same_player["stat_x"] != same_player["stat_y"]].copy()
    if not same_player.empty:
        same_player["relation_type"] = "same_player"
        pair_frames.append(_rename_pair_columns(same_player))

    teammate = base.merge(base, on=["game_id", "game_date", "game_date_only", "player_team"], how="inner")
    teammate = teammate[teammate["player_id_x"] != teammate["player_id_y"]].copy()
    teammate = teammate[teammate["leg_key_x"] < teammate["leg_key_y"]].copy()
    if not teammate.empty:
        teammate["relation_type"] = "teammates"
        pair_frames.append(_rename_pair_columns(teammate))

    opponent = base.merge(base, on=["game_id", "game_date", "game_date_only"], how="inner")
    opponent = opponent[opponent["player_team_x"] != opponent["player_team_y"]].copy()
    if {"opponent_team_x", "opponent_team_y"}.issubset(opponent.columns):
        opponent = opponent[
            (opponent["player_team_x"] == opponent["opponent_team_y"])
            & (opponent["player_team_y"] == opponent["opponent_team_x"])
        ].copy()
    opponent = opponent[opponent["leg_key_x"] < opponent["leg_key_y"]].copy()
    if not opponent.empty:
        opponent["relation_type"] = "opponents"
        pair_frames.append(_rename_pair_columns(opponent))

    cross_game = base.merge(base, on=["game_date_only", "is_home", "rest_bucket"], how="inner")
    cross_game = cross_game[cross_game["game_id_x"] != cross_game["game_id_y"]].copy()
    cross_game = cross_game[cross_game["leg_key_x"] < cross_game["leg_key_y"]].copy()
    if not cross_game.empty:
        cross_game["relation_type"] = "cross_game_context"
        pair_frames.append(_rename_pair_columns(cross_game))

    if not pair_frames:
        return pd.DataFrame()

    pair_events = pd.concat(pair_frames, ignore_index=True)
    pair_events["pair_hit"] = ((pair_events["hit_a"] == 1) & (pair_events["hit_b"] == 1)).astype(int)
    pair_events["pair_key"] = pair_events["leg_label_a"] + " || " + pair_events["leg_label_b"]
    pair_events = _attach_shared_context_columns(pair_events)
    return pair_events.reset_index(drop=True)


def build_raw_value_pair_events(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Build pair events on raw realised stat values for structural dependence."""
    raw_events = build_raw_stat_events(cleaned_df)
    if raw_events.empty:
        return pd.DataFrame()

    cols = [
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
            "minutes_played",
            "stat",
            "realized_value",
            "raw_leg_key",
            "raw_leg_label",
        ]
        if col in raw_events.columns
    ]
    base = raw_events[cols].copy()
    pair_frames: list[pd.DataFrame] = []

    same_player = base.merge(
        base,
        on=["player_id", "player_name", "game_id", "game_date", "game_date_only", "player_team", "opponent_team"],
        how="inner",
    )
    same_player = same_player[same_player["raw_leg_key_x"] < same_player["raw_leg_key_y"]].copy()
    same_player = same_player[same_player["stat_x"] != same_player["stat_y"]].copy()
    if not same_player.empty:
        same_player["relation_type"] = "same_player"
        pair_frames.append(
            _attach_shared_context_columns(
                same_player.rename(
                    columns={
                        "player_id_x": "player_id_a",
                        "player_name_x": "player_name_a",
                        "game_id_x": "game_id_a",
                        "game_date_x": "game_date_a",
                        "game_date_only_x": "game_date_only_a",
                        "player_team_x": "player_team_a",
                        "opponent_team_x": "opponent_team_a",
                        "is_home_x": "is_home_a",
                        "days_rest_x": "days_rest_a",
                        "back_to_back_x": "back_to_back_a",
                        "rest_bucket_x": "rest_bucket_a",
                        "season_phase_x": "season_phase_a",
                        "minutes_played_x": "minutes_played_a",
                        "stat_x": "stat_a",
                        "realized_value_x": "realized_value_a",
                        "raw_leg_key_x": "raw_leg_key_a",
                        "raw_leg_label_x": "raw_leg_label_a",
                        "player_id_y": "player_id_b",
                        "player_name_y": "player_name_b",
                        "game_id_y": "game_id_b",
                        "game_date_y": "game_date_b",
                        "game_date_only_y": "game_date_only_b",
                        "player_team_y": "player_team_b",
                        "opponent_team_y": "opponent_team_b",
                        "is_home_y": "is_home_b",
                        "days_rest_y": "days_rest_b",
                        "back_to_back_y": "back_to_back_b",
                        "rest_bucket_y": "rest_bucket_b",
                        "season_phase_y": "season_phase_b",
                        "minutes_played_y": "minutes_played_b",
                        "stat_y": "stat_b",
                        "realized_value_y": "realized_value_b",
                        "raw_leg_key_y": "raw_leg_key_b",
                        "raw_leg_label_y": "raw_leg_label_b",
                    }
                )
            )
        )

    teammate = base.merge(base, on=["game_id", "game_date", "game_date_only", "player_team"], how="inner")
    teammate = teammate[teammate["player_id_x"] != teammate["player_id_y"]].copy()
    teammate = teammate[teammate["raw_leg_key_x"] < teammate["raw_leg_key_y"]].copy()
    if not teammate.empty:
        teammate["relation_type"] = "teammates"
        pair_frames.append(
            _attach_shared_context_columns(
                teammate.rename(
                    columns={
                        "player_id_x": "player_id_a",
                        "player_name_x": "player_name_a",
                        "game_id_x": "game_id_a",
                        "game_date_x": "game_date_a",
                        "game_date_only_x": "game_date_only_a",
                        "player_team_x": "player_team_a",
                        "opponent_team_x": "opponent_team_a",
                        "is_home_x": "is_home_a",
                        "days_rest_x": "days_rest_a",
                        "back_to_back_x": "back_to_back_a",
                        "rest_bucket_x": "rest_bucket_a",
                        "season_phase_x": "season_phase_a",
                        "minutes_played_x": "minutes_played_a",
                        "stat_x": "stat_a",
                        "realized_value_x": "realized_value_a",
                        "raw_leg_key_x": "raw_leg_key_a",
                        "raw_leg_label_x": "raw_leg_label_a",
                        "player_id_y": "player_id_b",
                        "player_name_y": "player_name_b",
                        "game_id_y": "game_id_b",
                        "game_date_y": "game_date_b",
                        "game_date_only_y": "game_date_only_b",
                        "player_team_y": "player_team_b",
                        "opponent_team_y": "opponent_team_b",
                        "is_home_y": "is_home_b",
                        "days_rest_y": "days_rest_b",
                        "back_to_back_y": "back_to_back_b",
                        "rest_bucket_y": "rest_bucket_b",
                        "season_phase_y": "season_phase_b",
                        "minutes_played_y": "minutes_played_b",
                        "stat_y": "stat_b",
                        "realized_value_y": "realized_value_b",
                        "raw_leg_key_y": "raw_leg_key_b",
                        "raw_leg_label_y": "raw_leg_label_b",
                    }
                )
            )
        )

    opponent = base.merge(base, on=["game_id", "game_date", "game_date_only"], how="inner")
    opponent = opponent[opponent["player_team_x"] != opponent["player_team_y"]].copy()
    if {"opponent_team_x", "opponent_team_y"}.issubset(opponent.columns):
        opponent = opponent[
            (opponent["player_team_x"] == opponent["opponent_team_y"])
            & (opponent["player_team_y"] == opponent["opponent_team_x"])
        ].copy()
    opponent = opponent[opponent["raw_leg_key_x"] < opponent["raw_leg_key_y"]].copy()
    if not opponent.empty:
        opponent["relation_type"] = "opponents"
        pair_frames.append(
            _attach_shared_context_columns(
                opponent.rename(
                    columns={
                        "player_id_x": "player_id_a",
                        "player_name_x": "player_name_a",
                        "game_id_x": "game_id_a",
                        "game_date_x": "game_date_a",
                        "game_date_only_x": "game_date_only_a",
                        "player_team_x": "player_team_a",
                        "opponent_team_x": "opponent_team_a",
                        "is_home_x": "is_home_a",
                        "days_rest_x": "days_rest_a",
                        "back_to_back_x": "back_to_back_a",
                        "rest_bucket_x": "rest_bucket_a",
                        "season_phase_x": "season_phase_a",
                        "minutes_played_x": "minutes_played_a",
                        "stat_x": "stat_a",
                        "realized_value_x": "realized_value_a",
                        "raw_leg_key_x": "raw_leg_key_a",
                        "raw_leg_label_x": "raw_leg_label_a",
                        "player_id_y": "player_id_b",
                        "player_name_y": "player_name_b",
                        "game_id_y": "game_id_b",
                        "game_date_y": "game_date_b",
                        "game_date_only_y": "game_date_only_b",
                        "player_team_y": "player_team_b",
                        "opponent_team_y": "opponent_team_b",
                        "is_home_y": "is_home_b",
                        "days_rest_y": "days_rest_b",
                        "back_to_back_y": "back_to_back_b",
                        "rest_bucket_y": "rest_bucket_b",
                        "season_phase_y": "season_phase_b",
                        "minutes_played_y": "minutes_played_b",
                        "stat_y": "stat_b",
                        "realized_value_y": "realized_value_b",
                        "raw_leg_key_y": "raw_leg_key_b",
                        "raw_leg_label_y": "raw_leg_label_b",
                    }
                )
            )
        )

    cross_game = base.merge(base, on=["game_date_only", "is_home", "rest_bucket"], how="inner")
    cross_game = cross_game[cross_game["game_id_x"] != cross_game["game_id_y"]].copy()
    cross_game = cross_game[cross_game["raw_leg_key_x"] < cross_game["raw_leg_key_y"]].copy()
    if not cross_game.empty:
        cross_game["relation_type"] = "cross_game_context"
        pair_frames.append(
            _attach_shared_context_columns(
                cross_game.rename(
                    columns={
                        "player_id_x": "player_id_a",
                        "player_name_x": "player_name_a",
                        "game_id_x": "game_id_a",
                        "game_date_x": "game_date_a",
                        "game_date_only_x": "game_date_only_a",
                        "player_team_x": "player_team_a",
                        "opponent_team_x": "opponent_team_a",
                        "is_home_x": "is_home_a",
                        "days_rest_x": "days_rest_a",
                        "back_to_back_x": "back_to_back_a",
                        "rest_bucket_x": "rest_bucket_a",
                        "season_phase_x": "season_phase_a",
                        "minutes_played_x": "minutes_played_a",
                        "stat_x": "stat_a",
                        "realized_value_x": "realized_value_a",
                        "raw_leg_key_x": "raw_leg_key_a",
                        "raw_leg_label_x": "raw_leg_label_a",
                        "player_id_y": "player_id_b",
                        "player_name_y": "player_name_b",
                        "game_id_y": "game_id_b",
                        "game_date_y": "game_date_b",
                        "game_date_only_y": "game_date_only_b",
                        "player_team_y": "player_team_b",
                        "opponent_team_y": "opponent_team_b",
                        "is_home_y": "is_home_b",
                        "days_rest_y": "days_rest_b",
                        "back_to_back_y": "back_to_back_b",
                        "rest_bucket_y": "rest_bucket_b",
                        "season_phase_y": "season_phase_b",
                        "minutes_played_y": "minutes_played_b",
                        "stat_y": "stat_b",
                        "realized_value_y": "realized_value_b",
                        "raw_leg_key_y": "raw_leg_key_b",
                        "raw_leg_label_y": "raw_leg_label_b",
                    }
                )
            )
        )

    if not pair_frames:
        return pd.DataFrame()

    raw_pair_events = pd.concat(pair_frames, ignore_index=True)
    raw_pair_events["pair_key"] = (
        raw_pair_events["raw_leg_label_a"].astype(str) + " || " + raw_pair_events["raw_leg_label_b"].astype(str)
    )
    return raw_pair_events.reset_index(drop=True)


def _pair_support_tier(sample_size: int) -> str:
    """Support tiers for pairwise findings."""
    if sample_size >= 100:
        return "strongly_supported"
    if sample_size >= 50:
        return "supported"
    if sample_size >= 25:
        return "exploratory"
    return "insufficient"


def _phi_coefficient(n11: int, n10: int, n01: int, n00: int) -> float:
    numerator = (n11 * n00) - (n10 * n01)
    denominator = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _summarize_pair_group(group: pd.DataFrame, group_fields: dict[str, object]) -> dict[str, object]:
    """Compute interpretable dependence metrics for a grouped pair event series."""
    hit_a = group["hit_a"].astype(int)
    hit_b = group["hit_b"].astype(int)
    n_obs = len(group)
    n11 = int(((hit_a == 1) & (hit_b == 1)).sum())
    n10 = int(((hit_a == 1) & (hit_b == 0)).sum())
    n01 = int(((hit_a == 0) & (hit_b == 1)).sum())
    n00 = int(((hit_a == 0) & (hit_b == 0)).sum())

    p_a = float(hit_a.mean()) if n_obs else 0.0
    p_b = float(hit_b.mean()) if n_obs else 0.0
    joint_p = n11 / n_obs if n_obs else 0.0
    expected_joint = p_a * p_b
    lift = (joint_p / expected_joint) if expected_joint > 0 else np.nan
    p_a_given_b = (n11 / (n11 + n01)) if (n11 + n01) > 0 else np.nan
    p_b_given_a = (n11 / (n11 + n10)) if (n11 + n10) > 0 else np.nan
    phi = _phi_coefficient(n11, n10, n01, n00)

    return {
        **group_fields,
        "n_obs": n_obs,
        "co_hit_count": n11,
        "p_a": round(p_a, 4),
        "p_b": round(p_b, 4),
        "joint_hit_rate": round(joint_p, 4),
        "expected_joint_hit_rate": round(expected_joint, 4),
        "lift": round(float(lift), 4) if not pd.isna(lift) else np.nan,
        "p_a_given_b": round(float(p_a_given_b), 4) if not pd.isna(p_a_given_b) else np.nan,
        "p_b_given_a": round(float(p_b_given_a), 4) if not pd.isna(p_b_given_a) else np.nan,
        "phi": round(float(phi), 4),
        "support_tier": _pair_support_tier(n_obs),
    }


def _normalize_binary_broad_pairs(pair_events: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize a/b ordering for broad binary pair summaries."""
    normalized = pair_events.copy()
    if normalized.empty:
        return normalized

    rows: list[dict[str, object]] = []
    for _, row in normalized.iterrows():
        left = (
            str(row.get("stat_a", "")),
            str(row.get("threshold_band_a", "")),
            str(row.get("prop_family_a", "")),
        )
        right = (
            str(row.get("stat_b", "")),
            str(row.get("threshold_band_b", "")),
            str(row.get("prop_family_b", "")),
        )
        if right < left:
            row["stat_a"], row["stat_b"] = row["stat_b"], row["stat_a"]
            row["threshold_band_a"], row["threshold_band_b"] = row["threshold_band_b"], row["threshold_band_a"]
            row["prop_family_a"], row["prop_family_b"] = row["prop_family_b"], row["prop_family_a"]
        rows.append(row.to_dict())
    return pd.DataFrame(rows)


def _normalize_raw_broad_pairs(raw_pair_events: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize a/b ordering for broad raw-value pair summaries."""
    normalized = raw_pair_events.copy()
    if normalized.empty:
        return normalized

    rows: list[dict[str, object]] = []
    for _, row in normalized.iterrows():
        left = str(row.get("stat_a", ""))
        right = str(row.get("stat_b", ""))
        if right < left:
            row["stat_a"], row["stat_b"] = row["stat_b"], row["stat_a"]
            row["realized_value_a"], row["realized_value_b"] = row["realized_value_b"], row["realized_value_a"]
        rows.append(row.to_dict())
    return pd.DataFrame(rows)


def summarize_specific_pair_dependence(pair_events: pd.DataFrame) -> pd.DataFrame:
    """Summarize pairwise dependence at the specific leg-pair level."""
    if pair_events.empty:
        return pd.DataFrame()

    group_cols = [
        "relation_type",
        "leg_label_a",
        "leg_label_b",
        "player_name_a",
        "player_name_b",
        "stat_a",
        "stat_b",
        "threshold_a",
        "threshold_b",
        "threshold_band_a",
        "threshold_band_b",
        "player_team_a",
        "player_team_b",
    ]
    records: list[dict[str, object]] = []
    for keys, group in pair_events.groupby(group_cols):
        records.append(_summarize_pair_group(group, dict(zip(group_cols, keys))))

    result = pd.DataFrame(records).sort_values(
        ["lift", "phi", "n_obs"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)
    return result


def summarize_broad_pair_dependence(pair_events: pd.DataFrame) -> pd.DataFrame:
    """Summarize pairwise dependence at a broader family level."""
    if pair_events.empty:
        return pd.DataFrame()

    normalized = _normalize_binary_broad_pairs(pair_events)
    group_cols = [
        "relation_type",
        "stat_a",
        "stat_b",
        "threshold_band_a",
        "threshold_band_b",
        "prop_family_a",
        "prop_family_b",
    ]
    records: list[dict[str, object]] = []
    for keys, group in normalized.groupby(group_cols):
        records.append(_summarize_pair_group(group, dict(zip(group_cols, keys))))

    result = pd.DataFrame(records).sort_values(
        ["lift", "phi", "n_obs"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)
    return result


def _safe_rank_corr(a: pd.Series, b: pd.Series) -> float:
    if len(a) < 2 or a.nunique(dropna=True) < 2 or b.nunique(dropna=True) < 2:
        return float("nan")
    return float(a.rank(method="average").corr(b.rank(method="average")))


def _safe_linear_corr(a: pd.Series, b: pd.Series) -> float:
    if len(a) < 2 or a.nunique(dropna=True) < 2 or b.nunique(dropna=True) < 2:
        return float("nan")
    return float(a.corr(b))


def _upper_tail_metrics(a: pd.Series, b: pd.Series) -> tuple[float, float, float]:
    if len(a) < 4:
        return float("nan"), float("nan"), float("nan")

    upper_a = a >= a.quantile(0.75)
    upper_b = b >= b.quantile(0.75)
    joint_rate = float((upper_a & upper_b).mean())
    expected_rate = float(upper_a.mean() * upper_b.mean())
    lift = (joint_rate / expected_rate) if expected_rate > 0 else float("nan")
    return joint_rate, expected_rate, lift


def _summarize_raw_pair_group(group: pd.DataFrame, group_fields: dict[str, object]) -> dict[str, object]:
    values_a = pd.to_numeric(group["realized_value_a"], errors="coerce")
    values_b = pd.to_numeric(group["realized_value_b"], errors="coerce")
    valid = pd.DataFrame({"a": values_a, "b": values_b}).dropna()
    n_obs = len(valid)
    if n_obs == 0:
        return {
            **group_fields,
            "n_obs": 0,
            "support_tier": "insufficient",
        }

    pearson_corr = _safe_linear_corr(valid["a"], valid["b"])
    spearman_corr = _safe_rank_corr(valid["a"], valid["b"])
    upper_joint_rate, expected_upper_joint_rate, upper_tail_lift = _upper_tail_metrics(valid["a"], valid["b"])

    return {
        **group_fields,
        "n_obs": n_obs,
        "mean_a": round(float(valid["a"].mean()), 4),
        "mean_b": round(float(valid["b"].mean()), 4),
        "std_a": round(float(valid["a"].std(ddof=1)), 4) if n_obs > 1 else 0.0,
        "std_b": round(float(valid["b"].std(ddof=1)), 4) if n_obs > 1 else 0.0,
        "pearson_corr": round(float(pearson_corr), 4) if not pd.isna(pearson_corr) else np.nan,
        "spearman_corr": round(float(spearman_corr), 4) if not pd.isna(spearman_corr) else np.nan,
        "abs_pearson_corr": round(abs(float(pearson_corr)), 4) if not pd.isna(pearson_corr) else np.nan,
        "abs_spearman_corr": round(abs(float(spearman_corr)), 4) if not pd.isna(spearman_corr) else np.nan,
        "upper_joint_rate": round(float(upper_joint_rate), 4) if not pd.isna(upper_joint_rate) else np.nan,
        "expected_upper_joint_rate": round(float(expected_upper_joint_rate), 4)
        if not pd.isna(expected_upper_joint_rate)
        else np.nan,
        "upper_tail_lift": round(float(upper_tail_lift), 4) if not pd.isna(upper_tail_lift) else np.nan,
        "support_tier": _pair_support_tier(n_obs),
    }


def summarize_specific_raw_value_dependence(raw_pair_events: pd.DataFrame) -> pd.DataFrame:
    """Summarize raw-value dependence at the specific pair level."""
    if raw_pair_events.empty:
        return pd.DataFrame()

    group_cols = [
        "relation_type",
        "raw_leg_label_a",
        "raw_leg_label_b",
        "player_name_a",
        "player_name_b",
        "stat_a",
        "stat_b",
        "player_team_a",
        "player_team_b",
    ]
    records: list[dict[str, object]] = []
    for keys, group in raw_pair_events.groupby(group_cols):
        records.append(_summarize_raw_pair_group(group, dict(zip(group_cols, keys))))

    return pd.DataFrame(records).sort_values(
        ["abs_pearson_corr", "abs_spearman_corr", "n_obs"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)


def summarize_broad_raw_value_dependence(raw_pair_events: pd.DataFrame) -> pd.DataFrame:
    """Summarize raw-value dependence at the stat-family level."""
    if raw_pair_events.empty:
        return pd.DataFrame()

    normalized = _normalize_raw_broad_pairs(raw_pair_events)
    group_cols = ["relation_type", "stat_a", "stat_b"]
    records: list[dict[str, object]] = []
    for keys, group in normalized.groupby(group_cols):
        records.append(_summarize_raw_pair_group(group, dict(zip(group_cols, keys))))

    return pd.DataFrame(records).sort_values(
        ["abs_pearson_corr", "abs_spearman_corr", "n_obs"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)


def summarize_regime_pair_dependence(pair_events: pd.DataFrame) -> pd.DataFrame:
    """Summarize binary pair dependence across shared regimes."""
    if pair_events.empty:
        return pd.DataFrame()

    normalized = _normalize_binary_broad_pairs(pair_events)
    regime_columns = ["shared_is_home", "shared_back_to_back", "shared_rest_bucket", "shared_season_phase"]
    records: list[dict[str, object]] = []
    for regime_col in regime_columns:
        if regime_col not in pair_events.columns:
            continue
        group_cols = ["relation_type", "stat_a", "stat_b", regime_col]
        for keys, group in normalized.groupby(group_cols):
            relation_type, stat_a, stat_b, regime_value = keys
            records.append(
                _summarize_pair_group(
                    group,
                    {
                        "layer": "binary_hits",
                        "relation_type": relation_type,
                        "stat_a": stat_a,
                        "stat_b": stat_b,
                        "regime_dimension": regime_col,
                        "regime_value": regime_value,
                    },
                )
            )

    if not records:
        return pd.DataFrame()

    return pd.DataFrame(records).sort_values(
        ["lift", "phi", "n_obs"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)


def summarize_regime_raw_value_dependence(raw_pair_events: pd.DataFrame) -> pd.DataFrame:
    """Summarize raw-value dependence across shared regimes."""
    if raw_pair_events.empty:
        return pd.DataFrame()

    normalized = _normalize_raw_broad_pairs(raw_pair_events)
    regime_columns = ["shared_is_home", "shared_back_to_back", "shared_rest_bucket", "shared_season_phase"]
    records: list[dict[str, object]] = []
    for regime_col in regime_columns:
        if regime_col not in raw_pair_events.columns:
            continue
        group_cols = ["relation_type", "stat_a", "stat_b", regime_col]
        for keys, group in normalized.groupby(group_cols):
            relation_type, stat_a, stat_b, regime_value = keys
            records.append(
                _summarize_raw_pair_group(
                    group,
                    {
                        "layer": "raw_values",
                        "relation_type": relation_type,
                        "stat_a": stat_a,
                        "stat_b": stat_b,
                        "regime_dimension": regime_col,
                        "regime_value": regime_value,
                    },
                )
            )

    if not records:
        return pd.DataFrame()

    return pd.DataFrame(records).sort_values(
        ["abs_pearson_corr", "abs_spearman_corr", "n_obs"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)


def build_dependence_outputs(cleaned_df: pd.DataFrame, threshold_hits: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build binary, raw-value, and regime-conditioned dependence outputs."""
    pair_events = build_pair_events(threshold_hits)
    raw_pair_events = build_raw_value_pair_events(cleaned_df)
    return {
        "pair_events": pair_events,
        "broad_dependence": summarize_broad_pair_dependence(pair_events),
        "specific_dependence": summarize_specific_pair_dependence(pair_events),
        "raw_pair_events": raw_pair_events,
        "broad_raw_dependence": summarize_broad_raw_value_dependence(raw_pair_events),
        "specific_raw_dependence": summarize_specific_raw_value_dependence(raw_pair_events),
        "regime_dependence": summarize_regime_pair_dependence(pair_events),
        "raw_regime_dependence": summarize_regime_raw_value_dependence(raw_pair_events),
    }
