"""Inference layer for reliability, dependence, and regime-shift questions."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm


def _bh_adjust(p_values: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjustment for multiple testing."""
    if p_values.empty:
        return p_values

    valid = p_values.notna()
    adjusted = pd.Series(np.nan, index=p_values.index, dtype=float)
    if not valid.any():
        return adjusted

    p = p_values[valid].astype(float)
    order = np.argsort(p.to_numpy())
    ranked = p.to_numpy()[order]
    n = len(ranked)
    scaled = ranked * n / np.arange(1, n + 1)
    monotone = np.minimum.accumulate(scaled[::-1])[::-1]
    monotone = np.clip(monotone, 0.0, 1.0)

    adjusted_values = np.empty(n, dtype=float)
    adjusted_values[order] = monotone
    adjusted.loc[p.index] = adjusted_values
    return adjusted


def _support_label(n_obs: int) -> str:
    if n_obs >= 80:
        return "strongly_supported"
    if n_obs >= 40:
        return "supported"
    if n_obs >= 20:
        return "exploratory"
    return "insufficient"


def _two_proportion_test(
    successes_a: int,
    n_a: int,
    successes_b: int,
    n_b: int,
    alternative: str = "greater",
) -> tuple[float, float, float]:
    """One-sided or two-sided two-proportion z-test."""
    if min(n_a, n_b) <= 0:
        return float("nan"), float("nan"), float("nan")

    p_a = successes_a / n_a
    p_b = successes_b / n_b
    pooled = (successes_a + successes_b) / (n_a + n_b)
    variance = pooled * (1 - pooled) * ((1 / n_a) + (1 / n_b))
    if variance <= 0:
        return p_a, p_b, float("nan")

    z_score = (p_a - p_b) / math.sqrt(variance)
    if alternative == "greater":
        p_value = 1 - norm.cdf(z_score)
    elif alternative == "less":
        p_value = norm.cdf(z_score)
    else:
        p_value = 2 * (1 - norm.cdf(abs(z_score)))
    return p_a, p_b, float(p_value)


def test_player_threshold_vs_family_baseline(threshold_hits: pd.DataFrame) -> pd.DataFrame:
    """Test whether player-threshold hit rates exceed their broad prop-family baseline."""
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
        player_id, player_name, player_team, stat, threshold, threshold_label, threshold_band, prop_family = keys
        player_successes = int(group["hit"].sum())
        player_n = len(group)

        baseline_group = threshold_hits[
            (threshold_hits["prop_family"] == prop_family)
            & (threshold_hits["player_id"] != player_id)
        ]
        baseline_successes = int(baseline_group["hit"].sum())
        baseline_n = len(baseline_group)
        player_rate, baseline_rate, p_value = _two_proportion_test(
            player_successes,
            player_n,
            baseline_successes,
            baseline_n,
            alternative="greater",
        )
        records.append(
            {
                "player_id": player_id,
                "player_name": player_name,
                "player_team": player_team,
                "stat": stat,
                "threshold": threshold,
                "threshold_label": threshold_label,
                "threshold_band": threshold_band,
                "prop_family": prop_family,
                "player_sample_size": player_n,
                "player_hit_count": player_successes,
                "player_hit_rate": round(float(player_rate), 4) if not pd.isna(player_rate) else np.nan,
                "baseline_sample_size": baseline_n,
                "baseline_hit_count": baseline_successes,
                "baseline_hit_rate": round(float(baseline_rate), 4) if not pd.isna(baseline_rate) else np.nan,
                "hit_rate_delta": round(float(player_rate - baseline_rate), 4)
                if not pd.isna(player_rate) and not pd.isna(baseline_rate)
                else np.nan,
                "p_value": p_value,
                "support_tier": _support_label(player_n),
            }
        )

    result = pd.DataFrame(records)
    if result.empty:
        return result

    result["fdr_q_value"] = _bh_adjust(result["p_value"])
    result["significant_at_05"] = result["fdr_q_value"] <= 0.05
    return result.sort_values(
        ["significant_at_05", "hit_rate_delta", "player_sample_size"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def test_pair_dependence_vs_independence(specific_dependence: pd.DataFrame) -> pd.DataFrame:
    """Test whether pair co-hit rates exceed the independence expectation."""
    if specific_dependence.empty:
        return pd.DataFrame()

    result = specific_dependence.copy()
    p_values: list[float] = []
    for _, row in result.iterrows():
        n_obs = int(row["n_obs"])
        co_hit_count = int(row["co_hit_count"])
        expected_joint = float(row["expected_joint_hit_rate"])
        if n_obs <= 0 or np.isnan(expected_joint) or expected_joint <= 0 or expected_joint >= 1:
            p_values.append(np.nan)
            continue
        test = binomtest(co_hit_count, n=n_obs, p=expected_joint, alternative="greater")
        p_values.append(float(test.pvalue))

    result["p_value"] = p_values
    result["fdr_q_value"] = _bh_adjust(result["p_value"])
    result["significant_at_05"] = result["fdr_q_value"] <= 0.05
    return result.sort_values(
        ["significant_at_05", "lift", "n_obs"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)


def test_regime_shift_vs_global_baseline(
    regime_dependence: pd.DataFrame,
    broad_dependence: pd.DataFrame,
) -> pd.DataFrame:
    """Test whether regime-conditioned pair hit rates exceed their broad baseline."""
    if regime_dependence.empty or broad_dependence.empty:
        return pd.DataFrame()

    baseline_cols = ["relation_type", "stat_a", "stat_b", "co_hit_count", "n_obs", "joint_hit_rate"]
    baseline = broad_dependence[baseline_cols].rename(
        columns={
            "co_hit_count": "baseline_co_hit_count",
            "n_obs": "baseline_n_obs",
            "joint_hit_rate": "baseline_joint_hit_rate",
        }
    )
    merged = regime_dependence.merge(
        baseline,
        on=["relation_type", "stat_a", "stat_b"],
        how="left",
    )

    p_values: list[float] = []
    deltas: list[float] = []
    for _, row in merged.iterrows():
        successes_a = int(row["co_hit_count"])
        n_a = int(row["n_obs"])
        successes_b = int(row["baseline_co_hit_count"]) if not pd.isna(row["baseline_co_hit_count"]) else 0
        n_b = int(row["baseline_n_obs"]) if not pd.isna(row["baseline_n_obs"]) else 0
        regime_rate, baseline_rate, p_value = _two_proportion_test(
            successes_a,
            n_a,
            successes_b,
            n_b,
            alternative="two-sided",
        )
        deltas.append(
            round(float(regime_rate - baseline_rate), 4)
            if not pd.isna(regime_rate) and not pd.isna(baseline_rate)
            else np.nan
        )
        p_values.append(p_value)

    merged["joint_rate_delta_vs_baseline"] = deltas
    merged["p_value"] = p_values
    merged["fdr_q_value"] = _bh_adjust(merged["p_value"])
    merged["significant_at_05"] = merged["fdr_q_value"] <= 0.05
    return merged.sort_values(
        ["significant_at_05", "joint_rate_delta_vs_baseline", "n_obs"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)


def build_inference_outputs(
    threshold_hits: pd.DataFrame,
    dependence_outputs: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Build the inferential layer for the current study state."""
    player_vs_family = test_player_threshold_vs_family_baseline(threshold_hits)
    pair_vs_independence = test_pair_dependence_vs_independence(
        dependence_outputs.get("specific_dependence", pd.DataFrame())
    )
    regime_shift = test_regime_shift_vs_global_baseline(
        dependence_outputs.get("regime_dependence", pd.DataFrame()),
        dependence_outputs.get("broad_dependence", pd.DataFrame()),
    )
    return {
        "player_vs_family_baseline": player_vs_family,
        "pair_vs_independence": pair_vs_independence,
        "regime_shift_tests": regime_shift,
    }
