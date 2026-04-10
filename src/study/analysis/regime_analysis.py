"""Driver and regime analysis for reliability and dependence outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score


CONTEXT_COLUMNS = [
    "prop_family",
    "stat",
    "threshold_band",
    "is_home",
    "back_to_back",
    "rest_bucket",
    "season_phase",
    "road_trip_phase",
    "home_stand_phase",
    "game_density_7d_bucket",
    "game_density_14d_bucket",
    "rest_differential_bucket",
]


def summarize_reliability_by_context(
    threshold_hits: pd.DataFrame,
    context_col: str,
) -> pd.DataFrame:
    """Summarize hit reliability within a single context dimension."""
    if threshold_hits.empty or context_col not in threshold_hits.columns:
        return pd.DataFrame()

    group_cols = ["prop_family", "stat", "threshold_band", context_col]
    records = []
    for keys, group in threshold_hits.groupby(group_cols):
        prop_family, stat, threshold_band, context_value = keys
        records.append(
            {
                "context": context_col,
                "context_value": context_value,
                "prop_family": prop_family,
                "stat": stat,
                "threshold_band": threshold_band,
                "sample_size": len(group),
                "hit_count": int(group["hit"].sum()),
                "hit_rate": round(float(group["hit"].mean()), 4),
                "avg_minutes": round(float(group["minutes_played"].mean()), 2) if "minutes_played" in group.columns else np.nan,
                "avg_rest_days": round(float(group["days_rest"].mean()), 2) if "days_rest" in group.columns else np.nan,
            }
        )

    result = pd.DataFrame(records).sort_values(
        ["hit_rate", "sample_size"],
        ascending=[False, False],
    ).reset_index(drop=True)
    return result


def build_context_reliability_views(
    threshold_hits: pd.DataFrame,
    context_columns: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build reliability tables across multiple context dimensions."""
    contexts = context_columns or [
        "is_home",
        "back_to_back",
        "rest_bucket",
        "season_phase",
        "road_trip_phase",
        "home_stand_phase",
        "game_density_7d_bucket",
        "game_density_14d_bucket",
        "rest_differential_bucket",
    ]
    views: dict[str, pd.DataFrame] = {}
    for context_col in contexts:
        views[context_col] = summarize_reliability_by_context(threshold_hits, context_col)
    return views


def fit_reliability_driver_model(threshold_hits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit a simple interpretable logistic model for hit probability drivers."""
    if threshold_hits.empty:
        return pd.DataFrame(), pd.DataFrame()

    model_df = threshold_hits.copy()
    available_contexts = [col for col in CONTEXT_COLUMNS if col in model_df.columns]
    if not available_contexts:
        return pd.DataFrame(), pd.DataFrame()

    numeric_cols = [
        col
        for col in [
            "minutes_played",
            "days_rest",
            "road_trip_phase",
            "home_stand_phase",
            "workload_games_last_7d",
            "workload_games_last_14d",
            "team_road_trip_phase",
            "team_home_stand_phase",
            "team_games_last_7d",
            "team_games_last_14d",
            "team_days_rest",
            "opponent_team_days_rest",
            "rest_differential",
        ]
        if col in model_df.columns
    ]

    feature_df = pd.get_dummies(model_df[available_contexts], columns=[col for col in available_contexts if model_df[col].dtype == object], drop_first=False)
    for col in numeric_cols:
        feature_df[col] = pd.to_numeric(model_df[col], errors="coerce").fillna(0.0)

    if feature_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    y = model_df["hit"].astype(int)
    if y.nunique() < 2:
        return pd.DataFrame(), pd.DataFrame()

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(feature_df, y)
    pred_prob = clf.predict_proba(feature_df)[:, 1]

    coefficients = pd.DataFrame(
        {
            "feature": feature_df.columns,
            "coefficient": clf.coef_[0],
        }
    )
    coefficients["abs_coefficient"] = coefficients["coefficient"].abs()
    coefficients = coefficients.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)

    metrics = pd.DataFrame(
        [
            {
                "n_obs": len(model_df),
                "n_features": feature_df.shape[1],
                "positive_rate": round(float(y.mean()), 4),
                "predicted_rate": round(float(pred_prob.mean()), 4),
                "roc_auc": round(float(roc_auc_score(y, pred_prob)), 4),
                "brier": round(float(brier_score_loss(y, pred_prob)), 4),
            }
        ]
    )
    return coefficients, metrics


def build_driver_regime_outputs(threshold_hits: pd.DataFrame) -> dict[str, object]:
    """Build the first driver/regime output bundle."""
    context_views = build_context_reliability_views(threshold_hits)
    coefficients, metrics = fit_reliability_driver_model(threshold_hits)
    return {
        "context_views": context_views,
        "driver_coefficients": coefficients,
        "driver_metrics": metrics,
    }
