"""Time-respecting, leakage-adjusted analysis helpers."""

from __future__ import annotations

from datetime import date

import pandas as pd

from study.analysis.inference import test_player_threshold_vs_family_baseline
from study.analysis.prop_consistency import build_reliability_outputs
from study.modeling.screener import build_candidate_leg_screen


def historical_snapshot_builder(
    threshold_hits: pd.DataFrame,
    date_cutoff: date | str | pd.Timestamp,
) -> pd.DataFrame:
    """Materialize the threshold-hit history available strictly before a cutoff date."""
    if threshold_hits.empty or "game_date_only" not in threshold_hits.columns:
        return pd.DataFrame()

    cutoff_date = pd.Timestamp(date_cutoff).date()
    snapshot = threshold_hits[threshold_hits["game_date_only"] < cutoff_date].copy()
    return snapshot.sort_values(["game_date", "player_name", "stat", "threshold"]).reset_index(drop=True)


def build_leakage_adjusted_screen_history(
    threshold_hits: pd.DataFrame,
    top_n: int = 20,
    max_evaluation_dates: int = 15,
    min_history_rows: int = 500,
) -> pd.DataFrame:
    """Create a date-respecting screening history using only pre-date information."""
    if threshold_hits.empty or "game_date_only" not in threshold_hits.columns:
        return pd.DataFrame()

    evaluation_dates = sorted(pd.Series(threshold_hits["game_date_only"]).dropna().unique())
    if not evaluation_dates:
        return pd.DataFrame()
    evaluation_dates = evaluation_dates[-max_evaluation_dates:]

    records: list[pd.DataFrame] = []
    merge_cols = [
        "player_id",
        "player_name",
        "stat",
        "threshold",
        "threshold_label",
        "threshold_band",
        "prop_family",
    ]

    for evaluation_date in evaluation_dates:
        snapshot = historical_snapshot_builder(threshold_hits, evaluation_date)
        if len(snapshot) < min_history_rows:
            continue

        reliability_outputs = build_reliability_outputs(snapshot)
        player_vs_family = test_player_threshold_vs_family_baseline(snapshot)
        candidate_legs = build_candidate_leg_screen(
            reliability_outputs.get("player_threshold_reliability", pd.DataFrame()),
            player_vs_family,
        ).head(top_n)
        if candidate_legs.empty:
            continue

        current_day_hits = threshold_hits[threshold_hits["game_date_only"] == evaluation_date].copy()
        available_cols = merge_cols + [
            col
            for col in ["hit", "realized_value", "game_id", "game_date", "player_team", "opponent_team"]
            if col in current_day_hits.columns
        ]
        current_day_hits = current_day_hits[available_cols].rename(
            columns={
                "hit": "realized_hit_on_eval_date",
                "realized_value": "realized_value_on_eval_date",
                "game_id": "evaluation_game_id",
                "game_date": "evaluation_game_date",
            }
        )

        snapshot_end_date = snapshot["game_date_only"].max() if "game_date_only" in snapshot.columns and not snapshot.empty else None
        candidate_legs = candidate_legs.merge(current_day_hits, on=merge_cols, how="left")
        candidate_legs["evaluation_date"] = evaluation_date
        candidate_legs["snapshot_rows"] = len(snapshot)
        candidate_legs["snapshot_end_date"] = snapshot_end_date
        candidate_legs["methodology_mode"] = "practical_time_aware"
        candidate_legs["recommendation_view"] = "candidate_legs_practical_view"
        records.append(candidate_legs)

    if not records:
        return pd.DataFrame()

    history = pd.concat(records, ignore_index=True)
    history = history.sort_values(["evaluation_date", "screen_rank"]).reset_index(drop=True)
    return history


def summarize_leakage_adjusted_daily_results(screen_history: pd.DataFrame) -> pd.DataFrame:
    """Summarize realized outcomes of date-respecting candidate legs by evaluation date."""
    if screen_history.empty or "evaluation_date" not in screen_history.columns:
        return pd.DataFrame()

    records: list[dict[str, object]] = []
    for evaluation_date, group in screen_history.groupby("evaluation_date"):
        realized = group["realized_hit_on_eval_date"].dropna() if "realized_hit_on_eval_date" in group.columns else pd.Series(dtype=float)
        records.append(
            {
                "evaluation_date": evaluation_date,
                "recommended_legs": len(group),
                "resolved_legs": int(realized.notna().sum()) if not realized.empty else 0,
                "realized_hit_rate": round(float(realized.mean()), 4) if not realized.empty else pd.NA,
                "avg_screen_probability": round(float(group["screen_probability"].mean()), 4)
                if "screen_probability" in group.columns and not group.empty
                else pd.NA,
                "avg_screen_score": round(float(group["screen_score"].mean()), 4)
                if "screen_score" in group.columns and not group.empty
                else pd.NA,
                "validated_candidate_share": round(float((group["candidate_type"] == "validated_candidate").mean()), 4)
                if "candidate_type" in group.columns and not group.empty
                else pd.NA,
                "snapshot_rows": int(group["snapshot_rows"].max()) if "snapshot_rows" in group.columns else pd.NA,
            }
        )

    return pd.DataFrame(records).sort_values("evaluation_date").reset_index(drop=True)


def build_leakage_adjusted_outputs(
    threshold_hits: pd.DataFrame,
    top_n: int = 20,
    max_evaluation_dates: int = 15,
    min_history_rows: int = 500,
) -> dict[str, pd.DataFrame]:
    """Build time-aware practical screening outputs to complement retrospective research outputs."""
    screen_history = build_leakage_adjusted_screen_history(
        threshold_hits,
        top_n=top_n,
        max_evaluation_dates=max_evaluation_dates,
        min_history_rows=min_history_rows,
    )
    daily_summary = summarize_leakage_adjusted_daily_results(screen_history)

    latest_candidates = pd.DataFrame()
    if not screen_history.empty:
        latest_date = screen_history["evaluation_date"].max()
        latest_candidates = (
            screen_history[screen_history["evaluation_date"] == latest_date]
            .sort_values("screen_rank")
            .reset_index(drop=True)
        )

    return {
        "candidate_legs_practical_view": latest_candidates,
        "leakage_adjusted_screen_history": screen_history,
        "leakage_adjusted_daily_summary": daily_summary,
    }
