"""Decision-facing report assembly for the refactored study."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from study.config import REPORTS_DIR
from study.reporting.artifacts import slugify


def _table_markdown(
    df: pd.DataFrame,
    columns: list[str],
    top_n: int = 10,
) -> str:
    """Render a compact markdown table from a dataframe."""
    available = [col for col in columns if col in df.columns]
    if df.empty or not available:
        return "_No rows available._"
    table_df = df[available].head(top_n).copy()
    return table_df.to_markdown(index=False)


def _write_markdown(path: Path, lines: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return str(path)


def _build_team_breakdown_tables(
    candidate_legs: pd.DataFrame,
    top_events_per_team: int = 8,
) -> dict[str, pd.DataFrame]:
    """Build team-level tables with two thresholds per player-stat event."""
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


def save_betting_report(
    *,
    cleaned_df: pd.DataFrame,
    family_table: pd.DataFrame,
    candidate_legs_practical: pd.DataFrame,
    candidate_legs_research: pd.DataFrame,
    candidate_pairs_context: pd.DataFrame,
    leakage_daily_summary: pd.DataFrame,
    regime_shift_tests: pd.DataFrame,
    root_dir: Path | None = None,
    name: str = "betting_report",
) -> str:
    """Save the main decision-facing report."""
    report_dir = root_dir or REPORTS_DIR
    path = report_dir / f"{slugify(name)}.md"

    lines = [
        "# Betting Report",
        "",
        "This report separates historical research summaries from practical, leakage-adjusted betting-style outputs.",
        "",
        "## 1. Historical Strength",
        "",
        "Broad prop-family reliability highlights:",
        "",
        _table_markdown(
            family_table,
            [
                "prop_family",
                "stat",
                "threshold_band",
                "sample_size",
                "raw_hit_rate",
                "wilson_lower_bound",
                "reliability_score",
            ],
            top_n=10,
        ),
        "",
        "Top retrospective player-threshold findings:",
        "",
        _table_markdown(
            candidate_legs_research,
            [
                "screen_rank",
                "leg_label",
                "sample_size",
                "raw_hit_rate",
                "wilson_lower_bound",
                "screen_probability",
                "Adjusted Score",
                "screen_score",
            ],
            top_n=12,
        ),
        "",
        "## 2. Practical Betting Options",
        "",
        "Latest leakage-adjusted candidate legs, using only information available before the evaluation date:",
        "",
        _table_markdown(
            candidate_legs_practical,
            [
                "evaluation_date",
                "screen_rank",
                "leg_label",
                "sample_size",
                "screen_probability",
                "Adjusted Score",
                "screen_score",
                "candidate_type",
                "support_tier",
            ],
            top_n=12,
        ),
        "",
        "Leakage-adjusted daily recommendation summary:",
        "",
        _table_markdown(
            leakage_daily_summary,
            [
                "evaluation_date",
                "recommended_legs",
                "resolved_legs",
                "realized_hit_rate",
                "avg_screen_probability",
                "avg_screen_score",
                "validated_candidate_share",
            ],
            top_n=15,
        ),
        "",
        "## 3. Team Breakdown",
        "",
        "Team-level view of the strongest player-stat events. Each row shows two thresholds for the same event so the table reflects a more practical range rather than a single isolated line.",
        "",
    ]

    team_breakdown_tables = _build_team_breakdown_tables(candidate_legs_practical)
    if not team_breakdown_tables:
        team_breakdown_tables = _build_team_breakdown_tables(candidate_legs_research)
    if team_breakdown_tables:
        for team_name, team_table in team_breakdown_tables.items():
            lines.extend(
                [
                    f"### {team_name}",
                    "",
                    _table_markdown(
                        team_table,
                        [
                            "event",
                            "threshold_1",
                            "hit_prob_1",
                            "adjusted_score_1",
                            "threshold_2",
                            "hit_prob_2",
                            "adjusted_score_2",
                            "support_tier",
                            "candidate_type",
                        ],
                        top_n=8,
                    ),
                    "",
                ]
            )
    else:
        lines.extend(["_No team-level two-threshold rows available._", ""])

    lines.extend(
        [
        "## 4. Dependency And Context Warnings",
        "",
        "Context-sensitive candidate pair findings:",
        "",
        _table_markdown(
            candidate_pairs_context,
            [
                "combination_rank",
                "relation_type",
                "leg_label_a",
                "leg_label_b",
                "screen_joint_probability",
                "lift",
                "phi",
                "dependence_profile",
                "combination_score",
            ],
            top_n=12,
        ),
        "",
        "Largest regime-shift warnings or opportunities:",
        "",
        _table_markdown(
            regime_shift_tests,
            [
                "relation_type",
                "stat_a",
                "stat_b",
                "regime_dimension",
                "regime_value",
                "joint_rate_delta_vs_baseline",
                "fdr_q_value",
                "significant_at_05",
            ],
            top_n=12,
        ),
        "",
        "## 5. Methodology Notes",
        "",
        f"- Cleaned player-game rows: {len(cleaned_df):,}",
        f"- Unique players: {cleaned_df['player_id'].nunique() if 'player_id' in cleaned_df.columns else 0}",
        f"- Teams: {cleaned_df['player_team'].nunique() if 'player_team' in cleaned_df.columns else 0}",
        "- Historical strength tables are retrospective research summaries.",
        "- Practical betting options are leakage-adjusted and time-respecting.",
        "- Dependency/context outputs should be read as concentration warnings or coordinated-exposure notes, not as standalone recommendations.",
        ]
    )
    return _write_markdown(path, lines)


def save_appendix_report(
    *,
    descriptive_outputs: dict[str, pd.DataFrame] | None,
    contextual_outputs: dict[str, pd.DataFrame] | None,
    driver_outputs: dict[str, object] | None,
    root_dir: Path | None = None,
    name: str = "betting_report_appendix",
) -> str:
    """Save a supporting appendix report for diagnostics and context."""
    report_dir = root_dir or REPORTS_DIR
    path = report_dir / f"{slugify(name)}.md"

    descriptive_outputs = descriptive_outputs or {}
    contextual_outputs = contextual_outputs or {}
    driver_outputs = driver_outputs or {}

    lines = [
        "# Betting Report Appendix",
        "",
        "This appendix contains supporting diagnostics and descriptive context that should not dominate the final betting recommendations.",
        "",
        "## Descriptive Team Summary",
        "",
        _table_markdown(
            descriptive_outputs.get("team_agg", pd.DataFrame()),
            [
                "player_team",
                "total_player_games",
                "avg_PTS",
                "avg_AST",
                "avg_REB",
                "win_rate",
            ],
            top_n=15,
        ),
        "",
        "## Home / Away Context",
        "",
        _table_markdown(
            contextual_outputs.get("home_away", pd.DataFrame()),
            ["location", "Games", "Avg PTS", "Avg AST", "Avg REB", "Win Rate"],
            top_n=10,
        ),
        "",
        "## Season Phase Context",
        "",
        _table_markdown(
            contextual_outputs.get("season_phase", pd.DataFrame()),
            ["season_phase", "Games", "Avg PTS", "Avg AST", "Avg REB", "Win Rate"],
            top_n=10,
        ),
        "",
        "## Schedule-State Context",
        "",
        _table_markdown(
            driver_outputs.get("context_views", {}).get("road_trip_phase", pd.DataFrame()),
            [
                "context_value",
                "prop_family",
                "stat",
                "threshold_band",
                "sample_size",
                "hit_rate",
                "avg_minutes",
                "avg_rest_days",
            ],
            top_n=12,
        ),
        "",
        _table_markdown(
            driver_outputs.get("context_views", {}).get("rest_differential_bucket", pd.DataFrame()),
            [
                "context_value",
                "prop_family",
                "stat",
                "threshold_band",
                "sample_size",
                "hit_rate",
                "avg_minutes",
                "avg_rest_days",
            ],
            top_n=12,
        ),
        "",
        "## Driver Model Summary",
        "",
        _table_markdown(
            driver_outputs.get("driver_metrics", pd.DataFrame()),
            ["n_obs", "n_features", "positive_rate", "predicted_rate", "roc_auc", "brier"],
            top_n=5,
        ),
        "",
        "Top driver coefficients:",
        "",
        _table_markdown(
            driver_outputs.get("driver_coefficients", pd.DataFrame()),
            ["feature", "coefficient", "abs_coefficient"],
            top_n=15,
        ),
    ]
    return _write_markdown(path, lines)
