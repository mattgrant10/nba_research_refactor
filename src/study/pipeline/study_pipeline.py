"""Top-level console-first study pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from study.analysis.player_analysis import (
    aggregate_by_player,
    build_player_leaderboards,
    build_player_level_summary,
)
from study.analysis.dependencies import build_dependence_outputs
from study.analysis.inference import build_inference_outputs
from study.analysis.leakage_adjusted import build_leakage_adjusted_outputs
from study.analysis.regime_analysis import build_driver_regime_outputs
from study.analysis.prop_consistency import (
    build_reliability_outputs,
    build_threshold_hit_indicators,
)
from study.analysis.team_analysis import aggregate_by_team, build_team_leaderboard
from study.analysis.temporal_analysis import (
    analyze_home_away_performance,
    analyze_temporal_trends,
    analyze_win_loss_performance,
)
from study.io.loaders import DataLoadError, load_raw_player_stats
from study.prep.clean_player_stats import build_clean_player_games, save_player_game_artifacts
from study.modeling.screener import build_screening_outputs, build_team_breakdown_tables
from study.reporting import (
    display_dataframe,
    display_summary_stats,
    print_banner,
    print_kv_block,
    save_appendix_report,
    save_betting_report,
    save_manifest,
    save_markdown_report,
    print_step_footer,
    print_step_header,
    print_warning_block,
    save_default_research_figures,
    save_named_tables,
    setup_run_logging,
)


def _apply_raw_date_filter(
    raw_df: pd.DataFrame,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Filter the raw dataset by game date before downstream processing."""
    if raw_df.empty or (start_date is None and end_date is None):
        return raw_df

    if "gameDateTimeEst" in raw_df.columns:
        date_col = "gameDateTimeEst"
    elif "game_date" in raw_df.columns:
        date_col = "game_date"
    else:
        return raw_df

    filtered = raw_df.copy()
    parsed_dates = pd.to_datetime(filtered[date_col], errors="coerce")
    mask = pd.Series(True, index=filtered.index)

    if start_date:
        mask &= parsed_dates >= pd.Timestamp(start_date)
    if end_date:
        end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        mask &= parsed_dates <= end_ts

    return filtered.loc[mask].reset_index(drop=True)


def main(
    input_path: str | Path | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> int:
    """First real console-first stage of the refactored study workflow."""
    log_file = setup_run_logging(run_name="study_scaffold", level=logging.INFO)

    print_banner(
        "NBA RESEARCH REFACTOR",
        subtitle="Load And Clean PlayerStatistics Stage",
    )
    print_kv_block(
        "Run Metadata",
        [
            ("Log file", log_file),
            ("Mode", "load-clean-stage"),
            ("Primary goal", "canonical single-source game-level dataset"),
            ("Scope", "PlayerStatistics only, no videos or market odds"),
            ("Input override", input_path or "auto-discover"),
            ("Start date", start_date or "none"),
            ("End date", end_date or "none"),
        ],
    )

    print_step_header("Load raw playerstatistics dataset", step_number=1, total_steps=12)
    try:
        loaded = load_raw_player_stats(path=input_path)
    except DataLoadError as exc:
        print_warning_block(
            [
                str(exc),
                "Place the historical raw CSV or XLSX file into data/raw, or pass --input explicitly.",
            ],
            title="RAW DATA NOT FOUND",
        )
        print_step_footer("Load raw playerstatistics dataset", status="SKIPPED")
        return 0

    filtered_raw_df = _apply_raw_date_filter(
        loaded.dataframe,
        start_date=start_date,
        end_date=end_date,
    )
    if filtered_raw_df.empty:
        print_warning_block(
            [
                "The requested date filter returned zero rows.",
                f"Input file: {loaded.path}",
                f"Start date: {start_date or 'none'}",
                f"End date: {end_date or 'none'}",
            ],
            title="DATE FILTER REMOVED ALL ROWS",
        )
        print_step_footer("Load raw playerstatistics dataset", status="SKIPPED")
        return 0

    print_kv_block(
        "Raw Dataset",
        [
            ("Source file", loaded.path),
            ("Rows before date filter", f"{len(loaded.dataframe):,}"),
            ("Rows after date filter", f"{len(filtered_raw_df):,}"),
            ("Columns", len(filtered_raw_df.columns)),
        ],
    )
    display_dataframe(filtered_raw_df, title="Raw PlayerStatistics Preview")
    print_step_footer("Load raw playerstatistics dataset")

    print_step_header("Standardize and clean game-level dataset", step_number=2, total_steps=12)
    standardized_df, cleaned_df = build_clean_player_games(filtered_raw_df)
    saved_paths = save_player_game_artifacts(standardized_df, cleaned_df)

    display_dataframe(
        standardized_df,
        title="Standardized Player Games Preview",
    )
    display_dataframe(
        cleaned_df,
        title="Cleaned Player Games Preview",
    )
    display_summary_stats(
        cleaned_df,
        columns=[
            col
            for col in ["pts", "ast", "reb", "fg3m", "minutes_played", "days_rest", "PTS_PER_MIN"]
            if col in cleaned_df.columns
        ],
        title="Cleaned Player Games Numeric Summary",
    )
    print_kv_block(
        "Saved Artifacts",
        [
            ("Standardized dataset", saved_paths["standardized"]),
            ("Cleaned dataset", saved_paths["cleaned"]),
        ],
    )
    print_step_footer("Standardize and clean game-level dataset")

    print_step_header("Run descriptive analysis stage", step_number=3, total_steps=12)
    player_summary = build_player_level_summary(cleaned_df)

    if player_summary["top_games"].empty:
        print_warning_block(
            ["Top-game preview could not be created because the cleaned dataset is empty."],
            title="PLAYER ANALYSIS WARNING",
        )
    else:
        display_dataframe(player_summary["top_games"], title="Top Single-Game Performances By Points")

    if player_summary["game_stats"]:
        display_summary_stats(
            cleaned_df,
            columns=player_summary["game_stats"],
            title="Player-Level Game Statistics Summary",
        )
    if player_summary["shooting_stats"]:
        display_summary_stats(
            cleaned_df,
            columns=player_summary["shooting_stats"],
            title="Player-Level Shooting Summary",
        )
    if player_summary["per_minute_stats"]:
        display_summary_stats(
            cleaned_df,
            columns=player_summary["per_minute_stats"],
            title="Player-Level Per-Minute Summary",
        )

    player_agg = aggregate_by_player(cleaned_df)
    display_dataframe(player_agg, title="Player Season Averages")

    player_leaderboards = build_player_leaderboards(player_agg)
    leaderboard_titles = {
        "top_ppg": "Top Players By Points Per Game",
        "top_apg": "Top Players By Assists Per Game",
        "top_rpg": "Top Players By Rebounds Per Game",
        "efficient_scorers": "Most Efficient Scorers (FG% With 10+ PPG)",
    }
    for key, table in player_leaderboards.items():
        display_dataframe(table, title=leaderboard_titles[key])

    team_agg = aggregate_by_team(cleaned_df)
    display_dataframe(team_agg, title="Team Statistics")
    display_dataframe(build_team_leaderboard(team_agg), title="Teams Ranked By Win Rate")
    descriptive_outputs = {
        "player_agg": player_agg,
        "team_agg": team_agg,
    }

    print_step_footer("Run descriptive analysis stage")

    print_step_header("Run contextual descriptive analysis", step_number=4, total_steps=12)
    home_away = analyze_home_away_performance(cleaned_df)
    win_loss = analyze_win_loss_performance(cleaned_df)
    temporal_outputs = analyze_temporal_trends(cleaned_df)

    if not home_away.empty:
        display_dataframe(home_away, title="Home Vs Away Performance")
    if not win_loss.empty:
        display_dataframe(win_loss, title="Win Vs Loss Performance")
    for key, table in temporal_outputs.items():
        title_map = {
            "day_of_week": "Performance By Day Of Week",
            "season_phase": "Performance By Season Phase",
            "daily": "Daily Aggregated Statistics",
        }
        display_dataframe(table, title=title_map[key])
    contextual_outputs = {
        "home_away": home_away,
        "win_loss": win_loss,
        **temporal_outputs,
    }

    print_step_footer("Run contextual descriptive analysis")

    print_step_header("Build threshold-hit reliability layer", step_number=5, total_steps=12)
    threshold_hits = build_threshold_hit_indicators(cleaned_df)
    reliability_outputs = build_reliability_outputs(threshold_hits)

    threshold_preview_cols = [
        col
        for col in [
            "player_name",
            "game_date",
            "stat",
            "threshold",
            "realized_value",
            "hit",
            "prop_family",
        ]
        if col in threshold_hits.columns
    ]
    if threshold_preview_cols:
        display_dataframe(
            threshold_hits[threshold_preview_cols],
            title="Threshold-Hit Indicator Preview",
        )

    family_table = reliability_outputs["prop_family_reliability"]
    if not family_table.empty:
        display_dataframe(
            family_table.head(20).reset_index(drop=True),
            title="Broad Prop-Family Reliability Table",
        )

    player_threshold_table = reliability_outputs["player_threshold_reliability"]
    if not player_threshold_table.empty:
        display_dataframe(
            player_threshold_table.head(25).reset_index(drop=True),
            title="Player-Stat-Threshold Reliability Table",
        )

    print_step_footer("Build threshold-hit reliability layer")

    print_step_header("Build dependence layers", step_number=6, total_steps=12)
    dependence_outputs = build_dependence_outputs(cleaned_df, threshold_hits)
    pair_events = dependence_outputs["pair_events"]
    broad_dependence = dependence_outputs["broad_dependence"]
    specific_dependence = dependence_outputs["specific_dependence"]
    raw_pair_events = dependence_outputs["raw_pair_events"]
    broad_raw_dependence = dependence_outputs["broad_raw_dependence"]
    specific_raw_dependence = dependence_outputs["specific_raw_dependence"]
    regime_dependence = dependence_outputs["regime_dependence"]
    raw_regime_dependence = dependence_outputs["raw_regime_dependence"]

    if not pair_events.empty:
        pair_preview_cols = [
            col
            for col in [
                "relation_type",
                "leg_label_a",
                "leg_label_b",
                "hit_a",
                "hit_b",
                "pair_hit",
            ]
            if col in pair_events.columns
        ]
        display_dataframe(
            pair_events[pair_preview_cols].head(25).reset_index(drop=True),
            title="Dependence Pair-Event Preview",
        )
    else:
        print_warning_block(
            ["No dependence pair events were constructed from the current threshold-hit dataset."],
            title="DEPENDENCE LAYER WARNING",
        )

    if not broad_dependence.empty:
        display_dataframe(
            broad_dependence.head(20).reset_index(drop=True),
            title="Broad Dependence Table",
        )

    if not specific_dependence.empty:
        display_dataframe(
            specific_dependence.head(25).reset_index(drop=True),
            title="Specific Pairwise Dependence Table",
        )

    if not raw_pair_events.empty:
        raw_pair_preview_cols = [
            col
            for col in [
                "relation_type",
                "raw_leg_label_a",
                "raw_leg_label_b",
                "realized_value_a",
                "realized_value_b",
                "shared_season_phase",
            ]
            if col in raw_pair_events.columns
        ]
        display_dataframe(
            raw_pair_events[raw_pair_preview_cols].head(25).reset_index(drop=True),
            title="Raw-Value Pair Preview",
        )

    if not broad_raw_dependence.empty:
        display_dataframe(
            broad_raw_dependence.head(20).reset_index(drop=True),
            title="Broad Raw-Value Dependence Table",
        )

    if not specific_raw_dependence.empty:
        display_dataframe(
            specific_raw_dependence.head(25).reset_index(drop=True),
            title="Specific Raw-Value Dependence Table",
        )

    if not regime_dependence.empty:
        display_dataframe(
            regime_dependence.head(25).reset_index(drop=True),
            title="Regime-Conditioned Binary Dependence",
        )

    if not raw_regime_dependence.empty:
        display_dataframe(
            raw_regime_dependence.head(25).reset_index(drop=True),
            title="Regime-Conditioned Raw-Value Dependence",
        )

    print_step_footer("Build dependence layers")

    print_step_header("Build driver and regime layer", step_number=7, total_steps=12)
    driver_outputs = build_driver_regime_outputs(threshold_hits)
    context_views = driver_outputs["context_views"]
    driver_coefficients = driver_outputs["driver_coefficients"]
    driver_metrics = driver_outputs["driver_metrics"]

    for context_name, table in context_views.items():
        if not table.empty:
            display_dataframe(
                table.head(20).reset_index(drop=True),
                title=f"Reliability By {context_name.replace('_', ' ').title()}",
            )

    if not driver_metrics.empty:
        display_dataframe(driver_metrics, title="Driver Model Metrics")
    if not driver_coefficients.empty:
        display_dataframe(
            driver_coefficients.head(25).reset_index(drop=True),
            title="Driver Model Coefficients",
        )

    print_step_footer("Build driver and regime layer")

    print_step_header("Build inference layer", step_number=8, total_steps=12)
    inference_outputs = build_inference_outputs(threshold_hits, dependence_outputs)
    player_vs_family = inference_outputs["player_vs_family_baseline"]
    pair_vs_independence = inference_outputs["pair_vs_independence"]
    regime_shift_tests = inference_outputs["regime_shift_tests"]

    if not player_vs_family.empty:
        display_dataframe(
            player_vs_family.head(25).reset_index(drop=True),
            title="Player Threshold Vs Prop-Family Baseline Tests",
        )
    if not pair_vs_independence.empty:
        display_dataframe(
            pair_vs_independence.head(25).reset_index(drop=True),
            title="Pair Dependence Vs Independence Tests",
        )
    if not regime_shift_tests.empty:
        display_dataframe(
            regime_shift_tests.head(25).reset_index(drop=True),
            title="Regime Shift Dependence Tests",
        )
    print_step_footer("Build inference layer")

    print_step_header("Build leakage-adjusted analysis", step_number=9, total_steps=12)
    leakage_outputs = build_leakage_adjusted_outputs(threshold_hits)
    candidate_legs_practical = leakage_outputs["candidate_legs_practical_view"]
    leakage_history = leakage_outputs["leakage_adjusted_screen_history"]
    leakage_daily_summary = leakage_outputs["leakage_adjusted_daily_summary"]

    if not candidate_legs_practical.empty:
        display_dataframe(
            candidate_legs_practical.head(25).reset_index(drop=True),
            title="Leakage-Adjusted Candidate Legs",
        )
    if not leakage_daily_summary.empty:
        display_dataframe(
            leakage_daily_summary.reset_index(drop=True),
            title="Leakage-Adjusted Daily Summary",
        )
    print_step_footer("Build leakage-adjusted analysis")

    print_step_header("Build screening engine outputs", step_number=10, total_steps=12)
    screening_outputs = build_screening_outputs(
        reliability_outputs=reliability_outputs,
        dependence_outputs=dependence_outputs,
        inference_outputs=inference_outputs,
    )
    candidate_legs = screening_outputs["candidate_legs"]
    candidate_pairs = screening_outputs["candidate_pairs"]

    if not candidate_legs.empty:
        display_dataframe(
            candidate_legs.head(25).reset_index(drop=True),
            title="Candidate Leg Screening Table",
        )
    if not candidate_pairs.empty:
        display_dataframe(
            candidate_pairs.head(25).reset_index(drop=True),
            title="Candidate Pair Screening Table",
        )
    team_breakdown_tables = build_team_breakdown_tables(candidate_legs_practical)
    if not team_breakdown_tables:
        team_breakdown_tables = build_team_breakdown_tables(candidate_legs)
    for team_name, team_table in team_breakdown_tables.items():
        display_dataframe(
            team_table,
            title=f"Team Breakdown: {team_name}",
        )
    print_step_footer("Build screening engine outputs")

    print_step_header("Save research artifacts", step_number=11, total_steps=12)
    saved_table_paths = save_named_tables(
        {
            "prop_family_reliability": family_table,
            "player_threshold_reliability": player_threshold_table,
            "broad_dependence": broad_dependence,
            "specific_dependence": specific_dependence,
            "broad_raw_dependence": broad_raw_dependence,
            "specific_raw_dependence": specific_raw_dependence,
            "regime_dependence": regime_dependence,
            "raw_regime_dependence": raw_regime_dependence,
            "driver_coefficients": driver_coefficients,
            "driver_metrics": driver_metrics,
            "player_vs_family_baseline_tests": player_vs_family,
            "pair_vs_independence_tests": pair_vs_independence,
            "regime_shift_tests": regime_shift_tests,
            "candidate_legs_practical_view": candidate_legs_practical,
            "leakage_adjusted_screen_history": leakage_history,
            "leakage_adjusted_daily_summary": leakage_daily_summary,
            "candidate_legs_research_view": candidate_legs,
            "candidate_pairs_context_view": candidate_pairs,
            **{f"context_{name}": table for name, table in context_views.items()},
        },
        category="tables",
    )
    saved_figure_paths = save_default_research_figures(
        descriptive_outputs=descriptive_outputs,
        contextual_outputs=contextual_outputs,
        reliability_outputs=reliability_outputs,
        dependence_outputs=dependence_outputs,
        driver_outputs=driver_outputs,
        threshold_hits=threshold_hits,
        screening_outputs=screening_outputs,
    )
    manifest_path = save_manifest(
        {
            "log_file": log_file,
            "saved_tables": saved_table_paths,
            "saved_figures": saved_figure_paths,
            "methodology": {
                "research_mode": "retrospective_full_sample",
                "practical_mode": "time_aware_leakage_adjusted",
                "screening_views": [
                    "candidate_legs_practical_view",
                    "candidate_legs_research_view",
                    "candidate_pairs_context_view",
                ],
            },
            "summary": {
                "raw_rows": len(loaded.dataframe),
                "raw_rows_after_date_filter": len(filtered_raw_df),
                "cleaned_rows": len(cleaned_df),
                "unique_players": cleaned_df["player_id"].nunique() if "player_id" in cleaned_df.columns else 0,
                "teams": cleaned_df["player_team"].nunique() if "player_team" in cleaned_df.columns else 0,
                "threshold_hit_rows": len(threshold_hits),
                "pair_events": len(pair_events),
                "raw_pair_events": len(raw_pair_events),
                "inference_player_tests": len(player_vs_family),
                "inference_pair_tests": len(pair_vs_independence),
                "inference_regime_tests": len(regime_shift_tests),
                "candidate_legs_practical": len(candidate_legs_practical),
                "candidate_legs_research": len(candidate_legs),
                "candidate_pairs_context": len(candidate_pairs),
            },
        },
        name="study_run_manifest",
    )
    betting_report_path = save_betting_report(
        cleaned_df=cleaned_df,
        family_table=family_table,
        candidate_legs_practical=candidate_legs_practical,
        candidate_legs_research=candidate_legs,
        candidate_pairs_context=candidate_pairs,
        leakage_daily_summary=leakage_daily_summary,
        regime_shift_tests=regime_shift_tests,
    )
    appendix_report_path = save_appendix_report(
        descriptive_outputs=descriptive_outputs,
        contextual_outputs=contextual_outputs,
        driver_outputs=driver_outputs,
    )
    report_path = save_markdown_report(
        title="NBA Research Refactor Run Summary",
        sections=[
            (
                "Dataset",
                [
                    f"Raw rows before date filter: {len(loaded.dataframe):,}",
                    f"Raw rows after date filter: {len(filtered_raw_df):,}",
                    f"Cleaned rows: {len(cleaned_df):,}",
                    f"Unique players: {cleaned_df['player_id'].nunique() if 'player_id' in cleaned_df.columns else 0}",
                    f"Teams: {cleaned_df['player_team'].nunique() if 'player_team' in cleaned_df.columns else 0}",
                ],
            ),
            (
                "Reliability Layer",
                [
                    f"Threshold-hit rows: {len(threshold_hits):,}",
                    f"Broad prop families ranked: {len(family_table):,}",
                    f"Player-stat-threshold rows ranked: {len(player_threshold_table):,}",
                ],
            ),
            (
                "Dependence Layer",
                [
                    f"Binary pair events: {len(pair_events):,}",
                    f"Raw-value pair events: {len(raw_pair_events):,}",
                    f"Broad dependence rows: {len(broad_dependence):,}",
                    f"Broad raw dependence rows: {len(broad_raw_dependence):,}",
                ],
            ),
            (
                "Inference Layer",
                [
                    f"Player-vs-family tests: {len(player_vs_family):,}",
                    f"Pair-vs-independence tests: {len(pair_vs_independence):,}",
                    f"Regime-shift tests: {len(regime_shift_tests):,}",
                ],
            ),
            (
                "Screening Engine",
                [
                    f"Leakage-adjusted candidate legs: {len(candidate_legs_practical):,}",
                    f"Research candidate legs: {len(candidate_legs):,}",
                    f"Context candidate pairs: {len(candidate_pairs):,}",
                    f"Leakage-adjusted daily summaries: {len(leakage_daily_summary):,}",
                ],
            ),
            (
                "Artifacts",
                [
                    f"Saved tables: {len(saved_table_paths)}",
                    f"Saved figures: {len(saved_figure_paths)}",
                    f"Manifest: {manifest_path}",
                    f"Betting report: {betting_report_path}",
                    f"Appendix report: {appendix_report_path}",
                ],
            ),
        ],
        name="study_run_summary",
    )

    artifact_summary = [
        ("Saved tables", len(saved_table_paths)),
        ("Saved figures", len(saved_figure_paths)),
        ("Manifest", manifest_path),
        ("Betting report", betting_report_path),
        ("Appendix report", appendix_report_path),
        ("Markdown summary", report_path),
    ]
    for key, path in list(saved_table_paths.items())[:5]:
        artifact_summary.append((f"Table: {key}", path))
    for key, path in list(saved_figure_paths.items())[:5]:
        artifact_summary.append((f"Figure: {key}", path))
    print_kv_block("Saved Research Artifacts", artifact_summary)
    print_step_footer("Save research artifacts")

    print_step_header("Print stage summary", step_number=12, total_steps=12)
    summary_df = pd.DataFrame(
        {
            "metric": [
                "raw_rows",
                "raw_rows_after_date_filter",
                "standardized_rows",
                "cleaned_rows",
                "unique_players",
                "teams",
                "player_aggregate_rows",
                "home_away_rows",
                "win_loss_rows",
                "temporal_tables",
                "threshold_hit_rows",
                "prop_family_rows",
                "player_threshold_rows",
                "dependence_pair_events",
                "broad_dependence_rows",
                "specific_dependence_rows",
                "raw_pair_events",
                "broad_raw_dependence_rows",
                "specific_raw_dependence_rows",
                "regime_dependence_rows",
                "raw_regime_dependence_rows",
                "driver_context_views",
                "driver_coefficient_rows",
                "player_vs_family_tests",
                "pair_vs_independence_tests",
                "regime_shift_tests",
                "candidate_legs_practical",
                "leakage_adjusted_screen_history",
                "leakage_adjusted_daily_summary",
                "candidate_legs_research",
                "candidate_pairs_context",
                "saved_table_artifacts",
                "saved_figure_artifacts",
                "saved_report_artifacts",
                "date_start",
                "date_end",
            ],
            "value": [
                len(loaded.dataframe),
                len(filtered_raw_df),
                len(standardized_df),
                len(cleaned_df),
                cleaned_df["player_id"].nunique() if "player_id" in cleaned_df.columns else 0,
                cleaned_df["player_team"].nunique() if "player_team" in cleaned_df.columns else 0,
                len(player_agg),
                len(home_away),
                len(win_loss),
                len(temporal_outputs),
                len(threshold_hits),
                len(family_table),
                len(player_threshold_table),
                len(pair_events),
                len(broad_dependence),
                len(specific_dependence),
                len(raw_pair_events),
                len(broad_raw_dependence),
                len(specific_raw_dependence),
                len(regime_dependence),
                len(raw_regime_dependence),
                len([name for name, table in context_views.items() if not table.empty]),
                len(driver_coefficients),
                len(player_vs_family),
                len(pair_vs_independence),
                len(regime_shift_tests),
                len(candidate_legs_practical),
                len(leakage_history),
                len(leakage_daily_summary),
                len(candidate_legs),
                len(candidate_pairs),
                len(saved_table_paths),
                len(saved_figure_paths),
                4,
                str(cleaned_df["game_date"].min().date()) if not cleaned_df.empty else "N/A",
                str(cleaned_df["game_date"].max().date()) if not cleaned_df.empty else "N/A",
            ],
        }
    )
    display_dataframe(summary_df, title="Load And Clean Stage Summary")
    print_step_footer("Print stage summary")

    return 0
