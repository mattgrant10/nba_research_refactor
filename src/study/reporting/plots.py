"""Plot generation for saved research figures."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

_PLOT_CACHE_DIR = Path(tempfile.gettempdir()) / "nba_research_refactor_mpl"
_PLOT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_PLOT_CACHE_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(_PLOT_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from study.config import FIGURES_DIR
from study.reporting.artifacts import slugify


sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["font.size"] = 10


def _save_figure(fig: plt.Figure, category: str, name: str, root_dir: Path | None = None) -> str:
    """Save a matplotlib figure and return its path."""
    base_dir = root_dir or FIGURES_DIR
    target_dir = base_dir / category
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{slugify(name)}.png"
    fig.savefig(target_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(target_path)


def _wilson_interval(hit_count: float, sample_size: float, z: float = 1.96) -> tuple[float, float]:
    if sample_size <= 0:
        return 0.0, 0.0
    p_hat = hit_count / sample_size
    denominator = 1 + z**2 / sample_size
    center = (p_hat + z**2 / (2 * sample_size)) / denominator
    margin = (
        z
        * np.sqrt((p_hat * (1 - p_hat) / sample_size) + (z**2 / (4 * sample_size**2)))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _ordered_stat_list(values: pd.Series) -> list[str]:
    preferred = ["pts", "ast", "reb", "fg3m", "stl", "blk", "tov"]
    present = [value for value in preferred if value in set(values.astype(str))]
    remaining = sorted(set(values.astype(str)) - set(present))
    return present + remaining


def _build_horizontal_bar_plot(
    df: pd.DataFrame,
    label_col: str,
    value_col: str,
    title: str,
    color: str,
) -> plt.Figure | None:
    if df.empty or label_col not in df.columns or value_col not in df.columns:
        return None

    plot_df = df[[label_col, value_col]].dropna().copy()
    if plot_df.empty:
        return None

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.barplot(data=plot_df, x=value_col, y=label_col, orient="h", color=color, ax=ax)
    ax.set_title(title)
    ax.set_xlabel(value_col.replace("_", " ").title())
    ax.set_ylabel("")
    return fig


def plot_prop_family_reliability(reliability_df: pd.DataFrame, top_n: int = 12) -> plt.Figure | None:
    plot_df = reliability_df.head(top_n).copy()
    return _build_horizontal_bar_plot(
        plot_df,
        label_col="prop_family",
        value_col="reliability_score",
        title="Top Prop Families By Reliability Score",
        color="#1f77b4",
    )


def plot_hit_rate_ci_dotplot(player_threshold_df: pd.DataFrame, top_n_per_stat: int = 12) -> plt.Figure | None:
    """League-wide hit-rate with Wilson confidence intervals, split by stat type."""
    required_cols = {"player_name", "stat", "threshold", "sample_size", "hit_count", "raw_hit_rate"}
    if player_threshold_df.empty or not required_cols.issubset(player_threshold_df.columns):
        return None

    plot_df = player_threshold_df.copy()
    plot_df = plot_df.sort_values(["stat", "raw_hit_rate", "sample_size"], ascending=[True, False, False])
    plot_df = plot_df.groupby("stat", group_keys=False).head(top_n_per_stat).copy()
    if plot_df.empty:
        return None

    ci_bounds = plot_df.apply(
        lambda row: _wilson_interval(float(row["hit_count"]), float(row["sample_size"])),
        axis=1,
        result_type="expand",
    )
    plot_df["ci_low"] = ci_bounds[0]
    plot_df["ci_high"] = ci_bounds[1]
    plot_df["label"] = (
        plot_df["player_name"].astype(str)
        + " o"
        + plot_df["threshold"].astype(str)
    )

    stat_order = _ordered_stat_list(plot_df["stat"])
    fig, axes = plt.subplots(1, len(stat_order), figsize=(5 * len(stat_order), 8), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, stat in zip(axes, stat_order):
        stat_df = plot_df[plot_df["stat"] == stat].copy().sort_values("raw_hit_rate", ascending=True)
        if stat_df.empty:
            ax.set_visible(False)
            continue
        y_pos = np.arange(len(stat_df))
        ax.errorbar(
            stat_df["raw_hit_rate"].to_numpy(),
            y_pos,
            xerr=[
                (stat_df["raw_hit_rate"] - stat_df["ci_low"]).to_numpy(),
                (stat_df["ci_high"] - stat_df["raw_hit_rate"]).to_numpy(),
            ],
            fmt="o",
            color="#1f77b4",
            ecolor="#6baed6",
            capsize=3,
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(stat_df["label"])
        ax.set_xlim(0, 1)
        ax.set_title(stat.upper())
        ax.set_xlabel("Hit Rate")
        ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Hit Rate With Wilson Confidence Intervals By Stat Type", y=1.02)
    fig.tight_layout()
    return fig


def plot_sample_size_vs_hit_rate(player_threshold_df: pd.DataFrame) -> plt.Figure | None:
    """Diagnostic scatter for sample-size vs hit-rate stability."""
    required_cols = {"sample_size", "raw_hit_rate", "stat", "threshold_band"}
    if player_threshold_df.empty or not required_cols.issubset(player_threshold_df.columns):
        return None

    plot_df = player_threshold_df.copy()
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.scatterplot(
        data=plot_df,
        x="sample_size",
        y="raw_hit_rate",
        hue="stat",
        style="threshold_band",
        alpha=0.7,
        s=70,
        ax=ax,
    )
    ax.set_title("Sample Size Vs Hit Rate By Stat Type")
    ax.set_xlabel("Sample Size")
    ax.set_ylabel("Raw Hit Rate")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    return fig


def plot_player_threshold_heatmap(
    threshold_hits: pd.DataFrame,
    team_name: str,
    stat: str,
    min_games_per_player: int = 2,
) -> plt.Figure | None:
    """Team-split player-threshold heatmap for a single stat family."""
    required_cols = {"player_team", "player_name", "stat", "threshold", "hit"}
    if threshold_hits.empty or not required_cols.issubset(threshold_hits.columns):
        return None

    plot_df = threshold_hits[
        (threshold_hits["player_team"] == team_name)
        & (threshold_hits["stat"] == stat)
    ].copy()
    if plot_df.empty:
        return None

    eligible_players = (
        plot_df.groupby("player_name")["game_id"].nunique().reset_index(name="games")
        if "game_id" in plot_df.columns
        else pd.DataFrame({"player_name": plot_df["player_name"].unique(), "games": len(plot_df)})
    )
    eligible_players = eligible_players[eligible_players["games"] >= min_games_per_player]["player_name"]
    plot_df = plot_df[plot_df["player_name"].isin(eligible_players)].copy()
    if plot_df.empty:
        return None

    heatmap_df = (
        plot_df.groupby(["player_name", "threshold"])["hit"]
        .mean()
        .reset_index()
        .pivot(index="player_name", columns="threshold", values="hit")
        .sort_index()
    )
    if heatmap_df.empty:
        return None

    fig, ax = plt.subplots(figsize=(10, max(6, len(heatmap_df) * 0.45)))
    sns.heatmap(
        heatmap_df,
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "Hit Rate"},
        ax=ax,
    )
    ax.set_title(f"{team_name}: {stat.upper()} Threshold Hit Rates")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Player")
    fig.tight_layout()
    return fig


def plot_rolling_hit_rate_candidates(
    threshold_hits: pd.DataFrame,
    candidate_legs: pd.DataFrame,
    top_n: int = 6,
    window: int = 5,
) -> plt.Figure | None:
    """Player-level rolling hit-rate plot for top screened candidate legs."""
    if threshold_hits.empty or candidate_legs.empty:
        return None
    required_leg_cols = {"player_name", "stat", "threshold", "screen_rank"}
    required_hit_cols = {"player_name", "stat", "threshold", "game_date", "hit"}
    if not required_leg_cols.issubset(candidate_legs.columns) or not required_hit_cols.issubset(threshold_hits.columns):
        return None

    top_legs = candidate_legs.sort_values("screen_rank").head(top_n).copy()
    if top_legs.empty:
        return None

    fig, axes = plt.subplots(top_n, 1, figsize=(12, max(3 * top_n, 8)), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, (_, leg) in zip(axes, top_legs.iterrows()):
        leg_df = threshold_hits[
            (threshold_hits["player_name"] == leg["player_name"])
            & (threshold_hits["stat"] == leg["stat"])
            & (threshold_hits["threshold"] == leg["threshold"])
        ].copy()
        leg_df = leg_df.sort_values("game_date")
        if leg_df.empty:
            ax.set_visible(False)
            continue
        leg_df["rolling_hit_rate"] = leg_df["hit"].rolling(window=min(window, len(leg_df)), min_periods=1).mean()
        ax.plot(leg_df["game_date"], leg_df["rolling_hit_rate"], marker="o", color="#2ca02c")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Hit Rate")
        ax.set_title(str(leg.get("leg_label", f"{leg['player_name']} {leg['stat']} over {leg['threshold']}")))
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Game Date")
    fig.suptitle("Rolling Hit Rate For Top Candidate Legs", y=1.01)
    fig.tight_layout()
    return fig


def plot_team_by_date_prop_panel(
    threshold_hits: pd.DataFrame,
    team_name: str,
    stats: list[str] | None = None,
) -> plt.Figure | None:
    """Team-by-date prop panel with one subplot per stat family."""
    required_cols = {"player_team", "stat", "game_date_only", "hit"}
    if threshold_hits.empty or not required_cols.issubset(threshold_hits.columns):
        return None

    plot_df = threshold_hits[threshold_hits["player_team"] == team_name].copy()
    if plot_df.empty:
        return None

    stat_order = stats or [stat for stat in ["pts", "ast", "reb", "fg3m", "stl"] if stat in set(plot_df["stat"])]
    stat_order = [stat for stat in stat_order if stat in set(plot_df["stat"])]
    if not stat_order:
        return None

    plot_df["game_date_only"] = pd.to_datetime(plot_df["game_date_only"], errors="coerce")
    plot_df = plot_df.dropna(subset=["game_date_only"])
    if plot_df.empty:
        return None

    daily = (
        plot_df.groupby(["game_date_only", "stat"])["hit"]
        .mean()
        .reset_index(name="hit_rate")
        .sort_values(["stat", "game_date_only"])
    )
    if daily.empty:
        return None

    fig, axes = plt.subplots(len(stat_order), 1, figsize=(14, max(3.2 * len(stat_order), 8)), sharex=True)
    axes = np.atleast_1d(axes)
    palette = sns.color_palette("tab10", n_colors=max(len(stat_order), 3))

    for idx, (ax, stat) in enumerate(zip(axes, stat_order)):
        stat_df = daily[daily["stat"] == stat].copy()
        if stat_df.empty:
            ax.set_visible(False)
            continue

        stat_df["rolling_hit_rate"] = stat_df["hit_rate"].rolling(window=min(5, len(stat_df)), min_periods=1).mean()
        ax.plot(
            stat_df["game_date_only"],
            stat_df["hit_rate"],
            color=palette[idx],
            alpha=0.35,
            linewidth=1.5,
            marker="o",
            markersize=3,
        )
        ax.plot(
            stat_df["game_date_only"],
            stat_df["rolling_hit_rate"],
            color=palette[idx],
            linewidth=2.5,
        )
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"{stat.upper()} hit")
        ax.grid(alpha=0.3)
        ax.set_title(f"{team_name}: {stat.upper()} Over Hit Rate By Date")

    axes[-1].set_xlabel("Game Date")
    fig.suptitle(f"Team-By-Date Prop Panel: {team_name}", y=1.01)
    fig.tight_layout()
    return fig


def plot_calendar_style_heatmap(
    threshold_hits: pd.DataFrame,
    team_name: str,
    stat: str,
) -> plt.Figure | None:
    """Calendar-style heatmap for schedule-linked team prop behavior."""
    required_cols = {"player_team", "stat", "game_date_only", "hit"}
    if threshold_hits.empty or not required_cols.issubset(threshold_hits.columns):
        return None

    plot_df = threshold_hits[
        (threshold_hits["player_team"] == team_name)
        & (threshold_hits["stat"] == stat)
    ].copy()
    if plot_df.empty:
        return None

    plot_df["game_date_only"] = pd.to_datetime(plot_df["game_date_only"], errors="coerce")
    plot_df = plot_df.dropna(subset=["game_date_only"])
    if plot_df.empty:
        return None

    daily = (
        plot_df.groupby("game_date_only")["hit"]
        .mean()
        .reset_index(name="hit_rate")
        .sort_values("game_date_only")
    )
    if daily.empty:
        return None

    daily["weekday"] = daily["game_date_only"].dt.day_name()
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    daily["weekday"] = pd.Categorical(daily["weekday"], categories=weekday_order, ordered=True)
    daily["week_start"] = daily["game_date_only"] - pd.to_timedelta(daily["game_date_only"].dt.weekday, unit="D")

    heatmap_df = daily.pivot(index="weekday", columns="week_start", values="hit_rate")
    heatmap_df = heatmap_df.reindex(weekday_order)
    if heatmap_df.empty:
        return None

    fig_width = max(10, 1.2 * max(len(heatmap_df.columns), 6))
    fig, ax = plt.subplots(figsize=(fig_width, 6))
    sns.heatmap(
        heatmap_df,
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "Hit Rate"},
        ax=ax,
    )
    ax.set_title(f"Calendar Heatmap: {team_name} {stat.upper()} Overs")
    ax.set_xlabel("Week Starting")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return fig


def plot_lift_heatmap(dependence_df: pd.DataFrame, relation_type: str) -> plt.Figure | None:
    """Stat-pair lift heatmap for a single dependency class."""
    required_cols = {"relation_type", "stat_a", "stat_b", "lift"}
    if dependence_df.empty or not required_cols.issubset(dependence_df.columns):
        return None

    plot_df = dependence_df[dependence_df["relation_type"] == relation_type].copy()
    if plot_df.empty:
        return None

    heatmap_df = (
        plot_df.groupby(["stat_a", "stat_b"])["lift"]
        .mean()
        .reset_index()
        .pivot(index="stat_a", columns="stat_b", values="lift")
    )
    if heatmap_df.empty:
        return None

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        heatmap_df,
        cmap="RdYlBu_r",
        center=1.0,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "Lift"},
        ax=ax,
    )
    ax.set_title(f"Lift Heatmap: {relation_type.replace('_', ' ').title()}")
    ax.set_xlabel("Stat B")
    ax.set_ylabel("Stat A")
    fig.tight_layout()
    return fig


def plot_conditional_probability_heatmap(dependence_df: pd.DataFrame, relation_type: str) -> plt.Figure | None:
    """Directional conditional probability heatmap for a dependency class."""
    required_cols = {"relation_type", "stat_a", "stat_b", "p_b_given_a"}
    if dependence_df.empty or not required_cols.issubset(dependence_df.columns):
        return None

    plot_df = dependence_df[dependence_df["relation_type"] == relation_type].copy()
    if plot_df.empty:
        return None

    heatmap_df = (
        plot_df.groupby(["stat_a", "stat_b"])["p_b_given_a"]
        .mean()
        .reset_index()
        .pivot(index="stat_a", columns="stat_b", values="p_b_given_a")
    )
    if heatmap_df.empty:
        return None

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        heatmap_df,
        cmap="mako",
        vmin=0,
        vmax=1,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "P(B | A)"},
        ax=ax,
    )
    ax.set_title(f"Conditional Probability Heatmap: {relation_type.replace('_', ' ').title()}")
    ax.set_xlabel("Stat B")
    ax.set_ylabel("Stat A")
    fig.tight_layout()
    return fig


def plot_player_scoring_leaders(player_agg: pd.DataFrame, top_n: int = 12) -> plt.Figure | None:
    if player_agg.empty or "pts_mean" not in player_agg.columns or "player_name" not in player_agg.columns:
        return None
    plot_df = player_agg.sort_values("pts_mean", ascending=False).head(top_n).copy()
    return _build_horizontal_bar_plot(
        plot_df,
        label_col="player_name",
        value_col="pts_mean",
        title="Top Player Scoring Averages",
        color="#ff7f0e",
    )


def plot_team_win_rates(team_agg: pd.DataFrame, top_n: int = 12) -> plt.Figure | None:
    if team_agg.empty or "win_rate" not in team_agg.columns or "player_team" not in team_agg.columns:
        return None
    plot_df = team_agg.sort_values("win_rate", ascending=False).head(top_n).copy()
    return _build_horizontal_bar_plot(
        plot_df,
        label_col="player_team",
        value_col="win_rate",
        title="Team Win Rates",
        color="#17becf",
    )


def plot_home_away_split(home_away: pd.DataFrame) -> plt.Figure | None:
    if home_away.empty or "is_home" not in home_away.columns:
        return None
    plot_df = home_away.copy()
    if "pts_mean" not in plot_df.columns:
        return None
    plot_df["location"] = plot_df["is_home"].map({1: "Home", 0: "Away"}).fillna(plot_df["is_home"].astype(str))
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=plot_df, x="location", y="pts_mean", color="#8c564b", ax=ax)
    ax.set_title("Average Points By Home And Away")
    ax.set_xlabel("")
    ax.set_ylabel("Points Mean")
    return fig


def plot_season_phase_trends(season_phase_df: pd.DataFrame) -> plt.Figure | None:
    if season_phase_df.empty or "season_phase" not in season_phase_df.columns:
        return None
    if "pts_mean" not in season_phase_df.columns:
        return None
    plot_df = season_phase_df.copy()
    phase_order = ["early_season", "mid_season", "late_season", "other", "unknown"]
    plot_df["season_phase"] = pd.Categorical(plot_df["season_phase"], categories=phase_order, ordered=True)
    plot_df = plot_df.sort_values("season_phase")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.lineplot(data=plot_df, x="season_phase", y="pts_mean", marker="o", sort=False, ax=ax, color="#bcbd22")
    ax.set_title("Average Points Across Season Phases")
    ax.set_xlabel("")
    ax.set_ylabel("Points Mean")
    ax.tick_params(axis="x", rotation=20)
    return fig


def plot_player_threshold_reliability(reliability_df: pd.DataFrame, top_n: int = 12) -> plt.Figure | None:
    if reliability_df.empty:
        return None
    plot_df = reliability_df.head(top_n).copy()
    if {"player_name", "stat", "threshold"}.issubset(plot_df.columns):
        plot_df["label"] = (
            plot_df["player_name"].astype(str)
            + " "
            + plot_df["stat"].astype(str)
            + " o"
            + plot_df["threshold"].astype(str)
        )
    else:
        return None

    return _build_horizontal_bar_plot(
        plot_df,
        label_col="label",
        value_col="reliability_score",
        title="Top Player Thresholds By Reliability Score",
        color="#2ca02c",
    )


def plot_broad_dependence_lift(dependence_df: pd.DataFrame, top_n: int = 12) -> plt.Figure | None:
    if dependence_df.empty:
        return None
    plot_df = dependence_df.head(top_n).copy()
    if {"relation_type", "stat_a", "stat_b", "lift"}.issubset(plot_df.columns):
        plot_df["label"] = (
            plot_df["relation_type"].astype(str)
            + ": "
            + plot_df["stat_a"].astype(str)
            + " / "
            + plot_df["stat_b"].astype(str)
        )
    else:
        return None

    return _build_horizontal_bar_plot(
        plot_df,
        label_col="label",
        value_col="lift",
        title="Broad Binary Dependence By Lift",
        color="#d62728",
    )


def plot_broad_raw_dependence(raw_dependence_df: pd.DataFrame, top_n: int = 12) -> plt.Figure | None:
    if raw_dependence_df.empty:
        return None
    plot_df = raw_dependence_df.head(top_n).copy()
    if {"relation_type", "stat_a", "stat_b", "pearson_corr"}.issubset(plot_df.columns):
        plot_df["label"] = (
            plot_df["relation_type"].astype(str)
            + ": "
            + plot_df["stat_a"].astype(str)
            + " / "
            + plot_df["stat_b"].astype(str)
        )
    else:
        return None

    return _build_horizontal_bar_plot(
        plot_df,
        label_col="label",
        value_col="pearson_corr",
        title="Broad Raw-Value Dependence By Pearson Correlation",
        color="#9467bd",
    )


def plot_driver_coefficients(coefficients_df: pd.DataFrame, top_n: int = 12) -> plt.Figure | None:
    if coefficients_df.empty or "feature" not in coefficients_df.columns or "coefficient" not in coefficients_df.columns:
        return None

    plot_df = coefficients_df.head(top_n).copy()
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ["#1f77b4" if value >= 0 else "#d62728" for value in plot_df["coefficient"]]
    sns.barplot(data=plot_df, x="coefficient", y="feature", orient="h", palette=colors, ax=ax)
    ax.set_title("Largest Driver Model Coefficients")
    ax.set_xlabel("Coefficient")
    ax.set_ylabel("")
    return fig


def _save_team_threshold_heatmaps(threshold_hits: pd.DataFrame, top_teams: int = 4) -> dict[str, str]:
    saved: dict[str, str] = {}
    required_cols = {"player_team", "stat"}
    if threshold_hits.empty or not required_cols.issubset(threshold_hits.columns):
        return saved

    team_order = (
        threshold_hits.groupby("player_team")["game_id"].nunique().sort_values(ascending=False).index.tolist()
        if "game_id" in threshold_hits.columns
        else threshold_hits["player_team"].value_counts().index.tolist()
    )
    stats = [stat for stat in ["pts", "ast", "reb", "fg3m", "stl"] if stat in set(threshold_hits["stat"])]

    for team_name in team_order[:top_teams]:
        for stat in stats:
            fig = plot_player_threshold_heatmap(threshold_hits, team_name=team_name, stat=stat)
            if fig is not None:
                key = f"{team_name}_{stat}_threshold_heatmap"
                saved[key] = _save_figure(fig, category="team_threshold_heatmaps", name=key)
    return saved


def _save_dependency_heatmaps(dependence_df: pd.DataFrame) -> dict[str, str]:
    saved: dict[str, str] = {}
    if dependence_df.empty or "relation_type" not in dependence_df.columns:
        return saved

    for relation_type in sorted(dependence_df["relation_type"].dropna().astype(str).unique()):
        lift_fig = plot_lift_heatmap(dependence_df, relation_type=relation_type)
        if lift_fig is not None:
            key = f"{relation_type}_lift_heatmap"
            saved[key] = _save_figure(lift_fig, category="dependence_heatmaps", name=key)

        cond_fig = plot_conditional_probability_heatmap(dependence_df, relation_type=relation_type)
        if cond_fig is not None:
            key = f"{relation_type}_conditional_probability_heatmap"
            saved[key] = _save_figure(cond_fig, category="dependence_heatmaps", name=key)
    return saved


def _save_team_schedule_plots(threshold_hits: pd.DataFrame, top_teams: int = 4) -> dict[str, str]:
    saved: dict[str, str] = {}
    required_cols = {"player_team", "stat", "game_date_only", "hit"}
    if threshold_hits.empty or not required_cols.issubset(threshold_hits.columns):
        return saved

    team_order = (
        threshold_hits.groupby("player_team")["game_id"].nunique().sort_values(ascending=False).index.tolist()
        if "game_id" in threshold_hits.columns
        else threshold_hits["player_team"].value_counts().index.tolist()
    )
    calendar_stats = [stat for stat in ["pts", "ast", "reb", "fg3m", "stl"] if stat in set(threshold_hits["stat"])]

    for team_name in team_order[:top_teams]:
        team_panel = plot_team_by_date_prop_panel(threshold_hits, team_name=team_name, stats=calendar_stats[:4])
        if team_panel is not None:
            key = f"{team_name}_team_by_date_prop_panel"
            saved[key] = _save_figure(team_panel, category="schedule_context", name=key)

        for stat in calendar_stats[:3]:
            calendar_fig = plot_calendar_style_heatmap(threshold_hits, team_name=team_name, stat=stat)
            if calendar_fig is not None:
                key = f"{team_name}_{stat}_calendar_heatmap"
                saved[key] = _save_figure(calendar_fig, category="schedule_context", name=key)

    return saved


def save_default_research_figures(
    descriptive_outputs: dict[str, pd.DataFrame] | None,
    contextual_outputs: dict[str, pd.DataFrame] | None,
    reliability_outputs: dict[str, pd.DataFrame],
    dependence_outputs: dict[str, pd.DataFrame],
    driver_outputs: dict[str, object],
    threshold_hits: pd.DataFrame | None = None,
    screening_outputs: dict[str, pd.DataFrame] | None = None,
) -> dict[str, str]:
    """Save the first-pass research figures for the main analytical layers."""
    saved: dict[str, str] = {}

    figure_specs = [
        (
            "player_scoring_leaders",
            "descriptive",
            "player_scoring_leaders",
            plot_player_scoring_leaders((descriptive_outputs or {}).get("player_agg", pd.DataFrame())),
        ),
        (
            "team_win_rates",
            "descriptive",
            "team_win_rates",
            plot_team_win_rates((descriptive_outputs or {}).get("team_agg", pd.DataFrame())),
        ),
        (
            "home_away_points",
            "context",
            "home_away_points",
            plot_home_away_split((contextual_outputs or {}).get("home_away", pd.DataFrame())),
        ),
        (
            "season_phase_points",
            "context",
            "season_phase_points",
            plot_season_phase_trends((contextual_outputs or {}).get("season_phase", pd.DataFrame())),
        ),
        (
            "prop_family_reliability",
            "reliability",
            "prop_family_reliability",
            plot_prop_family_reliability(reliability_outputs.get("prop_family_reliability", pd.DataFrame())),
        ),
        (
            "player_threshold_reliability",
            "reliability",
            "player_threshold_reliability",
            plot_player_threshold_reliability(reliability_outputs.get("player_threshold_reliability", pd.DataFrame())),
        ),
        (
            "hit_rate_ci_dotplot",
            "reliability",
            "hit_rate_ci_dotplot_by_stat_type",
            plot_hit_rate_ci_dotplot(reliability_outputs.get("player_threshold_reliability", pd.DataFrame())),
        ),
        (
            "sample_size_vs_hit_rate",
            "reliability",
            "sample_size_vs_hit_rate",
            plot_sample_size_vs_hit_rate(reliability_outputs.get("player_threshold_reliability", pd.DataFrame())),
        ),
        (
            "broad_binary_dependence",
            "dependence",
            "broad_binary_dependence_lift",
            plot_broad_dependence_lift(dependence_outputs.get("broad_dependence", pd.DataFrame())),
        ),
        (
            "broad_raw_dependence",
            "dependence",
            "broad_raw_dependence_correlation",
            plot_broad_raw_dependence(dependence_outputs.get("broad_raw_dependence", pd.DataFrame())),
        ),
        (
            "driver_coefficients",
            "regimes",
            "driver_model_coefficients",
            plot_driver_coefficients(driver_outputs.get("driver_coefficients", pd.DataFrame())),
        ),
        (
            "rolling_hit_rate_candidates",
            "screening",
            "rolling_hit_rate_top_candidate_legs",
            plot_rolling_hit_rate_candidates(
                threshold_hits if threshold_hits is not None else pd.DataFrame(),
                (screening_outputs or {}).get("candidate_legs", pd.DataFrame()),
            ),
        ),
    ]

    for key, category, name, fig in figure_specs:
        if fig is not None:
            saved[key] = _save_figure(fig, category=category, name=name)

    saved.update(_save_team_threshold_heatmaps(threshold_hits if threshold_hits is not None else pd.DataFrame()))
    saved.update(_save_dependency_heatmaps(dependence_outputs.get("broad_dependence", pd.DataFrame())))
    saved.update(_save_team_schedule_plots(threshold_hits if threshold_hits is not None else pd.DataFrame()))

    return saved
