"""Player-level descriptive analysis."""

from __future__ import annotations

import pandas as pd


DEFAULT_GAME_STATS = ["pts", "ast", "reb", "fg3m", "stl", "blk", "tov"]
DEFAULT_SHOOTING_STATS = ["FG_PCT", "FG3_PCT", "FT_PCT"]
DEFAULT_PER_MINUTE_STATS = ["PTS_PER_MIN", "AST_PER_MIN", "REB_PER_MIN"]


def get_available_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Return only the requested columns that exist in the dataframe."""
    return [col for col in columns if col in df.columns]


def build_player_level_summary(df: pd.DataFrame) -> dict[str, object]:
    """Build the key player-level summary payload for console reporting."""
    game_stats = get_available_columns(df, DEFAULT_GAME_STATS)
    shooting_stats = get_available_columns(df, DEFAULT_SHOOTING_STATS)
    per_minute_stats = get_available_columns(df, DEFAULT_PER_MINUTE_STATS)

    top_game_columns = get_available_columns(
        df,
        [
            "player_name",
            "game_date_only",
            "player_team",
            "opponent_team",
            "pts",
            "ast",
            "reb",
            "fg3m",
            "minutes_played",
            "win",
            "is_home",
        ],
    )

    top_games = pd.DataFrame()
    if "pts" in df.columns and top_game_columns:
        top_games = df.nlargest(min(20, len(df)), "pts")[top_game_columns].reset_index(drop=True)

    summary = {
        "n_rows": len(df),
        "n_players": df["player_id"].nunique() if "player_id" in df.columns else 0,
        "date_start": df["game_date"].min() if "game_date" in df.columns and not df.empty else None,
        "date_end": df["game_date"].max() if "game_date" in df.columns and not df.empty else None,
        "game_stats": game_stats,
        "shooting_stats": shooting_stats,
        "per_minute_stats": per_minute_stats,
        "top_games": top_games,
    }
    return summary


def aggregate_by_player(df: pd.DataFrame, min_games: int = 10) -> pd.DataFrame:
    """Aggregate cleaned game-level data into player season-average rows."""
    aggregation_map = {
        "player_id": ("player_id", "first"),
        "games_played": ("game_id", "count"),
        "PPG": ("pts", "mean"),
        "APG": ("ast", "mean"),
        "RPG": ("reb", "mean"),
        "FG3M_PG": ("fg3m", "mean"),
        "SPG": ("stl", "mean"),
        "BPG": ("blk", "mean"),
        "TPG": ("tov", "mean"),
        "MPG": ("minutes_played", "mean"),
        "FG_PCT": ("FG_PCT", "mean"),
        "FG3_PCT": ("FG3_PCT", "mean"),
        "FT_PCT": ("FT_PCT", "mean"),
        "WIN_PCT": ("win", "mean"),
        "HOME_PCT": ("is_home", "mean"),
        "AVG_PLUS_MINUS": ("plus_minus", "mean"),
    }

    available_aggs = {
        out_col: spec
        for out_col, spec in aggregation_map.items()
        if spec[0] in df.columns
    }

    player_agg = (
        df.groupby("player_name")
        .agg(**available_aggs)
        .reset_index()
    )

    numeric_cols = player_agg.select_dtypes(include="number").columns
    player_agg[numeric_cols] = player_agg[numeric_cols].round(2)

    if "games_played" in player_agg.columns:
        player_agg = player_agg[player_agg["games_played"] >= min_games].copy()

    if {"PPG", "APG"}.issubset(player_agg.columns):
        player_agg["PTS_AST"] = (player_agg["PPG"] + player_agg["APG"]).round(2)
    if {"PPG", "RPG"}.issubset(player_agg.columns):
        player_agg["PTS_REB"] = (player_agg["PPG"] + player_agg["RPG"]).round(2)
    if {"PPG", "APG", "RPG"}.issubset(player_agg.columns):
        player_agg["PTS_AST_REB"] = (
            player_agg["PPG"] + player_agg["APG"] + player_agg["RPG"]
        ).round(2)

    if "PPG" in player_agg.columns:
        player_agg = player_agg.sort_values("PPG", ascending=False).reset_index(drop=True)

    return player_agg


def build_player_leaderboards(player_agg: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create compact leaderboard tables from the player aggregate dataframe."""
    leaderboards: dict[str, pd.DataFrame] = {}

    if {"player_name", "games_played", "PPG", "APG", "RPG"}.issubset(player_agg.columns):
        cols = get_available_columns(
            player_agg,
            ["player_name", "games_played", "PPG", "APG", "RPG", "FG3M_PG", "FG_PCT", "MPG", "WIN_PCT"],
        )
        leaderboards["top_ppg"] = player_agg.nlargest(min(20, len(player_agg)), "PPG")[cols].reset_index(drop=True)

    if {"player_name", "games_played", "APG"}.issubset(player_agg.columns):
        cols = get_available_columns(player_agg, ["player_name", "games_played", "APG", "PPG", "RPG", "MPG", "WIN_PCT"])
        leaderboards["top_apg"] = player_agg.nlargest(min(20, len(player_agg)), "APG")[cols].reset_index(drop=True)

    if {"player_name", "games_played", "RPG"}.issubset(player_agg.columns):
        cols = get_available_columns(player_agg, ["player_name", "games_played", "RPG", "PPG", "APG", "MPG", "WIN_PCT"])
        leaderboards["top_rpg"] = player_agg.nlargest(min(20, len(player_agg)), "RPG")[cols].reset_index(drop=True)

    if {"player_name", "PPG", "FG_PCT"}.issubset(player_agg.columns):
        efficient = player_agg[player_agg["PPG"] >= 10].copy()
        if not efficient.empty:
            cols = get_available_columns(player_agg, ["player_name", "games_played", "PPG", "FG_PCT", "FG3_PCT", "FT_PCT"])
            leaderboards["efficient_scorers"] = efficient.nlargest(min(20, len(efficient)), "FG_PCT")[cols].reset_index(drop=True)

    return leaderboards
