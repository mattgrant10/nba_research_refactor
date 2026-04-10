"""Schema and column-standardization definitions."""

from __future__ import annotations


RAW_PLAYER_STATS_COLUMN_MAP = {
    "personId": "player_id",
    "gameId": "game_id",
    "gameDateTimeEst": "game_date",
    "gameType": "game_type",
    "gameLabel": "game_label",
    "firstName": "first_name",
    "lastName": "last_name",
    "playerteamCity": "team_city",
    "playerteamName": "team_name",
    "opponentteamCity": "opponent_team_city",
    "opponentteamName": "opponent_team_name",
    "win": "win",
    "home": "home",
    "numMinutes": "minutes",
    "points": "pts",
    "assists": "ast",
    "reboundsTotal": "reb",
    "threePointersMade": "fg3m",
    "steals": "stl",
    "blocks": "blk",
    "turnovers": "tov",
    "fieldGoalsMade": "fgm",
    "fieldGoalsAttempted": "fga",
    "threePointersAttempted": "fg3a",
    "freeThrowsMade": "ftm",
    "freeThrowsAttempted": "fta",
    "plusMinusPoints": "plus_minus",
}

RAW_PLAYER_STATS_REQUIRED_COLUMNS = [
    "personId",
    "gameId",
    "gameDateTimeEst",
    "firstName",
    "lastName",
    "points",
    "assists",
    "reboundsTotal",
    "threePointersMade",
    "numMinutes",
]

STANDARD_PLAYER_STATS_REQUIRED_COLUMNS = [
    "player_id",
    "game_id",
    "game_date",
    "first_name",
    "last_name",
    "pts",
    "ast",
    "reb",
    "fg3m",
    "minutes",
]

STANDARD_NUMERIC_COLUMNS = [
    "minutes",
    "pts",
    "ast",
    "reb",
    "fg3m",
    "stl",
    "blk",
    "tov",
    "fgm",
    "fga",
    "fg3a",
    "ftm",
    "fta",
    "plus_minus",
]

STANDARD_BOOLEAN_COLUMNS = [
    "win",
    "home",
]
