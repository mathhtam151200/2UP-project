"""
NBA Data Fetcher — retrieves game logs and play-by-play data from NBA Stats API.
Uses local disk cache to avoid redundant API calls.
"""

import os
import json
import time
import logging
import pickle
from pathlib import Path
from typing import Optional

import pandas as pd
from nba_api.stats.endpoints import (
    leaguegamelog,
    playbyplayv2,
    scoreboardv2,
    leaguestandings,
    teamgamelogs,
)
from nba_api.stats.static import teams as nba_teams_static

from config import SEASONS, REQUEST_DELAY, CACHE_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/121.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Connection": "keep-alive",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
}


def _cache_path(key: str) -> Path:
    Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
    safe = key.replace("/", "_").replace(" ", "_")
    return Path(CACHE_DIR) / f"{safe}.pkl"


def _load_cache(key: str):
    p = _cache_path(key)
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    return None


def _save_cache(key: str, data):
    with open(_cache_path(key), "wb") as f:
        pickle.dump(data, f)


def get_all_games(seasons: list[str] = SEASONS) -> pd.DataFrame:
    """
    Return a DataFrame of all regular-season games for the given seasons.
    Columns: GAME_ID, GAME_DATE, TEAM_ID, TEAM_ABBREVIATION, WL,
             PTS, OPP_PTS, HOME_AWAY, MATCHUP, SEASON_YEAR
    """
    cache_key = f"all_games_{'_'.join(seasons)}"
    cached = _load_cache(cache_key)
    if cached is not None:
        log.info("Loaded all_games from cache.")
        return cached

    frames = []
    for season in seasons:
        log.info(f"Fetching game log for season {season}…")
        time.sleep(REQUEST_DELAY)
        try:
            gl = leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star="Regular Season",
                headers=HEADERS,
                timeout=60,
            )
            df = gl.get_data_frames()[0]
            df["SEASON_YEAR"] = season
            frames.append(df)
        except Exception as e:
            log.warning(f"Failed to fetch {season}: {e}")

    if not frames:
        return pd.DataFrame()

    all_games = pd.concat(frames, ignore_index=True)

    # Derive home/away from MATCHUP (e.g. "BOS vs. LAL" = home, "BOS @ LAL" = away)
    all_games["HOME_AWAY"] = all_games["MATCHUP"].apply(
        lambda m: "HOME" if "vs." in str(m) else "AWAY"
    )

    # Pair teams: each game appears twice (once per team)
    # Add opponent info by merging on GAME_ID
    home = all_games[all_games["HOME_AWAY"] == "HOME"][
        ["GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", "PTS"]
    ].rename(columns={"TEAM_ID": "HOME_TEAM_ID", "TEAM_ABBREVIATION": "HOME_ABB", "PTS": "HOME_PTS"})

    away = all_games[all_games["HOME_AWAY"] == "AWAY"][
        ["GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", "PTS"]
    ].rename(columns={"TEAM_ID": "AWAY_TEAM_ID", "TEAM_ABBREVIATION": "AWAY_ABB", "PTS": "AWAY_PTS"})

    paired = home.merge(away, on="GAME_ID")

    # Add back date and season
    meta = all_games[["GAME_ID", "GAME_DATE", "SEASON_YEAR"]].drop_duplicates("GAME_ID")
    paired = paired.merge(meta, on="GAME_ID")

    _save_cache(cache_key, paired)
    log.info(f"Fetched {len(paired)} games total.")
    return paired


def get_playbyplay(game_id: str) -> Optional[pd.DataFrame]:
    """
    Return play-by-play DataFrame for a given game_id.
    Key columns: PERIOD, PCTIMESTRING, SCORE, SCOREMARGIN, HOMEDESCRIPTION, VISITORDESCRIPTION
    """
    cache_key = f"pbp_{game_id}"
    cached = _load_cache(cache_key)
    if cached is not None:
        return cached

    time.sleep(REQUEST_DELAY)
    try:
        pbp = playbyplayv2.PlayByPlayV2(
            game_id=game_id,
            headers=HEADERS,
            timeout=60,
        )
        df = pbp.get_data_frames()[0]
        _save_cache(cache_key, df)
        return df
    except Exception as e:
        log.warning(f"PBP failed for {game_id}: {e}")
        return None


def get_todays_games() -> pd.DataFrame:
    """
    Return today's NBA scoreboard as a DataFrame with matchup info.
    """
    try:
        from datetime import date
        today = date.today().strftime("%m/%d/%Y")
        sb = scoreboardv2.ScoreboardV2(
            game_date=today,
            headers=HEADERS,
            timeout=30,
        )
        games_df = sb.get_data_frames()[0]  # GameHeader
        return games_df
    except Exception as e:
        log.warning(f"Could not fetch today's games: {e}")
        return pd.DataFrame()


def get_team_stats(seasons: list[str] = SEASONS) -> pd.DataFrame:
    """Return per-team aggregated stats from team game logs."""
    cache_key = f"team_stats_{'_'.join(seasons)}"
    cached = _load_cache(cache_key)
    if cached is not None:
        return cached

    all_teams = nba_teams_static.get_teams()
    frames = []

    for season in seasons:
        log.info(f"Fetching team game logs for {season}…")
        time.sleep(REQUEST_DELAY)
        try:
            tgl = teamgamelogs.TeamGameLogs(
                season_nullable=season,
                season_type_nullable="Regular Season",
                headers=HEADERS,
                timeout=60,
            )
            df = tgl.get_data_frames()[0]
            df["SEASON_YEAR"] = season
            frames.append(df)
        except Exception as e:
            log.warning(f"Team logs failed for {season}: {e}")

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    _save_cache(cache_key, result)
    return result


def get_standings(season: str = "2024-25") -> pd.DataFrame:
    """Return current standings."""
    try:
        time.sleep(REQUEST_DELAY)
        ls = leaguestandings.LeagueStandings(
            season=season,
            headers=HEADERS,
            timeout=30,
        )
        return ls.get_data_frames()[0]
    except Exception as e:
        log.warning(f"Standings fetch failed: {e}")
        return pd.DataFrame()
