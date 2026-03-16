"""
2UP Analysis Engine.

For each historical game where an outsider (underdog by odds proxy) built a
+18-point lead, this module calculates:
  - Whether the lead occurred at all (2UP trigger)
  - Whether the favorite came back to win (remontada)
  - Contextual factors: home/away, back-to-back, season segment

Since real-time odds are not available from the NBA API, we use two proxies for
"outsider":
  1. Road team (away team has historically won ~40% of games)
  2. Losing record team (team with worse win% on that date in the season)

The play-by-play SCOREMARGIN field tracks the running score differential from
the HOME team perspective. Positive = home team leading.
"""

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import LEAD_THRESHOLD, SEASONS, REQUEST_DELAY
from data_fetcher import get_all_games, get_playbyplay

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core play-by-play parser
# ---------------------------------------------------------------------------

def parse_max_leads_from_pbp(pbp_df: pd.DataFrame) -> dict:
    """
    Given a play-by-play DataFrame, extract:
      - max_home_lead: maximum lead the HOME team held at any point
      - max_away_lead: maximum lead the AWAY team held at any point
      - final_margin: HOME_PTS - AWAY_PTS (positive = home won)
    """
    if pbp_df is None or pbp_df.empty:
        return None

    # SCOREMARGIN: home lead (positive) or away lead (negative string "negative X")
    margins = []
    for val in pbp_df["SCOREMARGIN"].dropna():
        val_str = str(val).strip()
        if val_str == "TIE" or val_str == "0":
            margins.append(0)
        else:
            try:
                margins.append(int(val_str))
            except ValueError:
                continue

    if not margins:
        return None

    margin_series = pd.Series(margins)
    max_home_lead = margin_series.max()
    max_away_lead = (-margin_series).max()  # away lead = negative margin flipped

    # Final score from last SCORE entry
    final_margin = margins[-1] if margins else 0

    return {
        "max_home_lead": int(max_home_lead),
        "max_away_lead": int(max_away_lead),
        "final_margin": int(final_margin),  # positive = home won
    }


def get_lead_timeline(pbp_df: pd.DataFrame) -> pd.Series:
    """Return the score margin series (home perspective) over the game."""
    if pbp_df is None or pbp_df.empty:
        return pd.Series(dtype=float)
    margins = []
    for val in pbp_df["SCOREMARGIN"].dropna():
        val_str = str(val).strip()
        if val_str in ("TIE", "0"):
            margins.append(0)
        else:
            try:
                margins.append(int(val_str))
            except ValueError:
                pass
    return pd.Series(margins)


# ---------------------------------------------------------------------------
# Season analysis
# ---------------------------------------------------------------------------

def analyze_games_for_2up(
    games_df: pd.DataFrame,
    max_games: Optional[int] = None,
    lead_threshold: int = LEAD_THRESHOLD,
) -> pd.DataFrame:
    """
    For each game in games_df, fetch PBP and determine:
      - Did home team reach +lead_threshold lead? (home_hit_threshold)
      - Did away team reach +lead_threshold lead? (away_hit_threshold)
      - Who won? (home_won)
      - 2UP scenario for outsider proxy:
          * away_2up_hit: away team (typical underdog) reached +18 lead
          * away_2up_remontada: away reached +18 AND home came back to win
          * home_2up_hit: home reached +18 but home is less often the underdog
    Returns enriched DataFrame.
    """
    if max_games:
        games_df = games_df.head(max_games)

    records = []
    for _, row in tqdm(games_df.iterrows(), total=len(games_df), desc="Analyzing PBP"):
        game_id = str(row["GAME_ID"]).zfill(10)
        pbp = get_playbyplay(game_id)

        lead_data = parse_max_leads_from_pbp(pbp)
        if lead_data is None:
            continue

        home_won = lead_data["final_margin"] > 0

        # Away team reached threshold = away potential outsider 2UP trigger
        away_hit = lead_data["max_away_lead"] >= lead_threshold
        # Away hit threshold but lost (home came back) = perfect 2UP scenario
        away_2up_remontada = away_hit and home_won

        # Home team reached threshold but lost = home outsider scenario
        home_hit = lead_data["max_home_lead"] >= lead_threshold
        home_2up_remontada = home_hit and not home_won

        records.append({
            "GAME_ID": row["GAME_ID"],
            "GAME_DATE": row["GAME_DATE"],
            "SEASON_YEAR": row["SEASON_YEAR"],
            "HOME_ABB": row["HOME_ABB"],
            "AWAY_ABB": row["AWAY_ABB"],
            "HOME_PTS": row["HOME_PTS"],
            "AWAY_PTS": row["AWAY_PTS"],
            "HOME_WON": home_won,
            "MAX_HOME_LEAD": lead_data["max_home_lead"],
            "MAX_AWAY_LEAD": lead_data["max_away_lead"],
            # Away outsider scenario
            "AWAY_HIT_THRESHOLD": away_hit,
            "AWAY_2UP_REMONTADA": away_2up_remontada,
            # Home outsider scenario
            "HOME_HIT_THRESHOLD": home_hit,
            "HOME_2UP_REMONTADA": home_2up_remontada,
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Statistical aggregations
# ---------------------------------------------------------------------------

def compute_team_stats(analysis_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-team 2UP statistics combining both home and away roles.

    For each team as OUTSIDER (underdog proxy):
      - Games where team was away AND hit +18 lead
      - Of those, how often did the opponent (home favorite) come back

    Returns a DataFrame indexed by team abbreviation.
    """
    rows = []

    all_teams = sorted(
        set(analysis_df["HOME_ABB"].tolist() + analysis_df["AWAY_ABB"].tolist())
    )

    for team in all_teams:
        # --- Team as AWAY (road underdog) ---
        as_away = analysis_df[analysis_df["AWAY_ABB"] == team]
        away_total = len(as_away)

        away_hit = as_away["AWAY_HIT_THRESHOLD"].sum()
        away_remontada = as_away["AWAY_2UP_REMONTADA"].sum()

        # p(away team hits +18 | playing away)
        p_hit_away = away_hit / away_total if away_total > 0 else 0
        # p(remontada | away team hit +18)
        p_remontada_given_hit_away = away_remontada / away_hit if away_hit > 0 else 0
        # combined probability for 2UP scenario (outsider = away team)
        p_combined_away = p_hit_away * p_remontada_given_hit_away

        # --- Team as HOME (home underdog — less common but possible) ---
        as_home = analysis_df[analysis_df["HOME_ABB"] == team]
        home_total = len(as_home)
        home_hit = as_home["HOME_HIT_THRESHOLD"].sum()
        home_remontada = as_home["HOME_2UP_REMONTADA"].sum()
        p_hit_home = home_hit / home_total if home_total > 0 else 0
        p_remontada_given_hit_home = home_remontada / home_hit if home_hit > 0 else 0
        p_combined_home = p_hit_home * p_remontada_given_hit_home

        # --- Opponent comeback stats (team as HOME favorite vs away outsider) ---
        vs_away_outsider = analysis_df[analysis_df["HOME_ABB"] == team]
        opp_hit_and_team_won = vs_away_outsider[
            vs_away_outsider["AWAY_HIT_THRESHOLD"] & vs_away_outsider["HOME_WON"]
        ]
        comeback_total = vs_away_outsider["AWAY_HIT_THRESHOLD"].sum()
        comeback_wins = len(opp_hit_and_team_won)
        p_comeback = comeback_wins / comeback_total if comeback_total > 0 else 0

        rows.append({
            "TEAM": team,
            # As outsider (away)
            "AWAY_GAMES": away_total,
            "AWAY_HIT_18": int(away_hit),
            "AWAY_REMONTADA": int(away_remontada),
            "P_HIT_AWAY": round(p_hit_away * 100, 1),
            "P_REMONTADA_IF_HIT_AWAY": round(p_remontada_given_hit_away * 100, 1),
            "P_2UP_AWAY": round(p_combined_away * 100, 2),
            # As outsider (home — weaker underdogs)
            "HOME_GAMES": home_total,
            "HOME_HIT_18": int(home_hit),
            "HOME_REMONTADA": int(home_remontada),
            "P_HIT_HOME": round(p_hit_home * 100, 1),
            "P_REMONTADA_IF_HIT_HOME": round(p_remontada_given_hit_home * 100, 1),
            "P_2UP_HOME": round(p_combined_home * 100, 2),
            # As favorite (comeback ability)
            "AS_FAV_OPP_HIT_18": int(comeback_total),
            "AS_FAV_CAME_BACK": int(comeback_wins),
            "P_COMEBACK_AS_FAV": round(p_comeback * 100, 1),
        })

    return pd.DataFrame(rows).sort_values("P_2UP_AWAY", ascending=False)


def compute_matchup_stats(analysis_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-matchup statistics (AWAY_ABB vs HOME_ABB).
    Returns matchups sorted by 2UP probability.
    """
    grouped = analysis_df.groupby(["AWAY_ABB", "HOME_ABB"]).agg(
        GAMES=("GAME_ID", "count"),
        AWAY_HIT_18=("AWAY_HIT_THRESHOLD", "sum"),
        AWAY_REMONTADA=("AWAY_2UP_REMONTADA", "sum"),
    ).reset_index()

    grouped = grouped[grouped["GAMES"] >= 3]  # min sample

    grouped["P_HIT"] = grouped["AWAY_HIT_18"] / grouped["GAMES"]
    grouped["P_REMONTADA_IF_HIT"] = grouped["AWAY_REMONTADA"] / grouped["AWAY_HIT_18"].clip(lower=1)
    grouped["P_2UP"] = grouped["P_HIT"] * grouped["P_REMONTADA_IF_HIT"]

    return grouped.sort_values("P_2UP", ascending=False)


def compute_context_stats(analysis_df: pd.DataFrame) -> pd.DataFrame:
    """
    Break down 2UP occurrence rates by:
      - Season segment (early / mid / late)
      - Season year
    """
    df = analysis_df.copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    # Season segment by month
    df["MONTH"] = df["GAME_DATE"].dt.month
    df["SEGMENT"] = df["MONTH"].map(
        lambda m: "Early (Oct-Nov)" if m in [10, 11]
        else ("Mid (Dec-Feb)" if m in [12, 1, 2]
        else "Late (Mar-Jun)")
    )

    ctx = df.groupby("SEGMENT").agg(
        GAMES=("GAME_ID", "count"),
        AWAY_HIT_18=("AWAY_HIT_THRESHOLD", "sum"),
        AWAY_REMONTADA=("AWAY_2UP_REMONTADA", "sum"),
    ).reset_index()

    ctx["P_HIT"] = (ctx["AWAY_HIT_18"] / ctx["GAMES"] * 100).round(1)
    ctx["P_REMONTADA_IF_HIT"] = (
        ctx["AWAY_REMONTADA"] / ctx["AWAY_HIT_18"].clip(lower=1) * 100
    ).round(1)
    ctx["P_2UP"] = (ctx["P_HIT"] * ctx["P_REMONTADA_IF_HIT"] / 100).round(2)

    return ctx


def score_todays_games(
    todays_games: pd.DataFrame,
    team_stats: pd.DataFrame,
    matchup_stats: pd.DataFrame,
) -> pd.DataFrame:
    """
    Score tonight's matchups by estimated 2UP probability.

    For each game, we identify the underdog (away team by default, or the team
    with weaker recent record), look up historical team/matchup stats, and
    compute a blended probability score.
    """
    if todays_games.empty:
        return pd.DataFrame()

    scored = []
    for _, game in todays_games.iterrows():
        home_abb = game.get("HOME_TEAM_ABB") or game.get("HOME_ABB", "???")
        away_abb = game.get("AWAY_TEAM_ABB") or game.get("AWAY_ABB", "???")
        game_id = game.get("GAME_ID", "")
        game_time = game.get("GAME_STATUS_TEXT", "TBD")

        # Team-level priors
        away_row = team_stats[team_stats["TEAM"] == away_abb]
        home_row = team_stats[team_stats["TEAM"] == home_abb]

        p_away_hit = away_row["P_HIT_AWAY"].values[0] / 100 if len(away_row) else 0.05
        p_comeback = home_row["P_COMEBACK_AS_FAV"].values[0] / 100 if len(home_row) else 0.30

        # Matchup-specific adjustment
        matchup_row = matchup_stats[
            (matchup_stats["AWAY_ABB"] == away_abb) &
            (matchup_stats["HOME_ABB"] == home_abb)
        ]

        if len(matchup_row) and matchup_row["GAMES"].values[0] >= 3:
            p_hit_matchup = matchup_row["P_HIT"].values[0]
            p_rem_matchup = matchup_row["P_REMONTADA_IF_HIT"].values[0]
            # Blend: 50% historical matchup, 50% team priors
            p_combined = 0.5 * (p_hit_matchup * p_rem_matchup) + 0.5 * (p_away_hit * p_comeback)
            matchup_games = int(matchup_row["GAMES"].values[0])
        else:
            p_combined = p_away_hit * p_comeback
            matchup_games = 0

        scored.append({
            "GAME_ID": game_id,
            "GAME_TIME": game_time,
            "AWAY": away_abb,
            "HOME": home_abb,
            "MATCHUP": f"{away_abb} @ {home_abb}",
            "P_AWAY_HIT_18": round(p_away_hit * 100, 1),
            "P_HOME_COMEBACK": round(p_comeback * 100, 1),
            "P_2UP_SCORE": round(p_combined * 100, 2),
            "HISTORICAL_H2H": matchup_games,
        })

    return (
        pd.DataFrame(scored)
        .sort_values("P_2UP_SCORE", ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# League-wide global stats
# ---------------------------------------------------------------------------

def compute_global_stats(analysis_df: pd.DataFrame) -> dict:
    total = len(analysis_df)
    away_hit = analysis_df["AWAY_HIT_THRESHOLD"].sum()
    remontada = analysis_df["AWAY_2UP_REMONTADA"].sum()

    return {
        "total_games": total,
        "away_hit_18": int(away_hit),
        "remontada_after_hit": int(remontada),
        "p_away_hits_18": round(away_hit / total * 100, 1) if total else 0,
        "p_remontada_given_hit": round(remontada / away_hit * 100, 1) if away_hit else 0,
        "p_2up_combined": round(remontada / total * 100, 2) if total else 0,
        "seasons_covered": analysis_df["SEASON_YEAR"].unique().tolist(),
    }
