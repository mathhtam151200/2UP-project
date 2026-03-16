"""
One-time script to build the full analysis dataset from NBA API.
Run: python src/build_dataset.py

This fetches play-by-play for thousands of games — takes ~30-60 min first time.
Progress is saved after each game so you can interrupt and resume.
"""

import logging
import pickle
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# Add src to path when running directly
sys.path.insert(0, str(Path(__file__).parent))

from config import SEASONS, CACHE_DIR
from data_fetcher import get_all_games, get_playbyplay
from analyzer import parse_max_leads_from_pbp, compute_global_stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("data/build.log"),
    ],
)
log = logging.getLogger(__name__)

ANALYSIS_CACHE = Path(CACHE_DIR) / "full_analysis.pkl"
PROGRESS_CACHE = Path(CACHE_DIR) / "build_progress.pkl"


def load_progress() -> dict:
    if PROGRESS_CACHE.exists():
        with open(PROGRESS_CACHE, "rb") as f:
            return pickle.load(f)
    return {"completed_ids": set(), "records": []}


def save_progress(progress: dict):
    with open(PROGRESS_CACHE, "wb") as f:
        pickle.dump(progress, f)


def main():
    log.info("=== 2UP Dataset Builder ===")

    # Fetch all games metadata
    log.info("Loading game metadata…")
    games_df = get_all_games(SEASONS)
    log.info(f"Total games to analyze: {len(games_df)}")

    # Load any existing progress
    progress = load_progress()
    completed = progress["completed_ids"]
    records = progress["records"]
    log.info(f"Resuming from {len(completed)} already processed games.")

    # Process only new games
    todo = games_df[~games_df["GAME_ID"].astype(str).isin(completed)]
    log.info(f"Games remaining: {len(todo)}")

    LEAD_THRESHOLD = 18

    for i, (_, row) in enumerate(tqdm(todo.iterrows(), total=len(todo), desc="PBP")):
        game_id = str(row["GAME_ID"]).zfill(10)

        pbp = get_playbyplay(game_id)
        lead_data = parse_max_leads_from_pbp(pbp)

        if lead_data is None:
            completed.add(str(row["GAME_ID"]))
            continue

        home_won = lead_data["final_margin"] > 0
        away_hit = lead_data["max_away_lead"] >= LEAD_THRESHOLD
        away_remontada = away_hit and home_won
        home_hit = lead_data["max_home_lead"] >= LEAD_THRESHOLD
        home_remontada = home_hit and not home_won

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
            "AWAY_HIT_THRESHOLD": away_hit,
            "AWAY_2UP_REMONTADA": away_remontada,
            "HOME_HIT_THRESHOLD": home_hit,
            "HOME_2UP_REMONTADA": home_remontada,
        })
        completed.add(str(row["GAME_ID"]))

        # Save progress every 50 games
        if i % 50 == 0:
            save_progress({"completed_ids": completed, "records": records})

    # Final save
    save_progress({"completed_ids": completed, "records": records})

    result_df = pd.DataFrame(records)
    with open(ANALYSIS_CACHE, "wb") as f:
        pickle.dump(result_df, f)

    log.info(f"\n=== Done! Analyzed {len(result_df)} games ===")
    stats = compute_global_stats(result_df)
    log.info(f"Global stats: {stats}")


if __name__ == "__main__":
    main()
