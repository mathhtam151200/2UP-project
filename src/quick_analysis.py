"""
Quick analysis script — run without Streamlit to test the pipeline.
python src/quick_analysis.py
"""
import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

from data_fetcher import get_all_games
from analyzer import analyze_games_for_2up, compute_team_stats, compute_global_stats


def main():
    log.info("Fetching game metadata for 2023-24…")
    games = get_all_games(["2023-24"])
    log.info(f"{len(games)} games found")

    # Analyze a small sample for quick testing
    log.info("Analyzing 100 games (quick test)…")
    analysis = analyze_games_for_2up(games, max_games=100)

    if analysis.empty:
        log.error("No data returned")
        return

    stats = compute_global_stats(analysis)
    log.info(f"\n=== Global Stats ===\n{stats}")

    team_stats = compute_team_stats(analysis)
    log.info(f"\n=== Top 2UP Teams ===\n{team_stats.head(10).to_string()}")


if __name__ == "__main__":
    main()
