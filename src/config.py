"""Configuration for 2UP NBA Analysis."""

# Seasons to analyze (NBA season format: "2023-24")
SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25"]

# 2UP promo threshold
LEAD_THRESHOLD = 18  # points

# NBA API rate limiting
REQUEST_DELAY = 0.6  # seconds between requests to avoid 429

# Cache directory
CACHE_DIR = "data/cache"

# Team abbreviation to full name mapping
TEAM_NAMES = {
    "ATL": "Atlanta Hawks",
    "BOS": "Boston Celtics",
    "BKN": "Brooklyn Nets",
    "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls",
    "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks",
    "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors",
    "HOU": "Houston Rockets",
    "IND": "Indiana Pacers",
    "LAC": "LA Clippers",
    "LAL": "LA Lakers",
    "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks",
    "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans",
    "NYK": "New York Knicks",
    "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic",
    "PHI": "Philadelphia 76ers",
    "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers",
    "SAC": "Sacramento Kings",
    "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors",
    "UTA": "Utah Jazz",
    "WAS": "Washington Wizards",
}

# Emoji/icons for dashboard
TEAM_EMOJIS = {
    "BOS": "🍀", "LAL": "💜", "GSW": "💛", "MIA": "🔥", "CHI": "🐂",
    "NYK": "🗽", "BKN": "⚫", "PHI": "🔔", "MIL": "🦌", "CLE": "⚡",
    "DEN": "🏔️", "MIN": "🐺", "OKC": "⛈️", "DAL": "🤠", "PHX": "☀️",
    "SAC": "👑", "LAC": "✂️", "NOP": "⚜️", "MEM": "🐻", "HOU": "🚀",
    "SAS": "🪖", "POR": "🌹", "UTA": "🎵", "DET": "🔧", "IND": "🏎️",
    "CHA": "🐝", "ORL": "✨", "WAS": "🦅", "TOR": "🦖", "ATL": "🦅",
}
