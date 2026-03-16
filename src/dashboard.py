"""
2UP Napoleon Games — NBA Analysis Dashboard
Run: streamlit run src/dashboard.py
"""

import pickle
import sys
import time
import logging
from pathlib import Path
from datetime import date, datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from config import TEAM_NAMES, TEAM_EMOJIS, SEASONS, LEAD_THRESHOLD
from data_fetcher import get_all_games, get_playbyplay, get_todays_games
from analyzer import (
    analyze_games_for_2up,
    compute_team_stats,
    compute_matchup_stats,
    compute_context_stats,
    compute_global_stats,
    score_todays_games,
)

log = logging.getLogger(__name__)

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="2UP NBA Dashboard",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 5px;
    }
    .metric-value { font-size: 2.2rem; font-weight: 700; color: #e94560; }
    .metric-label { font-size: 0.85rem; color: #a8b2c1; margin-top: 4px; }
    .game-card {
        border: 1px solid #0f3460;
        border-radius: 10px;
        padding: 16px;
        margin: 8px 0;
        background: linear-gradient(135deg, #1a1a2e 0%, #0d0d1a 100%);
    }
    .prob-high { color: #00ff9d; font-weight: 700; }
    .prob-mid  { color: #ffd700; font-weight: 700; }
    .prob-low  { color: #ff6b6b; font-weight: 700; }
    .team-badge {
        display: inline-block;
        background: #0f3460;
        border-radius: 6px;
        padding: 3px 10px;
        font-weight: 600;
        font-size: 1.1rem;
        margin: 2px;
    }
    .stTabs [data-baseweb="tab"] { font-size: 1rem; font-weight: 600; }
    h1 { color: #e94560 !important; }
</style>
""", unsafe_allow_html=True)


# ─── Data loading with caching ────────────────────────────────────────────────
ANALYSIS_CACHE = Path("data/cache/full_analysis.pkl")
PROGRESS_CACHE = Path("data/cache/build_progress.pkl")


@st.cache_data(ttl=3600, show_spinner=False)
def load_analysis_data():
    """Load pre-built analysis or build from progress cache."""
    # Try full analysis first
    if ANALYSIS_CACHE.exists():
        with open(ANALYSIS_CACHE, "rb") as f:
            return pickle.load(f)

    # Fallback: load from progress cache (partial build)
    if PROGRESS_CACHE.exists():
        with open(PROGRESS_CACHE, "rb") as f:
            progress = pickle.load(f)
        records = progress.get("records", [])
        if records:
            return pd.DataFrame(records)

    return None


@st.cache_data(ttl=1800, show_spinner=False)
def load_sample_data(n_games: int = 800):
    """
    Load a sample of recent games for quick analysis when full cache is missing.
    Fetches the most recent seasons first.
    """
    seasons_to_try = ["2024-25", "2023-24", "2022-23"]
    all_games = get_all_games(seasons_to_try)

    if all_games.empty:
        return pd.DataFrame()

    # Sample most recent games
    all_games = all_games.sort_values("GAME_DATE", ascending=False).head(n_games)

    records = []
    progress_bar = st.progress(0, text="Fetching play-by-play data…")
    total = len(all_games)

    for i, (_, row) in enumerate(all_games.iterrows()):
        progress_bar.progress((i + 1) / total, text=f"Game {i+1}/{total} — {row['HOME_ABB']} vs {row['AWAY_ABB']}")
        game_id = str(row["GAME_ID"]).zfill(10)

        from analyzer import parse_max_leads_from_pbp
        pbp = get_playbyplay(game_id)
        lead_data = parse_max_leads_from_pbp(pbp)

        if lead_data is None:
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

    progress_bar.empty()
    return pd.DataFrame(records)


@st.cache_data(ttl=300, show_spinner=False)
def load_todays_games():
    return get_todays_games()


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    threshold_override = st.slider(
        "Lead threshold (pts)", min_value=10, max_value=25,
        value=LEAD_THRESHOLD, step=1,
        help="Minimum lead required for 2UP trigger"
    )

    st.markdown("---")
    st.markdown("### 📖 How 2UP works")
    st.markdown(f"""
    **Napoleon Games 2UP promo:**
    - Bet on the underdog
    - If **outsider leads by +{threshold_override} pts** at any point → bet auto-wins
    - Even if the favorite comes back to win!

    **Best scenario:**
    1. Outsider builds big lead early
    2. Favorite mounts a comeback
    3. You win regardless of final score
    """)

    st.markdown("---")
    sample_size = st.selectbox(
        "Quick analysis sample size",
        options=[200, 500, 800, 1500],
        index=1,
        help="Number of recent games for quick analysis (pre-built full dataset recommended)"
    )

    use_full_cache = ANALYSIS_CACHE.exists() or PROGRESS_CACHE.exists()
    if use_full_cache:
        st.success("✅ Full dataset cache found")
    else:
        st.info(f"ℹ️ Will analyze {sample_size} recent games")

    rebuild = st.button("🔄 Refresh Analysis", use_container_width=True)
    if rebuild:
        st.cache_data.clear()
        st.rerun()


# ─── Load data ────────────────────────────────────────────────────────────────
st.title("🏀 2UP NBA Strategy Dashboard")
st.markdown(f"*Napoleon Games — Stratégie Outsider +{threshold_override}pts lead → Remontada favorite*")
st.markdown("---")

with st.spinner("Chargement des données historiques NBA…"):
    analysis_df = load_analysis_data()
    if analysis_df is None or len(analysis_df) < 50:
        st.info(f"🔄 Analyse en cours sur {sample_size} matchs récents (NBA Stats API)…")
        analysis_df = load_sample_data(sample_size)

if analysis_df is None or analysis_df.empty:
    st.error("❌ Impossible de charger les données NBA. Vérifiez votre connexion.")
    st.stop()

# Apply threshold override if different from config
if threshold_override != LEAD_THRESHOLD:
    analysis_df = analysis_df.copy()
    analysis_df["AWAY_HIT_THRESHOLD"] = analysis_df["MAX_AWAY_LEAD"] >= threshold_override
    analysis_df["AWAY_2UP_REMONTADA"] = (
        analysis_df["AWAY_HIT_THRESHOLD"] & analysis_df["HOME_WON"]
    )
    analysis_df["HOME_HIT_THRESHOLD"] = analysis_df["MAX_HOME_LEAD"] >= threshold_override
    analysis_df["HOME_2UP_REMONTADA"] = (
        analysis_df["HOME_HIT_THRESHOLD"] & ~analysis_df["HOME_WON"]
    )

# Compute stats
global_stats = compute_global_stats(analysis_df)
team_stats = compute_team_stats(analysis_df)
matchup_stats = compute_matchup_stats(analysis_df)
context_stats = compute_context_stats(analysis_df)


# ─── KPI Row ──────────────────────────────────────────────────────────────────
st.markdown("## 📊 Statistiques Globales")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("Matchs analysés", f"{global_stats['total_games']:,}",
              delta=f"{len(global_stats['seasons_covered'])} saisons")

with col2:
    st.metric(f"Outsider prend +{threshold_override}pts",
              f"{global_stats['p_away_hits_18']}%",
              delta=f"{global_stats['away_hit_18']} matchs")

with col3:
    st.metric("Remontada si +18 atteint",
              f"{global_stats['p_remontada_given_hit']}%",
              delta=f"{global_stats['remontada_after_hit']} matchs")

with col4:
    st.metric("Probabilité 2UP combinée",
              f"{global_stats['p_2up_combined']}%",
              delta="outsider lead + remontada")

with col5:
    expected_roi = (global_stats['p_2up_combined'] / 100) * 2.0 - 1
    st.metric("ROI estimé (cote 2.0)",
              f"{expected_roi*100:+.1f}%",
              delta="Si cote outsider ≥ 2.0")


# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Matchs du Soir",
    "📈 Stats par Équipe",
    "⚔️ Duel par Duel",
    "🌍 Contexte & Tendances",
    "🔬 Analyse Détaillée"
])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: Tonight's Games
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown(f"## 🎯 Matchs du {date.today().strftime('%d %B %Y')} — Score 2UP")
    st.markdown(
        "Classement par probabilité décroissante du scénario : "
        f"**outsider prend +{threshold_override}pts** puis **favori remonte**"
    )

    with st.spinner("Chargement du calendrier NBA…"):
        todays_raw = load_todays_games()

    if todays_raw.empty:
        st.warning("Aucun match NBA prévu ce soir (ou données non disponibles).")
        st.markdown("### 📋 Simulation sur matchups récurrents")

        # Show top historical matchups as preview
        top_matchups = matchup_stats.head(10).copy()
        top_matchups["MATCHUP"] = top_matchups["AWAY_ABB"] + " @ " + top_matchups["HOME_ABB"]
        top_matchups["P_2UP %"] = (top_matchups["P_2UP"] * 100).round(2)

        st.dataframe(
            top_matchups[["MATCHUP", "GAMES", "AWAY_HIT_18", "AWAY_REMONTADA", "P_2UP %"]],
            use_container_width=True,
        )
    else:
        # Parse scoreboard
        try:
            games_today = []
            for _, g in todays_raw.iterrows():
                home_id = g.get("HOME_TEAM_ID")
                away_id = g.get("VISITOR_TEAM_ID")

                # Look up abbreviations
                from nba_api.stats.static import teams as nba_teams_static
                all_teams = nba_teams_static.get_teams()
                team_map = {t["id"]: t["abbreviation"] for t in all_teams}

                games_today.append({
                    "GAME_ID": g.get("GAME_ID", ""),
                    "GAME_TIME": g.get("GAME_STATUS_TEXT", "TBD"),
                    "HOME_ABB": team_map.get(home_id, "???"),
                    "AWAY_ABB": team_map.get(away_id, "???"),
                })
            todays_df = pd.DataFrame(games_today)
        except Exception:
            todays_df = todays_raw

        scored_games = score_todays_games(todays_df, team_stats, matchup_stats)

        if scored_games.empty:
            st.info("Données de score non disponibles pour ce soir.")
        else:
            st.markdown(f"**{len(scored_games)} matchs ce soir**")

            for rank, (_, g) in enumerate(scored_games.iterrows(), 1):
                away = g["AWAY"]
                home = g["HOME"]
                prob = g["P_2UP_SCORE"]

                # Color code probability
                if prob >= 3.0:
                    prob_class = "prob-high"
                    star = "⭐⭐⭐"
                elif prob >= 1.5:
                    prob_class = "prob-mid"
                    star = "⭐⭐"
                else:
                    prob_class = "prob-low"
                    star = "⭐"

                away_emoji = TEAM_EMOJIS.get(away, "🏀")
                home_emoji = TEAM_EMOJIS.get(home, "🏀")

                col_rank, col_matchup, col_stats, col_prob = st.columns([1, 3, 4, 2])

                with col_rank:
                    st.markdown(f"### #{rank}")
                    st.markdown(star)

                with col_matchup:
                    st.markdown(f"### {away_emoji} {away} @ {home_emoji} {home}")
                    st.caption(f"🕐 {g['GAME_TIME']}")
                    if g["HISTORICAL_H2H"] > 0:
                        st.caption(f"📚 {g['HISTORICAL_H2H']} matchs H2H en base")

                with col_stats:
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.metric(f"{away} prend +{threshold_override}",
                                  f"{g['P_AWAY_HIT_18']:.1f}%",
                                  help="Fréquence historique outsider lead")
                    with c2:
                        st.metric(f"{home} remonte",
                                  f"{g['P_HOME_COMEBACK']:.1f}%",
                                  help="Fréquence comeback du favori")
                    with c3:
                        st.metric("H2H matchups", str(g["HISTORICAL_H2H"]))

                with col_prob:
                    st.markdown(
                        f'<div style="text-align:center; padding:15px;">'
                        f'<div class="metric-value">{prob:.2f}%</div>'
                        f'<div class="metric-label">Proba 2UP</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                st.divider()


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: Team Stats
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("## 📈 Statistiques par Équipe")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### 🚀 Outsiders qui démarrent fort (prennent +18)")
        st.caption("Équipes qui construisent les grandes avances en tant que visiteur")

        top_hitters = team_stats.nlargest(15, "P_HIT_AWAY")[
            ["TEAM", "AWAY_GAMES", "AWAY_HIT_18", "P_HIT_AWAY", "P_REMONTADA_IF_HIT_AWAY", "P_2UP_AWAY"]
        ].copy()
        top_hitters.columns = ["Équipe", "Matchs Ext.", "Fois +18", "% Prend +18", "% Remontada si +18", "% 2UP"]
        top_hitters["Équipe"] = top_hitters["Équipe"].apply(
            lambda t: f"{TEAM_EMOJIS.get(t, '🏀')} {t}"
        )
        st.dataframe(top_hitters, use_container_width=True, hide_index=True)

        fig_hit = px.bar(
            top_hitters.head(10),
            x="Équipe", y="% Prend +18",
            title=f"Top équipes prenant +{threshold_override}pts lead (visiteur)",
            color="% Prend +18",
            color_continuous_scale="RdYlGn",
        )
        fig_hit.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
        )
        st.plotly_chart(fig_hit, use_container_width=True)

    with col_right:
        st.markdown("### 🔄 Favoris qui remontent le plus souvent")
        st.caption("Favoris à domicile qui reviennent après avoir encaissé +18")

        top_comeback = team_stats.nlargest(15, "P_COMEBACK_AS_FAV")[
            ["TEAM", "AS_FAV_OPP_HIT_18", "AS_FAV_CAME_BACK", "P_COMEBACK_AS_FAV"]
        ].copy()
        top_comeback.columns = ["Équipe", "Fois adversaire +18", "Fois remontée", "% Comeback"]
        top_comeback["Équipe"] = top_comeback["Équipe"].apply(
            lambda t: f"{TEAM_EMOJIS.get(t, '🏀')} {t}"
        )
        st.dataframe(top_comeback, use_container_width=True, hide_index=True)

        fig_comeback = px.bar(
            top_comeback.head(10),
            x="Équipe", y="% Comeback",
            title="Top favoris qui remontent après -18",
            color="% Comeback",
            color_continuous_scale="Blues",
        )
        fig_comeback.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
        )
        st.plotly_chart(fig_comeback, use_container_width=True)

    st.markdown("### 🏆 Score 2UP combiné (outsider extérieur)")
    st.caption("Probabilité combinée : outsider prend +18 ET favori fait remontada")

    top_2up = team_stats.nlargest(20, "P_2UP_AWAY").copy()
    top_2up["TEAM_LABEL"] = top_2up["TEAM"].apply(
        lambda t: f"{TEAM_EMOJIS.get(t, '🏀')} {t}"
    )

    fig_2up = px.scatter(
        top_2up,
        x="P_HIT_AWAY",
        y="P_REMONTADA_IF_HIT_AWAY",
        size="AWAY_GAMES",
        color="P_2UP_AWAY",
        hover_name="TEAM_LABEL",
        text="TEAM",
        title=f"Matrice 2UP : % prend +{threshold_override}pts vs % remontada si +{threshold_override}pts",
        labels={
            "P_HIT_AWAY": f"% fois outsider prend +{threshold_override}pts (visiteur)",
            "P_REMONTADA_IF_HIT_AWAY": "% remontada si seuil atteint",
            "P_2UP_AWAY": "Score 2UP %",
        },
        color_continuous_scale="RdYlGn",
    )
    fig_2up.update_traces(textposition="top center")
    fig_2up.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        height=500,
    )
    st.plotly_chart(fig_2up, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: Matchup-by-Matchup
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("## ⚔️ Analyse par Duel (AWAY @ HOME)")
    st.caption(f"Min. 3 matchs en base. Outsider = équipe visiteur.")

    min_games_filter = st.slider("Minimum matchs H2H", 3, 10, 4, key="h2h_min")
    filtered_matchups = matchup_stats[matchup_stats["GAMES"] >= min_games_filter].copy()
    filtered_matchups["P_2UP_PCT"] = (filtered_matchups["P_2UP"] * 100).round(2)
    filtered_matchups["P_HIT_PCT"] = (filtered_matchups["P_HIT"] * 100).round(1)
    filtered_matchups["P_REM_PCT"] = (filtered_matchups["P_REMONTADA_IF_HIT"] * 100).round(1)
    filtered_matchups["MATCHUP"] = (
        filtered_matchups["AWAY_ABB"] + " @ " + filtered_matchups["HOME_ABB"]
    )

    col_a, col_b = st.columns([3, 2])
    with col_a:
        search = st.text_input("🔍 Filtrer par équipe (ex: BOS, LAL)", "")
        if search:
            mask = (
                filtered_matchups["AWAY_ABB"].str.contains(search.upper()) |
                filtered_matchups["HOME_ABB"].str.contains(search.upper())
            )
            filtered_matchups = filtered_matchups[mask]

    display_cols = ["MATCHUP", "GAMES", "AWAY_HIT_18", "AWAY_REMONTADA",
                    "P_HIT_PCT", "P_REM_PCT", "P_2UP_PCT"]
    display_labels = {
        "MATCHUP": "Duel", "GAMES": "Matchs",
        "AWAY_HIT_18": f"Visiteur +{threshold_override}",
        "AWAY_REMONTADA": "Remontada",
        "P_HIT_PCT": "% Lead",
        "P_REM_PCT": "% Remontada si lead",
        "P_2UP_PCT": "% 2UP ⭐"
    }

    st.dataframe(
        filtered_matchups[display_cols].rename(columns=display_labels),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### 🗺️ Heatmap : Probabilité 2UP par duel")
    top20_away = team_stats.nlargest(12, "P_HIT_AWAY")["TEAM"].tolist()
    top20_home = team_stats.nlargest(12, "P_COMEBACK_AS_FAV")["TEAM"].tolist()

    heat_data = matchup_stats[
        matchup_stats["AWAY_ABB"].isin(top20_away) &
        matchup_stats["HOME_ABB"].isin(top20_home)
    ].copy()

    if not heat_data.empty:
        heat_pivot = heat_data.pivot_table(
            index="AWAY_ABB", columns="HOME_ABB", values="P_2UP",
            aggfunc="mean", fill_value=0
        ) * 100

        fig_heat = px.imshow(
            heat_pivot,
            title="Heatmap 2UP % (AWAY outsider vs HOME favori)",
            color_continuous_scale="RdYlGn",
            aspect="auto",
            labels={"color": "% 2UP"},
        )
        fig_heat.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
            height=500,
        )
        st.plotly_chart(fig_heat, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4: Context & Trends
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown("## 🌍 Contexte & Tendances Temporelles")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📅 Par segment de saison")
        if not context_stats.empty:
            fig_ctx = px.bar(
                context_stats,
                x="SEGMENT", y=["P_HIT", "P_REMONTADA_IF_HIT", "P_2UP"],
                title="% 2UP par segment de saison",
                barmode="group",
                color_discrete_map={
                    "P_HIT": "#e94560",
                    "P_REMONTADA_IF_HIT": "#ffd700",
                    "P_2UP": "#00ff9d",
                },
                labels={"value": "%", "variable": "Métrique"},
            )
            fig_ctx.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="white",
            )
            st.plotly_chart(fig_ctx, use_container_width=True)
            st.dataframe(context_stats, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("### 📆 Par saison")
        season_df = analysis_df.groupby("SEASON_YEAR").agg(
            GAMES=("GAME_ID", "count"),
            AWAY_HIT=("AWAY_HIT_THRESHOLD", "sum"),
            REMONTADA=("AWAY_2UP_REMONTADA", "sum"),
        ).reset_index()
        season_df["P_HIT"] = (season_df["AWAY_HIT"] / season_df["GAMES"] * 100).round(1)
        season_df["P_REMONTADA"] = (season_df["REMONTADA"] / season_df["AWAY_HIT"].clip(1) * 100).round(1)
        season_df["P_2UP"] = (season_df["REMONTADA"] / season_df["GAMES"] * 100).round(2)

        fig_season = px.line(
            season_df, x="SEASON_YEAR", y=["P_HIT", "P_REMONTADA", "P_2UP"],
            title="Évolution des % 2UP par saison",
            markers=True,
            color_discrete_map={
                "P_HIT": "#e94560",
                "P_REMONTADA": "#ffd700",
                "P_2UP": "#00ff9d",
            },
        )
        fig_season.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
        )
        st.plotly_chart(fig_season, use_container_width=True)
        st.dataframe(season_df, use_container_width=True, hide_index=True)

    st.markdown("### 📊 Distribution des leads maximaux")
    col_a, col_b = st.columns(2)

    with col_a:
        fig_dist_away = px.histogram(
            analysis_df,
            x="MAX_AWAY_LEAD",
            nbins=30,
            title="Distribution du lead max visiteur",
            color_discrete_sequence=["#e94560"],
        )
        fig_dist_away.add_vline(x=threshold_override, line_dash="dash",
                                 line_color="gold", annotation_text=f"+{threshold_override}")
        fig_dist_away.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
        )
        st.plotly_chart(fig_dist_away, use_container_width=True)

    with col_b:
        fig_dist_home = px.histogram(
            analysis_df,
            x="MAX_HOME_LEAD",
            nbins=30,
            title="Distribution du lead max domicile",
            color_discrete_sequence=["#0f3460"],
        )
        fig_dist_home.add_vline(x=threshold_override, line_dash="dash",
                                 line_color="gold", annotation_text=f"+{threshold_override}")
        fig_dist_home.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="white",
        )
        st.plotly_chart(fig_dist_home, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 5: Detailed Analysis
# ─────────────────────────────────────────────────────────────────────────────
with tab5:
    st.markdown("## 🔬 Analyse Détaillée — Données Brutes")

    st.markdown("### Matchs avec scénario 2UP (outsider +18 + remontada favori)")
    two_up_games = analysis_df[analysis_df["AWAY_2UP_REMONTADA"]].copy()
    two_up_games["MATCHUP"] = two_up_games["AWAY_ABB"] + " @ " + two_up_games["HOME_ABB"]
    two_up_games["SCORE"] = (
        two_up_games["AWAY_PTS"].astype(str) + " - " +
        two_up_games["HOME_PTS"].astype(str)
    )
    two_up_games["LEAD_BUILT"] = two_up_games["MAX_AWAY_LEAD"].astype(str) + " pts"
    two_up_games["MARGIN_LOST"] = (
        two_up_games["HOME_PTS"] - two_up_games["AWAY_PTS"]
    ).astype(str) + " pts"

    st.dataframe(
        two_up_games[[
            "GAME_DATE", "SEASON_YEAR", "MATCHUP", "SCORE",
            "LEAD_BUILT", "MARGIN_LOST", "MAX_HOME_LEAD"
        ]].sort_values("GAME_DATE", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown(f"**{len(two_up_games)} matchs 2UP parfaits trouvés** sur {len(analysis_df)} analysés")

    st.markdown("### Téléchargement des données")
    col_dl1, col_dl2, col_dl3 = st.columns(3)
    with col_dl1:
        st.download_button(
            "📥 Données complètes (CSV)",
            data=analysis_df.to_csv(index=False).encode(),
            file_name="nba_2up_analysis.csv",
            mime="text/csv",
        )
    with col_dl2:
        st.download_button(
            "📥 Stats équipes (CSV)",
            data=team_stats.to_csv(index=False).encode(),
            file_name="team_stats_2up.csv",
            mime="text/csv",
        )
    with col_dl3:
        st.download_button(
            "📥 Matchs 2UP parfaits (CSV)",
            data=two_up_games.to_csv(index=False).encode(),
            file_name="perfect_2up_games.csv",
            mime="text/csv",
        )

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    f"<div style='text-align:center; color:#666; font-size:0.8rem;'>"
    f"Données: NBA Stats API • Saisons: {', '.join(global_stats['seasons_covered'])} • "
    f"Matchs analysés: {global_stats['total_games']:,} • "
    f"Mis à jour: {datetime.now().strftime('%d/%m/%Y %H:%M')}"
    f"</div>",
    unsafe_allow_html=True,
)
