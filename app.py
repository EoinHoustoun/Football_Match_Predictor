"""
Premier League Match Predictor — Streamlit App
Poisson · Dixon-Coles · XGBoost ensemble
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import portfolio as pf
import matchday as md
import notify
import preview
import backtest_cache
import floodlights
import scenes
import stickers
import tickets
from chart_labels import now_badge_offset, spread_label_shifts
import season_archive as sa
from data import (
    add_rolling_features,
    fetch_remaining_season_fixtures,
    fetch_upcoming_fixtures,
    fetch_espn_results,
    get_current_elo,
    get_current_stats,
    get_current_table,
    preseason_table,
    table_is_stale_for,
    get_current_teams,
    get_head_to_head,
    get_team_form,
    load_data,
    xg_ok,
    team_match_counts,
)
from models import (
    MARKET_ODDS_CAPTURED,
    PROMOTED_PRIOR,
    market_odds_age_days,
    market_odds_are_stale,
    promoted_prior_for,
    seed_promoted_elo,
    promoted_elo_offsets,
    backtest_models,
    backtest_models_v2,
    blend,
    blend_dc,
    blend_draw_specialist,
    compute_backtest_summary,
    compute_dixon_coles_kn_ratings,
    compute_dixon_coles_ratings,
    seed_promoted_teams,
    compute_draw_dc_ratings,
    compute_poisson_ratings,
    predict_dixon_coles,
    predict_dixon_coles_kn,
    predict_draw_xgb,
    predict_poisson,
    predict_xgb,
    simulate_season,
    train_draw_xgb,
    train_xgb,
)

# ─────────────────────────────────────────────────────────────────────────────
# Premier League symbol (inlined as base64 data URI so it travels with the app)
# ─────────────────────────────────────────────────────────────────────────────
def _load_pl_symbol_data_uri() -> str:
    path = Path(__file__).parent / "assets" / "pl_symbol.jpg"
    if not path.exists():
        return ""
    try:
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return ""


PL_SYMBOL_URI = _load_pl_symbol_data_uri()


# ─────────────────────────────────────────────────────────────────────────────
# Team badges (ESPN CDN)
# ─────────────────────────────────────────────────────────────────────────────
_BADGE_URL: dict[str, str] = {
    "Arsenal":        "https://a.espncdn.com/i/teamlogos/soccer/500/359.png",
    "Aston Villa":    "https://a.espncdn.com/i/teamlogos/soccer/500/362.png",
    "Bournemouth":    "https://a.espncdn.com/i/teamlogos/soccer/500/349.png",
    "Brentford":      "https://a.espncdn.com/i/teamlogos/soccer/500/337.png",
    "Brighton":       "https://a.espncdn.com/i/teamlogos/soccer/500/331.png",
    "Burnley":        "https://a.espncdn.com/i/teamlogos/soccer/500/379.png",
    "Chelsea":        "https://a.espncdn.com/i/teamlogos/soccer/500/363.png",
    "Coventry":       "https://a.espncdn.com/i/teamlogos/soccer/500/388.png",
    "Crystal Palace": "https://a.espncdn.com/i/teamlogos/soccer/500/384.png",
    "Everton":        "https://a.espncdn.com/i/teamlogos/soccer/500/368.png",
    "Fulham":         "https://a.espncdn.com/i/teamlogos/soccer/500/370.png",
    "Hull":           "https://a.espncdn.com/i/teamlogos/soccer/500/306.png",
    "Ipswich":        "https://a.espncdn.com/i/teamlogos/soccer/500/373.png",
    "Leeds":          "https://a.espncdn.com/i/teamlogos/soccer/500/357.png",
    "Leicester":      "https://a.espncdn.com/i/teamlogos/soccer/500/375.png",
    "Liverpool":      "https://a.espncdn.com/i/teamlogos/soccer/500/364.png",
    "Man City":       "https://a.espncdn.com/i/teamlogos/soccer/500/382.png",
    "Man United":     "https://a.espncdn.com/i/teamlogos/soccer/500/360.png",
    "Newcastle":      "https://a.espncdn.com/i/teamlogos/soccer/500/361.png",
    "Nott'm Forest":  "https://a.espncdn.com/i/teamlogos/soccer/500/393.png",
    "Southampton":    "https://a.espncdn.com/i/teamlogos/soccer/500/376.png",
    "Sunderland":     "https://a.espncdn.com/i/teamlogos/soccer/500/366.png",
    "Tottenham":      "https://a.espncdn.com/i/teamlogos/soccer/500/367.png",
    "West Ham":       "https://a.espncdn.com/i/teamlogos/soccer/500/371.png",
    "Wolves":         "https://a.espncdn.com/i/teamlogos/soccer/500/380.png",
}


def badge(team: str, size: int = 20) -> str:
    """Return an <img> tag for the team badge, or empty string if not found.

    Tagged with class="team-badge" so the universal halo CSS can apply.
    """
    url = _BADGE_URL.get(team, "")
    if not url:
        return ""
    return (
        f'<img class="team-badge" src="{url}" width="{size}" height="{size}" '
        f'style="vertical-align:middle;margin-right:4px" />'
    )


def tb(team: str, size: int = 20) -> str:
    """Team name with badge: <img> + name."""
    return f'{badge(team, size)}{team}'


# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="F Pred",
    page_icon="assets/icon-192.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;900&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif !important; }

.stApp { background: #0a0e1a; }
.main .block-container { padding-top: 2.5rem; padding-bottom: 3rem; max-width: 1300px; }

/* ── Animations ────────────────────────────────────────────────────── */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes growFromLeft {
    from { transform: scaleX(0); }
    to   { transform: scaleX(1); }
}
@keyframes softPulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(124,77,255,0.0); }
    50%      { box-shadow: 0 0 0 6px rgba(124,77,255,0.08); }
}
@keyframes shimmer {
    0%   { background-position: -400px 0; }
    100% { background-position: 400px 0; }
}

/* Fade-in for content cards — gentle, staggered by default */
.fixture-card, .pend-card, .metric-card, .res-card,
.score-table, .scan-card, .kpi-card {
    animation: fadeInUp 0.5s cubic-bezier(.22,.61,.36,1) both;
}

/* Probability bar grows in from the left */
.fixture-prob-bar { transform-origin: left center; }
.bar-home, .bar-draw, .bar-away, .res-prob-bar > div {
    transform-origin: left center;
    animation: growFromLeft 0.7s cubic-bezier(.22,.61,.36,1);
}

/* Team badges: subtle lift on card hover */
.fixture-card img, .res-card img, .pend-card img {
    transition: transform 0.28s cubic-bezier(.22,.61,.36,1),
                filter     0.28s ease;
}
.fixture-card:hover img,
.res-card:hover img,
.pend-card:hover img {
    transform: scale(1.12) rotate(-3deg);
    filter: drop-shadow(0 4px 8px rgba(124,77,255,0.25));
}

/* Cards themselves lift very slightly on hover */
.fixture-card, .pend-card, .res-card {
    transition: transform 0.25s ease, border-color 0.25s ease;
}
.fixture-card:hover, .pend-card:hover, .res-card:hover {
    transform: translateY(-2px);
    border-color: rgba(124,77,255,0.25) !important;
}

/* Buttons: gentle press feedback */
.stButton > button {
    transition: transform 0.12s ease, box-shadow 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(124,77,255,0.12);
}
.stButton > button:active {
    transform: translateY(0);
}

/* Metric cards: soft pulse on mount */
.metric-card { animation: fadeInUp 0.5s cubic-bezier(.22,.61,.36,1) both,
                          softPulse 2.4s ease-in-out 0.5s; }

/* ── Hero strip (live stats banner above tabs) ─────────────────────── */
.hero-strip {
    display: grid;
    grid-template-columns: 1fr 1fr 2fr;
    gap: 0.8rem;
    margin: 1rem 0 1.5rem;
    animation: fadeInUp 0.55s cubic-bezier(.22,.61,.36,1) both;
}
.hero-stat {
    background: linear-gradient(135deg, rgba(124,77,255,0.05), rgba(0,229,255,0.03));
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 0.9rem 1.1rem;
    transition: border-color 0.25s ease, transform 0.25s ease;
}
.hero-stat:hover {
    border-color: rgba(124,77,255,0.25);
    transform: translateY(-2px);
}
.hero-stat-label {
    font-size: 0.8rem; color: #b8c0d0; letter-spacing: 2px;
    text-transform: uppercase; font-weight: 700; margin-bottom: 0.35rem;
}
.hero-stat-value {
    font-size: 1.6rem; font-weight: 900; color: #e8eaf0;
    line-height: 1.1; margin-bottom: 0.2rem;
}
.hero-stat-sub {
    font-size: 0.82rem; color: #c9d0dc; font-weight: 600;
}

/* ── Insight cards (Why this prediction) — larger, more visual weight ── */
.insight-card {
    background: linear-gradient(135deg, rgba(124,77,255,0.07), rgba(0,229,255,0.02));
    border: 1px solid rgba(124,77,255,0.18);
    border-left: 4px solid #7c4dff;
    border-radius: 14px;
    padding: 1.3rem 1.6rem;
    margin-bottom: 0.85rem;
    display: flex; align-items: center; gap: 1.1rem;
    animation: fadeInUp 0.45s cubic-bezier(.22,.61,.36,1) both;
    transition: transform 0.22s ease, border-left-color 0.22s ease,
                box-shadow 0.22s ease;
}
.insight-card:hover {
    transform: translateX(3px);
    border-left-color: #00e5ff;
    box-shadow: 0 6px 20px rgba(124,77,255,0.20);
}
.insight-emoji {
    font-size: 2rem; flex-shrink: 0; line-height: 1;
    filter: drop-shadow(0 2px 6px rgba(124,77,255,0.4));
}
.insight-body { flex: 1; min-width: 0; }
.insight-head {
    font-size: 1.18rem; color: #e8eaf0; font-weight: 700; line-height: 1.4;
    letter-spacing: -0.1px;
}
.insight-sub {
    font-size: 0.94rem; color: #c9d0dc; margin-top: 0.4rem;
    line-height: 1.5;
}

/* ── Home landing screen ─────────────────────────────────────────── */
.home-hero {
    display: flex; flex-direction: column; align-items: center;
    padding: 3.5rem 1rem 1.5rem;
    animation: fadeInUp 0.7s cubic-bezier(.22,.61,.36,1) both;
}
.home-hero img {
    width: 180px; height: 180px;
    object-fit: cover; border-radius: 28px;
    box-shadow: 0 10px 40px rgba(124,77,255,0.18),
                0 0 0 1px rgba(255,255,255,0.06);
    transition: transform 0.4s cubic-bezier(.22,.61,.36,1);
}
.home-hero img:hover { transform: scale(1.04) rotate(-2deg); }
.home-title {
    font-size: clamp(2.2rem, 5vw, 3.5rem);
    font-weight: 900; letter-spacing: -0.5px;
    text-align: center; margin-top: 1.6rem;
    background: linear-gradient(135deg, #7c4dff 0%, #00e5ff 55%, #00ff87 100%);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
}
.home-sub {
    font-size: 1.1rem; color: #a78bfa; letter-spacing: 2.5px;
    text-transform: uppercase; font-weight: 800;
    margin-top: 0.9rem; text-align: center; opacity: 0.85;
}

/* ── Home screen — Activity Feed ── */
.home-feed-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.9rem;
    margin: 1.4rem auto 1rem;
    max-width: 1200px;
    animation: fadeInUp 0.55s cubic-bezier(.22,.61,.36,1) both;
}
.hf-tile {
    background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
    border: 1px solid rgba(124,77,255,0.18);
    border-radius: 16px; padding: 1.1rem 1.2rem;
    display: flex; flex-direction: column; gap: 0.4rem;
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}
.hf-tile:hover {
    transform: translateY(-3px);
    border-color: rgba(124,77,255,0.45);
    box-shadow: 0 10px 30px rgba(124,77,255,0.15);
}
.hf-tile-icon { font-size: 1.7rem; line-height: 1; }
.hf-tile-lbl  {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.6px;
    text-transform: uppercase; color: #a78bfa;
}
.hf-tile-val  {
    font-size: 2.4rem; font-weight: 900; color: #e8eaf0;
    line-height: 1; letter-spacing: -1px; font-variant-numeric: tabular-nums;
}
.hf-tile-sub  { font-size: 0.86rem; color: #c9d0dc; line-height: 1.45; }

.hf-portfolios-row {
    display: flex; flex-direction: column; gap: 0.25rem;
    font-variant-numeric: tabular-nums;
}
.hf-port-line {
    font-size: 1.1rem; color: #cdd; font-weight: 800;
    display: flex; justify-content: space-between; gap: 0.5rem;
}
.hf-port-line b { color: #c9d0dc; font-weight: 700; }

/* Next fixture variant — different feel from numeric tiles */
.hf-next .hf-next-when {
    font-size: 1.55rem; font-weight: 900; color: #00e5ff; line-height: 1.05;
    letter-spacing: -0.4px; margin-top: 0.1rem;
}
.hf-next .hf-next-match {
    font-size: 0.94rem; color: #cdd; font-weight: 700; margin-top: 0.3rem;
    line-height: 1.35;
}

/* Recent events feed */
.hf-feed-title {
    font-size: 0.86rem; font-weight: 800; letter-spacing: 1.6px;
    text-transform: uppercase; color: #a78bfa;
    margin: 1.4rem 0 0.5rem; max-width: 1200px;
}
.hf-feed-list {
    display: flex; flex-direction: column; gap: 0.4rem;
    max-width: 1200px; margin: 0 auto 1rem;
}
.hf-evt {
    display: grid; grid-template-columns: 80px 1fr 90px;
    gap: 0.85rem; align-items: center;
    padding: 0.7rem 1rem;
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.06);
    border-left: 3px solid;
    border-radius: 10px;
    transition: transform 0.18s ease, border-color 0.18s ease;
}
.hf-evt:hover {
    transform: translateX(2px);
    border-color: rgba(124,77,255,0.4);
}
.hf-evt-place { border-left-color: #00e5ff;
                background: linear-gradient(90deg, rgba(0,229,255,0.06), transparent); }
.hf-evt-won   { border-left-color: #00e676;
                background: linear-gradient(90deg, rgba(0,230,118,0.06), transparent); }
.hf-evt-lost  { border-left-color: #ff4081;
                background: linear-gradient(90deg, rgba(255,64,129,0.06), transparent); }
.hf-evt-clv   { border-left-color: #a78bfa; }
.hf-evt-warn  { border-left-color: #ffd600;
                background: linear-gradient(90deg, rgba(255,214,0,0.06), transparent); }

.hf-evt-time { font-size: 0.86rem; color: #c9d0dc; font-weight: 700; }
.scan-explainer { background: rgba(124,77,255,0.07); border: 1px solid rgba(124,77,255,0.25);
    border-radius: 12px; padding: 0.8rem 1.1rem; margin-bottom: 0.8rem; font-size: 0.86rem;
    color: #e8eaf0; line-height: 1.5; }
.scan-day { font-size: 0.82rem; font-weight: 800; color: #c9d0dc; text-transform: uppercase;
    letter-spacing: 2px; margin: 1.2rem 0 0.4rem; }
.scan-verdict { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4rem 0.8rem;
    margin-top: 0.8rem; padding-top: 0.7rem; border-top: 1px dashed rgba(255,255,255,0.08); }
.scan-v-text { font-size: 0.9rem; color: #eef1f5; font-weight: 700; }
.scan-v-nums { font-size: 0.82rem; color: #c9d0dc; font-variant-numeric: tabular-nums; }
.scan-mkts { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.6rem; }
.scan-mkt { font-size: 0.82rem; color: #c9d0dc; background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08); border-radius: 8px; padding: 0.25rem 0.55rem; }
.scan-mkt b { color: #eef1f5; }
.scan-fixture-card.scan-bet { border-color: rgba(0,230,118,0.55); }
.scan-fixture-card.scan-placed { border-color: rgba(0,229,255,0.45); }
.pend-v2-tags { display: flex; flex-wrap: wrap; gap: 0.35rem; justify-content: center; margin: 0.2rem 0 0.6rem; }
.pend-v2-tag { font-size: 0.8rem; font-weight: 700; color: #ffd600; background: rgba(255,214,0,0.10);
    border: 1px solid rgba(255,214,0,0.40); border-radius: 999px; padding: 0.15rem 0.6rem; }
/* Streamlit widgets take primaryColor (#5b36d6, dark enough for white tag text);
   lift the text Streamlit paints IN that colour on the dark page. */
[data-testid="stSliderThumbValue"], [data-testid="stTickBarMin"], [data-testid="stTickBarMax"] { color: #eef1f5 !important; }
[data-baseweb="tag"] span { color: #ffffff !important; }
.fx-card { background: #111627; border: 1px solid rgba(255,255,255,0.08); border-radius: 16px;
    padding: 1rem 1.2rem 0.9rem; margin: 0.6rem 0 0.1rem; animation: fadeInUp 0.5s cubic-bezier(.22,.61,.36,1) both; }
.fx-card.fx-bet { border-color: rgba(0,230,118,0.55); }
.fx-card.fx-placed { border-color: rgba(0,229,255,0.45); }
.fx-top { display: flex; justify-content: space-between; margin-bottom: 0.5rem; }
.fx-when { font-size: 0.82rem; font-weight: 800; letter-spacing: 1.5px; text-transform: uppercase; color: #c9d0dc; }
.fx-row { display: grid; grid-template-columns: minmax(8rem, 1fr) minmax(0, 2.6fr) minmax(8rem, 1fr); gap: 1rem; align-items: center; }
.fx-team { font-size: 1rem; font-weight: 800; color: #eef1f5; display: flex; }
.fx-home { justify-content: flex-end; }
.fx-bars { display: flex; flex-direction: column; gap: 0.3rem; }
.fx-bar-row { display: grid; grid-template-columns: 3.6rem 1fr; gap: 0.5rem; align-items: center; }
.fx-bar-lbl { font-size: 0.8rem; color: #c9d0dc; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; }
.fx-bar { display: flex; border-radius: 8px; overflow: hidden; }
.fx-bar-model { height: 32px; }
.fx-bar-mkt { height: 22px; opacity: 0.78; }
.fx-bar-mkt div { font-size: 0.8rem !important; }
/* Our model wears its own colours (cyan / lime / pink) so it never reads as the market */
.fx-bar-model .bar-home { background: linear-gradient(135deg, #00b8d9 0%, #00e5ff 100%); }
.fx-bar-model .bar-draw { background: linear-gradient(135deg, #9be22d 0%, #c6ff00 100%); }
.fx-bar-model .bar-away { background: linear-gradient(135deg, #ff6fa1 0%, #ff8ab4 100%); }
.fx-bar-model div { /* on: #ff6fa1 */ color: #0b0f1a !important; text-shadow: none !important; }
.fx-bar-row:first-child .fx-bar-lbl { color: #c6ff00; }
.fx-draw { margin-top: 0.7rem; font-size: 0.88rem; color: #eef1f5; line-height: 1.5; }
.fx-draw b { color: #ffd600; }
.fx-freq { display: block; font-size: 0.84rem; color: #c9d0dc; }
.fx-verdicts { display: flex; flex-wrap: wrap; gap: 0.5rem 1.2rem; margin-top: 0.6rem; }
.fx-verdict { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 0.45rem; }
.fx-verdict-text { font-size: 0.84rem; color: #eef1f5; font-weight: 600; }
html body div.stButton > button[kind="tertiary"], html body div.stButton > button[data-testid="stBaseButton-tertiary"] {
    background: none !important; box-shadow: none !important; color: #7ea2ff !important;
    padding: 0.1rem 0.2rem !important; letter-spacing: 0.3px !important; font-size: 0.86rem !important;
    font-weight: 700 !important; min-height: 0 !important; text-transform: none !important; }
div.stButton > button[kind="tertiary"]:hover { color: #b6caff !important; transform: none !important; }
@media (max-width: 760px) { .fx-row { grid-template-columns: 1fr 1fr; }
    .fx-bars { grid-column: 1 / -1; order: 3; } .fx-home { justify-content: flex-start; } }
.md-summary { display: flex; flex-wrap: wrap; gap: 1rem 2.2rem; align-items: flex-end;
    background: #111627; border: 1px solid rgba(255,255,255,0.08); border-radius: 16px;
    padding: 1rem 1.3rem; margin: 0.6rem 0 0.4rem; }
.md-sum-lbl { font-size: 0.8rem; font-weight: 800; letter-spacing: 1.5px; text-transform: uppercase; color: #c9d0dc; }
.md-sum-val { font-size: 1.35rem; font-weight: 900; color: #eef1f5; font-variant-numeric: tabular-nums; }
.md-sum-note { flex-basis: 100%; font-size: 0.86rem; color: #c9d0dc; }
.boot-card { max-width: 520px; margin: 12vh auto 0; text-align: center; background: #111627;
    border: 1px solid rgba(255,255,255,0.08); border-radius: 20px; padding: 2rem 2rem 1.6rem; }
.boot-card img { width: 64px !important; height: 64px !important; object-fit: cover; border-radius: 16px; margin-bottom: 0.8rem; }
.boot-title { font-size: 1.9rem; letter-spacing: -0.5px; font-weight: 900; color: #eef1f5; }
.boot-tag { font-size: 0.9rem; font-weight: 700; color: #eef1f5; margin-top: 0.2rem; }
.boot-sub { font-size: 0.9rem; color: #c9d0dc; margin: 0.4rem 0 1.2rem; line-height: 1.5; }
.boot-step { display: flex; gap: 0.7rem; align-items: center; justify-content: flex-start;
    font-size: 0.95rem; font-weight: 700; padding: 0.35rem 0.4rem; text-align: left; }
.boot-step span { width: 1.2rem; text-align: center; }
.boot-done { color: #00e676; } .boot-now { color: #eef1f5; } .boot-now span { color: #ffd600; animation: pulse 1.2s ease-in-out infinite; }
.boot-todo { color: #c9d0dc; }
@keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
.ch-head { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap;
    margin: 0.2rem 0 1rem; }
.ch-brand { display: flex; align-items: center; gap: 0.9rem; }
.ch-brand img { width: 52px !important; height: 52px !important; object-fit: cover; border-radius: 14px; box-shadow: 0 6px 24px rgba(0,230,118,0.25); }
.ch-title { font-size: 1.9rem; font-weight: 900; letter-spacing: -0.5px; color: #eef1f5; line-height: 1; }
.ch-sub { font-size: 0.86rem; color: #c9d0dc; margin-top: 0.25rem; }
.ch-tiles { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.8rem; }
.ch-tile { background: #111627; border: 1px solid rgba(255,255,255,0.08); border-radius: 16px;
    padding: 0.9rem 1.1rem; display: flex; flex-direction: column; gap: 0.15rem; }
.ch-lbl { font-size: 0.8rem; font-weight: 800; letter-spacing: 1.6px; text-transform: uppercase; color: #c9d0dc; }
.ch-val { font-size: 1.8rem; font-weight: 900; color: #eef1f5; font-variant-numeric: tabular-nums; }
.ch-sub2 { font-size: 0.86rem; color: #c9d0dc; }
.ch-spark { margin-top: 0.3rem; }
.ch-board { background: #111627; border: 1px solid rgba(255,255,255,0.08); border-radius: 16px;
    padding: 1rem 1.2rem 0.6rem; margin-top: 0.9rem; }
.ch-board-head { display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem; flex-wrap: wrap;
    margin-bottom: 0.5rem; }
.ch-board-title { font-size: 1.2rem; font-weight: 900; color: #eef1f5; }
.ch-board-note { font-size: 0.86rem; color: #c9d0dc; }
.ch-row { display: grid; grid-template-columns: 5.2rem minmax(14rem, 2.4fr) 4.6rem 3.8rem 4.4rem 1fr;
    gap: 0.6rem; align-items: center; padding: 0.42rem 0; border-top: 1px solid rgba(255,255,255,0.06); white-space: nowrap;
    font-size: 0.9rem; color: #eef1f5; }
.ch-row-h { font-size: 0.8rem; font-weight: 800; color: #c9d0dc; letter-spacing: 1px; text-transform: uppercase; border-top: 0; }
.ch-t { color: #c9d0dc; font-weight: 700; font-variant-numeric: tabular-nums; }
.ch-fx { font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ch-v { color: #c9d0dc; font-weight: 600; }
.ch-num { font-weight: 800; font-variant-numeric: tabular-nums; }
.ch-group { font-size: 0.82rem; font-weight: 800; letter-spacing: 2px; text-transform: uppercase; color: #c9d0dc;
    margin: 1.3rem 0 0.35rem; }
html body div[class*="st-key-navtile_"] button {
    min-height: 64px !important; justify-content: flex-start !important; text-align: left !important;
    background: #141a2e !important; border: 1px solid rgba(179,157,255,0.28) !important; border-radius: 14px !important;
    color: #eef1f5 !important; font-size: 1.02rem !important; font-weight: 800 !important; letter-spacing: 0.2px !important;
    text-transform: none !important; padding: 0.7rem 1rem !important; box-shadow: none !important; }
html body div[class*="st-key-navtile_"] button p { font-size: 1.02rem !important; font-weight: 800 !important; }
html body div[class*="st-key-navtile_"] button > div { justify-content: flex-start !important; width: 100%; }
.ch-blurb { margin-top: -0.5rem !important; }
html body div[class*="st-key-navtile_"] button:hover { border-color: #b39dff !important; transform: translateY(-2px) !important;
    background: #1a2140 !important; }
.ch-blurb { font-size: 0.84rem; color: #c9d0dc; margin: 0.25rem 0 0 0.2rem; }
.ch-foot { text-align: center; font-size: 0.8rem; color: #c9d0dc; letter-spacing: 2px; margin-top: 2rem; }
@media (max-width: 900px) { .ch-tiles { grid-template-columns: 1fr; }
    .ch-row { grid-template-columns: 4rem minmax(0, 1fr) 2.8rem 5.6rem; white-space: normal; }
    .ch-row > span:nth-child(4), .ch-row > span:nth-child(5), .ch-row > span:nth-child(7) { display: none; }
    .ch-fx { white-space: normal; } .ch-spark { display: none; } }
.mc-table { overflow-x: auto; background: #111627; border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; }
.mc-table table { width: 100%; border-collapse: collapse; font-size: 0.9rem; color: #eef1f5; }
.mc-table th { text-align: left; font-size: 0.8rem; letter-spacing: 1px; text-transform: uppercase; color: #c9d0dc;
    padding: 0.6rem 0.8rem; border-bottom: 1px solid rgba(255,255,255,0.08); }
.mc-table td { padding: 0.5rem 0.8rem; border-bottom: 1px solid rgba(255,255,255,0.05); }
.mc-table td.num { font-variant-numeric: tabular-nums; }
.gwb { display: grid; grid-template-columns: repeat(auto-fit, minmax(22rem, 1fr)); gap: 0.8rem; margin-bottom: 1rem; }
.gwb-card { background: #111627; border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; padding: 0.9rem 1.1rem; }
.gwb-head { display: flex; flex-wrap: wrap; gap: 0.4rem 1rem; align-items: baseline; margin-bottom: 0.4rem; }
.gwb-stat { font-size: 0.92rem; color: #eef1f5; }
.gwb-row { display: grid; grid-template-columns: minmax(0, 2fr) 1fr 4rem 5.5rem; gap: 0.5rem; align-items: center;
    padding: 0.35rem 0; border-top: 1px solid rgba(255,255,255,0.05); font-size: 0.86rem; color: #eef1f5; }
.rk-strip { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)) minmax(0, 1.6fr); gap: 0.7rem; margin-bottom: 1.2rem; }
.rk-tile { background: #111627; border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; padding: 0.8rem 1rem; }
.rk-val { font-size: 1.5rem; font-weight: 900; color: #eef1f5; font-variant-numeric: tabular-nums; }
.pend-v2-move { text-align: center; font-size: 0.84rem; color: #eef1f5; margin: -0.2rem 0 0.6rem; }
@media (max-width: 900px) { .rk-strip { grid-template-columns: 1fr 1fr; } .rk-clv { grid-column: 1 / -1; } }
[data-testid="stButtonGroup"] button { color: #eef1f5 !important; }
[data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[kind*="Active"] {
    background: #2a1f63 !important; border-color: #b39dff !important; color: #ffffff !important; }
[data-testid="stButtonGroup"] button p { color: inherit !important; font-weight: 700; }
button[role="tab"] p { color: #eef1f5 !important; font-weight: 700; }
/* ── Phone layout (under 640px, where Streamlit stacks columns) ── */
@media (max-width: 640px) {
  /* Header stays one compact row instead of logo, title and a full-width button stacked */
  .st-key-topbar [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; align-items: center; gap: 0.5rem !important; }
  .st-key-topbar [data-testid="stColumn"] { min-width: 0 !important; width: auto !important; flex: 0 0 auto !important; }
  .st-key-topbar [data-testid="stColumn"]:nth-child(2) { flex: 1 1 auto !important; }
  .st-key-topbar .top-bar img { width: 34px !important; height: 34px !important; }
  .st-key-topbar .top-bar-title { font-size: 1.15rem !important; }
  .st-key-topbar .top-bar-sub { display: none; }
  .st-key-topbar button { padding: 0.35rem 0.8rem !important; letter-spacing: 1px !important;
      font-size: 0.8rem !important; min-height: 0 !important; }
  /* Rows of small stat tiles go two-up rather than one per screen-width row */
  [data-testid="stHorizontalBlock"]:has(.pstat-card) { flex-wrap: wrap !important; gap: 0.5rem !important; }
  [data-testid="stHorizontalBlock"]:has(.pstat-card) > [data-testid="stColumn"] {
      min-width: calc(50% - 0.5rem) !important; flex: 1 1 calc(50% - 0.5rem) !important; width: auto !important; }
  .pstat-card { padding: 0.7rem 0.4rem !important; }
  .pstat-val { font-size: 1.35rem !important; }
  .pend-v2-stats { display: grid !important; grid-template-columns: 1fr 1fr; }
  .fx-card { padding: 0.8rem 0.8rem 0.7rem; }
  .fx-team { font-size: 0.92rem; }
  .md-summary { gap: 0.6rem 1.4rem; }
  .md-sum-val { font-size: 1.1rem; }
  .ch-title { font-size: 1.5rem; }
  .rk-val { font-size: 1.25rem; }
  .mc-table table { font-size: 0.82rem; }
  .gwb-row { grid-template-columns: minmax(0, 1fr) 4.2rem 5rem; }
  .gwb-row > span:nth-child(3) { display: none; }
}
@media (max-width: 640px) {
  [data-testid="stHorizontalBlock"]:has(.bbc), .st-key-predpick [data-testid="stHorizontalBlock"] {
      flex-wrap: nowrap !important; gap: 0.4rem !important; align-items: center; }
  [data-testid="stHorizontalBlock"]:has(.bbc) > [data-testid="stColumn"],
  .st-key-predpick [data-testid="stColumn"] { min-width: 0 !important; width: auto !important; flex: 1 1 0 !important; }
  [data-testid="stHorizontalBlock"]:has(.bbc) > [data-testid="stColumn"]:has(.vs-wrap),
  .st-key-predpick [data-testid="stColumn"]:nth-child(2) { flex: 0 0 1.6rem !important; }
  .vs-wrap { height: auto !important; } .vs-wrap .vs-badge { font-size: 1rem !important; padding: 0 !important; }
  .bbc { padding: 1.6rem 0.2rem 0.5rem !important; }
  .bbc > div:first-child { font-size: 0.8rem !important; letter-spacing: 1.2px !important; left: 0.5rem !important; }
  .bbc-img { width: 84px !important; height: 84px !important; }
  .bbc > div:last-child { font-size: 0.95rem !important; }
  .prob-stack-bar .team-badge, .seg-draw-word { display: none !important; }
  .prob-stack-seg { padding: 0 0.35rem !important; justify-content: center !important; }
  .prob-stack-bar .seg-pct { font-size: 1rem !important; }
  [data-testid="stHorizontalBlock"]:has(.mkt-tile) { flex-wrap: wrap !important; gap: 0.5rem !important; }
  [data-testid="stHorizontalBlock"]:has(.mkt-tile) > [data-testid="stColumn"] {
      min-width: calc(50% - 0.5rem) !important; flex: 1 1 calc(50% - 0.5rem) !important; width: auto !important; }
  .mkt-tile div:last-child { font-size: 0.8rem !important; letter-spacing: 1px !important; }
}
@media (max-width: 640px) {
  /* Season table: one compact row per club (rank, club, points now, projected,
     80% range), scenario pills underneath. Played, Elo and form are on Teams. */
  html body .sim-row { grid-template-columns: 1.9rem minmax(0, 1fr) 2.2rem 2.9rem 4.4rem !important;
      padding: 0.55rem 0.6rem !important; gap: 0.3rem 0.45rem !important; align-items: center; }
  html body .sim-row.sim-header { display: grid !important; font-size: 0.8rem; }
  html body .sim-row.sim-header .sim-pills, html body .sim-row.sim-header .sim-elo,
  html body .sim-row.sim-header .sim-spark, html body .sim-row.sim-header .sim-played { display: none !important; }
  html body .sim-team { grid-column: auto !important; gap: 0.4rem; }
  html body .sim-team img.team-badge { width: 26px !important; height: 26px !important; }
  html body .sim-team > span { font-size: 0.9rem !important; }
  html body .sim-rank { font-size: 1rem !important; }
  html body .sim-zone-emoji { display: none; }
  html body .sim-played, html body .sim-elo, html body .sim-spark { display: none !important; }
  html body .sim-pts-now { font-size: 1.05rem !important; text-align: center; }
  html body .sim-pts-proj { font-size: 0.98rem !important; text-align: center; }
  html body .sim-pts-ml { font-size: 0.86rem !important; text-align: center; }
  html body .sim-pills { grid-column: 1 / -1 !important; }
  html body .sim-pill { font-size: 0.8rem !important; padding: 0.12rem 0.45rem !important; }
}
@media (max-width: 640px) {
  html body .pf-board-row { grid-template-columns: 0.8fr 2.2fr !important; gap: 0.35rem 0.5rem !important; }
  html body .pf-board-row > span:nth-child(1) { grid-column: 1 / -1; font-size: 0.8rem; }
  html body .pf-board-row > span:nth-child(2) { grid-column: 1 / -1; margin-top: -0.2rem; }
  html body .pf-board-head { display: none !important; }
  html body .pf-board-row > span:nth-child(3) { font-size: 0.9rem !important; }
}
.hf-evt-rep { font-size: 0.82rem; color: #c9d0dc; font-weight: 600; margin-left: 0.3rem; }
.pf-board-row { display: grid; grid-template-columns: 5.5rem minmax(12rem, 1.6fr) 6rem 1.4fr;
    gap: 0.8rem; align-items: center; padding: 0.6rem 0; border-bottom: 1px solid rgba(255,255,255,0.06); }
.pf-board-head { font-size: 0.8rem; color: #c9d0dc; font-weight: 800; letter-spacing: 1px;
    text-transform: uppercase; padding-top: 0; }
.pf-board-row:last-child { border-bottom: 0; }
@media (max-width: 760px) { .pf-board-row { grid-template-columns: 1fr 1fr; }
    .pf-board-head { display: none; } }
.hf-evt-body { font-size: 0.96rem; color: #e8eaf0; line-height: 1.45; }
.hf-evt-body .hf-evt-match { color: #c9d0dc; font-weight: 600; margin-left: 0.4rem; }
.hf-evt-port-cell { text-align: right; }
.hf-evt-port {
    display: inline-block; padding: 0.2rem 0.55rem;
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.4px;
    background: rgba(124,77,255,0.1); border: 1px solid rgba(124,77,255,0.3);
    color: #a5b4fc; border-radius: 999px;
}

@media (max-width: 1000px) {
    .home-feed-grid { grid-template-columns: repeat(2, 1fr); }
    .hf-evt { grid-template-columns: 70px 1fr; }
    .hf-evt-port-cell { display: none; }
}
@media (max-width: 600px) {
    .home-feed-grid { grid-template-columns: 1fr; }
}

/* Force st.button into tile shape — scoped by injecting CSS only on home view */
.home-tile-mode .stButton > button {
    min-height: 190px !important;
    font-size: 1.18rem !important;
    font-weight: 800 !important;
    white-space: pre-wrap !important;
    line-height: 1.55 !important;
    background: linear-gradient(135deg, rgba(124,77,255,0.04), rgba(0,229,255,0.02)) !important;
    border: 1px solid rgba(124,77,255,0.18) !important;
    border-radius: 22px !important;
    color: #e8eaf0 !important;
    padding: 1.6rem 1.3rem !important;
    transition: transform 0.3s cubic-bezier(.22,.61,.36,1),
                border-color 0.3s ease,
                background 0.3s ease,
                box-shadow 0.3s ease !important;
    animation: fadeInUp 0.55s cubic-bezier(.22,.61,.36,1) both;
    box-shadow: 0 4px 16px rgba(0,0,0,0.25) !important;
}
.home-tile-mode .stButton > button:hover {
    transform: translateY(-5px) !important;
    border-color: rgba(124,77,255,0.55) !important;
    background: linear-gradient(135deg, rgba(124,77,255,0.14), rgba(0,229,255,0.07)) !important;
    box-shadow: 0 16px 40px rgba(124,77,255,0.25) !important;
}

/* Compact top bar on non-home views */
.top-bar {
    display: flex; align-items: center; gap: 0.8rem;
    padding: 0.4rem 0 1rem;
    margin-bottom: 0.3rem;
    animation: fadeInUp 0.4s cubic-bezier(.22,.61,.36,1) both;
}
.top-bar img {
    width: 72px; height: 72px;
    object-fit: cover; border-radius: 16px;
    box-shadow: 0 6px 22px rgba(124,77,255,0.28),
                0 0 0 1px rgba(255,255,255,0.06);
}
.top-bar-title {
    font-size: 2rem; font-weight: 900; color: #e8eaf0;
    letter-spacing: -0.6px; line-height: 1.1;
}
.top-bar-sub {
    font-size: 0.94rem; color: #c9d0dc; letter-spacing: 2px;
    text-transform: uppercase; font-weight: 800; margin-top: 0.2rem;
}

/* ── Edge badge (value vs market) ─────────────────────────────────── */
.edge-badge {
    display: inline-flex; align-items: center; gap: 0.3rem;
    background: linear-gradient(135deg, rgba(0,230,118,0.18), rgba(0,229,255,0.14));
    border: 1px solid rgba(0,230,118,0.45);
    border-radius: 999px;
    padding: 0.22rem 0.7rem;
    font-size: 0.8rem; font-weight: 800; color: #00e676;
    letter-spacing: 1px;
    animation: softPulse 3s ease-in-out 2;
}
.edge-badge.edge-neg {
    background: linear-gradient(135deg, rgba(255,64,129,0.15), rgba(124,77,255,0.08));
    border-color: rgba(255,64,129,0.35);
    color: #ff6fa1;
    animation: none;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: rgba(255,255,255,0.03);
    border-radius: 12px;
    padding: 0.4rem;
    border: 1px solid rgba(255,255,255,0.07);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #b8c0d0 !important;
    font-weight: 600;
    font-size: 0.9rem;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #7c4dff22, #00e5ff22) !important;
    color: #ccd !important;
    border-bottom: 2px solid #7c4dff !important;
}

/* ── Header ── */
.pl-header { text-align: center; padding: 2rem 0 1rem; }
.pl-title {
    font-size: clamp(2rem, 5vw, 3.5rem); font-weight: 900;
    background: linear-gradient(135deg, #7c4dff 0%, #00e5ff 60%, #00ff87 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
    line-height: 1.1; margin-bottom: 0.4rem;
}
.pl-subtitle { font-size: 0.9rem; color: #b8c0d0; letter-spacing: 2px; text-transform: uppercase; font-weight: 500; }
.pl-meta { font-size: 0.88rem; color: #b8c0d0; margin-top: 0.6rem; line-height: 1.5; }

/* ── Divider ── */
.divider { height: 1px; background: linear-gradient(90deg, transparent, rgba(124,77,255,0.4), transparent); margin: 2rem 0; }

/* ── Section label ── */
.section-label { font-size: 0.86rem; font-weight: 800; color: #a78bfa; text-transform: uppercase; letter-spacing: 2.5px; margin-bottom: 1.2rem; }

.vs-badge { text-align: center; font-size: 2rem; font-weight: 900;
            background: linear-gradient(135deg, #7c4dff, #00e5ff);
            -webkit-background-clip: text; background-clip: text;
            -webkit-text-fill-color: transparent;
            padding-top: 1.9rem; }

/* ── Probability cards ── */
.prob-card {
    background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.07);
    border-radius: 20px; padding: 1.8rem 1rem; text-align: center;
    position: relative; overflow: hidden;
}
.prob-card::before { content: ''; position: absolute; top: 0; left: 0; right: 0; height: 4px; }
.prob-card-home::before { background: linear-gradient(90deg, #6366f1, #22d3ee); }
.prob-card-draw::before { background: linear-gradient(90deg, #f59e0b, #fbbf24); }
.prob-card-away::before { background: linear-gradient(90deg, #e11d48, #fb7185); }

.prob-team { font-size: 0.95rem; font-weight: 800; color: #cdd; margin-bottom: 0.6rem;
             white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.prob-pct  { font-size: 3.4rem; font-weight: 900; line-height: 1; margin-bottom: 0.3rem;
             letter-spacing: -1.5px; }
.prob-pct-home { color: #949bf7; }
.prob-pct-draw { color: #fbbf24; }
.prob-pct-away { color: #fb7185; }
.prob-label { font-size: 0.8rem; font-weight: 800; letter-spacing: 3px; text-transform: uppercase; color: #b8c0d0; }

/* ── Stacked probability bar — H / D / A with badges + bold % ── */
.prob-stack-bar {
    display: flex; width: 100%; height: 110px; border-radius: 18px;
    overflow: hidden; box-shadow: 0 6px 24px rgba(0,0,0,0.5);
    margin: 0.6rem 0 1rem;
}
.prob-stack-seg {
    display: flex; align-items: center; gap: 0.85rem;
    padding: 0 1.1rem; min-width: 0; overflow: hidden;
    transform-origin: left center;
    animation: growFromLeft 0.7s cubic-bezier(.22,.61,.36,1);
}
.prob-stack-seg img {
    width: 64px; height: 64px; object-fit: contain;
    filter: drop-shadow(0 4px 10px rgba(0,0,0,0.6));
    flex-shrink: 0;
}
.seg-home {
    background: linear-gradient(135deg, #4f46e5 0%, #6366f1 50%, #22d3ee 100%);
    justify-content: flex-start;
}
.seg-draw {
    background: linear-gradient(135deg, #f59e0b 0%, #fbbf24 100%);
    justify-content: center;
}
.seg-away {
    background: linear-gradient(135deg, #fb7185 0%, #e11d48 50%, #9f1239 100%);
    justify-content: flex-end;
}
.seg-pct {
    font-size: 1.7rem; font-weight: 900; color: #fff;
    text-shadow: 0 2px 3px rgba(0,0,0,0.45); letter-spacing: -0.6px;
    font-variant-numeric: tabular-nums;
    white-space: nowrap; line-height: 1;
}
.seg-pct-dark { /* on: #ffd600 */ color: #1a1d27; text-shadow: 0 1px 2px rgba(255,255,255,0.22); }

/* ── Model comparison cards ── */
.model-card {
    background: rgba(255,255,255,0.025); border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px; padding: 1.2rem 1.4rem; margin-bottom: 0.5rem;
}
.model-title { font-size: 0.8rem; font-weight: 800; color: #b8c0d0; text-transform: uppercase; letter-spacing: 2px; }

/* Accuracy badge in the corner of each model card */
.model-acc-badge {
    display: inline-flex; flex-direction: column; align-items: center;
    padding: 0.32rem 0.7rem; border-radius: 10px;
    border: 1px solid rgba(255,255,255,0.12);
    background: rgba(255,255,255,0.04);
    line-height: 1; flex-shrink: 0;
    font-variant-numeric: tabular-nums;
}
.model-acc-num { font-size: 1.15rem; font-weight: 900; line-height: 1; }
.model-acc-lbl { font-size: 0.8rem; font-weight: 800; letter-spacing: 1.2px;
                 text-transform: uppercase; color: #b8c0d0; margin-top: 0.25rem; }
.model-acc-na  { color: #b8c0d0; }

/* ── Scoreline card ── */
.score-hero {
    background: linear-gradient(135deg, rgba(124,77,255,0.15), rgba(0,229,255,0.08));
    border: 1px solid rgba(124,77,255,0.35); border-radius: 24px; padding: 2.5rem 2rem; text-align: center;
}
.score-hero-label { font-size: 0.92rem; font-weight: 800; color: #c9d0dc; letter-spacing: 2.5px; text-transform: uppercase; margin-bottom: 1rem; }
.score-digits { font-size: clamp(3.5rem, 8vw, 5.5rem); font-weight: 900; color: #e8eaf0; letter-spacing: -2px; line-height: 1; }
.score-dash { color: #9aa6ba; margin: 0 0.5rem; }
.score-prob { margin-top: 0.9rem; font-size: 1rem; color: #00e5ff; font-weight: 700; letter-spacing: 0.3px; }
.score-ci { margin-top: 1.2rem; display: flex; justify-content: center; gap: 2rem; flex-wrap: wrap; }
.ci-item { font-size: 0.92rem; color: #c9d0dc; line-height: 1.4; }
.ci-range { font-weight: 800; color: #cdd; }

/* ── Top scorelines table ── */
.score-table { width: 100%; border-collapse: collapse; }
.score-table th { font-size: 0.8rem; font-weight: 700; color: #b8c0d0; text-transform: uppercase;
                  letter-spacing: 2px; padding: 0.4rem 0.8rem; border-bottom: 1px solid rgba(255,255,255,0.06); text-align: left; }
.score-table td { padding: 0.55rem 0.8rem; font-size: 0.85rem; color: #ccd; border-bottom: 1px solid rgba(255,255,255,0.04); }
.score-table tr:hover td { background: rgba(124,77,255,0.06); }
.score-table tr:first-child td { font-weight: 700; color: #e8eaf0; }
.badge-H { background: rgba(61,110,255,0.15); color: #7fa3ff; padding: 2px 8px; border-radius: 20px; font-size: 0.8rem; font-weight: 700; }
.badge-D { background: rgba(255,214,0,0.15);  color: #ffd600; padding: 2px 8px; border-radius: 20px; font-size: 0.8rem; font-weight: 700; }
.badge-A { background: rgba(255,64,129,0.15); color: #ff6fa1; padding: 2px 8px; border-radius: 20px; font-size: 0.8rem; font-weight: 700; }

/* ── Form badges ── */
.form-row { display: flex; gap: 6px; align-items: flex-start; flex-wrap: wrap; }
.form-item { display: flex; flex-direction: column; align-items: center; gap: 3px; }
.form-badge { width: 34px; height: 34px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 0.8rem; font-weight: 800; }
.form-W { background: #00e676; color: #003; }
.form-D { background: #ffd600; color: #332200; }
.form-L { background: #ff7aa8; color: #2a0012; }
.form-score { font-size: 0.8rem; color: #b8c0d0; font-weight: 700; }
.form-opp   { font-size: 0.8rem;  color: #b8c0d0; max-width: 56px; text-align: center; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 600; }

/* ── Form card ── */
.form-card { background: rgba(255,255,255,0.025); border: 1px solid rgba(255,255,255,0.06); border-radius: 16px; padding: 1.4rem 1.6rem; }
.form-team-name { font-size: 1rem; font-weight: 700; color: #ccd; margin-bottom: 0.4rem; }
.form-stats { font-size: 0.82rem; color: #b8c0d0; margin-bottom: 1rem; }
.form-stats span { color: #c9d0dc; font-weight: 600; margin-right: 0.8rem; }

/* ── H2H section ── */
.h2h-summary { display: flex; justify-content: center; gap: 2rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
.h2h-stat { text-align: center; }
.h2h-num { font-size: 2rem; font-weight: 900; }
.h2h-lbl { font-size: 0.8rem; color: #b8c0d0; text-transform: uppercase; letter-spacing: 2px; font-weight: 700; }

/* ── Predict button ── */
div.stButton > button {
    background: linear-gradient(135deg, #5b36d6, #1e40af) !important; color: #fff !important;
    border: none !important; border-radius: 50px !important; padding: 0.85rem 2.5rem !important;
    font-size: 1rem !important; font-weight: 800 !important; letter-spacing: 3px !important;
    text-transform: uppercase !important; width: 100% !important;
    box-shadow: 0 6px 30px rgba(124,77,255,0.35) !important;
}
div.stButton > button:hover { box-shadow: 0 10px 40px rgba(124,77,255,0.55) !important; transform: translateY(-2px) !important; }

/* ── Selectbox ── */
div[data-baseweb="select"] > div {
    background: rgba(255,255,255,0.04) !important; border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 12px !important; font-size: 1rem !important; font-weight: 600 !important;
}

/* ── Fixture card (Weekend tab) ── */
.fixture-card {
    background: rgba(255,255,255,0.025); border: 1px solid rgba(255,255,255,0.07);
    border-radius: 20px; padding: 1.4rem 1.8rem; margin-bottom: 1rem;
}
.fixture-teams {
    display: grid; grid-template-columns: 1fr 3fr 1fr;
    align-items: center; gap: 1rem;
}
.fixture-team-name {
    font-size: 1.15rem; font-weight: 800; color: #e8eaf0;
    display: flex; align-items: center; gap: 0.5rem;
}
.fixture-team-home { justify-content: flex-end; text-align: right; }
.fixture-team-away { justify-content: flex-start; text-align: left; }
.fixture-prob-bar {
    display: flex; border-radius: 10px; overflow: hidden; height: 36px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.35);
}
.bar-home { background: linear-gradient(135deg, #3730a3 0%, #4338ca 50%, #1e40af 100%);
            display: flex; align-items: center; justify-content: center;
            font-size: 0.86rem; font-weight: 900; color: #fff; min-width: 26px;
            text-shadow: 0 1px 2px rgba(0,0,0,0.4);
            font-variant-numeric: tabular-nums; letter-spacing: -0.2px; }
.bar-draw { background: linear-gradient(135deg, #f59e0b 0%, #fbbf24 100%);
            display: flex; align-items: center; justify-content: center;
            font-size: 0.86rem; font-weight: 900; color: #1a1d27; min-width: 26px;
            text-shadow: 0 1px 2px rgba(255,255,255,0.18);
            font-variant-numeric: tabular-nums; letter-spacing: -0.2px; }
.bar-away { background: linear-gradient(135deg, #a50e30 0%, #9f1239 50%, #881337 100%);
            display: flex; align-items: center; justify-content: center;
            font-size: 0.86rem; font-weight: 900; color: #fff; min-width: 26px;
            text-shadow: 0 1px 2px rgba(0,0,0,0.4);
            font-variant-numeric: tabular-nums; letter-spacing: -0.2px; }
/* Compact variants for the result-card and model-comparison strips */
.bar-home.bar-sm, .bar-draw.bar-sm, .bar-away.bar-sm {
    font-size: 0.8rem; min-width: 20px;
}
.fixture-footer {
    display: flex; justify-content: center; gap: 2rem;
    margin-top: 1rem; flex-wrap: wrap;
}
.fixture-xg { font-weight: 700; color: #a78bfa; }
.fixture-score { font-weight: 700; color: #aab; }

/* xG chip — highlighted box, hover-tooltip explains expected goals */
.fixture-xg-chip {
    display: inline-flex; align-items: center; gap: 0.5rem;
    padding: 0.4rem 1rem;
    background: linear-gradient(135deg, rgba(124,77,255,0.15), rgba(0,229,255,0.06));
    border: 1px solid rgba(124,77,255,0.35);
    border-radius: 999px;
    font-variant-numeric: tabular-nums;
    cursor: help;
    transition: border-color 0.2s ease, background 0.2s ease;
}
.fixture-xg-chip:hover {
    border-color: rgba(124,77,255,0.6);
    background: linear-gradient(135deg, rgba(124,77,255,0.25), rgba(0,229,255,0.10));
}
.fixture-xg-chip .xg-label {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 2px;
    color: #a78bfa; text-transform: uppercase;
}
.fixture-xg-chip .xg-home { font-size: 1.25rem; font-weight: 900; color: #949bf7; }
.fixture-xg-chip .xg-away { font-size: 1.25rem; font-weight: 900; color: #fb7185; }
.fixture-xg-chip .xg-dash { font-size: 1.15rem; font-weight: 700; color: #b8c0d0; }

/* Universal bright backdrop for team badges so dark/black crests (Tottenham,
   Newcastle, dark Liverpool variants) lift visibly against the dark UI.
   The badge sits ON TOP of a circular light halo — never blurred. */
.team-badge {
    background: radial-gradient(circle at 50% 50%,
                rgba(255,255,255,0.32) 0%,
                rgba(255,255,255,0.20) 45%,
                rgba(255,255,255,0.08) 75%,
                transparent 95%);
    border-radius: 50%;
    padding: 5px;
    box-sizing: border-box;
}
/* Slightly stronger halo on bigger badges (predict-tab picker, fixture cards) */
.team-badge[width="40"], .team-badge[width="44"],
.team-badge[width="80"], .team-badge[width="120"], .team-badge[width="200"] {
    background: radial-gradient(circle at 50% 50%,
                rgba(255,255,255,0.38) 0%,
                rgba(255,255,255,0.22) 50%,
                rgba(255,255,255,0.08) 80%,
                transparent 100%);
    padding: 7px;
}

/* ── Backtest table ── */
.bt-correct   { color: #00e676; font-weight: 700; }
.bt-incorrect { color: #ff6fa1; }
.metric-card {
    background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px; padding: 1.2rem; text-align: center;
}
.metric-value { font-size: 2.2rem; font-weight: 900; color: #e8eaf0;
                line-height: 1.05; letter-spacing: -0.7px;
                font-variant-numeric: tabular-nums; }
.metric-label { font-size: 0.86rem; color: #c9d0dc; font-weight: 800;
                text-transform: uppercase; letter-spacing: 1.6px; margin-top: 0.4rem; }
.metric-better { color: #00e676; }
.metric-worse  { color: #ff6fa1; }

.stSpinner > div { border-top-color: #a78bfa !important; }

/* ── Portfolio: P&L Hero ── */
.pnl-hero {
    border-radius: 24px; padding: 2.5rem 2rem; text-align: center;
    margin-bottom: 1.5rem; position: relative; overflow: hidden;
}
.pnl-profit {
    background: linear-gradient(135deg, rgba(0,230,118,0.12), rgba(0,200,83,0.05));
    border: 2px solid rgba(0,230,118,0.35);
}
.pnl-loss {
    background: linear-gradient(135deg, rgba(255,64,129,0.12), rgba(213,0,0,0.05));
    border: 2px solid rgba(255,64,129,0.35);
}
.pnl-neutral {
    background: rgba(255,255,255,0.03); border: 2px solid rgba(255,255,255,0.1);
}
.pnl-tag { font-size: 0.8rem; font-weight: 800; letter-spacing: 3px; text-transform: uppercase; color: #b8c0d0; margin-bottom: 0.8rem; }
.pnl-amount { font-size: clamp(2.8rem, 7vw, 5rem); font-weight: 900; line-height: 1; margin-bottom: 0.4rem; }

/* ── Portfolio journey panel — Started → Now → Potential ── */
.pnl-journey {
    display: grid;
    grid-template-columns: 1fr auto 1.2fr auto 1.4fr;
    gap: 1rem; align-items: stretch;
    margin: 0.8rem 0 1.5rem;
    animation: fadeInUp 0.5s cubic-bezier(.22,.61,.36,1) both;
}
.pj-step {
    background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px; padding: 1.1rem 1.3rem;
    display: flex; flex-direction: column; gap: 0.3rem;
    justify-content: center;
}
.pj-start  { border-left: 4px solid #8892a4; }
.pj-now    { border-left: 4px solid #7c4dff;
             background: linear-gradient(180deg, rgba(124,77,255,0.10), rgba(124,77,255,0.02)); }
.pj-future { border-left: 4px solid #00e5ff; padding: 0.7rem 0.8rem; }

.pj-lbl {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.6px;
    text-transform: uppercase; color: #c9d0dc;
}
.pj-val {
    font-size: 2.2rem; font-weight: 900; color: #e8eaf0;
    line-height: 1; font-variant-numeric: tabular-nums; letter-spacing: -1px;
    margin-top: 0.15rem;
}
.pj-sub {
    font-size: 0.92rem; color: #c9d0dc; line-height: 1.4;
    margin-top: 0.3rem;
}

.pj-arrow {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    font-size: 2.2rem; font-weight: 900; line-height: 1;
    min-width: 80px;
}
.pj-arrow-sub {
    font-size: 0.92rem; font-weight: 800; line-height: 1.2;
    text-align: center; margin-top: 0.4rem;
    font-variant-numeric: tabular-nums;
}
.pj-arrow-future { min-width: 130px; }
.pj-future-lbl {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.4px;
    text-transform: uppercase; color: #00e5ff; text-align: center; line-height: 1.4;
}

.pj-future-row { display: flex; gap: 0.6rem; }
.pj-future-half {
    flex: 1; padding: 0.65rem 0.8rem; border-radius: 12px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.06);
}
.pj-future-win  { border-left: 3px solid #00e676;
                  background: linear-gradient(180deg, rgba(0,230,118,0.10), rgba(0,230,118,0.02)); }
.pj-future-lose { border-left: 3px solid #ff4081;
                  background: linear-gradient(180deg, rgba(255,64,129,0.08), rgba(255,64,129,0.02)); }
.pj-future-lbl-small {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.2px;
    text-transform: uppercase; color: #c9d0dc;
}
.pj-future-val {
    font-size: 1.55rem; font-weight: 900; line-height: 1;
    margin-top: 0.25rem; font-variant-numeric: tabular-nums; letter-spacing: -0.5px;
}
.pj-future-win-val  { color: #00e676; }
.pj-future-lose-val { color: #ff6fa1; }

@media (max-width: 900px) {
    .pnl-journey { grid-template-columns: 1fr; }
    .pj-arrow { flex-direction: row; gap: 0.6rem; min-height: 0; padding: 0.5rem 0; }
    .pj-arrow-sub { margin-top: 0; }
}
.pnl-profit .pnl-amount { color: #00e676; }
.pnl-loss   .pnl-amount { color: #ff6fa1; }
.pnl-neutral .pnl-amount { color: #e8eaf0; }
.pnl-subtitle { font-size: 0.9rem; color: #b8c0d0; font-weight: 500; }

/* ── Portfolio: Stat cards ── */
.pstat-card {
    background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px; padding: 1rem 1.1rem; text-align: center;
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}
.pstat-card:hover {
    transform: translateY(-2px);
    border-color: rgba(124,77,255,0.35);
    box-shadow: 0 8px 24px rgba(124,77,255,0.10);
}
.pstat-val { font-size: 1.85rem; font-weight: 900; color: #e8eaf0; line-height: 1.05;
             font-variant-numeric: tabular-nums; letter-spacing: -0.5px; }
.pstat-lbl { font-size: 0.8rem; font-weight: 800; letter-spacing: 1.6px; text-transform: uppercase; color: #b8c0d0; margin-top: 0.3rem; }

/* ── Portfolio: Pending bet cards ── */
.pend-card {
    background: rgba(255,214,0,0.05); border: 1px solid rgba(255,214,0,0.12);
    border-radius: 12px; padding: 0.9rem 1.1rem; margin-bottom: 0.5rem;
}
.pend-match  { font-size: 0.88rem; font-weight: 700; color: #e8eaf0; }
.pend-sel    { font-size: 0.8rem; font-weight: 700; margin-top: 0.2rem; }
.pend-meta   { display: flex; gap: 1rem; font-size: 0.82rem; color: #b8c0d0; margin-top: 0.35rem; flex-wrap: wrap; }
.pend-date   { font-size: 0.8rem; color: #9aa6ba; margin-top: 0.25rem; }
.pend-return {
    display: flex; align-items: center; gap: 0.6rem;
    margin-top: 0.45rem; padding: 0.5rem 0.75rem;
    background: rgba(0,230,118,0.06); border: 1px solid rgba(0,230,118,0.15);
    border-radius: 8px;
}
.pend-return-label { font-size: 0.8rem; color: #b8c0d0; text-transform: uppercase; letter-spacing: 1px; }
.pend-return-val   { font-size: 1.15rem; font-weight: 800; color: #00e676; }
.pend-return-profit { font-size: 0.88rem; color: #69f0ae; font-weight: 700; }

/* ── Pending bet cards v2 — bigger badges, bolder layout ── */
.pend-card-v2 {
    background: linear-gradient(180deg, rgba(255,214,0,0.06), rgba(255,255,255,0.02));
    border: 1px solid rgba(255,214,0,0.2);
    border-left: 4px solid #ffd600;
    border-radius: 16px; padding: 1.2rem 1.4rem; margin-bottom: 0.6rem;
    transition: border-color 0.22s ease, transform 0.22s ease, box-shadow 0.22s ease;
    animation: fadeInUp 0.45s cubic-bezier(.22,.61,.36,1) both;
}
.pend-card-v2:hover {
    border-color: #ffd600;
    transform: translateY(-2px);
    box-shadow: 0 10px 30px rgba(255,214,0,0.15);
}
.pend-v2-top {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 0.85rem;
}
.pend-v2-date {
    font-size: 0.92rem; font-weight: 800; color: #c9d0dc;
    letter-spacing: 0.3px;
}
.pend-v2-badge {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.5px;
    padding: 0.25rem 0.7rem; border-radius: 999px;
    border: 1px solid; text-transform: uppercase;
}
.pend-v2-teams {
    display: grid; grid-template-columns: 1fr auto 1fr;
    gap: 1rem; align-items: center;
    padding: 0.6rem 0.4rem;
    background: rgba(0,0,0,0.18);
    border-radius: 12px;
    margin-bottom: 0.85rem;
}
.pend-v2-team {
    display: flex; flex-direction: column; align-items: center; gap: 0.4rem;
    text-align: center;
}
.pend-v2-team img { width: 56px; height: 56px; object-fit: contain;
                    filter: drop-shadow(0 4px 10px rgba(0,0,0,0.5)); }
.pend-v2-team span {
    font-size: 0.95rem; font-weight: 700; color: #e8eaf0;
    line-height: 1.2; max-width: 130px;
}
.pend-v2-vs {
    font-size: 1.4rem; font-weight: 900;
    background: linear-gradient(135deg, #7c4dff, #00e5ff);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
}
.pend-v2-pick {
    font-size: 1.35rem; font-weight: 900; text-align: center;
    margin-bottom: 0.85rem; letter-spacing: -0.3px;
    font-variant-numeric: tabular-nums;
}
.pend-v2-pick .pend-v2-at { color: #b8c0d0; font-weight: 700; }
.pend-v2-pick .pend-v2-odds { color: #00e5ff; }
.pend-v2-stats {
    display: grid; grid-template-columns: 1fr 1fr 1fr;
    gap: 0.6rem; margin-bottom: 0.85rem;
}
.pend-v2-stat {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px; padding: 0.55rem 0.6rem; text-align: center;
}
.pend-v2-stat-lbl {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.4px;
    text-transform: uppercase; color: #c9d0dc;
}
.pend-v2-stat-val {
    font-size: 1.15rem; font-weight: 900; color: #e8eaf0;
    line-height: 1.05; margin-top: 0.2rem;
    font-variant-numeric: tabular-nums; letter-spacing: -0.3px;
}
.pend-v2-model { color: #a78bfa; }
.pend-v2-ev    { color: #00e676; }
.pend-v2-return {
    display: flex; align-items: center; gap: 1rem;
    padding: 0.85rem 1.1rem;
    background: linear-gradient(135deg, rgba(0,230,118,0.13), rgba(0,229,255,0.06));
    border: 1px solid rgba(0,230,118,0.3);
    border-radius: 12px;
    flex-wrap: wrap;
}
.pend-v2-return-block { flex: 1; min-width: 0; }
.pend-v2-return-lbl {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.4px;
    text-transform: uppercase; color: #c9d0dc;
}
.pend-v2-return-val {
    font-size: 1.5rem; font-weight: 900; color: #e8eaf0;
    line-height: 1; margin-top: 0.2rem;
    font-variant-numeric: tabular-nums; letter-spacing: -0.5px;
}
.pend-v2-return-profit {
    font-size: 1.5rem; font-weight: 900; color: #00e676;
    line-height: 1; margin-top: 0.2rem;
    font-variant-numeric: tabular-nums; letter-spacing: -0.5px;
}
.pend-v2-return-pct {
    font-size: 0.84rem; font-weight: 700; color: #69f0ae;
    margin-top: 0.2rem;
}
.pend-v2-arrow {
    font-size: 1.5rem; font-weight: 900; color: #00e676;
    flex-shrink: 0;
}

.bet-return-box {
    background: linear-gradient(135deg, rgba(0,230,118,0.08), rgba(124,77,255,0.06));
    border: 1px solid rgba(0,230,118,0.2);
    border-radius: 12px; padding: 0.7rem 1rem; margin: 0.5rem 0;
    display: flex; align-items: center; gap: 1rem; flex-wrap: wrap;
}
.bet-return-total { font-size: 1.4rem; font-weight: 800; color: #00e676; }
.bet-return-detail { font-size: 0.8rem; color: #69f0ae; font-weight: 600; }

/* ── Bet History — custom card-style table (Mock Portfolio singles) ── */
/* Scrollable container — keeps the table from dominating the page */
.bh-scroll {
    max-height: 600px;
    overflow-y: auto;
    padding: 0.4rem 0.4rem 0.4rem 0;
    border-radius: 12px;
    background: rgba(0,0,0,0.18);
    border: 1px solid rgba(255,255,255,0.05);
}
.bh-scroll::-webkit-scrollbar          { width: 10px; }
.bh-scroll::-webkit-scrollbar-track    { background: rgba(255,255,255,0.02); border-radius: 8px; }
.bh-scroll::-webkit-scrollbar-thumb    { background: rgba(124,77,255,0.4); border-radius: 8px; }
.bh-scroll::-webkit-scrollbar-thumb:hover { background: rgba(124,77,255,0.6); }
.bh-table {
    display: flex; flex-direction: column; gap: 0.4rem;
    margin-bottom: 0.8rem;
    font-variant-numeric: tabular-nums;
}
/* Team badges in the bet history rows */
.bh-team img.team-badge {
    width: 38px !important; height: 38px !important; padding: 3px;
    /* Brighter halo than the default: Liverpool's red crest disappeared into
       the faint one at this size. */
    background: radial-gradient(circle, rgba(255,255,255,0.85) 0%,
                rgba(255,255,255,0.65) 60%, rgba(255,255,255,0.15) 100%);
}

/* ── CLV Hero panel — unified all-time + recent-trend layout ── */
.clv-hero {
    margin-bottom: 1rem;
    animation: fadeInUp 0.45s cubic-bezier(.22,.61,.36,1) both;
}
.clv-hero-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;
}
.clv-hero-side {
    background: linear-gradient(180deg, rgba(124,77,255,0.06), rgba(124,77,255,0.01));
    border: 1px solid rgba(124,77,255,0.18);
    border-radius: 16px;
    padding: 1.1rem 1.3rem;
    display: flex; flex-direction: column; gap: 0.85rem;
}
.clv-hero-recent {
    background: linear-gradient(180deg, rgba(0,229,255,0.06), rgba(0,229,255,0.01));
    border-color: rgba(0,229,255,0.2);
}
.clv-hero-side-lbl {
    font-size: 0.84rem; font-weight: 800; letter-spacing: 1.6px;
    text-transform: uppercase; color: #a78bfa;
}
.clv-hero-recent .clv-hero-side-lbl { color: #00e5ff; }
.clv-hero-row {
    display: flex; gap: 1rem; flex-wrap: wrap; align-items: stretch;
}
.clv-hero-block {
    flex: 1; min-width: 100px;
    display: flex; flex-direction: column; gap: 0.25rem;
}
.clv-hero-lbl {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.4px;
    text-transform: uppercase; color: #c9d0dc;
}
.clv-hero-val {
    font-size: 1.85rem; font-weight: 900; color: #e8eaf0;
    line-height: 1.05; font-variant-numeric: tabular-nums; letter-spacing: -0.5px;
}
.clv-hero-status {
    padding: 0.7rem 0.95rem; border-radius: 10px;
    background: rgba(255,255,255,0.03);
    border-left: 3px solid;
    font-size: 0.94rem; line-height: 1.45;
}
.clv-hero-status b { font-size: 1rem; }
.clv-hero-note {
    font-size: 0.86rem; color: #c9d0dc; margin-top: 0.3rem;
}

/* Per-window mini blocks inside the Recent panel */
.clv-win {
    flex: 1; min-width: 90px;
    background: rgba(0,0,0,0.18);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 10px;
    padding: 0.55rem 0.7rem;
    text-align: center;
}
.clv-win-lbl {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.4px;
    text-transform: uppercase; color: #c9d0dc;
}
.clv-win-val {
    font-size: 1.4rem; font-weight: 900; color: #e8eaf0;
    margin-top: 0.2rem; line-height: 1;
    font-variant-numeric: tabular-nums; letter-spacing: -0.3px;
}
.clv-win-val.clv-win-na { color: #b8c0d0; }
.clv-win-pos {
    font-size: 0.8rem; color: #c9d0dc; margin-top: 0.2rem; font-weight: 600;
}

@media (max-width: 900px) {
    .clv-hero-grid { grid-template-columns: 1fr; }
}

/* ── CLV Guide (inside the "What do these numbers mean?" expander) ── */
.clv-guide {
    color: #e8eaf0; line-height: 1.6;
    font-size: 1rem;
    display: flex; flex-direction: column; gap: 1.1rem;
    padding: 0.4rem 0.2rem;
}

/* Hero header inside the guide */
.clv-guide-hero {
    display: flex; align-items: center; gap: 1.2rem;
    padding: 1.4rem 1.6rem;
    background: linear-gradient(135deg, rgba(124,77,255,0.18), rgba(0,229,255,0.06));
    border: 1px solid rgba(124,77,255,0.35);
    border-radius: 16px;
}
.clv-guide-hero-icon {
    font-size: 3.2rem; line-height: 1;
    filter: drop-shadow(0 4px 10px rgba(124,77,255,0.4));
}
.clv-guide-hero-title {
    font-size: 1.6rem; font-weight: 900; color: #e8eaf0;
    letter-spacing: -0.4px; line-height: 1.1;
    background: linear-gradient(135deg, #7c4dff, #00e5ff);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
}
.clv-guide-hero-sub {
    font-size: 1.05rem; color: #cdd; margin-top: 0.3rem; line-height: 1.5;
}

/* Worked example block */
.clv-guide-example {
    background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
    border: 1px solid rgba(255,255,255,0.08); border-radius: 14px;
    padding: 1.2rem 1.4rem;
}
.clv-guide-example-title {
    font-size: 0.92rem; font-weight: 800; letter-spacing: 1.4px;
    text-transform: uppercase; color: #ffd600; margin-bottom: 0.85rem;
}
.clv-guide-example-row {
    display: flex; align-items: center; gap: 1rem; flex-wrap: wrap;
    margin-bottom: 0.85rem;
}
.clv-guide-example-block {
    flex: 1; min-width: 130px;
    background: rgba(0,0,0,0.2); padding: 0.85rem 1rem;
    border: 1px solid rgba(255,255,255,0.06); border-radius: 10px;
}
.clv-guide-example-arrow {
    font-size: 1.6rem; font-weight: 900; color: #a78bfa;
    flex-shrink: 0;
}
.clv-guide-eg-lbl {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.4px;
    text-transform: uppercase; color: #c9d0dc;
}
.clv-guide-eg-val {
    font-size: 1.5rem; font-weight: 900; color: #e8eaf0;
    margin-top: 0.3rem; font-variant-numeric: tabular-nums;
    line-height: 1; letter-spacing: -0.3px;
}
.clv-guide-eg-took   { color: #00e5ff; }
.clv-guide-eg-close  { color: #c9d0dc; }
.clv-guide-eg-result { color: #00e676; }
.clv-guide-example-note {
    font-size: 0.96rem; color: #cdd; line-height: 1.5;
    padding: 0.7rem 0.95rem; border-radius: 8px;
    background: rgba(255,214,0,0.06); border-left: 3px solid #ffd600;
}

/* CLV vs ROI comparison */
.clv-guide-vs {
    display: flex; align-items: stretch; gap: 1rem;
}
.clv-guide-vs-card {
    flex: 1; padding: 1.2rem 1.4rem; border-radius: 14px;
    display: flex; flex-direction: column; gap: 0.5rem;
}
.clv-guide-roi {
    background: linear-gradient(135deg, rgba(255,64,129,0.10), rgba(255,64,129,0.02));
    border: 1px solid rgba(255,64,129,0.3);
}
.clv-guide-clv {
    background: linear-gradient(135deg, rgba(0,230,118,0.10), rgba(0,229,255,0.04));
    border: 1px solid rgba(0,230,118,0.4);
}
.clv-guide-vs-icon { font-size: 2rem; line-height: 1; }
.clv-guide-vs-title { font-size: 1.4rem; font-weight: 900; color: #e8eaf0; }
.clv-guide-vs-body  { font-size: 1rem; color: #cdd; line-height: 1.55; }
.clv-guide-vs-vs {
    font-size: 1.4rem; font-weight: 900;
    color: #a78bfa; align-self: center; padding: 0 0.4rem;
}

/* The four metrics — header + per-metric block */
.clv-guide-metric-title {
    font-size: 1.2rem; font-weight: 900; color: #e8eaf0;
    letter-spacing: -0.3px; margin-top: 0.4rem;
}
.clv-guide-metric {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.07);
    border-left: 4px solid #7c4dff;
    border-radius: 12px;
    padding: 1rem 1.3rem;
    display: flex; flex-direction: column; gap: 0.5rem;
}
.clv-guide-metric-name {
    font-size: 1.18rem; font-weight: 900; color: #e8eaf0;
    letter-spacing: -0.2px;
}
.clv-guide-metric-desc { font-size: 1rem; color: #cdd; line-height: 1.55; }

/* Threshold bands inside Median CLV */
.clv-guide-bands {
    display: flex; flex-direction: column; gap: 0.4rem; margin-top: 0.3rem;
}
.clv-guide-band {
    display: flex; align-items: center; gap: 0.85rem;
    padding: 0.55rem 0.85rem; border-radius: 8px;
    font-size: 0.96rem; font-weight: 700;
}
.clv-guide-band-tier {
    flex: 0 0 110px;
    font-size: 0.92rem; font-weight: 900;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.3px;
}
.clv-band-sharp { background: rgba(0,229,255,0.10);  border: 1px solid rgba(0,229,255,0.35); color: #00e5ff; }
.clv-band-good  { background: rgba(0,230,118,0.10);  border: 1px solid rgba(0,230,118,0.35); color: #00e676; }
.clv-band-warn  { background: rgba(255,214,0,0.10);  border: 1px solid rgba(255,214,0,0.35); color: #ffd600; }
.clv-band-bad   { background: rgba(255,64,129,0.10); border: 1px solid rgba(255,64,129,0.35); color: #ff6fa1; }

/* Target / what success looks like */
.clv-guide-target {
    background: linear-gradient(135deg, rgba(0,230,118,0.13), rgba(0,229,255,0.05));
    border: 1px solid rgba(0,230,118,0.4);
    border-left: 5px solid #00e676;
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
}
.clv-guide-target-title {
    font-size: 1.18rem; font-weight: 900; color: #00e676; letter-spacing: -0.2px;
    margin-bottom: 0.4rem;
}
.clv-guide-target-body { font-size: 1rem; color: #cdd; line-height: 1.55; }

@media (max-width: 800px) {
    .clv-guide-vs { flex-direction: column; }
    .clv-guide-vs-vs { padding: 0.4rem 0; }
    .clv-guide-example-row { flex-direction: column; align-items: stretch; }
    .clv-guide-example-arrow { transform: rotate(90deg); align-self: center; }
}

/* ── Season simulation — Projected Final Table ── */
.sim-table {
    display: flex; flex-direction: column; gap: 0.45rem;
    margin-bottom: 1rem;
    font-variant-numeric: tabular-nums;
}
.sim-row {
    display: grid;
    grid-template-columns:
        70px        /* rank */
        1.6fr       /* team */
        46px        /* played */
        62px        /* pts now */
        72px        /* proj μ */
        104px       /* 80% points range */
        108px       /* elo */
        90px        /* form sparkline */
        2.0fr;      /* scenarios */
    gap: 0.7rem; align-items: center;
    padding: 0.85rem 1.1rem;
    background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
    border: 1px solid rgba(255,255,255,0.07);
    border-left: 4px solid transparent;
    border-radius: 12px;
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    animation: fadeInUp 0.4s cubic-bezier(.22,.61,.36,1) both;
}
.sim-row:hover {
    transform: translateX(2px);
    box-shadow: 0 6px 20px rgba(124,77,255,0.10);
}
.sim-row.sim-header {
    background: transparent; border: none; padding: 0.4rem 1.1rem 0.2rem;
    font-size: 0.8rem; font-weight: 800; color: #a78bfa;
    letter-spacing: 1.6px;
}
.sim-row.sim-header:hover { transform: none; box-shadow: none; }

/* Zone stripes */
.sim-row.zone-title { border-left-color: #ffd600; background: linear-gradient(180deg, rgba(255,214,0,0.08), rgba(255,214,0,0.01)); }
.sim-row.zone-top4  { border-left-color: #00e5ff; background: linear-gradient(180deg, rgba(0,229,255,0.06), rgba(0,229,255,0.01)); }
.sim-row.zone-top6  { border-left-color: #a78bfa; background: linear-gradient(180deg, rgba(124,77,255,0.06), rgba(124,77,255,0.01)); }
.sim-row.zone-rel   { border-left-color: #ff4081; background: linear-gradient(180deg, rgba(255,64,129,0.06), rgba(255,64,129,0.01)); }

.sim-rank {
    font-size: 1.5rem; font-weight: 900; color: #cdd;
    line-height: 1.05; display: flex; align-items: baseline; gap: 0.35rem;
    letter-spacing: -0.5px;
}
.sim-zone-emoji { font-size: 1.05rem; line-height: 1; }

.sim-team {
    display: flex; align-items: center; gap: 0.7rem;
    min-width: 0;
}
.sim-team img.team-badge { width: 44px !important; height: 44px !important; }
.sim-team > span {
    font-size: 1.05rem; font-weight: 800; color: #e8eaf0;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    letter-spacing: -0.2px;
}

.sim-played   { font-size: 1rem;   color: #c9d0dc; font-weight: 700; text-align: center; }
.sim-pts-now  { font-size: 1.4rem; font-weight: 900; color: #e8eaf0;
                text-align: center; line-height: 1.05; letter-spacing: -0.5px; }
.sim-pts-proj { font-size: 1.2rem; font-weight: 800; color: #a78bfa;
                text-align: center; line-height: 1.05; letter-spacing: -0.3px; }
.sim-pts-ml   { font-size: 1.2rem; font-weight: 800; color: #00e5ff;
                text-align: center; line-height: 1.05; letter-spacing: -0.3px;
                cursor: help; }

.sim-elo {
    display: flex; flex-direction: column; align-items: center; gap: 0.1rem;
}
.sim-elo-num   { font-size: 1.05rem; font-weight: 900; color: #e8eaf0;
                 letter-spacing: -0.3px; line-height: 1; }
.sim-elo-delta { font-size: 0.86rem; font-weight: 800; line-height: 1;
                 letter-spacing: -0.2px; }

.sim-spark { line-height: 0; text-align: center; }

.sim-pills {
    display: flex; flex-wrap: wrap; gap: 0.35rem;
}
.sim-pill {
    display: inline-block;
    padding: 0.32rem 0.7rem; border-radius: 999px;
    font-size: 0.86rem; font-weight: 700;
    letter-spacing: 0.2px; white-space: nowrap;
}
.sim-pill b { font-weight: 900; }
.sim-pill-none { color: #b8c0d0; font-size: 0.92rem; }

@media (max-width: 1100px) {
    .sim-row { grid-template-columns: repeat(2, 1fr); padding: 0.85rem; gap: 0.5rem; }
    .sim-row.sim-header { display: none; }
    .sim-team { grid-column: span 2; }
}

/* ── Season simulator math sanity banner ── */
.sim-math-banner {
    display: flex; align-items: center; gap: 1.6rem;
    padding: 1.1rem 1.4rem; margin-bottom: 1.2rem;
    background: linear-gradient(135deg, rgba(0,230,118,0.08), rgba(124,77,255,0.04));
    border: 1px solid rgba(0,230,118,0.25);
    border-left: 5px solid;
    border-radius: 14px;
    flex-wrap: wrap;
}
.sim-math-icon {
    font-size: 2rem; line-height: 1; flex-shrink: 0;
    filter: drop-shadow(0 3px 8px rgba(124,77,255,0.5));
}
.sim-math-block {
    display: flex; flex-direction: column; gap: 0.2rem;
    min-width: 140px;
}
.sim-math-block.sim-math-verdict { flex: 1; min-width: 200px; }
.sim-math-lbl {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.4px;
    text-transform: uppercase; color: #c9d0dc;
}
.sim-math-val {
    font-size: 1.6rem; font-weight: 900; color: #e8eaf0;
    line-height: 1.05; font-variant-numeric: tabular-nums;
    letter-spacing: -0.4px;
}
.sim-math-sub {
    font-size: 0.86rem; color: #c9d0dc; line-height: 1.4;
}
.bh-row {
    display: grid;
    /* # and date share a cell, as do pick and odds, so the team columns keep
       real width in Streamlit's ~970px content column. With ten columns the
       fixed widths left each team 33px and the names drew over each other. */
    grid-template-columns:
        84px                   /* # + date */
        minmax(0, 1fr)         /* home */
        minmax(0, 1fr)         /* away */
        78px                   /* pick + odds */
        minmax(124px, 1.1fr)   /* why we bet */
        96px                   /* stake */
        92px                   /* result */
        136px;                 /* P&L */
    gap: 0.6rem; align-items: center;
    padding: 0.85rem 1.1rem;
    background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px;
    transition: border-color 0.22s ease, transform 0.22s ease, box-shadow 0.22s ease;
    animation: fadeInUp 0.4s cubic-bezier(.22,.61,.36,1) both;
}
.bh-row:hover {
    border-color: rgba(124,77,255,0.35);
    transform: translateX(2px);
    box-shadow: 0 6px 20px rgba(124,77,255,0.10);
}
.bh-row.bh-header {
    background: transparent; border: none; padding: 0.4rem 1.1rem 0.2rem;
    font-size: 0.8rem; font-weight: 800; color: #a78bfa;
    letter-spacing: 1.6px;
}
.bh-row.bh-header:hover { transform: none; box-shadow: none; }
.bh-row.bh-row-highlight {
    border-color: #00e5ff !important;
    box-shadow: 0 0 0 2px rgba(0,229,255,0.5),
                0 8px 28px rgba(0,229,255,0.18);
    background: linear-gradient(180deg, rgba(0,229,255,0.06), rgba(255,255,255,0.01));
}

.bh-num   { font-size: 1rem; font-weight: 800; color: #a78bfa;
            letter-spacing: -0.3px; }
.bh-date  { font-size: 0.92rem; color: #cdd; font-weight: 700;
            letter-spacing: 0.2px; }
.bh-team  { display: flex; align-items: center; gap: 0.5rem;
            font-size: 0.95rem; font-weight: 700; color: #e8eaf0; min-width: 0; }
.bh-team img { flex-shrink: 0; }
.bh-name  { min-width: 0; line-height: 1.2; }
/* A narrow team column stacks the badge above the name, so a long single
   word like "Sunderland" never breaks mid-word or runs into the next cell. */
.bh-row:not(.bh-header) .bh-team { container-type: inline-size; }
@container (max-width: 150px) {
    .bh-name { display: block; text-align: center; font-size: 0.88rem; }
}
.bh-team-inner { display: flex; align-items: center; gap: 0.5rem; width: 100%; }
.bh-row.bh-header .bh-team { justify-content: center; }
@container (max-width: 150px) {
    .bh-team-inner { flex-direction: column; gap: 0.3rem; }
}
.bh-meta, .bh-pick { display: flex; flex-direction: column; gap: 0.2rem; }
.bh-sel   { font-size: 0.95rem; font-weight: 700; color: #ffd600; }
.bh-odds  { font-size: 1.1rem; font-weight: 900; color: #00e5ff;
            letter-spacing: -0.3px; }

/* Why we bet — model vs bookie probability stack */
.bh-edge {
    display: flex; flex-direction: column; gap: 0.15rem;
    padding: 0.4rem 0.65rem;
    background: rgba(124,77,255,0.06);
    border: 1px solid rgba(124,77,255,0.18);
    border-radius: 8px;
    cursor: help;
}
.bh-edge-row {
    display: flex; justify-content: space-between; align-items: baseline;
    gap: 0.5rem;
}
.bh-edge-lbl {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.2px;
    text-transform: uppercase; color: #c9d0dc;
}
.bh-edge-num {
    font-size: 0.95rem; font-weight: 900; color: #cdd;
}
.bh-edge-gap {
    font-size: 0.8rem; font-weight: 800; margin-top: 0.15rem;
    text-align: center; letter-spacing: 0.3px;
    border-top: 1px dashed rgba(255,255,255,0.06); padding-top: 0.2rem;
}

.bh-stake { font-size: 1.05rem; font-weight: 800; color: #e8eaf0;
            text-align: right; }

/* Result chip */
.bh-result {
    display: inline-block; padding: 0.32rem 0.7rem;
    font-size: 0.86rem; font-weight: 800;
    border-radius: 999px; letter-spacing: 0.3px;
}
.bh-result.bh-won  { background: rgba(0,230,118,0.15); color: #00e676;
                     border: 1px solid rgba(0,230,118,0.35); }
.bh-result.bh-lost { background: rgba(255,64,129,0.15); color: #ff6fa1;
                     border: 1px solid rgba(255,64,129,0.35); }

/* P&L chip — large & loud */
.bh-pnl {
    display: inline-block; padding: 0.45rem 0.85rem;
    font-size: 1.1rem; font-weight: 900;
    border-radius: 10px; letter-spacing: -0.3px;
}
.bh-pnl.bh-pnl-pos {
    color: #00e676;
    background: linear-gradient(135deg, rgba(0,230,118,0.18), rgba(0,229,255,0.06));
    border: 1px solid rgba(0,230,118,0.4);
}
.bh-pnl.bh-pnl-neg {
    color: #ff6fa1;
    background: linear-gradient(135deg, rgba(255,64,129,0.16), rgba(159,18,57,0.05));
    border: 1px solid rgba(255,64,129,0.35);
}
.bh-pnl.bh-pnl-flat {
    color: #c9d0dc; background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
}
.bh-cell-result, .bh-cell-pnl { text-align: right; }

@media (max-width: 1100px) {
    .bh-row { grid-template-columns: repeat(2, 1fr); padding: 0.85rem; gap: 0.5rem; }
    .bh-row.bh-header { display: none; }
}

/* ── Portfolio: Value scanner cards (legacy class kept for accumulator builder) ── */
.scan-card {
    background: rgba(255,255,255,0.025); border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px; padding: 1.1rem 1.4rem; margin-bottom: 0.3rem;
    display: flex; align-items: center; gap: 1.5rem; flex-wrap: wrap;
}
.scan-match { font-size: 0.95rem; font-weight: 700; color: #e8eaf0; flex: 1; min-width: 180px; }
.scan-probs { display: flex; gap: 1.2rem; align-items: center; }
.scan-prob-item { text-align: center; }
.scan-pct  { font-size: 1.3rem; font-weight: 800; line-height: 1; }
.scan-lbl  { font-size: 0.84rem; font-weight: 800; letter-spacing: 1.8px; text-transform: uppercase; color: #b8c0d0; }
.scan-odds-source { font-size: 0.86rem; color: #c9d0dc; }

/* ── New scanner fixture card — fixture-tab style, big badges + gradient bar ── */
.scan-fixture-card {
    background: linear-gradient(180deg, rgba(255,255,255,0.025), rgba(255,255,255,0.005));
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px; padding: 1.2rem 1.4rem; margin-bottom: 0.3rem;
    animation: fadeInUp 0.4s cubic-bezier(.22,.61,.36,1) both;
    transition: border-color 0.25s ease, box-shadow 0.25s ease;
}
.scan-fixture-card:hover {
    border-color: rgba(124,77,255,0.25);
    box-shadow: 0 6px 24px rgba(124,77,255,0.10);
}
.scan-fixture-row {
    display: grid; grid-template-columns: 1fr 2.4fr 1fr;
    gap: 1.1rem; align-items: center;
}
.scan-fixture-row .fixture-team-name { font-size: 1.15rem; }

/* O/U 2.5 secondary bar */
.scan-ou-row {
    display: flex; align-items: center; gap: 1rem;
    margin-top: 0.85rem; padding-top: 0.85rem;
    border-top: 1px dashed rgba(255,255,255,0.06);
}
.scan-ou-lbl {
    font-size: 0.84rem; font-weight: 800; letter-spacing: 1.4px;
    text-transform: uppercase; color: #a78bfa; min-width: 130px;
}
.scan-ou-bar {
    flex: 1; display: flex; height: 26px; border-radius: 8px;
    overflow: hidden; box-shadow: 0 2px 8px rgba(0,0,0,0.3);
}
.scan-ou-over  { background: linear-gradient(135deg, #5b36d6, #1e40af);
                 display: flex; align-items: center; justify-content: center;
                 font-size: 0.84rem; font-weight: 900; color: #fff;
                 font-variant-numeric: tabular-nums; }
.scan-ou-under { background: linear-gradient(135deg, #1a1d27, #2d3148);
                 display: flex; align-items: center; justify-content: center;
                 font-size: 0.84rem; font-weight: 900; color: #cdd;
                 font-variant-numeric: tabular-nums; }
.scan-src-chip {
    font-size: 0.8rem; font-weight: 700; padding: 0.3rem 0.7rem;
    border-radius: 999px; background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08); color: #c9d0dc;
    white-space: nowrap;
}
.scan-src-live {
    background: rgba(0,230,118,0.10); border-color: rgba(0,230,118,0.3);
    color: #00e676;
}

/* ── BIG, OBVIOUS value banner (above the bet expander) ── */
.scan-value-banner {
    display: flex; align-items: center; gap: 1.5rem; flex-wrap: wrap;
    padding: 1.1rem 1.5rem; margin: 0.6rem 0 0.3rem;
    background: linear-gradient(135deg, rgba(0,230,118,0.16), rgba(0,229,255,0.08));
    border: 1.5px solid rgba(0,230,118,0.45);
    border-left: 5px solid #00e676;
    border-radius: 14px;
    box-shadow: 0 6px 24px rgba(0,230,118,0.18);
    animation: fadeInUp 0.45s cubic-bezier(.22,.61,.36,1) both;
}
.scan-value-banner .svb-icon {
    font-size: 2.4rem; line-height: 1; flex-shrink: 0;
    filter: drop-shadow(0 3px 8px rgba(0,230,118,0.5));
}
.scan-value-banner .svb-block {
    display: flex; flex-direction: column; gap: 0.2rem; min-width: 110px;
}
.scan-value-banner .svb-lbl {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.6px;
    text-transform: uppercase; color: #c9d0dc;
}
.scan-value-banner .svb-val {
    font-size: 1.35rem; font-weight: 900; color: #e8eaf0;
    line-height: 1.05; font-variant-numeric: tabular-nums;
    letter-spacing: -0.3px;
}
.scan-value-banner .svb-edge  { color: #00e676; }
.scan-value-banner .svb-stake { color: #ffd600; }
.scan-value-banner .svb-win   { color: #00e5ff; }

/* ── EV tags ── */
.ev-tag { display: inline-block; padding: 2px 9px; border-radius: 20px; font-size: 0.8rem; font-weight: 800; letter-spacing: 0.5px; }
.ev-strong  { background: rgba(0,230,118,0.18); color: #00e676; }
.ev-mild    { background: rgba(105,240,174,0.15); color: #69f0ae; }
.ev-neutral { background: rgba(255,255,255,0.06); color: #b8c0d0; }
.ev-neg     { background: rgba(255,64,129,0.12); color: #ff6fa1; }

/* ── Last Gameweek result cards ── */
.res-card {
    border-radius: 16px; padding: 1.2rem 1.5rem; margin-bottom: 0.9rem;
    border-left: 4px solid; display: flex; flex-direction: column; gap: 0.65rem;
}
.res-correct { background: rgba(0,230,118,0.04); border-color: rgba(0,230,118,0.4); }
.res-wrong   { background: rgba(255,64,129,0.04); border-color: rgba(255,64,129,0.3); }
.res-teams   { display: flex; align-items: center; gap: 0.8rem; flex-wrap: wrap; }
.res-team    { font-size: 1.1rem; font-weight: 700; color: #e8eaf0; display: inline-flex; align-items: center; gap: 0.5rem; }
.res-score   { font-size: 2.4rem; font-weight: 900; color: #e8eaf0; letter-spacing: -2px;
               padding: 0 0.6rem;
               background: linear-gradient(135deg, #fff 0%, #aab 100%);
               -webkit-background-clip: text; -webkit-text-fill-color: transparent;
               background-clip: text; }
.res-badge   { font-size: 0.8rem; font-weight: 800; padding: 4px 12px; border-radius: 20px;
               margin-left: auto; letter-spacing: 0.4px; }
.res-win  { background: rgba(0,230,118,0.15); color: #00e676; border: 1px solid rgba(0,230,118,0.3); }
.res-loss { background: rgba(255,64,129,0.15); color: #ff6fa1; border: 1px solid rgba(255,64,129,0.3); }

/* Predicted vs Actual headline row — bigger, clearer */
.res-headline {
    display: flex; gap: 1.5rem; flex-wrap: wrap; align-items: center;
    margin-top: 0.2rem;
}
.res-headline-item {
    display: inline-flex; flex-direction: column; gap: 0.15rem;
}
.res-headline-label {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.8px;
    text-transform: uppercase; color: #b8c0d0;
}
.res-headline-value {
    font-size: 1.3rem; font-weight: 800; color: #e8eaf0;
    font-variant-numeric: tabular-nums; line-height: 1.1;
}

/* Goals-comparison chip — explicit Total Expected vs Total Actual */
.res-goals {
    display: inline-flex; align-items: center; gap: 0.7rem;
    padding: 0.45rem 0.95rem;
    background: linear-gradient(135deg, rgba(124,77,255,0.13), rgba(0,229,255,0.06));
    border: 1px solid rgba(124,77,255,0.3);
    border-radius: 12px;
    font-variant-numeric: tabular-nums;
}
.res-goals-block { display: inline-flex; flex-direction: column; gap: 0.1rem; }
.res-goals-lbl   { font-size: 0.8rem; letter-spacing: 1.4px; font-weight: 800;
                   color: #a78bfa; text-transform: uppercase; }
.res-goals-val   { font-size: 1.25rem; font-weight: 900; color: #e8eaf0; line-height: 1.05; }
.res-goals-vs    { font-size: 0.88rem; font-weight: 800; color: #b8c0d0; }

.res-meta  { font-size: 0.84rem; color: #b8c0d0; display: flex; gap: 1rem; flex-wrap: wrap;
             align-items: center; }
.res-meta b { color: #c9d0dc; }

/* Per-team xG chip in the meta row */
.res-xg-chip {
    display: inline-flex; align-items: center; gap: 0.55rem;
    padding: 0.4rem 0.95rem;
    background: linear-gradient(135deg, rgba(124,77,255,0.13), rgba(0,229,255,0.06));
    border: 1px solid rgba(124,77,255,0.3);
    border-radius: 12px;
    font-variant-numeric: tabular-nums;
    cursor: help;
}
.res-xg-chip .res-xg-lbl  { font-size: 0.8rem; font-weight: 800; letter-spacing: 1.6px;
                            color: #a78bfa; text-transform: uppercase; }
.res-xg-chip .res-xg-val  { font-size: 1.25rem; font-weight: 900; line-height: 1; }
.res-xg-chip .res-xg-h    { color: #949bf7; }
.res-xg-chip .res-xg-a    { color: #fb7185; }
.res-xg-chip .res-xg-dash { color: #b8c0d0; font-weight: 700; }
.res-prob-bar { display: flex; border-radius: 8px; overflow: hidden; height: 24px;
                margin-top: 0.3rem; box-shadow: 0 2px 8px rgba(0,0,0,0.3); }

/* ── Summary stat chips ── */
.gw-stat { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.07);
           border-radius: 14px; padding: 0.9rem 1rem; text-align: center; }

/* ── Team Deep Dive page ── */
.td-hero {
    display: flex; align-items: center; gap: 1.6rem;
    padding: 1.6rem 1.8rem;
    background: linear-gradient(135deg, rgba(124,77,255,0.10), rgba(0,229,255,0.04));
    border: 1px solid rgba(124,77,255,0.3);
    border-radius: 18px;
    margin: 0.8rem 0 1.2rem;
    animation: fadeInUp 0.5s cubic-bezier(.22,.61,.36,1) both;
}
.td-hero-badge img.team-badge {
    width: 130px !important; height: 130px !important;
    filter: drop-shadow(0 8px 24px rgba(0,0,0,0.5));
}
.td-hero-body { flex: 1; min-width: 0; }
.td-hero-name {
    font-size: 2.5rem; font-weight: 900; color: #e8eaf0;
    line-height: 1.05; letter-spacing: -1px; margin-bottom: 0.85rem;
}
.td-hero-stats {
    display: flex; flex-wrap: wrap; gap: 1.4rem; align-items: center;
}
.td-stat {
    display: flex; flex-direction: column; gap: 0.15rem;
}
.td-stat-lbl {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.4px;
    text-transform: uppercase; color: #c9d0dc;
}
.td-stat-val {
    font-size: 1.7rem; font-weight: 900; color: #e8eaf0;
    line-height: 1.05; letter-spacing: -0.5px;
    font-variant-numeric: tabular-nums;
}
.td-stat-spark { line-height: 0; margin-top: 0.15rem; }

/* Last-5 result chips */
.td-results-row {
    display: flex; gap: 0.7rem; flex-wrap: wrap;
    margin-bottom: 1.4rem;
}
.td-result-chip {
    display: flex; align-items: center; gap: 0.7rem;
    padding: 0.7rem 0.95rem;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    flex: 1; min-width: 160px;
    transition: transform 0.18s ease, border-color 0.18s ease;
}
.td-result-chip:hover {
    transform: translateY(-2px);
    border-color: rgba(124,77,255,0.4);
}
.td-result-circle {
    width: 42px; height: 42px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    border: 2px solid;
    font-size: 1.05rem; font-weight: 900;
    flex-shrink: 0;
}
.td-result-meta { flex: 1; min-width: 0; }
.td-result-score {
    font-size: 1.1rem; font-weight: 900; color: #e8eaf0;
    font-variant-numeric: tabular-nums; letter-spacing: -0.3px;
}
.td-result-opp  { font-size: 0.84rem; color: #cdd; font-weight: 600;
                  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.td-result-date { font-size: 0.8rem; color: #c9d0dc; }
.td-result-chip img.team-badge {
    width: 34px !important; height: 34px !important; flex-shrink: 0;
}

/* Upcoming fixture cards inside team deep-dive */
.td-fix-card {
    background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 1rem 1.3rem;
    margin-bottom: 0.7rem;
}
.td-fix-top {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 0.7rem;
}
.td-fix-date { font-size: 0.92rem; color: #c9d0dc; font-weight: 800; letter-spacing: 0.3px; }
.td-fix-verdict {
    font-size: 0.84rem; font-weight: 800; letter-spacing: 1.2px;
    padding: 0.3rem 0.8rem; border-radius: 999px;
    border: 1px solid; text-transform: uppercase;
}
.td-fix-row {
    display: grid; grid-template-columns: 1fr 2.4fr 1fr;
    gap: 1rem; align-items: center;
}

/* Portfolio summary stats row */
.td-portfolio-stats {
    display: grid; grid-template-columns: repeat(4, 1fr);
    gap: 0.85rem; margin-bottom: 1.2rem;
}
.td-stat-card {
    background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    transition: transform 0.22s ease, box-shadow 0.22s ease;
}
.td-stat-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(124,77,255,0.10);
}
.td-stat-card .td-stat-lbl { color: #c9d0dc; }
.td-stat-card .td-stat-val { font-size: 1.85rem; margin-top: 0.3rem; }
.td-stat-card .td-stat-sub { font-size: 0.86rem; color: #c9d0dc; margin-top: 0.25rem;
                              line-height: 1.4; }

/* Per-bet rows */
.td-bet-table {
    display: flex; flex-direction: column; gap: 0.4rem;
    font-variant-numeric: tabular-nums;
}
.td-bet-row {
    display: grid;
    grid-template-columns: 90px 60px 1.4fr 1.5fr 70px 80px 100px 90px;
    gap: 0.7rem; align-items: center;
    padding: 0.7rem 1rem;
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 10px;
    font-size: 0.94rem;
    transition: transform 0.18s ease, border-color 0.18s ease;
}
.td-bet-row:hover {
    transform: translateX(2px);
    border-color: rgba(124,77,255,0.35);
}
.td-bet-row.td-bet-header {
    background: transparent; border: none; padding: 0.3rem 1rem 0.1rem;
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.4px;
    color: #a78bfa;
}
.td-bet-row.td-bet-header:hover { transform: none; }
.td-bet-date  { color: #cdd; font-weight: 700; }
.td-bet-port  { color: #a78bfa; font-weight: 800; font-size: 0.8rem;
                letter-spacing: 0.6px; text-transform: uppercase; }
.td-bet-match { color: #e8eaf0; font-weight: 700; }
.td-bet-sel   { color: #ffd600; font-weight: 700; }
.td-bet-odds  { color: #00e5ff; font-weight: 900; font-size: 1.05rem;
                text-align: center; }
.td-bet-stake { color: #e8eaf0; font-weight: 800; text-align: right; }
.td-bet-pl    { font-weight: 900; text-align: right;
                font-size: 1rem; letter-spacing: -0.2px; }
.td-bet-status {
    display: inline-block; padding: 0.25rem 0.6rem;
    font-size: 0.8rem; font-weight: 800; border-radius: 999px;
    letter-spacing: 0.3px;
}
.td-bet-status.td-won  { background: rgba(0,230,118,0.15); color: #00e676; border: 1px solid rgba(0,230,118,0.35); }
.td-bet-status.td-lost { background: rgba(255,64,129,0.15); color: #ff6fa1; border: 1px solid rgba(255,64,129,0.35); }
.td-bet-status.td-pend { background: rgba(255,214,0,0.10);  color: #ffd600; border: 1px solid rgba(255,214,0,0.35); }

@media (max-width: 1100px) {
    .td-bet-row { grid-template-columns: repeat(2, 1fr); padding: 0.7rem; }
    .td-bet-row.td-bet-header { display: none; }
    .td-portfolio-stats { grid-template-columns: repeat(2, 1fr); }
    .td-fix-row { grid-template-columns: 1fr; gap: 0.5rem; }
}
@media (max-width: 700px) {
    .td-hero { flex-direction: column; text-align: center; }
    .td-hero-stats { justify-content: center; }
    .td-portfolio-stats { grid-template-columns: 1fr; }
    .td-results-row > .td-result-chip { flex: 1 1 100%; }
}

/* Gameweek recap header — 4-block story summary above the per-match cards */
.gw-recap {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.85rem;
    margin: 0.6rem 0 1.4rem;
    animation: fadeInUp 0.5s cubic-bezier(.22,.61,.36,1) both;
}
.gw-recap-block {
    background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.01));
    border: 1px solid rgba(255,255,255,0.08);
    border-left: 4px solid;
    border-radius: 14px;
    padding: 1rem 1.2rem;
    display: flex; flex-direction: column; gap: 0.3rem;
    transition: transform 0.22s ease, box-shadow 0.22s ease;
}
.gw-recap-block:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(124,77,255,0.15);
}
.gw-recap-icon { font-size: 1.6rem; line-height: 1; }
.gw-recap-lbl  {
    font-size: 0.8rem; font-weight: 800; letter-spacing: 1.6px;
    text-transform: uppercase; color: #c9d0dc;
}
.gw-recap-val  {
    font-size: 1.7rem; font-weight: 900; color: #e8eaf0;
    line-height: 1.05; letter-spacing: -0.5px; font-variant-numeric: tabular-nums;
    display: flex; align-items: center; gap: 0.3rem;
}
.gw-recap-sub  {
    font-size: 0.92rem; color: #cdd; line-height: 1.45; margin-top: 0.2rem;
}

@media (max-width: 1100px) {
    .gw-recap { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 600px) {
    .gw-recap { grid-template-columns: 1fr; }
}
.gw-stat-val { font-size: 1.85rem; font-weight: 900; color: #e8eaf0; line-height: 1.05; }
.gw-stat-lbl { font-size: 0.8rem; font-weight: 800; letter-spacing: 1.6px; text-transform: uppercase; color: #b8c0d0; margin-top: 0.4rem; }

.scan-value-alert {
    background: rgba(0,230,118,0.08); border: 1px solid rgba(0,230,118,0.2);
    border-radius: 10px; padding: 0.65rem 1rem; margin-bottom: 0.6rem;
    font-size: 0.82rem; color: #aab;
}

/* ── Mobile pass — phone-width breakpoints across heavy panels ── */
@media (max-width: 900px) {
    /* Hero strip (live stats banner) — stack 3 columns to 1 */
    .hero-strip { grid-template-columns: 1fr; gap: 0.6rem; margin: 0.8rem 0 1.1rem; }
    .hero-stat { padding: 0.8rem 1rem; }
    .hero-stat-value { font-size: 1.4rem; }

    /* Fixture cards (Weekend tab) — tighten columns + padding */
    .fixture-card { padding: 1.1rem 1.2rem; }
    .fixture-teams { grid-template-columns: 1fr 1.6fr 1fr; gap: 0.6rem; }
    .fixture-team-name { font-size: 0.96rem; gap: 0.35rem; }

    /* Scanner fixture cards — same pattern */
    .scan-fixture-card { padding: 1rem 1.1rem; }
    .scan-fixture-row { grid-template-columns: 1fr 1.6fr 1fr; gap: 0.7rem; }
    .scan-fixture-row .fixture-team-name { font-size: 0.98rem; }

    /* Pending bet card v2 — smaller badges/typography */
    .pend-v2-team img { width: 48px; height: 48px; }
    .pend-v2-team span { font-size: 0.88rem; max-width: 110px; }
    .pend-v2-pick { font-size: 1.15rem; }
    .pend-v2-stat-val { font-size: 1rem; }

    /* PnL hero — slightly less padding */
    .pnl-hero { padding: 1.9rem 1.3rem; }

    /* Predict-tab insight cards */
    .insight-card { padding: 1.1rem 1.2rem; gap: 0.85rem; }
    .insight-head { font-size: 1.05rem; }
    .insight-sub  { font-size: 0.88rem; }
}

@media (max-width: 700px) {
    /* Fixture cards — stack name above bar */
    .fixture-teams { grid-template-columns: 1fr; gap: 0.55rem; text-align: center; }
    .fixture-team-home, .fixture-team-away { justify-content: center; text-align: center; }
    .fixture-prob-bar { height: 32px; }
    .scan-fixture-row { grid-template-columns: 1fr; gap: 0.55rem; text-align: center; }
    .scan-fixture-row .fixture-team-home,
    .scan-fixture-row .fixture-team-away { justify-content: center; text-align: center; }
    /* O/U row label can shorten */
    .scan-ou-lbl { min-width: 0; }
    .scan-ou-row { flex-wrap: wrap; gap: 0.6rem; }

    /* Pending v2 — tighter stat grid */
    .pend-v2-stats { gap: 0.4rem; }
    .pend-v2-stat { padding: 0.45rem 0.5rem; }
    .pend-v2-team img { width: 40px; height: 40px; }
    .pend-v2-vs { font-size: 1.1rem; }
    .pend-v2-return { padding: 0.7rem 0.9rem; gap: 0.7rem; }
    .pend-v2-return-val, .pend-v2-return-profit { font-size: 1.2rem; }

    /* Bet history rows — tighten 2-col stack */
    .bh-row { grid-template-columns: repeat(2, 1fr); gap: 0.4rem; padding: 0.7rem; }

    /* Sim table — collapse to single column on phone */
    .sim-row { grid-template-columns: 1fr; gap: 0.45rem; padding: 0.7rem 0.85rem; }
    .sim-team { grid-column: auto; }
    .sim-rank { font-size: 1.2rem; }

    /* PnL hero — shrink amount letter-spacing for narrow screens */
    .pnl-hero { padding: 1.6rem 1rem; }
    .pnl-amount { letter-spacing: -1.5px; }

    /* Insight cards — even tighter */
    .insight-card { padding: 1rem 1.1rem; gap: 0.7rem; }
    .insight-emoji { font-size: 1.6rem; }
    .insight-head { font-size: 0.98rem; }
    .insight-sub  { font-size: 0.85rem; }

    /* Section headers don't need huge top margin on phone */
    .stMarkdown h2 { font-size: 1.3rem; }
    .stMarkdown h3 { font-size: 1.1rem; }
}
</style>
""", unsafe_allow_html=True)
st.markdown(scenes.CSS, unsafe_allow_html=True)
st.markdown("""<style>
/* Floodlights theme: big condensed titles, colour-filled page buttons */
.ch-title, .top-bar-title { font-family: "Barlow Condensed","Arial Narrow",sans-serif !important; font-weight: 700 !important;
    font-size: 2.7rem !important; letter-spacing: 0 !important; color: #fff !important; background: none !important; -webkit-text-fill-color: #fff !important; }
.top-bar-sub { font-size: 1rem !important; letter-spacing: 0 !important; text-transform: none !important; color: #fff !important; font-weight: 500 !important; }
.section-label, .scan-day, .ch-group { font-family: "Barlow Condensed","Arial Narrow",sans-serif !important; font-size: 1.7rem !important; font-weight: 700 !important;
    letter-spacing: 0 !important; text-transform: none !important; color: #fff !important; }
.main .block-container, [data-testid="stMainBlockContainer"] { padding-top: 3.2rem !important; }
.st-key-home_nav [data-testid="stHorizontalBlock"] { gap: 14px; }
html body .st-key-home_nav div[class*="st-key-navtile_"] button { min-height: 124px !important; border: 0 !important; border-radius: 18px !important;
    background: var(--tile) !important; color: #fff !important; padding: 18px !important; box-shadow: none !important; align-items: flex-end !important; transition: transform .15s ease-out !important; }
html body .st-key-home_nav div[class*="st-key-navtile_"] button:hover { transform: translateY(-5px) !important; }
html body .st-key-home_nav div[class*="st-key-navtile_"] button:active { transform: scale(.98) !important; }
html body .st-key-home_nav div[class*="st-key-navtile_"] button p { font-family: "Barlow Condensed","Arial Narrow",sans-serif !important; font-size: 1.7rem !important; font-weight: 700 !important; color: inherit !important; text-transform: none !important; letter-spacing: 0 !important; }
html body .st-key-home_nav div[class*="st-key-navtile_"] button [data-testid="stIconMaterial"] { font-size: 2rem !important; color: inherit !important; }
.st-key-navtile_portfolio { --tile: #0b6b3a; } .st-key-navtile_weekend { --tile: #b80f2a; } .st-key-navtile_results { --tile: #1f6ba6; } .st-key-navtile_predict { --tile: #5a2ea6; }
.st-key-navtile_season { --tile: #8a4b08; } .st-key-navtile_teams { --tile: #0f5c50; } .st-key-navtile_modelcheck { --tile: #1746c4; } .st-key-navtile_preflight { --tile: #34405f; } .st-key-navtile_modelguide { --tile: #6b1237; }
div[class*="st-key-detail_"] label { border: 2px solid #fff; border-radius: 14px; padding: 12px 18px !important; min-height: 52px; align-items: center; }
div[class*="st-key-detail_"] label p { font-size: 1.1rem !important; font-weight: 600 !important; color: #fff !important; }
html body .st-key-home_back button { background: #ffd600 !important; color: #10121a !important; border: 0 !important; border-radius: 12px !important; box-shadow: none !important; }
html body .st-key-home_back button p { background: #ffd600; color: #10121a !important; font-weight: 600 !important; letter-spacing: 0 !important; text-transform: none !important; font-size: 1.05rem !important; }
html body [data-testid="stButtonGroup"] button { min-height: 42px !important; background: #111830 !important; border: 2px solid transparent !important; border-radius: 12px !important; margin-right: 6px !important; }
html body [data-testid="stButtonGroup"] button[aria-checked="true"], html body [data-testid="stButtonGroup"] button[kind*="Active"] { background: #111830 !important; border-color: #ffd600 !important; color: #fff !important; }
@media (max-width: 640px) { .st-key-home_nav [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 10px; }
    .st-key-home_nav [data-testid="stColumn"] { min-width: 0 !important; flex: 1 1 calc(50% - 5px) !important; width: calc(50% - 5px) !important; }
    html body .st-key-home_nav div[class*="st-key-navtile_"] button { min-height: 104px !important; padding: 12px !important; }
    html body .st-key-home_nav div[class*="st-key-navtile_"] button p { font-size: 1.35rem !important; }
    .ch-title, .top-bar-title { font-size: 2.1rem !important; } }
</style>""", unsafe_allow_html=True)


_open_at_top = st.components.v2.component("fpred_top", html="<span hidden></span>", js=scenes.TOP_JS)


def _scene(html: str) -> None:
    st.markdown(html, unsafe_allow_html=True)


def _detail(key: str, label: str) -> bool:
    """The tables and charts under a page's scene: off until asked for."""
    return st.toggle(label, key=f"detail_{key}")


# ─────────────────────────────────────────────────────────────────────────────
# Cached loaders
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def cached_data():
    df = load_data()
    df_features = add_rolling_features(df, window=5)
    return df, df_features


@st.cache_resource(show_spinner=False)
def cached_models(df_hash: str):
    df, df_features = cached_data()
    poisson_r  = compute_poisson_ratings(df)
    dc_r       = compute_dixon_coles_ratings(df)
    dc_draw_r  = compute_draw_dc_ratings(df)
    xgb_m, fc  = train_xgb(df_features)
    draw_xgb_m, draw_fc = train_draw_xgb(df_features)
    elo_dict   = get_current_elo(df)
    return poisson_r, dc_r, dc_draw_r, xgb_m, fc, draw_xgb_m, draw_fc, elo_dict


@st.cache_resource(show_spinner=False)
def cached_promoted_seeding(df_hash: str, fixture_key: str, _dc_r, _dc_draw_r):
    """Seed promoted sides into the fitted ratings.

    `predict_dixon_coles` falls back to 0.0 for an unknown team, and 0.0 is
    league average rather than "unknown" — so a promoted side is silently
    modelled as a mid-table club. On the real 2026-27 opener that inflated the
    Arsenal v Coventry draw from 13.3% to 31.7%, against a market-implied 10.9%.

    Kept out of `cached_models` on purpose: the fixture list comes from a
    separate cached function, and nesting one Streamlit cache inside another
    couples two independent TTLs and their locks.

    Betting on seeded sides stays blocked by the no-history gate. This is so
    predictions read honestly, not so they can be staked.
    """
    teams = [t for pair in fixture_key.split("|") if pair for t in pair.split("~")]
    if not teams:
        return _dc_r, _dc_draw_r
    return (seed_promoted_teams(_dc_r, teams),
            seed_promoted_teams(_dc_draw_r, teams))


class _NoFixtures(Exception):
    pass


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_fixtures_nonempty():
    fixtures = fetch_upcoming_fixtures(lookahead_days=30)
    if not fixtures:
        raise _NoFixtures  # st.cache_data never stores a raised call
    return fixtures


@st.cache_resource(show_spinner=False)
def _fixtures_empty_at() -> list:
    # app.py re-executes on every rerun, so a plain module global would reset.
    return []


def cached_fixtures():
    """Upcoming fixtures, cached for an hour, but never cache an EMPTY list.

    An empty result used to be held for the full hour, so one failed ESPN call
    (or ESPN's Sep 2026 switch to rejecting range queries) blanked the Weekend
    tab and starved every other consumer long after the fetch recovered.
    Empty results are retried at most every five minutes instead.
    """
    import time
    empty_at = _fixtures_empty_at()
    if empty_at and time.time() - empty_at[0] < 300:
        return []
    try:
        fixtures = _cached_fixtures_nonempty()
    except _NoFixtures:
        empty_at[:] = [time.time()]
        return []
    empty_at.clear()
    return fixtures


@st.cache_data(ttl=3600, show_spinner=False)
def cached_top_weekend_pick(dc_hash: str):
    """Find the highest-confidence upcoming fixture in the next 7 days.

    Uses Dixon-Coles only (cheap — no XGB) so the hero strip loads fast.
    Returns a dict: {home, away, pick, prob, date} or None.
    """
    try:
        fixtures = fetch_upcoming_fixtures(lookahead_days=7)
    except Exception:
        return None
    if not fixtures:
        return None
    dc_r = st.session_state.get("_hero_dc_r")
    if dc_r is None:
        return None
    best = None
    for fix in fixtures:
        h, a = fix.get("home"), fix.get("away")
        if not h or not a:
            continue
        if h not in dc_r["team_idx"] or a not in dc_r["team_idx"]:
            continue
        try:
            pred = predict_dixon_coles(h, a, dc_r)
        except Exception:
            continue
        probs = [("home_win", pred["home_win"], h),
                 ("draw",     pred["draw"],     "Draw"),
                 ("away_win", pred["away_win"], a)]
        market, prob, label = max(probs, key=lambda x: x[1])
        if best is None or prob > best["prob"]:
            best = {
                "home": h, "away": a,
                "pick_market": market, "pick_label": label,
                "prob": prob,
                "date": fix.get("date"),
            }
    return best


def render_hero_strip(dc_r: dict) -> None:
    """Live stat banner above the tabs: portfolio + weekend top pick."""
    # Cache dc_r in session so cached_top_weekend_pick can see it
    st.session_state["_hero_dc_r"] = dc_r

    # ── Portfolio snapshot ─────────────────────────────────────────────
    try:
        port = pf.load_portfolio()
        br  = port.get("bankroll", 0.0)
        init = port.get("initial_bankroll", 10_000.0)
        pending = [b for b in port.get("bets", []) if b.get("status") == "pending"]
        delta = br - init
        roi   = (delta / init * 100.0) if init else 0.0
    except Exception:
        br, init, pending, delta, roi = 10_000.0, 10_000.0, [], 0.0, 0.0

    delta_sign  = "+" if delta >= 0 else "−"
    delta_color = "#00e676" if delta >= 0 else "#ff6fa1"
    roi_color   = delta_color

    # ── Top weekend pick ───────────────────────────────────────────────
    try:
        top = cached_top_weekend_pick(str(dc_r.get("home_adv", ""))[:8])
    except Exception:
        top = None

    if top:
        pick_color = {"home_win": "#3d6eff", "draw": "#ffd600",
                      "away_win": "#ff4081"}.get(top["pick_market"], "#7c4dff")
        pick_html = (
            f'<div class="hero-stat">'
            f'  <div class="hero-stat-label">🔥 TOP WEEKEND PICK</div>'
            f'  <div class="hero-stat-value" style="color:{pick_color};font-size:1.05rem">'
            f'    {tb(top["home"], 20)} <span style="color:#b8c0d0">vs</span> {tb(top["away"], 20)}'
            f'  </div>'
            f'  <div class="hero-stat-sub">'
            f'    Model backs <b style="color:{pick_color}">{top["pick_label"]}</b> '
            f'    at <b style="color:#e8eaf0">{top["prob"]*100:.0f}%</b> confidence'
            f'  </div>'
            f'</div>'
        )
    else:
        pick_html = (
            '<div class="hero-stat">'
            '  <div class="hero-stat-label">🔥 TOP WEEKEND PICK</div>'
            '  <div class="hero-stat-value" style="color:#b8c0d0;font-size:0.95rem">No fixtures found</div>'
            '  <div class="hero-stat-sub">Try again closer to matchday</div>'
            '</div>'
        )

    st.markdown(f"""
    <div class="hero-strip">
        <div class="hero-stat">
            <div class="hero-stat-label">💰 BANKROLL</div>
            <div class="hero-stat-value">£{br:,.0f}</div>
            <div class="hero-stat-sub" style="color:{delta_color}">
                {md.fmt_money(delta)} &nbsp;·&nbsp; ROI {delta_sign}{abs(roi):.1f}%
            </div>
        </div>
        <div class="hero-stat">
            <div class="hero-stat-label">⏳ PENDING BETS</div>
            <div class="hero-stat-value">{len(pending)}</div>
            <div class="hero-stat-sub">
                £{sum(b.get('stake',0) for b in pending):,.0f} at stake
            </div>
        </div>
        {pick_html}
    </div>
    """, unsafe_allow_html=True)


def _prediction_insights(hs: dict, as_: dict, home_team: str, away_team: str) -> list[tuple[str, str, str]]:
    """Return up to 3 most differentiating factors driving the prediction.

    Each item: (emoji, headline HTML, sub-note).
    """
    insights = []

    # xG attack differential
    if "avg_xg" in hs and "avg_xg" in as_:
        hx, ax = hs["avg_xg"], as_["avg_xg"]
        diff = hx - ax
        leader = home_team if hx > ax else away_team
        leader_color = "#3d6eff" if hx > ax else "#ff6fa1"
        insights.append((abs(diff), "⚡",
            f'<b style="color:{leader_color}">{leader}</b> averaging '
            f'<b style="color:#e8eaf0">{max(hx,ax):.2f} xG</b> vs '
            f'<b style="color:#e8eaf0">{min(hx,ax):.2f}</b> over last 6 matches',
            f'xG advantage of {abs(diff):.2f} goals per game'))

    # xG defensive differential
    if "avg_xga" in hs and "avg_xga" in as_:
        hx, ax = hs["avg_xga"], as_["avg_xga"]
        diff = ax - hx  # lower xGA is better, so home leads if hx < ax
        leader = home_team if hx < ax else away_team
        leader_color = "#3d6eff" if hx < ax else "#ff6fa1"
        insights.append((abs(diff), "🛡️",
            f'<b style="color:{leader_color}">{leader}</b> defence conceding just '
            f'<b style="color:#e8eaf0">{min(hx,ax):.2f} xGA</b> vs '
            f'<b style="color:#e8eaf0">{max(hx,ax):.2f}</b>',
            f'{abs(diff):.2f} fewer quality chances conceded per game'))

    # Form (pts / game)
    if "avg_pts" in hs and "avg_pts" in as_:
        hp, ap = hs["avg_pts"], as_["avg_pts"]
        diff = hp - ap
        leader = home_team if hp > ap else away_team
        leader_color = "#3d6eff" if hp > ap else "#ff6fa1"
        insights.append((abs(diff) * 1.5, "📈",
            f'<b style="color:{leader_color}">{leader}</b> earning '
            f'<b style="color:#e8eaf0">{max(hp,ap):.1f} pts/game</b> vs '
            f'<b style="color:#e8eaf0">{min(hp,ap):.1f}</b> recently',
            f'Form advantage of {abs(diff):.2f} pts/game'))

    # Venue-specific: home at home vs away away
    if "home_venue_pts" in hs and "away_venue_pts" in as_:
        h_home = hs["home_venue_pts"]
        a_away = as_["away_venue_pts"]
        diff = h_home - a_away
        insights.append((abs(diff) * 1.2, "🏟️",
            f'<b style="color:#7fa3ff">{home_team}</b> averaging '
            f'<b style="color:#e8eaf0">{h_home:.1f} pts at home</b> · '
            f'<b style="color:#ff6fa1">{away_team}</b> '
            f'<b style="color:#e8eaf0">{a_away:.1f} pts away</b>',
            f'Venue-specific gap of {abs(diff):.2f} pts/game'))

    # Elo gap
    if "elo" in hs and "elo" in as_:
        he, ae = hs["elo"], as_["elo"]
        diff = he - ae
        if abs(diff) > 20:  # only show if the gap is meaningful
            leader = home_team if he > ae else away_team
            leader_color = "#3d6eff" if he > ae else "#ff6fa1"
            insights.append((abs(diff) / 30.0, "📊",
                f'<b style="color:{leader_color}">{leader}</b> carries a '
                f'<b style="color:#e8eaf0">{abs(diff):.0f}-point Elo advantage</b> '
                f'({he:.0f} vs {ae:.0f})',
                'Historical-strength edge based on results quality'))

    # Sort by differentiator magnitude, take top 3
    insights.sort(key=lambda x: x[0], reverse=True)
    return [(emoji, headline, sub) for _, emoji, headline, sub in insights[:3]]


@st.cache_data(show_spinner=False)
def cached_backtest(df_hash: int, test_weeks: int):
    df, df_features = cached_data()
    bt = backtest_cache.load_or_run(backtest_models, df, df_features, test_weeks,
                                    preview.DATA_DIR / "cache")
    summary = compute_backtest_summary(bt)
    return bt, summary


@st.cache_resource(show_spinner=False)
def cached_calibrators(df_hash: int):
    """Fit per-market isotonic calibrators from a full season of backtest.

    LIVE-BETTING USE ONLY. The window is genuinely in the past relative to any
    new live bet, so this is leak-free for live sizing — but it must NOT be
    handed to a backtest evaluating an overlapping window. Backtests use
    `cached_honest_calibrators` instead.

    Forty weeks, not ten. Ten weeks is 80 matches pre-season, and isotonic on 80
    points is a three-step staircase: on 2026-08-09 it mapped six of nine
    opening fixtures to exactly 31.2% and sent a raw 17.3% to the 0.005 floor,
    leaving one bet on the board. `MIN_CALIBRATION_SAMPLES` now refuses such a
    fit outright, so a short window here means no calibration at all.
    """
    bt, _ = cached_backtest(df_hash, test_weeks=40)
    return pf.fit_calibrators_from_backtest(bt)


@st.cache_resource(show_spinner=False)
def cached_honest_calibrators(df_hash: int, exclude_weeks: int):
    """Leak-free calibrators for backtesting: fit on data strictly BEFORE the
    eval window.

    Truncates the dataset to exclude the most recent `exclude_weeks` weeks
    (the backtest's eval window), then fits the isotonic calibrators from a
    10-week backtest on what remains — same honest pattern as
    scripts/honest_random_search.py `_build_honest_calibrator`. Returns {} if
    there isn't enough prior data to fit.
    """
    df, df_features = cached_data()
    cutoff = df["Date"].max() - pd.Timedelta(weeks=int(exclude_weeks))
    pre = df[df["Date"] <= cutoff].copy()
    pre_ft = df_features[df_features["Date"] <= cutoff].copy()
    if len(pre) < 200:
        return {}
    try:
        bt_pre = backtest_models(pre, pre_ft, test_weeks=10)
        return pf.fit_calibrators_from_backtest(bt_pre)
    except Exception:
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Prediction helper (applies draw specialist automatically)
# ─────────────────────────────────────────────────────────────────────────────

def full_predict(home, away, dc_r, dc_draw_r, xgb_m, feat_cols,
                 draw_xgb_m, draw_fc, hs, as_):
    """Run full prediction pipeline: DC + XGB + draw specialist blend."""
    dc_pred  = predict_dixon_coles(home, away, dc_r)
    xgb_p    = predict_xgb(xgb_m, feat_cols, hs, as_)
    dc_blend = blend_dc(dc_pred, xgb_p)
    draw_xgb_prob = predict_draw_xgb(draw_xgb_m, draw_fc, hs, as_)
    final = blend_draw_specialist(dc_blend, dc_draw_r, draw_xgb_prob, home, away)
    return dc_pred, dc_blend, final


def full_predict_v2(home, away, dc_kn_r, dc_draw_r, xgb_m, feat_cols,
                    draw_xgb_m, draw_fc, hs, as_):
    """Research-track prediction (Mock Portfolio Two): swaps in Dixon-Coles
    with Karlis-Ntzoufras diagonal inflation. XGB blend + draw specialist
    weighting are otherwise unchanged so the only difference vs `full_predict`
    is the underlying DC variant.
    """
    kn_pred  = predict_dixon_coles_kn(home, away, dc_kn_r)
    xgb_p    = predict_xgb(xgb_m, feat_cols, hs, as_)
    kn_blend = blend_dc(kn_pred, xgb_p)
    draw_xgb_prob = predict_draw_xgb(draw_xgb_m, draw_fc, hs, as_)
    final = blend_draw_specialist(kn_blend, dc_draw_r, draw_xgb_prob, home, away)
    return kn_pred, kn_blend, final


@st.cache_resource(show_spinner=False)
def _cached_mock_two_dc(df_hash: str, variant: str, decay_weeks: float):
    """Fit and cache Mock Two's Dixon-Coles layer for one variant."""
    df, _ = cached_data()
    # Looked up at call time, not imported at the top: an app process started
    # before 22 Nov 2026 holds an older `models` in memory until it restarts,
    # and should keep running on K-N rather than fail to load this page.
    import models as _models
    fit = getattr(_models, "compute_mock_two_dc_ratings", None)
    if fit is None:
        return compute_dixon_coles_kn_ratings(df)
    return fit(df, {"v2_dc_variant": variant, "v2_dc_decay_weeks": decay_weeks})


def cached_dc_kn(df_hash: str):
    """Mock Two's Dixon-Coles layer, as its settings ask for it.

    K-N diagonal inflation by default; the scaled-xG trial when
    `v2_dc_variant` says so. The variant is part of the cache key, so changing
    the setting refits on the next rerun. Separate from the main DC fit.
    """
    s = pf.load_portfolio_two().get("settings", {})
    return _cached_mock_two_dc(df_hash, s.get("v2_dc_variant", "kn"),
                               float(s.get("v2_dc_decay_weeks", 26.0)))


@st.cache_resource(show_spinner=False)
def cached_bin_variances(df_hash: int, test_weeks: int = 10):
    """Per-bin Var(p̂) for each market, computed from the most recent backtest.
    Used by Mock Two's uncertainty-shrunk Kelly to size stakes by calibration
    confidence in each probability bucket.

    LIVE-BETTING USE ONLY — same leak rule as `cached_calibrators`. Backtests
    must use `cached_honest_bin_variances` so the variance estimates never see
    the eval window's outcomes.
    """
    bt, _ = cached_backtest(df_hash, test_weeks)
    return {
        "H":       pf.compute_per_bin_variance(bt, "H", n_bins=8),
        "D":       pf.compute_per_bin_variance(bt, "D", n_bins=8),
        "A":       pf.compute_per_bin_variance(bt, "A", n_bins=8),
    }


@st.cache_resource(show_spinner=False)
def cached_honest_bin_variances(df_hash: int, exclude_weeks: int):
    """Leak-free per-bin Var(p̂) for backtesting: computed from a backtest on
    data strictly BEFORE the eval window (mirrors `cached_honest_calibrators`).
    Returns {} when there isn't enough prior data — the v2 simulator then
    falls back to its fixed moderate-variance default rather than leaking
    (passing None would trigger its in-sample fit on the eval window).
    """
    df, df_features = cached_data()
    cutoff = df["Date"].max() - pd.Timedelta(weeks=int(exclude_weeks))
    pre = df[df["Date"] <= cutoff].copy()
    pre_ft = df_features[df_features["Date"] <= cutoff].copy()
    if len(pre) < 200:
        return {}
    try:
        bt_pre = backtest_models(pre, pre_ft, test_weeks=10)
        return {
            "H": pf.compute_per_bin_variance(bt_pre, "H", n_bins=8),
            "D": pf.compute_per_bin_variance(bt_pre, "D", n_bins=8),
            "A": pf.compute_per_bin_variance(bt_pre, "A", n_bins=8),
        }
    except Exception:
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Plotly theme
# ─────────────────────────────────────────────────────────────────────────────
DARK = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#c9d0dc", size=11),
    margin=dict(l=10, r=10, t=40, b=10),
)


# ─────────────────────────────────────────────────────────────────────────────
# Chart helpers
# ─────────────────────────────────────────────────────────────────────────────
def heatmap_fig(matrix, home_team, away_team, most_likely):
    n = 7
    z = matrix[:n, :n] * 100
    text = [[f"{z[i, j]:.1f}%" for j in range(n)] for i in range(n)]
    colorscale = [[0.0, "#0a0e1a"], [0.15, "#1a1040"], [0.4, "#3d1f8a"], [0.7, "#6a35d9"], [1.0, "#b388ff"]]
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(i) for i in range(n)], y=[str(i) for i in range(n)],
        colorscale=colorscale, text=text, texttemplate="%{text}",
        textfont=dict(size=10, color="#e8eaf0"), showscale=False,
        hovertemplate="Score %{y}–%{x}: %{text}<extra></extra>",
    ))
    ml_r, ml_c = most_likely
    if ml_r < n and ml_c < n:
        fig.add_shape(type="rect", x0=ml_c-0.5, x1=ml_c+0.5, y0=ml_r-0.5, y1=ml_r+0.5,
                      line=dict(color="#ffd600", width=2.5))
    fig.update_layout(**DARK, height=380,
        title=dict(text="Score Probability Matrix", font=dict(size=13, color="#c9d0dc"), x=0.5),
        xaxis=dict(title=f"{away_team} goals", gridcolor="rgba(255,255,255,0.04)", title_font=dict(size=11)),
        yaxis=dict(title=f"{home_team} goals", gridcolor="rgba(255,255,255,0.04)", title_font=dict(size=11)))
    return fig


def goal_dist_fig(home_pmf, away_pmf, home_team, away_team, lam_h, lam_a, home_ci, away_ci):
    goals = list(range(8))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=goals, y=[float(home_pmf[i])*100 for i in goals], name=home_team,
        marker=dict(color="rgba(61,110,255,0.75)", line=dict(color="#3d6eff", width=1)),
        hovertemplate="P(%{x} goals) = %{y:.1f}%<extra>" + home_team + "</extra>"))
    fig.add_trace(go.Bar(x=goals, y=[float(away_pmf[i])*100 for i in goals], name=away_team,
        marker=dict(color="rgba(255,64,129,0.75)", line=dict(color="#ff4081", width=1)),
        hovertemplate="P(%{x} goals) = %{y:.1f}%<extra>" + away_team + "</extra>"))
    for lam, color, name in [(lam_h, "#7c9dff", home_team), (lam_a, "#ff80ab", away_team)]:
        fig.add_vline(x=lam, line=dict(color=color, width=1.5, dash="dot"),
            annotation_text=f"xG {name[:3]}: {lam:.2f}", annotation_position="top",
            annotation_font=dict(size=9, color=color))
    fig.update_layout(**DARK, height=380, barmode="group", bargap=0.15, bargroupgap=0.05,
        title=dict(text="Goal Probability Distribution", font=dict(size=13, color="#c9d0dc"), x=0.5),
        xaxis=dict(title="Goals Scored", tickvals=goals, gridcolor="rgba(255,255,255,0.04)"),
        yaxis=dict(title="Probability (%)", gridcolor="rgba(255,255,255,0.04)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return fig


def h2h_fig(h2h_df, home_team, away_team):
    hw = int(((h2h_df["HomeTeam"] == home_team) & (h2h_df["FTR"] == "H")).sum() +
             ((h2h_df["AwayTeam"] == home_team) & (h2h_df["FTR"] == "A")).sum())
    d  = int((h2h_df["FTR"] == "D").sum())
    aw = int(((h2h_df["HomeTeam"] == away_team) & (h2h_df["FTR"] == "H")).sum() +
             ((h2h_df["AwayTeam"] == away_team) & (h2h_df["FTR"] == "A")).sum())
    fig = go.Figure()
    for cat, val, color, border in zip(
        [home_team[:15], "Draw", away_team[:15]],
        [hw, d, aw],
        ["rgba(61,110,255,0.7)", "rgba(255,214,0,0.7)", "rgba(255,64,129,0.7)"],
        ["#3d6eff", "#ffd600", "#ff4081"],
    ):
        fig.add_trace(go.Bar(x=[cat], y=[val], marker=dict(color=color, line=dict(color=border, width=1.5)),
            text=[str(val)], textposition="outside", textfont=dict(size=13, color="#e8eaf0"),
            showlegend=False, hovertemplate=f"{cat}: {val}<extra></extra>"))
    fig.update_layout(**DARK, height=280, barmode="group",
        title=dict(text=f"Head-to-Head (Last {len(h2h_df)} meetings)", font=dict(size=13, color="#c9d0dc"), x=0.5),
        xaxis=dict(gridcolor="rgba(0,0,0,0)"), yaxis=dict(gridcolor="rgba(255,255,255,0.04)", dtick=1))
    return fig


def win_prob_bar_html(final, home_team, away_team) -> str:
    """HTML stacked probability bar — badges + bold % text in vibrant gradient segments.

    Replaces the Plotly version: bigger, bolder, badge-led, smoother animation.
    """
    h = round(final["home_win"] * 100, 1)
    d = round(final["draw"]     * 100, 1)
    a = round(final["away_win"] * 100, 1)
    h_url = _BADGE_URL.get(home_team, "")
    a_url = _BADGE_URL.get(away_team, "")

    # Bigger badges (64px) need a bit more segment width to fit cleanly
    h_badge = (f'<img class="team-badge" src="{h_url}" alt="{home_team}" />' if (h_url and h >= 12) else "")
    a_badge = (f'<img class="team-badge" src="{a_url}" alt="{away_team}" />' if (a_url and a >= 12) else "")

    return (
        f'<div class="prob-stack-bar">'
        f'  <div class="prob-stack-seg seg-home" style="flex:{h}">'
        f'    {h_badge}<span class="seg-pct">{h}%</span>'
        f'  </div>'
        f'  <div class="prob-stack-seg seg-draw" style="flex:{d}">'
        f'    <span class="seg-pct seg-pct-dark seg-draw-word">DRAW</span>'
        f'    <span class="seg-pct seg-pct-dark">{d}%</span>'
        f'  </div>'
        f'  <div class="prob-stack-seg seg-away" style="flex:{a}">'
        f'    <span class="seg-pct">{a}%</span>{a_badge}'
        f'  </div>'
        f'</div>'
    )


# ─────────────────────────────────────────────────────────────────────────────
# HTML helpers
# ─────────────────────────────────────────────────────────────────────────────
def form_badges_html(form_data):
    items = ""
    for m in form_data:
        items += f"""
        <div class="form-item">
            <div class="form-badge form-{m['result']}">{m['result']}</div>
            <div class="form-score">{m['gf']}–{m['ga']}</div>
            <div class="form-opp" title="{m['opponent']}">{badge(m['opponent'], 22) or m['opponent'][:6]}</div>
        </div>"""
    return f'<div class="form-row">{items}</div>'


def top5_table_html(top5, home_team, away_team):
    rows = ""
    for hg, ag, pct in top5:
        if hg > ag:
            badge = '<span class="badge-H">Home Win</span>'
        elif hg == ag:
            badge = '<span class="badge-D">Draw</span>'
        else:
            badge = '<span class="badge-A">Away Win</span>'
        rows += f"<tr><td><b>{hg} – {ag}</b></td><td>{pct}%</td><td>{badge}</td></tr>"
    return f"""<table class="score-table">
        <thead><tr><th>Score</th><th>Probability</th><th>Result</th></tr></thead>
        <tbody>{rows}</tbody></table>"""


def _compute_edge_badge(result: dict, odds: dict | None) -> str:
    """Return an HTML edge badge showing best model-vs-market value, or ''."""
    if not odds:
        return ""
    try:
        oh = float(odds.get("H", 0.0))
        od = float(odds.get("D", 0.0))
        oa = float(odds.get("A", 0.0))
    except (TypeError, ValueError):
        return ""
    if min(oh, od, oa) <= 1.0:
        return ""

    # De-vig implied probabilities
    imp_h, imp_d, imp_a = 1.0 / oh, 1.0 / od, 1.0 / oa
    margin = imp_h + imp_d + imp_a
    if margin <= 0:
        return ""
    mkt_h, mkt_d, mkt_a = imp_h / margin, imp_d / margin, imp_a / margin

    # Edge per market
    candidates = [
        ("Home Win", result["home_win"] - mkt_h, result["home_win"], mkt_h, "#3d6eff"),
        ("Draw",     result["draw"]     - mkt_d, result["draw"],     mkt_d, "#ffd600"),
        ("Away Win", result["away_win"] - mkt_a, result["away_win"], mkt_a, "#ff4081"),
    ]
    label, edge, model_p, mkt_p, color = max(candidates, key=lambda x: x[1])

    if edge <= 0.01:   # under 1% not worth highlighting
        return ""

    cls = "edge-badge" if edge > 0 else "edge-badge edge-neg"
    sign = "+" if edge > 0 else ""
    return (
        f'<span class="{cls}" title="Model {model_p*100:.0f}% · Market {mkt_p*100:.0f}%">'
        f'💎 {label} &nbsp;{sign}{edge*100:.1f}% edge'
        f'</span>'
    )


def fixture_card_html(home_team, away_team, result, lam_h, lam_a, odds: dict | None = None):
    """Render a fixture card — informational view (no betting edge).

    The Weekend tab is for "what does the model think will happen this week",
    distinct from the Mock Portfolio's betting flow. So we skip the edge badge
    (that lives in the portfolio scanner) and keep this card clean and visual.
    `odds` parameter retained for backwards compatibility but ignored here.
    """
    h_pct = round(result["home_win"] * 100, 1)
    d_pct = round(result["draw"]     * 100, 1)
    a_pct = round(result["away_win"] * 100, 1)
    return f"""
    <div class="fixture-card">
        <div class="fixture-teams">
            <div class="fixture-team-name fixture-team-home">{tb(home_team, 44)}</div>
            <div class="fixture-prob-bar">
                <div class="bar-home" style="width:{h_pct}%">{h_pct}%</div>
                <div class="bar-draw" style="width:{d_pct}%">{d_pct}%</div>
                <div class="bar-away" style="width:{a_pct}%">{a_pct}%</div>
            </div>
            <div class="fixture-team-name fixture-team-away">{tb(away_team, 44)}</div>
        </div>
        <div class="fixture-footer">
            <span class="fixture-xg-chip"
                  title="Model goals: the Dixon-Coles forecast of each side's goals from attack and defence ratings. {home_team}: {lam_h:.2f} · {away_team}: {lam_a:.2f}">
                <span class="xg-label">Model goals</span>
                <span class="xg-home">{lam_h:.1f}</span>
                <span class="xg-dash">–</span>
                <span class="xg-away">{lam_a:.1f}</span>
            </span>
        </div>
    </div>"""


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1 — Match Predictor
# ─────────────────────────────────────────────────────────────────────────────
def _big_badge_card(team: str, label: str, accent: str) -> str:
    """Big-badge card for the team picker. 200px badge + team name + corner label."""
    url = _BADGE_URL.get(team, "")
    badge_html = (f'<img class="team-badge bbc-img" width="200" src="{url}" alt="{team}" '
                  f'style="width:200px;height:200px;object-fit:contain;'
                  f'filter:drop-shadow(0 8px 24px rgba(0,0,0,0.5));'
                  f'transition:transform 0.25s ease">'
                  if url else
                  '<div style="width:200px;height:200px;display:flex;align-items:center;'
                  'justify-content:center;color:#b8c0d0;font-size:0.9rem">no badge</div>')
    return (
        f'<div class="bbc" style="position:relative;text-align:center;padding:1.2rem 0.5rem 0.8rem;'
        f'background:linear-gradient(180deg,rgba({accent},0.06),transparent);'
        f'border-radius:14px;'
        f'border:1px solid rgba({accent},0.18)">'
        f'<div style="position:absolute;top:0.6rem;left:0.9rem;'
        f'font-size:0.8rem;letter-spacing:2.5px;color:rgb({accent});'
        f'font-weight:700;text-transform:uppercase">{label}</div>'
        f'{badge_html}'
        f'<div style="font-size:1.2rem;font-weight:700;color:#e8eaf0;'
        f'margin-top:0.6rem;letter-spacing:-0.2px">{team}</div>'
        f'</div>'
    )


def tab_predict(df, df_features, poisson_r, dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m, draw_fc, teams, elo_dict):
    _home_pick = "Arsenal" if "Arsenal" in teams else teams[0]
    _away_pick = "Chelsea" if "Chelsea" in teams else (teams[1] if len(teams) > 1 else teams[0])
    for _k, _d in (("pred_home", _home_pick), ("pred_away", _away_pick)):
        if st.session_state.get(_k) not in teams:
            st.session_state[_k] = _d

    # ── Dropdowns underneath — secondary "change team" controls ─────────
    sl_l, _, sl_r = st.container(key="predpick").columns([5, 1, 5])
    with sl_l:
        home_team = st.selectbox("Change home team", teams,
            key="pred_home", label_visibility="collapsed")
    with sl_r:
        away_team = st.selectbox("Change away team", teams,
            key="pred_away", label_visibility="collapsed")

    st.markdown("<br>", unsafe_allow_html=True)
    if home_team == away_team:
        st.warning("Please select two different teams.")
        return

    # Predicts as soon as both teams are picked (about 3s); the extra
    # "Predict Match" press added nothing.
    with st.spinner(f"Analysing {home_team} vs {away_team}..."):
        # Models
        p_pred   = predict_poisson(home_team, away_team, poisson_r)
        hs       = get_current_stats(df, home_team, elo_dict=elo_dict)
        as_      = get_current_stats(df, away_team, elo_dict=elo_dict)
        xgb_p    = predict_xgb(xgb_m, feat_cols, hs, as_)
        p_blend  = blend(p_pred, xgb_p)
        dc_pred, dc_blend, final = full_predict(
            home_team, away_team, dc_r, dc_draw_r, xgb_m, feat_cols,
            draw_xgb_m, draw_fc, hs, as_,
        )

        home_form = get_team_form(df, home_team, n=5)
        away_form = get_team_form(df, away_team, n=5)
        h2h_df    = get_head_to_head(df, home_team, away_team, n=10)

    # Use DC+XGB+Draw Specialist as the primary for the detailed breakdown below
    # (final already set by full_predict above)
    dc_lam_h = dc_pred["lambda_home"]
    dc_lam_a = dc_pred["lambda_away"]

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    _scene(scenes.poster(home_team, away_team, final, _BADGE_URL, floodlights.load_faces()))
    if not _detail("predict", "Show why, with form, scorelines and past meetings"):
        return

    # ── Stacked probability bar — primary outcome view (full ensemble) ───
    st.markdown('<p class="section-label" style="text-align:center">F Pred model · Dixon-Coles + XGBoost + draw specialist</p>',
                unsafe_allow_html=True)
    st.markdown(win_prob_bar_html(final, home_team, away_team),
                unsafe_allow_html=True)

    with st.expander("Compare the component models", expanded=False):
        # ── Model comparison ──────────────────────────────────────────────────

        # Pull accuracy scores from the cached 10-week walk-forward backtest
        try:
            _, _bt_summary = cached_backtest(len(df), test_weeks=10)
        except Exception:
            _bt_summary = {}
        _acc_pois = _bt_summary.get("pois_accuracy")
        _acc_dcb  = _bt_summary.get("dcb_accuracy")
        _acc_full = _bt_summary.get("dc_accuracy")

        def _acc_badge(acc: float | None) -> str:
            if acc is None:
                return ('<span class="model-acc-badge model-acc-na">'
                        'accuracy n/a</span>')
            col = "#00e676" if acc >= 55 else ("#ffd600" if acc >= 50 else "#ff6fa1")
            return (f'<span class="model-acc-badge" style="color:{col};'
                    f'border-color:{col}55;background:rgba({_hex_to_rgb(col)},0.10)">'
                    f'<span class="model-acc-num">{acc:.1f}%</span>'
                    f'<span class="model-acc-lbl">10-wk accuracy</span></span>')

        cA, cB, cC = st.columns(3)
        for col, title, result, tag_color, acc in [
            (cA, "Poisson + XGB",                p_blend,  "#7c4dff", _acc_pois),
            (cB, "DC + XGB",                     dc_blend, "#00e5ff", _acc_dcb),
            (cC, "DC + XGB + Draw Specialist",   final,    "#00e676", _acc_full),
        ]:
            with col:
                h_p = round(result["home_win"] * 100, 1)
                d_p = round(result["draw"]     * 100, 1)
                a_p = round(result["away_win"] * 100, 1)
                st.markdown(f"""
                <div class="model-card">
                    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.6rem;margin-bottom:0.6rem">
                        <div class="model-title" style="color:{tag_color};margin:0">{title}</div>
                        {_acc_badge(acc)}
                    </div>
                    <div class="fixture-prob-bar" style="height:34px;margin-bottom:0.6rem">
                        <div class="bar-home bar-sm" style="width:{h_p}%">{h_p}%</div>
                        <div class="bar-draw bar-sm" style="width:{d_p}%">{d_p}%</div>
                        <div class="bar-away bar-sm" style="width:{a_p}%">{a_p}%</div>
                    </div>
                </div>""", unsafe_allow_html=True)


    # ── Why this prediction — key drivers from rolling stats ──────────────
    insights = _prediction_insights(hs, as_, home_team, away_team)
    if insights:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<p class="section-label" style="text-align:center;font-size:1rem">Why this prediction</p>',
                    unsafe_allow_html=True)
        st.markdown(
            '<p style="font-size:0.95rem;color:#c9d0dc;text-align:center;margin-bottom:1.2rem">'
            'Top factors driving the model — ranked by how much they favour one side.</p>',
            unsafe_allow_html=True,
        )
        for emoji, headline, sub in insights:
            st.markdown(f"""
            <div class="insight-card">
                <div class="insight-emoji">{emoji}</div>
                <div class="insight-body">
                    <div class="insight-head">{headline}</div>
                    <div class="insight-sub">{sub}</div>
                </div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Scoreline hero (Dixon-Coles) ──────────────────────────────────────
    ml_h, ml_a = dc_pred["most_likely"]
    ml_prob    = round(dc_pred["score_matrix"][ml_h, ml_a] * 100, 1)
    h_lo, h_hi = dc_pred["home_ci"]
    a_lo, a_hi = dc_pred["away_ci"]

    _, score_col, _ = st.columns([1, 2, 1])
    with score_col:
        st.markdown(f"""<div class="score-hero">
            <div class="score-hero-label">Most Likely Scoreline · Dixon-Coles</div>
            <div class="score-digits">{ml_h}<span class="score-dash"> — </span>{ml_a}</div>
            <div class="score-prob">{ml_prob}% probability</div>
            <div class="score-ci">
                <div class="ci-item">{home_team[:14]}<br>
                    xG <span class="ci-range">{dc_lam_h:.2f}</span> &nbsp;·&nbsp;
                    80% CI <span class="ci-range">{h_lo}–{h_hi}</span> goals</div>
                <div class="ci-item">{away_team[:14]}<br>
                    xG <span class="ci-range">{dc_lam_a:.2f}</span> &nbsp;·&nbsp;
                    80% CI <span class="ci-range">{a_lo}–{a_hi}</span> goals</div>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Additional markets ────────────────────────────────────────────────
    st.markdown('<p class="section-label" style="text-align:center">Additional Markets · Dixon-Coles</p>',
                unsafe_allow_html=True)

    markets = [
        ("Over 1.5 Goals",   dc_pred["over_15"],   "#eef1f5"),
        ("Over 2.5 Goals",   dc_pred["over_25"],   "#eef1f5"),
        ("Over 3.5 Goals",   dc_pred["over_35"],   "#eef1f5"),
        ("Both Teams Score", dc_pred["btts"],       "#eef1f5"),
        (f"{home_team} Clean Sheet", dc_pred["home_cs"], "#7ea2ff"),
        (f"{away_team} Clean Sheet", dc_pred["away_cs"], "#ff6fa1"),
    ]
    mkt_cols = st.columns(len(markets))
    for col, (label, prob, color) in zip(mkt_cols, markets):
        pct = round(prob * 100, 1)
        with col:
            st.markdown(f"""<div class="mkt-tile" style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);
                border-radius:14px;padding:0.9rem 0.5rem;text-align:center;">
                <div style="font-size:1.5rem;font-weight:900;color:{color}">{pct}%</div>
                <div style="font-size:0.88rem;color:#b8c0d0;text-transform:uppercase;letter-spacing:2px;
                margin-top:0.3rem;font-weight:700">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Heatmap + goal distribution ──────────────────────────────────────
    st.markdown('<p class="section-label">Detailed Probability Analysis · Dixon-Coles</p>',
                unsafe_allow_html=True)
    map_col, dist_col = st.columns(2)
    with map_col:
        st.plotly_chart(heatmap_fig(dc_pred["score_matrix"], home_team, away_team, dc_pred["most_likely"]),
                        use_container_width=True, config={"displayModeBar": False})
    with dist_col:
        st.plotly_chart(goal_dist_fig(dc_pred["home_pmf"], dc_pred["away_pmf"],
            home_team, away_team, dc_lam_h, dc_lam_a, dc_pred["home_ci"], dc_pred["away_ci"]),
                        use_container_width=True, config={"displayModeBar": False})

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Top 5 scorelines ─────────────────────────────────────────────────
    st.markdown('<p class="section-label">Top 5 Most Likely Scorelines · Dixon-Coles</p>',
                unsafe_allow_html=True)
    _, t5_col, _ = st.columns([1, 2, 1])
    with t5_col:
        st.markdown(top5_table_html(dc_pred["top5"], home_team, away_team), unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Recent form ───────────────────────────────────────────────────────
    st.markdown('<p class="section-label">Recent Form (Last 5 Matches)</p>', unsafe_allow_html=True)
    fl, fr = st.columns(2)
    for col, team, form, stats in [(fl, home_team, home_form, hs), (fr, away_team, away_form, as_)]:
        with col:
            st.markdown(f"""<div class="form-card">
                <div class="form-team-name">{tb(team, 24)}</div>
                <div class="form-stats">
                    <span>Avg Scored: {stats['avg_gf']:.1f}</span>
                    <span>Avg Conceded: {stats['avg_ga']:.1f}</span>
                    <span>Pts/Game: {stats['avg_pts']:.1f}</span>
                </div>
                {form_badges_html(form)}
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Head-to-head ──────────────────────────────────────────────────────
    st.markdown('<p class="section-label">Head-to-Head Record</p>', unsafe_allow_html=True)
    if len(h2h_df) == 0:
        st.info("No head-to-head data found for this fixture.")
    else:
        st.plotly_chart(h2h_fig(h2h_df, home_team, away_team),
                        use_container_width=True, config={"displayModeBar": False})
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<p class="section-label">Recent Meetings</p>', unsafe_allow_html=True)
        rows_html = ""
        for _, row in h2h_df.tail(5).iloc[::-1].iterrows():
            hg, ag = int(row["FTHG"]), int(row["FTAG"])
            winner = row["HomeTeam"] if row["FTR"] == "H" else (row["AwayTeam"] if row["FTR"] == "A" else "Draw")
            bc = "badge-H" if row["FTR"] == "H" else ("badge-A" if row["FTR"] == "A" else "badge-D")
            label = winner if row["FTR"] != "D" else "Draw"
            rows_html += f"""<tr>
                <td style="color:#b8c0d0">{row['Date'].strftime('%d %b %Y')}</td>
                <td style="font-weight:700">{tb(row['HomeTeam'], 18)}</td>
                <td style="font-size:1.1rem;font-weight:900;color:#e8eaf0;text-align:center">{hg} – {ag}</td>
                <td style="font-weight:700">{tb(row['AwayTeam'], 18)}</td>
                <td><span class="{bc}">{label}</span></td>
            </tr>"""
        st.markdown(f"""<table class="score-table" style="text-align:left">
            <thead><tr><th>Date</th><th>Home</th>
            <th style="text-align:center">Score</th><th>Away</th><th>Result</th></tr></thead>
            <tbody>{rows_html}</tbody></table>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2 — This Weekend
# ─────────────────────────────────────────────────────────────────────────────
def tab_weekend(df, dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m, draw_fc, teams, elo_dict):
    """Next matchday: every fixture as the shared card, model against market.

    Rebuilt 25 Sep 2026 on matchday_state, so each card carries the same
    verdicts the portfolios and Pre-Flight show, plus the market's
    margin-free prices.
    """
    state = matchday_state(df, dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m,
                           draw_fc, teams, elo_dict)
    nm = state["next"]
    if not nm or not state["preds"]:
        if _render_offseason_card(df, "Fixtures will appear here once the new "
                                  "season's schedule is released.", "weekend"):
            return
        st.info("No fixtures in the next 30 days.")
        return

    ms = floodlights.matches(state, [("Our bet", pf.load_portfolio())], _BADGE_URL, {})
    _scene(scenes.match_wall(ms, _BADGE_URL, "How many draws in 100 games?"))
    if not _detail("weekend", "Show every match in detail"):
        return

    v_main = state["verdicts"]["main"]
    n_bet = sum(1 for v in v_main.values() if v["status"] in ("bet", "placed"))
    span = nm["start"].strftime("%a %-d %b")
    if nm["end"] != nm["start"]:
        span += " to " + nm["end"].strftime("%a %-d %b")
    days = nm["days_away"]
    opens = nm["start"] - timedelta(days=md.BETTING_WINDOW_DAYS)
    window = ("inside the 14-day betting window" if days <= md.BETTING_WINDOW_DAYS
              else f"betting opens {opens.strftime('%a %-d %b')}")
    st.markdown(
        f'<div class="md-summary"><div><div class="md-sum-lbl">Next matchday</div>'
        f'<div class="md-sum-val">{span}</div></div>'
        f'<div><div class="md-sum-lbl">Kick-off</div><div class="md-sum-val">'
        f'{"today" if days == 0 else ("tomorrow" if days == 1 else f"in {days} days")}</div></div>'
        f'<div><div class="md-sum-lbl">Fixtures</div><div class="md-sum-val">{nm["n"]}</div></div>'
        f'<div><div class="md-sum-lbl">Main bets on it</div><div class="md-sum-val">{n_bet}</div></div>'
        f'<div class="md-sum-note">Window: {window}. Top bar is the model, the thinner bar '
        f'under it is the market with the bookmaker margin removed.</div></div>',
        unsafe_allow_html=True)

    current = None
    for q in state["preds"]:
        d = q["fix_date"]
        if d != current:
            current = d
            st.markdown(f'<p class="scan-day">{d.strftime("%A %-d %B")}</p>',
                        unsafe_allow_html=True)
        _fixture_card(q, state, key="wk")


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3 — Backtesting
# ─────────────────────────────────────────────────────────────────────────────
def _mc_layout(fig, height=360, ytitle="", xtitle="", pct_y=True):
    """Chart styling for Model Check: legible axes, faint grid, no chrome."""
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        font=dict(family="Inter", color="#c9d0dc", size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color="#eef1f5")),
        hoverlabel=dict(bgcolor="#141a2e", font_color="#eef1f5"))
    fig.update_xaxes(title=xtitle, gridcolor="rgba(255,255,255,0.06)", zeroline=False,
                     tickfont=dict(color="#c9d0dc"))
    fig.update_yaxes(title=ytitle, gridcolor="rgba(255,255,255,0.06)", zeroline=False,
                     tickformat=".0%" if pct_y else None, tickfont=dict(color="#c9d0dc"))
    return fig


@st.cache_data(show_spinner=False)
def _mc_pack(mtime: float):
    import model_check as mc
    return mc.load()


def tab_model_check_calibration(df) -> None:
    """Is the live draw model honest, and where does its edge sit?

    Rebuilt 25 Sep 2026. Pools the out-of-sample predictions from the
    weekly walk-forward (every match since 2023-24, the full live ensemble,
    refitted before each gameweek as live does) instead of refitting two
    intermediate models on the last 50 matches.
    """
    import model_check as mc
    if not mc.source_path().exists():
        st.info("No validation pack yet. Build it with `python3 scripts/validate_exposure_cap.py` "
                "and this page fills in.")
        tab_backtest(len(df))
        return
    mtime = mc.source_path().stat().st_mtime
    f = _mc_pack(mtime)
    built = datetime.fromtimestamp(mtime).strftime("%-d %b %Y")
    seasons = sorted(f["Season"].unique())
    rel = mc.reliability(f)
    edge = mc.edge_by_bucket(f)
    seas = mc.season_table(f)
    full = seas[seas["n"] >= 300]
    beat = int((full["brier_model"] < full["brier_market"]).sum())
    _scene(scenes.honesty(*mc.bet_zone(f)))
    if not _detail("modelcheck", "Show the charts"):
        return

    st.markdown(
        f'<div class="md-summary"><div><div class="md-sum-lbl">Out-of-sample matches</div>'
        f'<div class="md-sum-val">{len(f):,}</div></div>'
        f'<div><div class="md-sum-lbl">Seasons</div><div class="md-sum-val">{seasons[0]} to {seasons[-1]}</div></div>'
        f'<div><div class="md-sum-lbl">Draws: model v actual</div><div class="md-sum-val">'
        f'{f["p_d"].mean():.1%} v {f["drew"].mean():.1%}</div></div>'
        f'<div><div class="md-sum-lbl">Seasons sharper than the closing market</div><div class="md-sum-val">{beat} of {len(full)}</div></div>'
        f'<div class="md-sum-note">Every probability here is the full live model before calibration '
        f'(the raw number the 30% floor gates), refitted before every gameweek as the live app does. '
        f'Built {built} from matches to {f["Date"].max():%-d %b %Y}; scripts/build_model_check.py adds recent ones.</div></div>',
        unsafe_allow_html=True)

    _section_header("When the model says X% draw, how often is it a draw?",
                    "Each dot is one band of raw draw probability. The bar is the 90% range the "
                    "true rate could sit in, given how many matches fell in that band. On the "
                    "dashed line the model is exactly right.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0.15, 0.42], y=[0.15, 0.42], mode="lines", name="Perfectly calibrated",
                             line=dict(color="#c9d0dc", dash="dash", width=1)))
    fig.add_trace(go.Scatter(
        x=rel["predicted"], y=rel["actual"], mode="markers+text", name="Model (raw)",
        text=[f"n={n}" for n in rel["n"]], textposition="middle right",
        textfont=dict(color="#c9d0dc", size=12),
        error_y=dict(type="data", symmetric=False, array=rel["hi"] - rel["actual"],
                     arrayminus=rel["actual"] - rel["lo"], color="#ffd600", thickness=2, width=6),
        marker=dict(size=13, color="#ffd600", line=dict(color="#0a0e1a", width=2)),
        hovertemplate="Model %{x:.1%} · actual %{y:.1%}<extra></extra>"))
    fig.add_trace(go.Scatter(x=rel["predicted"], y=rel["market"], mode="markers", name="Market close, same matches",
                             marker=dict(size=9, color="#7ea2ff", symbol="diamond"),
                             hovertemplate="Market %{y:.1%}<extra></extra>"))
    _mc_layout(fig, 380, "Actual draw rate", "Model's raw draw probability")
    fig.update_xaxes(tickformat=".0%", range=[0.15, 0.42])
    fig.update_yaxes(range=[0.1, 0.42])
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    worst = rel.loc[(rel["predicted"] - rel["actual"]).idxmax()]
    st.markdown(
        f'<div class="scan-explainer">Read it this way: in the <b>{worst["bin"]}</b> band the model '
        f'averaged <b>{worst["predicted"]:.0%}</b> and <b>{worst["actual"]:.0%}</b> of those matches were '
        f'draws (90% range {worst["lo"]:.0%} to {worst["hi"]:.0%}). Where the dot sits below the line the '
        f'raw model is too keen on the draw; the betting gates exist to absorb that.</div>',
        unsafe_allow_html=True)

    _section_header("Where the edge sits",
                    "£1 on every draw in each band, settled at the closing price (Pinnacle, or Betfair for "
                    "2026-27). The close is harder than the price actually taken, so read the pattern, "
                    "not the size.")
    e = edge.copy()
    fig2 = go.Figure(go.Bar(
        x=e["bin"], y=e["roi"],
        marker_color=["#00e676" if v >= 0 else "#ff6fa1" for v in e["roi"]],
        text=[f"{v:+.1%}<br>n={n}" for v, n in zip(e["roi"], e["n"])], textposition="outside",
        textfont=dict(color="#eef1f5", size=12),
        hovertemplate="%{x}: %{y:+.1%} per £1<extra></extra>"))
    _mc_layout(fig2, 320, "Return per £1 at the close", "Model's raw draw probability")
    lo, hi = float(e["roi"].min()), float(e["roi"].max())
    fig2.update_yaxes(range=[min(lo, 0) - 0.06, max(hi, 0) + 0.08])
    fig2.add_vrect(x0=2.5, x1=4.5, fillcolor="rgba(255,214,0,0.06)", line_width=0,
                   annotation_text="Raw floor 30%: only these bands can be bet",
                   annotation_position="bottom left", annotation_font_color="#ffd600")
    st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    def _sharper(r) -> str:
        if pd.isna(r.brier_market):
            return ""
        if r.brier_model < r.brier_market:
            return '<b style="color:#00e676">model</b>'
        return '<b style="color:#7ea2ff">market</b>'

    _section_header("Season by season",
                    "Draw Brier score: lower is better. The market column is the Pinnacle close, "
                    "or Betfair's for 2026-27.")
    rows = "".join(
        f'<tr><td>{r.season}</td><td class="num">{r.n}</td><td class="num">{r.draw_rate:.1%}</td>'
        f'<td class="num">{r.model_mean:.1%}</td><td class="num">{r.brier_model:.3f}</td>'
        f'<td class="num">{"no data" if pd.isna(r.brier_market) else f"{r.brier_market:.3f}"}</td>'
        f'<td>{_sharper(r)}</td></tr>'
        for r in seas.itertuples())
    st.markdown(
        '<div class="mc-table"><table><thead><tr><th>Season</th><th>Matches</th><th>Draw rate</th>'
        '<th>Model mean</th><th>Brier model</th><th>Brier market</th><th>Sharper</th></tr></thead>'
        f'<tbody>{rows}</tbody></table></div>', unsafe_allow_html=True)

    _section_header("Draw rate, 76 matches at a time",
                    "How often matches have really been drawn lately, against what the model expected. "
                    "The dotted line is the long-run 22%.")
    rr = mc.rolling_draw_rate(f)
    # Break the lines over each summer instead of drawing a flat bridge.
    gap = rr["Date"].diff().dt.days > 30
    if gap.any():
        breaks = rr.loc[gap, ["Date"]].copy()
        breaks["Date"] = breaks["Date"] - pd.Timedelta(days=1)
        breaks[["actual", "model"]] = np.nan
        rr = pd.concat([rr, breaks]).sort_values("Date")
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=rr["Date"], y=rr["actual"], name="Actual draw rate", mode="lines",
                              line=dict(color="#ffd600", width=2.5)))
    fig3.add_trace(go.Scatter(x=rr["Date"], y=rr["model"], name="Model's mean raw draw", mode="lines",
                              line=dict(color="#7ea2ff", width=2)))
    fig3.add_hline(y=mc.LONG_RUN_DRAW_RATE, line=dict(color="#c9d0dc", dash="dot", width=1))
    _mc_layout(fig3, 300, "Draw rate", "")
    st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

    with st.expander("Recent-window backtest, all three outcomes (last 4 to 20 weeks)", expanded=False):
        tab_backtest(len(df))


def tab_backtest(df_hash: int):
    st.markdown('<p class="section-label" style="margin-top:1rem">Model Backtesting</p>',
                unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.8rem;color:#b8c0d0;margin-bottom:1.5rem;">'
        'Train each model on historical data, test on recent matches. '
        'Compares the old Poisson + XGBoost baseline with the full live model (Dixon-Coles + XGBoost + draw specialist), before calibration.</p>',
        unsafe_allow_html=True,
    )

    test_weeks = st.slider("Test window (weeks)", min_value=4, max_value=20, value=10, step=2,
                           key="bt_weeks")

    _, btn_col, _ = st.columns([2, 3, 2])
    with btn_col:
        run = st.button("⚡  Run Backtest", key="run_bt")

    if not run:
        return

    with st.spinner("Training models and running backtest..."):
        bt, summary = cached_backtest(df_hash, test_weeks)

    if bt.empty:
        st.error("Not enough data for backtesting. Try a smaller test window.")
        return

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Summary metrics ───────────────────────────────────────────────────
    st.markdown('<p class="section-label">Performance Summary</p>', unsafe_allow_html=True)

    n  = summary["n_matches"]
    pa, da, ta = summary["pois_accuracy"], summary["dc_accuracy"], summary["table_accuracy"]
    # Before matchday 1 there is no table; those rows used to count as table
    # misses under a placeholder rank of 999.
    _ranked = bt[(bt["HomePos"] != 999) & (bt["AwayPos"] != 999)]
    if len(_ranked):
        ta = round(_ranked["Table_Correct"].mean() * 100, 1)
    pb, db     = summary["pois_brier"],    summary["dc_brier"]
    rb         = summary["rand_brier"]

    cols = st.columns(6)
    metrics = [
        (cols[0], f"{n}",    "Matches Tested",         None),
        (cols[1], "33.3%",   "Random Baseline",         None),
        (cols[2], f"{ta}%",  "Table Position Baseline", ta > 33.3),
        (cols[3], f"{pa}%",  "Poisson + XGB",           pa > ta),
        (cols[4], f"{da}%",  "Full model",              da > ta),
        (cols[5], f"{rb}",   "Random Brier ↓",          None),
    ]
    for col, val, label, good in metrics:
        cls = "metric-better" if good is True else ("metric-worse" if good is False else "")
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value {cls}">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.8rem;color:#b8c0d0;text-align:center;">'
        'Table baseline = always predict the higher-placed team wins (home wins ties). '
        'Green = beats the table baseline. '
        'Brier: lower is better (0 = perfect, 0.33 = random).</p>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Per-match results table ────────────────────────────────────────────
    st.markdown('<p class="section-label">Match-by-Match Results</p>', unsafe_allow_html=True)

    rows_html = ""
    for _, row in bt.sort_values("Date", ascending=False).iterrows():
        t_cls  = "bt-correct" if row["Table_Correct"] else "bt-incorrect"
        p_cls  = "bt-correct" if row["Pois_Correct"]  else "bt-incorrect"
        dc_cls = "bt-correct" if row["DC_Correct"]    else "bt-incorrect"
        t_icon  = "✓" if row["Table_Correct"] else "✗"
        p_icon  = "✓" if row["Pois_Correct"]  else "✗"
        dc_icon = "✓" if row["DC_Correct"]    else "✗"
        _no_table = 999 in (row["HomePos"], row["AwayPos"])
        pos_str = "No table yet" if _no_table else f"#{row['HomePos']} vs #{row['AwayPos']}"
        if _no_table:
            t_cls, t_icon = "bt-na", ""
        rows_html += f"""<tr>
            <td style="color:#b8c0d0;white-space:nowrap">{row['Date'].strftime('%d %b')}</td>
            <td style="font-weight:700">{row['Home']}</td>
            <td style="text-align:center;font-weight:900;color:#e8eaf0">{row['Score']}</td>
            <td style="font-weight:700">{row['Away']}</td>
            <td style="color:#aab">{row['Actual']}</td>
            <td>
                <span style="color:#b8c0d0;font-size:0.8rem">{pos_str}</span><br>
                <span class="{t_cls}">{t_icon} {"–" if _no_table else row['Table_Pred']}</span>
            </td>
            <td>
                <span style="color:#b8c0d0;font-size:0.82rem">{row['Pois_H']}·{row['Pois_D']}·{row['Pois_A']}</span><br>
                <span class="{p_cls}">{p_icon} {row['Pois_Pred']}</span>
            </td>
            <td>
                <span style="color:#b8c0d0;font-size:0.82rem">{row['DC_H']}·{row['DC_D']}·{row['DC_A']}</span><br>
                <span class="{dc_cls}">{dc_icon} {row['DC_Pred']}</span>
            </td>
        </tr>"""

    st.markdown(f"""<div style="overflow-x:auto">
    <table class="score-table" style="text-align:left;min-width:800px">
        <thead><tr>
            <th>Date</th><th>Home</th>
            <th style="text-align:center">Score</th>
            <th>Away</th><th>Actual</th>
            <th>Table Baseline</th>
            <th>Poisson+XGB</th><th>Full model</th>
        </tr></thead>
        <tbody>{rows_html}</tbody>
    </table></div>""", unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Reliability diagram ────────────────────────────────────────────────
    st.markdown('<p class="section-label">Model Calibration — Reliability Diagram</p>',
                unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.8rem;color:#b8c0d0;margin-bottom:1.2rem">'
        'A well-calibrated model sits on the diagonal. '
        'Points <b style="color:#00e676">above the line</b> = model under-estimates that outcome. '
        'Points <b style="color:#ff6fa1">below</b> = model over-estimates it. '
        'Marker size = number of samples in that probability bin.</p>',
        unsafe_allow_html=True,
    )

    # Collect (predicted, actual) pairs for DC+XGB and Poisson+XGB
    cal_pairs = []
    for _, row in bt.iterrows():
        for prefix, col_h, col_d, col_a in [
            ("Full model",      "_dc_h", "_dc_d", "_dc_a"),
            ("Poisson+XGB", "_p_h",  "_p_d",  "_p_a"),
        ]:
            cal_pairs += [
                (prefix, "Home Win",  row[col_h], row["_act_h"]),
                (prefix, "Draw",      row[col_d], row["_act_d"]),
                (prefix, "Away Win",  row[col_a], row["_act_a"]),
            ]
    cal_df = pd.DataFrame(cal_pairs, columns=["Model", "Market", "pred", "actual"])
    cal_df["bin"] = pd.cut(cal_df["pred"], bins=np.linspace(0, 1, 11), labels=False,
                           include_lowest=True)

    # ── Calibration metrics (ECE + Brier per model) ───────────────────────
    def _ece(sub: pd.DataFrame) -> float:
        """Expected Calibration Error — sample-weighted |pred − actual| across bins."""
        grp = (sub.groupby("bin", observed=True)
                  .agg(mean_pred=("pred", "mean"),
                       mean_act=("actual", "mean"),
                       count=("actual", "count")))
        if grp["count"].sum() == 0:
            return float("nan")
        gap = (grp["mean_pred"] - grp["mean_act"]).abs()
        return float((gap * grp["count"]).sum() / grp["count"].sum())

    ece_dc  = _ece(cal_df[cal_df["Model"] == "Full model"])
    ece_p   = _ece(cal_df[cal_df["Model"] == "Poisson+XGB"])

    cal_cols = st.columns(4)
    cal_metrics = [
        (cal_cols[0], f"{ece_dc*100:.1f}%",  "Full model · ECE ↓",       ece_dc < ece_p),
        (cal_cols[1], f"{db:.3f}",            "Full model · Brier ↓",     db < pb),
        (cal_cols[2], f"{ece_p*100:.1f}%",   "Poisson+XGB · ECE ↓",  ece_p < ece_dc),
        (cal_cols[3], f"{pb:.3f}",            "Poisson+XGB · Brier ↓", pb < db),
    ]
    for col, val, label, good in cal_metrics:
        cls = "metric-better" if good is True else ("metric-worse" if good is False else "")
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value {cls}">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown(
        '<p style="font-size:0.82rem;color:#b8c0d0;text-align:center;margin:0.6rem 0 1.2rem;">'
        'ECE = average gap between predicted probability and actual outcome frequency '
        '(weighted by bin sample count). Lower is better — 0% means perfectly calibrated.</p>',
        unsafe_allow_html=True,
    )

    fig_cal = go.Figure()
    # Perfect calibration reference
    fig_cal.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        line=dict(color="rgba(255,255,255,0.18)", dash="dot", width=1.5),
        name="Perfect calibration",
        showlegend=True,
    ))

    style_map = {
        ("Full model",      "Home Win"):  ("#3d6eff", "circle",  "solid"),
        ("Full model",      "Draw"):      ("#ffd600", "diamond", "solid"),
        ("Full model",      "Away Win"):  ("#ff4081", "square",  "solid"),
        ("Poisson+XGB", "Home Win"):  ("#3d6eff", "circle",  "dot"),
        ("Poisson+XGB", "Draw"):      ("#ffd600", "diamond", "dot"),
        ("Poisson+XGB", "Away Win"):  ("#ff4081", "square",  "dot"),
    }
    for (model, market), (color, symbol, dash) in style_map.items():
        sub = cal_df[(cal_df["Model"] == model) & (cal_df["Market"] == market)]
        binned = (
            sub.groupby("bin", observed=True)
            .agg(mean_pred=("pred", "mean"), mean_actual=("actual", "mean"),
                 count=("actual", "count"))
            .reset_index()
            .dropna()
        )
        if binned.empty:
            continue
        fig_cal.add_trace(go.Scatter(
            x=binned["mean_pred"].tolist(),
            y=binned["mean_actual"].tolist(),
            mode="lines+markers",
            name=f"{model} — {market}",
            line=dict(color=color, width=1.8, dash=dash),
            marker=dict(
                symbol=symbol,
                size=binned["count"].apply(lambda n: max(7, min(18, int(n / 3)))).tolist(),
                color=color,
                opacity=0.85,
            ),
            hovertemplate=(
                f"<b>{model} · {market}</b><br>"
                "Predicted: %{x:.1%}<br>"
                "Actual:    %{y:.1%}<br>"
                "<extra></extra>"
            ),
        ))

    fig_cal.update_layout(
        **DARK,
        height=400,
        xaxis=dict(title="Predicted Probability", tickformat=".0%",
                   gridcolor="rgba(255,255,255,0.04)", range=[-0.02, 1.02]),
        yaxis=dict(title="Actual Frequency",       tickformat=".0%",
                   gridcolor="rgba(255,255,255,0.04)", range=[-0.02, 1.02]),
        legend=dict(x=0.02, y=0.98, font=dict(size=10)),
    )
    st.plotly_chart(fig_cal, use_container_width=True, config={"displayModeBar": False})
    st.markdown(
        '<p style="font-size:0.82rem;color:#b8c0d0;text-align:center">'
        'Solid lines = full model · Dashed = Poisson+XGB · '
        '🔵 Home Win &nbsp;🟡 Draw &nbsp;🔴 Away Win</p>',
        unsafe_allow_html=True,
    )

    # ── Diagnostics matrix — where does the draw model bleed? ─────────────
    if "_dc_d" in bt.columns and "_act_d" in bt.columns:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown('<p class="section-label">DIAGNOSTICS MATRIX · DRAW MODEL RESIDUALS</p>',
                    unsafe_allow_html=True)
        st.markdown(
            '<p style="font-size:0.82rem;color:#b8c0d0;margin-bottom:1rem">'
            'Where does the Draw model bleed? Slice the backtest residuals (empirical − predicted) '
            'on the Draw market by closing-odds bucket, model-prob bucket, |xG diff|, and team. '
            'Positive gap = model under-predicts draws in that slice. Brier per-bucket.</p>',
            unsafe_allow_html=True,
        )
        # Pull closing odds (PSD) and xG diff into the backtest frame via merge
        df_full, _ = cached_data()
        merge_cols = ["Date", "HomeTeam", "AwayTeam"]
        extra = ["PSD", "xg_h", "xg_a"]
        avail = [c for c in extra if c in df_full.columns]
        bt_diag = bt.merge(
            df_full[merge_cols + avail].rename(columns={"HomeTeam": "Home", "AwayTeam": "Away"}),
            on=["Date", "Home", "Away"], how="left",
        )
        bt_diag["resid"] = bt_diag["_act_d"] - bt_diag["_dc_d"]
        bt_diag["brier"] = (bt_diag["_dc_d"] - bt_diag["_act_d"]) ** 2
        if "xg_h" in bt_diag.columns and "xg_a" in bt_diag.columns:
            bt_diag["xg_diff_abs"] = (bt_diag["xg_h"] - bt_diag["xg_a"]).abs()
        diag_tabs = st.tabs(["By model prob", "By closing odds", "By |xG diff|", "Per team"])

        def _render_bucket(agg_df: pd.DataFrame, x_col: str, x_label: str,
                           bin_label_col: str | None = None):
            """Render a paired bar chart (predicted vs empirical) + per-bin Brier."""
            if agg_df.empty:
                st.markdown('<div style="color:#b8c0d0;font-size:0.82rem">'
                            'Not enough data in this slice.</div>', unsafe_allow_html=True)
                return
            x_vals = agg_df[bin_label_col if bin_label_col else x_col].astype(str).tolist()
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=x_vals, y=agg_df["mean_pred"].tolist(),
                name="Model predicted",
                marker=dict(color="#7c4dff", line=dict(width=0)),
                hovertemplate="<b>%{x}</b><br>Predicted: %{y:.1%}<extra></extra>",
            ))
            fig.add_trace(go.Bar(
                x=x_vals, y=agg_df["empirical"].tolist(),
                name="Actual draw freq",
                marker=dict(color="#ffd600", line=dict(width=0)),
                hovertemplate="<b>%{x}</b><br>Empirical: %{y:.1%}<extra></extra>",
            ))
            fig.update_layout(
                **{k: v for k, v in DARK.items() if k != "margin"},
                height=320, barmode="group",
                xaxis=dict(title=x_label, gridcolor="rgba(255,255,255,0.04)"),
                yaxis=dict(title="Draw probability", tickformat=".0%",
                           gridcolor="rgba(255,255,255,0.04)"),
                legend=dict(x=0.02, y=0.98, font=dict(size=11)),
                margin=dict(t=20, l=40, r=20, b=50),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
            tbl = agg_df.copy()
            tbl["Mean pred"] = tbl["mean_pred"].apply(lambda v: f"{v*100:.1f}%")
            tbl["Empirical"] = tbl["empirical"].apply(lambda v: f"{v*100:.1f}%")
            tbl["Gap"]       = (tbl["empirical"] - tbl["mean_pred"]).apply(lambda v: f"{v*100:+.1f}%")
            tbl["Brier"]     = tbl["brier"].apply(lambda v: f"{v:.3f}")
            tbl["N"]         = tbl["n"].astype(int)
            display_col = bin_label_col if bin_label_col else x_col
            st.dataframe(
                tbl[[display_col, "N", "Mean pred", "Empirical", "Gap", "Brier"]]
                  .rename(columns={display_col: x_label}),
                use_container_width=True, hide_index=True,
            )

        # By model prob bucket
        with diag_tabs[0]:
            prob_edges  = [0.0, 0.18, 0.22, 0.26, 0.30, 0.34, 1.01]
            prob_labels = ["<18%", "18-22%", "22-26%", "26-30%", "30-34%", "34%+"]
            bt_diag["prob_bucket"] = pd.cut(bt_diag["_dc_d"], bins=prob_edges,
                                            labels=prob_labels, right=False)
            agg = (bt_diag.groupby("prob_bucket", observed=True)
                          .agg(n=("brier", "count"),
                               mean_pred=("_dc_d", "mean"),
                               empirical=("_act_d", "mean"),
                               brier=("brier", "mean"))
                          .reset_index())
            _render_bucket(agg, "prob_bucket", "Model Probability Bucket")

        # By closing-odds bucket (Pinnacle close)
        with diag_tabs[1]:
            if "PSD" in bt_diag.columns and bt_diag["PSD"].notna().sum() > 0:
                odds_edges  = [1.0, 2.8, 3.0, 3.2, 3.4, 3.6, 4.0, 999.0]
                odds_labels = ["<2.8", "2.8-3.0", "3.0-3.2", "3.2-3.4", "3.4-3.6", "3.6-4.0", "4.0+"]
                bt_diag["odds_bucket"] = pd.cut(bt_diag["PSD"], bins=odds_edges,
                                                labels=odds_labels, right=False)
                agg = (bt_diag.dropna(subset=["odds_bucket"])
                              .groupby("odds_bucket", observed=True)
                              .agg(n=("brier", "count"),
                                   mean_pred=("_dc_d", "mean"),
                                   empirical=("_act_d", "mean"),
                                   brier=("brier", "mean"))
                              .reset_index())
                _render_bucket(agg, "odds_bucket", "Pinnacle Close (Draw)")
                st.markdown(
                    '<p style="font-size:0.8rem;color:#b8c0d0;text-align:center;margin-top:0.4rem">'
                    'Practitioner literature flags the <b style="color:#ffd600">3.20-3.60</b> '
                    'closing-odds bucket as the historically highest-EV draw zone.</p>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown('<div style="color:#b8c0d0;font-size:0.82rem">'
                            'Pinnacle closing odds not available in this dataset.</div>',
                            unsafe_allow_html=True)

        # By |xG diff| bucket
        with diag_tabs[2]:
            if "xg_diff_abs" in bt_diag.columns and bt_diag["xg_diff_abs"].notna().sum() > 0:
                xg_edges  = [0.0, 0.3, 0.6, 1.0, 1.5, 99.0]
                xg_labels = ["<0.3 (very tight)", "0.3-0.6", "0.6-1.0", "1.0-1.5", "1.5+"]
                bt_diag["xg_bucket"] = pd.cut(bt_diag["xg_diff_abs"], bins=xg_edges,
                                              labels=xg_labels, right=False)
                agg = (bt_diag.dropna(subset=["xg_bucket"])
                              .groupby("xg_bucket", observed=True)
                              .agg(n=("brier", "count"),
                                   mean_pred=("_dc_d", "mean"),
                                   empirical=("_act_d", "mean"),
                                   brier=("brier", "mean"))
                              .reset_index())
                _render_bucket(agg, "xg_bucket", "Match |xG diff|")
                st.markdown(
                    '<p style="font-size:0.8rem;color:#b8c0d0;text-align:center;margin-top:0.4rem">'
                    'Tight xG matchups (<0.3) are the canonical draw signal — empirical draw rate '
                    'should exceed model prediction here if the model is under-weighting parity.</p>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown('<div style="color:#b8c0d0;font-size:0.82rem">'
                            'xG data not available.</div>', unsafe_allow_html=True)

        # Per-team — biggest residual outliers
        with diag_tabs[3]:
            home_resid = bt_diag.groupby("Home").agg(
                n=("brier", "count"),
                mean_pred=("_dc_d", "mean"),
                empirical=("_act_d", "mean"),
                brier=("brier", "mean"),
            ).reset_index().rename(columns={"Home": "Team"})
            away_resid = bt_diag.groupby("Away").agg(
                n=("brier", "count"),
                mean_pred=("_dc_d", "mean"),
                empirical=("_act_d", "mean"),
                brier=("brier", "mean"),
            ).reset_index().rename(columns={"Away": "Team"})
            comb = pd.concat([home_resid, away_resid], ignore_index=True)
            # Aggregate per team without using groupby.apply(include_groups=...)
            # which requires pandas 2.1+. Build the aggregate manually so it
            # works on older pandas as well.
            _team_rows = []
            for team, g in comb.groupby("Team"):
                n_total = int(g["n"].sum())
                if n_total == 0:
                    continue
                _team_rows.append({
                    "Team":      team,
                    "n":         n_total,
                    "mean_pred": float((g["mean_pred"] * g["n"]).sum() / n_total),
                    "empirical": float((g["empirical"] * g["n"]).sum() / n_total),
                    "brier":     float((g["brier"]     * g["n"]).sum() / n_total),
                })
            agg = pd.DataFrame(_team_rows)
            agg["gap"]      = agg["empirical"] - agg["mean_pred"]
            agg["abs_gap"]  = agg["gap"].abs()
            agg = agg.sort_values("abs_gap", ascending=False).head(12)
            tbl = agg.copy()
            tbl["Mean pred"]  = tbl["mean_pred"].apply(lambda v: f"{v*100:.1f}%")
            tbl["Empirical"]  = tbl["empirical"].apply(lambda v: f"{v*100:.1f}%")
            tbl["Gap"]        = tbl["gap"].apply(lambda v: f"{v*100:+.1f}%")
            tbl["Brier"]      = tbl["brier"].apply(lambda v: f"{v:.3f}")
            st.markdown(
                '<p style="font-size:0.82rem;color:#b8c0d0;margin-bottom:0.5rem">'
                'Top 12 teams by absolute calibration gap. Persistently under-predicted draw teams '
                'are candidates for a per-team residual bias term.</p>',
                unsafe_allow_html=True,
            )
            st.dataframe(
                tbl[["Team", "n", "Mean pred", "Empirical", "Gap", "Brier"]]
                  .rename(columns={"n": "N"}),
                use_container_width=True, hide_index=True,
            )

    # ── Equaliser-vs-winner empirical study ────────────────────────────────
    # Eoin's hypothesis: when a team is trailing at half-time, they're more likely
    # to score an equaliser than a level team is to score a winner. Tests an
    # asymmetry that math models miss because of point-value incentives.
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<p class="section-label">RESEARCH · LATE-GAME EQUALISER ASYMMETRY</p>',
                unsafe_allow_html=True)
    df_eq, _ = cached_data()
    if {"HTHG", "HTAG", "FTHG", "FTAG"}.issubset(df_eq.columns):
        eq = df_eq.dropna(subset=["HTHG", "HTAG"]).copy()
        eq["HTHG"] = eq["HTHG"].astype(int)
        eq["HTAG"] = eq["HTAG"].astype(int)
        eq["ht_diff"]   = eq["HTHG"] - eq["HTAG"]
        eq["ft_diff"]   = eq["FTHG"] - eq["FTAG"]
        eq["sh_h_goals"] = eq["FTHG"] - eq["HTHG"]
        eq["sh_a_goals"] = eq["FTAG"] - eq["HTAG"]
        eq["sh_total_goals"] = eq["sh_h_goals"] + eq["sh_a_goals"]
        # Buckets: was the match level at HT, was someone trailing by exactly 1, etc.
        level_at_ht = eq[eq["ht_diff"] == 0]
        trailing_one_h = eq[eq["ht_diff"] == -1]   # home trailing by 1
        trailing_one_a = eq[eq["ht_diff"] == 1]    # away trailing by 1
        # Outcomes from level-at-HT
        level_n = len(level_at_ht)
        if level_n > 0:
            level_winner_rate = float((level_at_ht["ft_diff"] != 0).mean())
            level_stay_rate   = float((level_at_ht["ft_diff"] == 0).mean())
            level_avg_sh_goals = float(level_at_ht["sh_total_goals"].mean())
        else:
            level_winner_rate = level_stay_rate = level_avg_sh_goals = 0.0
        # Outcomes from trailing-by-1 (combine both perspectives)
        trail_n = len(trailing_one_h) + len(trailing_one_a)
        if trail_n > 0:
            home_eq_rate = float((trailing_one_h["FTHG"] >= trailing_one_h["FTAG"]).mean()) if len(trailing_one_h) > 0 else 0.0
            away_eq_rate = float((trailing_one_a["FTAG"] >= trailing_one_a["FTHG"]).mean()) if len(trailing_one_a) > 0 else 0.0
            # "Equalise or take the lead" — i.e., they recovered at least to a draw
            home_at_least_lvl = float((trailing_one_h["ft_diff"] >= 0).mean()) if len(trailing_one_h) > 0 else 0.0
            away_at_least_lvl = float((trailing_one_a["ft_diff"] <= 0).mean()) if len(trailing_one_a) > 0 else 0.0
            recover_rate = (home_at_least_lvl * len(trailing_one_h) + away_at_least_lvl * len(trailing_one_a)) / trail_n
            # Pure equaliser (got to draw, did not win)
            home_eq_only = float(((trailing_one_h["ft_diff"] == 0)).mean()) if len(trailing_one_h) > 0 else 0.0
            away_eq_only = float(((trailing_one_a["ft_diff"] == 0)).mean()) if len(trailing_one_a) > 0 else 0.0
            equaliser_rate = (home_eq_only * len(trailing_one_h) + away_eq_only * len(trailing_one_a)) / trail_n
        else:
            recover_rate = equaliser_rate = 0.0
        # Render
        eq1, eq2, eq3 = st.columns(3)
        with eq1:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value" style="color:#ffd600">{equaliser_rate*100:.1f}%</div>
                <div class="metric-label">P(EQUALISER) · 1-DOWN AT HT</div>
            </div>""", unsafe_allow_html=True)
        with eq2:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value" style="color:#7fa3ff">{level_winner_rate*100:.1f}%</div>
                <div class="metric-label">P(LATE WINNER) · LEVEL AT HT</div>
            </div>""", unsafe_allow_html=True)
        with eq3:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value" style="color:#a78bfa">{recover_rate*100:.1f}%</div>
                <div class="metric-label">P(RECOVERY ≥ DRAW) · 1-DOWN AT HT</div>
            </div>""", unsafe_allow_html=True)
        # Verdict
        if equaliser_rate > 0:
            ratio = equaliser_rate / max(level_winner_rate, 0.001)
            ratio_msg = (
                f"Trailing teams equalise {ratio:.2f}× as often as level teams produce a winner."
                if ratio > 1.0 else
                f"Trailing teams equalise {ratio:.2f}× the rate of late winners — hypothesis NOT supported."
            )
            verdict_col = "#00e676" if ratio > 1.05 else ("#ffd600" if ratio > 0.95 else "#ff6fa1")
            st.markdown(
                f'<div style="padding:0.7rem 1rem;margin-top:0.6rem;'
                f'background:rgba(124,77,255,0.06);border-left:3px solid {verdict_col};'
                f'border-radius:6px;font-size:0.84rem;color:#e8eaf0">'
                f'<b style="color:{verdict_col}">{ratio_msg}</b> '
                f'&nbsp;·&nbsp; <span style="color:#c9d0dc">Sample: '
                f'{trail_n} trailing-by-1 matches, {level_n} level-at-HT matches '
                f'across {df_eq["Season"].nunique()} seasons. '
                f'2nd-half avg goals when level: {level_avg_sh_goals:.2f}.</span></div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            '<p style="font-size:0.88rem;color:#b8c0d0;margin-top:0.6rem;text-align:center">'
            'Caveat: HT/FT data is coarser than minute-by-minute. A "winner from level at HT" '
            'and an "equaliser when 1 down at HT" both require a goal in the second half, but '
            'the stronger version of the hypothesis (last-30-minute goals only) needs minute-level '
            'event data we don\'t cache. This study answers the directional question only.</p>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 4 — Season Outlook (Monte Carlo simulator)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600 * 12, show_spinner=False)
def cached_season_sim(dc_hash: str, n_sims: int = 10_000, param_noise: float = 0.12):
    df, _ = cached_data()
    table_df  = get_current_table(df)
    remaining = fetch_remaining_season_fixtures()
    # Pre-season the loaded data still ends in May, so `get_current_table` hands
    # back LAST season's finished standings: every club on Played 38, the
    # relegated three still present, and the promoted sides missing entirely.
    # Simulating 380 fixtures on top of that projects a second season onto
    # completed points for the wrong twenty clubs.
    if table_is_stale_for(table_df, remaining):
        table_df = preseason_table(remaining)
    summary, sim_pts, fixtures_used, sim_positions = simulate_season(
        remaining, table_df, st.session_state["_dc_r_"],
        n_sims=n_sims, param_noise=param_noise, return_samples=True,
    )
    return table_df, summary, len(remaining), sim_pts, fixtures_used, sim_positions


_SIM_CACHE_DIR = preview.DATA_DIR / "cache"


def season_sim_result(df, dc_r, param_noise: float):
    """10,000-season simulation, memoised on disk by match data and sigma.

    The in-memory cache keyed on the home-advantage figure alone and read the
    ratings from session_state, which the cache never sees: a refit that left
    home advantage unchanged would serve an old simulation. The key here is
    the data itself (row count, last match date, a ratings fingerprint).
    """
    import pickle, hashlib, time
    fp = hashlib.md5(json.dumps({k: dc_r.get(k) for k in ("home_adv", "rho")},
                                default=str, sort_keys=True).encode()
                     + json.dumps(sorted((dc_r.get("attacks") or {}).items()),
                                  default=str).encode()).hexdigest()[:10]
    stamp = f"{len(df)}_{df['Date'].max().date()}_{fp}_{param_noise:.2f}"
    path = _SIM_CACHE_DIR / f"season_sim_{stamp}.pkl"
    if path.exists():
        try:
            return pickle.loads(path.read_bytes())
        except Exception:
            pass
    with st.spinner("Simulating 10,000 seasons (about a minute, once per results update)…"):
        result = cached_season_sim(dc_hash=stamp, param_noise=param_noise)
    try:
        _SIM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for old in _SIM_CACHE_DIR.glob("season_sim_*.pkl"):
            if old.stat().st_mtime < time.time() - 14 * 86400:
                old.unlink()
        path.write_bytes(pickle.dumps(result))
    except Exception:
        pass
    return result


def tab_season(df: pd.DataFrame, dc_r: dict):
    hero = st.container()
    with st.expander("Change how open the race is", expanded=False):
        st.markdown('<p class="section-label" style="margin-top:1rem">Season Outlook · Monte Carlo Simulation</p>',
                    unsafe_allow_html=True)
        st.markdown(
            '<p style="font-size:1rem;color:#c9d0dc;margin-bottom:1.5rem;line-height:1.55">'
            'Simulates the remaining season <b>10,000 times</b> using Dixon-Coles match probabilities '
            '(with parametric-bootstrap noise on attack/defence ratings) to estimate each team\'s '
            'final position distribution. Elo and 5-game form trend shown alongside as supporting context.</p>',
            unsafe_allow_html=True,
        )

        # ── Rating-uncertainty slider ─────────────────────────────────────────
        st.markdown(
            '<p style="font-size:0.8rem;color:#c9d0dc;margin-bottom:0.3rem;font-weight:600">'
            '⚙️  Rating uncertainty (σ)</p>',
            unsafe_allow_html=True,
        )
        param_noise = st.slider(
            label="Rating uncertainty (σ)",
            min_value=0.02, max_value=0.30, value=0.12, step=0.01,
            key="sim_noise",
            label_visibility="collapsed",
            help=(
                "Gaussian noise injected on each team's attack/defence log-rating per simulation. "
                "Higher σ → more race unpredictability (outsiders have realistic title chances). "
                "Lower σ → favourites dominate. "
                "Cross-check against bookmaker odds: if the leader's title probability looks too "
                "certain vs the market, raise σ; if too flat, lower it."
            ),
        )
        st.markdown(
            f'<p style="font-size:0.92rem;color:#c9d0dc;margin:-0.4rem 0 1rem 0;">'
            f'σ = <b style="color:#a78bfa;font-size:1.05rem">{param_noise:.2f}</b> '
            f'&nbsp;·&nbsp; <b>0.05</b> ≈ very confident favourites &nbsp;·&nbsp; '
            f'<b>0.12</b> ≈ balanced default &nbsp;·&nbsp; <b>0.25</b> ≈ wide open race</p>',
            unsafe_allow_html=True,
        )

    # Opens straight onto the result: simulations are saved to disk per match
    # data and sigma, so only the first visit after new results (or a new
    # sigma) waits the ~75s the 10,000 seasons take.
    st.session_state["_dc_r_"] = dc_r
    try:
        table_df, sim_df, n_remaining, sim_pts, fixtures_used, sim_positions = \
            season_sim_result(df, dc_r, param_noise)
    except Exception as e:
        st.error(f"Simulation failed: {e}")
        return

    if sim_df.empty:
        if _render_offseason_card(df, "Monte Carlo forecasts return when the "
                                  "new season's fixtures are released.", "season"):
            return
        st.warning("No remaining fixtures found — season may already be complete.")
        return

    st.markdown(
        f'<p style="font-size:0.8rem;color:#b8c0d0;text-align:center;margin-bottom:1rem;">'
        f'{n_remaining} remaining fixtures · 10,000 simulations</p>',
        unsafe_allow_html=True,
    )
    race = sim_df.sort_values("p_title", ascending=False).head(3)
    with hero:
        _scene(scenes.podium(
            [(r["Team"], f"{r['p_title'] * 100:.0f}", "titles in 100 seasons") for _, r in race.iterrows()],
            _BADGE_URL, floodlights.load_faces(), "Who wins the league?"))
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Summary table — card-style rows with badges + Elo form ────────────
    st.markdown('<p class="section-label">Projected Final Table</p>', unsafe_allow_html=True)

    cur_pts = table_df.set_index("Team")["Pts"].to_dict()
    cur_played = table_df.set_index("Team")["Played"].to_dict()

    # ── Math sanity banner ────────────────────────────────────────────
    # Each remaining match awards (3 − p_draw) expected pts in total
    # (3 if decisive, 2 if drawn). Sum across remaining fixtures gives
    # total points still up for grabs. Then compare to the simulator's
    # implied pts-to-be-distributed = sum of (proj − current) per team.
    _exp_remaining = 0.0
    for _fix in fixtures_used:
        try:
            _pred = predict_dixon_coles(_fix["home"], _fix["away"], dc_r)
            _exp_remaining += 3.0 - _pred["draw"]
        except Exception:
            _exp_remaining += 2.66  # safe fallback
    _proj_gain_total = sum(
        max(0, sim_df.set_index("Team").loc[t, "mean_pts"] - cur_pts.get(t, 0))
        for t in sim_df["Team"]
    )
    # Decisive-match outcomes give 3 pts, draws give 2. So absolute bounds:
    _max_pts = 3.0 * len(fixtures_used)   # all decisive
    _min_pts = 2.0 * len(fixtures_used)   # all drawn
    _check_ok = (_min_pts - 1) <= _proj_gain_total <= (_max_pts + 1)
    # A self-check, so it only speaks up when it fails.
    if not _check_ok:
        st.warning(f"Simulation check failed: projected gains total {_proj_gain_total:.0f} "
                   f"points, outside the {_min_pts:.0f} to {_max_pts:.0f} the "
                   f"{len(fixtures_used)} remaining matches can hand out.")

    # Pre-compute Elo + recent Elo trajectory per team (last 5 matches)
    from data import _compute_elo_series as _elo_fn
    _records, _current_elo = _elo_fn(df)
    _records["Date"] = pd.to_datetime(_records["Date"])
    elo_form_map = {}
    for _t in sim_df["Team"].tolist():
        _team_recs = _records[
            (_records["HomeTeam"] == _t) | (_records["AwayTeam"] == _t)
        ].sort_values("Date").tail(5)
        if len(_team_recs) >= 2:
            _series = []
            for _, _r in _team_recs.iterrows():
                _series.append(_r["home_elo"] if _r["HomeTeam"] == _t else _r["away_elo"])
            _series.append(_current_elo.get(_t, 1500))
            _delta_5 = _series[-1] - _series[0]
            elo_form_map[_t] = {
                "elo":   _current_elo.get(_t, 1500),
                "form":  _series,
                "delta": _delta_5,
            }
        else:
            elo_form_map[_t] = {"elo": _current_elo.get(_t, 1500), "form": [], "delta": 0}

    n_total = len(sim_df)
    _no_pill = '<span class="sim-pill-none">—</span>'

    # 80% range of final points (10th to 90th percentile of the simulations).
    # Replaced a "most likely" column that summed each match's single likeliest
    # result, so every favourite won every game (Arsenal 111 against a mean of 77).
    _order = list(table_df["Team"])
    pts_range = {}
    for _t in sim_df["Team"]:
        if _t in _order:
            _lo, _hi = np.percentile(sim_pts[:, _order.index(_t)], [10, 90])
            pts_range[_t] = (int(round(_lo)), int(round(_hi)))

    rows_html_parts = []
    for pos, row in sim_df.iterrows():
        team    = row["Team"]
        pts     = cur_pts.get(team, 0)
        played  = cur_played.get(team, 0)
        mean_pts = round(row["mean_pts"], 1)
        rank    = pos + 1

        # Zone classification stripe colour
        if rank == 1:                               zone_cls, zone_lbl = "zone-title",  "👑"
        elif rank <= 4:                             zone_cls, zone_lbl = "zone-top4",   "🏆"
        elif rank <= 6:                             zone_cls, zone_lbl = "zone-top6",   "⭐"
        elif rank > n_total - 3:                    zone_cls, zone_lbl = "zone-rel",    "⬇"
        else:                                       zone_cls, zone_lbl = "zone-mid",    ""

        # Probability pills — only show when meaningful
        pills = ""
        def _pill(prob, color, label):
            return (f'<span class="sim-pill" style="color:{color};'
                    f'background:rgba({_hex_to_rgb(color)},0.10);'
                    f'border:1px solid rgba({_hex_to_rgb(color)},0.35)">'
                    f'{label} <b>{prob*100:.0f}%</b></span>')
        if row["p_title"]     > 0.005: pills += _pill(row["p_title"],     "#ffd600", "Title")
        if row["p_top4"]      > 0.02:  pills += _pill(row["p_top4"],      "#00e5ff", "Top 4")
        if row["p_top6"]      > 0.02:  pills += _pill(row["p_top6"],      "#7c4dff", "Top 6")
        if row["p_relegated"] > 0.02:  pills += _pill(row["p_relegated"], "#ff4081", "Rel")

        # Elo + form sparkline
        elo_data = elo_form_map.get(team, {})
        elo_now  = elo_data.get("elo", 1500)
        elo_d    = elo_data.get("delta", 0)
        spark_svg = _elo_sparkline_svg(elo_data.get("form", []), width=80, height=28) \
            if len(elo_data.get("form", [])) >= 2 else ""
        delta_col = "#00e676" if elo_d > 5 else ("#ff6fa1" if elo_d < -5 else "#c9d0dc")
        delta_arrow = "▲" if elo_d > 0 else ("▼" if elo_d < 0 else "→")

        # Team badge (bigger 44px)
        badge_url = _BADGE_URL.get(team, "")
        badge_html = (f'<img class="team-badge" src="{badge_url}" alt="{team}" />'
                      if badge_url else '')

        _lo, _hi = pts_range.get(team, (None, None))
        ml_pts = f"{_lo} to {_hi}" if _lo is not None else "–"

        rows_html_parts.append(
            f'<div class="sim-row {zone_cls}">'
              f'<div class="sim-rank">{rank}<span class="sim-zone-emoji">{zone_lbl}</span></div>'
              f'<div class="sim-team">{badge_html}<span>{team}</span></div>'
              f'<div class="sim-played">{played}</div>'
              f'<div class="sim-pts-now">{pts}</div>'
              f'<div class="sim-pts-proj">{mean_pts}</div>'
              f'<div class="sim-pts-ml" title="Eight in ten simulated seasons end '
                f'inside this points range.">{ml_pts}</div>'
              f'<div class="sim-elo">'
                f'<div class="sim-elo-num">{elo_now:.0f}</div>'
                f'<div class="sim-elo-delta" style="color:{delta_col}">'
                  f'{delta_arrow} {abs(elo_d):.0f}</div>'
              f'</div>'
              f'<div class="sim-spark">{spark_svg}</div>'
              f'<div class="sim-pills">{pills or _no_pill}</div>'
            f'</div>'
        )

    header_html = (
        '<div class="sim-row sim-header">'
        '<div class="sim-rank">#</div>'
        '<div class="sim-team">TEAM</div>'
        '<div class="sim-played">P</div>'
        '<div class="sim-pts-now">PTS</div>'
        '<div class="sim-pts-proj" title="Mean projected points across 10,000 sims">PROJ μ</div>'
        '<div class="sim-pts-ml" title="10th to 90th percentile of final points">'
        '80% RANGE</div>'
        '<div class="sim-elo">ELO · 5-GAME Δ</div>'
        '<div class="sim-spark">FORM</div>'
        '<div class="sim-pills">SCENARIOS</div>'
        '</div>'
    )

    st.markdown(
        '<div class="sim-table">' + header_html + ''.join(rows_html_parts) + '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Position probability heatmap ──────────────────────────────────────
    st.markdown('<p class="section-label">Position Probability Heatmap</p>', unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.92rem;color:#c9d0dc;margin-bottom:0.6rem">'
        'How often each team finishes at each rank across 10,000 simulations. '
        'Brighter cells = more likely outcome. Hover for exact % per cell.</p>',
        unsafe_allow_html=True,
    )

    n_teams = len(sim_df)
    z = np.array([
        [sim_df.iloc[i][f"pos_{p+1}"] * 100 for p in range(n_teams)]
        for i in range(n_teams)
    ])
    team_labels = sim_df["Team"].tolist()

    text_grid = [[f"<b>{v:.0f}%</b>" if v >= 1 else "" for v in row] for row in z]

    # Use numeric x positions so shapes/labels align cleanly with cells
    fig = go.Figure(go.Heatmap(
        z=z,
        x=list(range(1, n_teams + 1)),  # 1, 2, …, 20 numeric
        y=list(range(n_teams)),          # numeric y so images line up
        colorscale=[
            [0.0,  "#1a1d27"],
            [0.10, "#2d3148"],
            [0.25, "#4f46e5"],
            [0.50, "#7c4dff"],
            [0.75, "#22d3ee"],
            [1.0,  "#a5f3fc"],
        ],
        text=text_grid,
        texttemplate="%{text}",
        textfont=dict(size=14, color="#fff", family="Inter"),
        showscale=False,
        hovertemplate="<b>%{customdata}</b><br>Finish #%{x}: %{z:.1f}%<extra></extra>",
        customdata=[[t] * n_teams for t in team_labels],
        xgap=2, ygap=2,
    ))

    # ── European/relegation zones (per UEFA qualification rules) ────────
    # Full-column vertical bands so it reads as "this is the X race" at a glance.
    # Labels above the heatmap stay in a single row, short enough to avoid overlap.
    def _zone_band(c_start, c_end, color, label):
        # Full-height column band UNDERNEATH the cells (plus a brighter strip
        # at the very top + bottom so the zone is unmistakable). Cell content
        # still reads on top because layer="below".
        fig.add_shape(
            type="rect",
            x0=c_start - 0.5, x1=c_end + 0.5,
            y0=-0.5,           y1=n_teams - 0.5,
            xref="x", yref="y",
            fillcolor=color, opacity=0.28,
            line=dict(color=color, width=2),
            layer="below",
        )
        # Pill label centred above the band
        fig.add_annotation(
            x=(c_start + c_end) / 2.0, y=-1.3,
            text=f"<b>{label}</b>",
            showarrow=False,
            xref="x", yref="y",
            font=dict(size=12, color=color, family="Inter"),
            bgcolor=f"rgba({_hex_to_rgb(color)},0.18)",
            bordercolor=color, borderwidth=1.2, borderpad=5,
        )

    # Short labels — keeps Europa + Conference from running into each other
    ZONES = [
        (1, 1,                  "#ffd600", "👑 TITLE"),
        (2, 5,                  "#00e5ff", "🏆 CHAMPIONS LEAGUE"),
        (6, 7,                  "#fb923c", "🥈 EUROPA"),
        (8, 8,                  "#22c55e", "🥉 CONFERENCE"),
        (n_teams - 2, n_teams,  "#ff4081", "⬇ RELEGATION"),
    ]
    for c_start, c_end, col, lbl in ZONES:
        _zone_band(c_start, c_end, col, lbl)

    # ── Replace y-axis text with badge images via layout.images ─────────
    # Plotly heatmap doesn't natively support image y-tick labels, so we
    # overlay a badge for each team row, positioned just left of the plot.
    for i, team in enumerate(team_labels):
        url = _BADGE_URL.get(team, "")
        if not url:
            continue
        fig.add_layout_image(dict(
            source=url,
            xref="paper", yref="y",
            x=-0.005, y=i,  # just outside the left edge of the plot
            sizex=0.05, sizey=0.95,
            xanchor="right", yanchor="middle",
            layer="above",
        ))

    fig.update_layout(
        plot_bgcolor="#10131c",
        paper_bgcolor="#0e111a",
        font=dict(family="Inter", color="#cdd"),
        height=780,
        margin=dict(t=110, b=30, l=110, r=30),  # extra top room for zone labels
        title=dict(
            text="Probability (%) of finishing in each position · 10,000 simulated seasons",
            font=dict(size=15, color="#cdd", family="Inter"), x=0.5, y=0.98,
        ),
        xaxis=dict(
            title=dict(text="Final Position",
                       font=dict(size=14, color="#7c4dff", family="Inter")),
            side="top",
            gridcolor="rgba(255,255,255,0.05)",
            tickfont=dict(size=15, color="#cdd", family="Inter"),
            tickmode="array",
            tickvals=list(range(1, n_teams + 1)),
            ticktext=[str(p) for p in range(1, n_teams + 1)],
            range=[0.5, n_teams + 0.5],   # tight to the cell grid, no padding
        ),
        yaxis=dict(
            autorange="reversed",
            gridcolor="rgba(255,255,255,0.05)",
            tickmode="array",
            tickvals=list(range(n_teams)),
            ticktext=[""] * n_teams,
            range=[n_teams - 0.5, -0.5],
        ),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # ── Team drill-down ───────────────────────────────────────────────────
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<p class="section-label">Team Drill-Down</p>', unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.8rem;color:#b8c0d0;margin-bottom:1rem">'
        'Pick a team to see their remaining fixtures, expected points per match, '
        'and the distribution of their final points across 10,000 simulated seasons.</p>',
        unsafe_allow_html=True,
    )

    teams_order = list(table_df["Team"])
    t_idx_map = {t: i for i, t in enumerate(teams_order)}

    default_team = sim_df.iloc[0]["Team"] if not sim_df.empty else teams_order[0]
    sel_team = st.selectbox(
        "Team", teams_order,
        index=teams_order.index(default_team) if default_team in teams_order else 0,
        key="sim_team_select",
    )

    if sel_team and sel_team in t_idx_map:
        ti = t_idx_map[sel_team]
        team_pts_samples = sim_pts[:, ti]
        team_pos_samples = sim_positions[:, ti]

        # Summary cards for selected team
        mean_pts = float(team_pts_samples.mean())
        p5_pts, p95_pts = np.percentile(team_pts_samples, [5, 95])
        mean_pos = float(team_pos_samples.mean())

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{mean_pts:.1f}</div>
                <div class="metric-label">Mean Final Points</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{p5_pts:.0f} to {p95_pts:.0f}</div>
                <div class="metric-label">90% Points Range</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">#{mean_pos:.1f}</div>
                <div class="metric-label">Mean Finish Position</div>
            </div>""", unsafe_allow_html=True)
        with c4:
            # Most-likely position
            pos_counts = np.bincount(team_pos_samples, minlength=len(teams_order) + 1)[1:]
            mode_pos = int(np.argmax(pos_counts)) + 1
            mode_pct = float(pos_counts[mode_pos - 1]) / len(team_pos_samples) * 100
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">#{mode_pos} <span style="font-size:0.82rem;color:#c9d0dc">({mode_pct:.0f}%)</span></div>
                <div class="metric-label">Most Likely Finish</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Points distribution histogram ────────────────────────────────
        hist_col, fix_col = st.columns([1, 1])

        with hist_col:
            st.markdown('<p class="section-label" style="font-size:0.8rem">Final Points Distribution</p>',
                        unsafe_allow_html=True)
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=team_pts_samples,
                nbinsx=30,
                marker=dict(
                    color="#7c4dff",
                    line=dict(color="#a5b4fc", width=1),
                ),
                opacity=0.92,
                hovertemplate="<b>%{x:.0f} pts</b><br>%{y} sims<extra></extra>",
            ))
            fig_hist.add_vline(x=mean_pts, line=dict(color="#00e5ff", width=3, dash="dash"),
                               annotation_text=f"<b>Mean {mean_pts:.0f}</b>",
                               annotation_position="top right",
                               annotation=dict(font=dict(color="#00e5ff", size=14, family="Inter"),
                                               bgcolor="rgba(0,229,255,0.10)",
                                               bordercolor="rgba(0,229,255,0.35)",
                                               borderpad=4))
            fig_hist.update_layout(
                plot_bgcolor="#10131c",
                paper_bgcolor="#0e111a",
                font=dict(family="Inter", color="#cdd"),
                height=360,
                margin=dict(t=32, b=40, l=50, r=20),
                xaxis=dict(
                    title=dict(text="Final Points",
                               font=dict(size=13, color="#7c4dff", family="Inter")),
                    gridcolor="rgba(255,255,255,0.06)",
                    tickfont=dict(size=14, color="#cdd", family="Inter"),
                    zeroline=False,
                ),
                yaxis=dict(
                    title=dict(text="Simulations",
                               font=dict(size=13, color="#7c4dff", family="Inter")),
                    gridcolor="rgba(255,255,255,0.06)",
                    tickfont=dict(size=14, color="#cdd", family="Inter"),
                    zeroline=False,
                ),
                showlegend=False,
            )
            st.plotly_chart(fig_hist, use_container_width=True, config={"displayModeBar": False})

        # ── Remaining fixtures table — where points are gained/lost ─────
        with fix_col:
            st.markdown('<p class="section-label" style="font-size:0.8rem">Remaining fixtures and expected points</p>',
                        unsafe_allow_html=True)

            # Compute expected points per remaining fixture for this team
            team_fixtures = []
            for fix in fixtures_used:
                h, a = fix["home"], fix["away"]
                if sel_team not in (h, a):
                    continue
                pred = predict_dixon_coles(h, a, dc_r)
                if sel_team == h:
                    opp = a
                    venue = "H"
                    exp_pts = 3.0 * pred["home_win"] + 1.0 * pred["draw"]
                    p_win  = pred["home_win"]
                    p_draw = pred["draw"]
                    p_loss = pred["away_win"]
                else:
                    opp = h
                    venue = "A"
                    exp_pts = 3.0 * pred["away_win"] + 1.0 * pred["draw"]
                    p_win  = pred["away_win"]
                    p_draw = pred["draw"]
                    p_loss = pred["home_win"]
                team_fixtures.append({
                    "Opp": opp, "Venue": venue,
                    "exp_pts": exp_pts,
                    "p_win": p_win, "p_draw": p_draw, "p_loss": p_loss,
                })

            if not team_fixtures:
                st.info("No remaining fixtures for this team.")
            else:
                total_exp = sum(f["exp_pts"] for f in team_fixtures)
                st.markdown(
                    f'<p style="font-size:0.82rem;color:#b8c0d0;margin-bottom:0.5rem">'
                    f'{len(team_fixtures)} fixtures · expected {total_exp:.1f} points</p>',
                    unsafe_allow_html=True,
                )

                rows_html = ""
                for f in team_fixtures:
                    # Classify by expected points: favourite / even / underdog
                    if f["exp_pts"] >= 2.0:
                        tag_color, tag_text = "#00e676", "FAVOURITE"
                    elif f["exp_pts"] <= 1.0:
                        tag_color, tag_text = "#ff4081", "UNDERDOG"
                    else:
                        tag_color, tag_text = "#ffd600", "EVEN"
                    venue_color = "#3d6eff" if f["Venue"] == "H" else "#ff6fa1"
                    rows_html += f"""<tr>
                        <td style="color:{venue_color};font-weight:700;width:2rem">{f['Venue']}</td>
                        <td style="font-weight:700;color:#e8eaf0">{tb(f['Opp'], 18)}</td>
                        <td style="color:#b8c0d0;font-size:0.82rem">
                            W {f['p_win']*100:.0f}% · D {f['p_draw']*100:.0f}% · L {f['p_loss']*100:.0f}%
                        </td>
                        <td style="font-weight:900;color:#e8eaf0;text-align:right">{f['exp_pts']:.2f}</td>
                        <td><span style="background:{tag_color}22;color:{tag_color};
                            border:1px solid {tag_color}44;border-radius:10px;padding:1px 6px;
                            font-size:0.8rem;font-weight:700">{tag_text}</span></td>
                    </tr>"""

                st.markdown(f"""<div style="overflow-x:auto;max-height:320px;overflow-y:auto">
                <table class="score-table" style="text-align:left;min-width:100%;font-size:0.82rem">
                    <thead><tr>
                        <th>Venue</th><th>Opponent</th><th>W/D/L</th>
                        <th style="text-align:right">xPts</th><th></th>
                    </tr></thead>
                    <tbody>{rows_html}</tbody>
                </table></div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3 — Last Gameweek Results
# ─────────────────────────────────────────────────────────────────────────────

GW_HISTORY_PATH = os.path.join(os.path.dirname(__file__), preview.DATA_DIR, "gameweek_history.json")


def _load_gw_history() -> list:
    if os.path.exists(GW_HISTORY_PATH):
        with open(GW_HISTORY_PATH) as f:
            return json.load(f)
    return []


def _save_gw_history(history: list):
    if preview.ACTIVE:
        return
    os.makedirs(os.path.dirname(GW_HISTORY_PATH), exist_ok=True)
    with open(GW_HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)


def _gw_date_label(matches: list) -> str:
    dates = sorted(set(m["date"] for m in matches))
    d0 = pd.to_datetime(dates[0])
    d1 = pd.to_datetime(dates[-1])
    if d0.date() == d1.date():
        return d0.strftime("%-d %b %Y")
    return f"{d0.strftime('%-d %b')} – {d1.strftime('%-d %b %Y')}"


def _render_gw_records(records: list, date_label: str):
    """Render summary stats + match cards for a list of gameweek records."""
    n           = len(records)
    n_correct   = sum(r["correct"] for r in records)
    n_ou        = sum(r["ou_correct"] for r in records)
    total_goals = sum(r["total"] for r in records)
    exp_goals   = sum(r["exp_total"] for r in records)
    goals_err   = np.mean([abs(r["total"] - r["exp_total"]) for r in records])

    acc_col = "#00e676" if n_correct / n >= 0.5 else ("#ffd600" if n_correct / n >= 0.33 else "#ff6fa1")
    ou_col  = "#00e676" if n_ou / n >= 0.5 else "#ff6fa1"

    def _gw_stat(val, lbl, color="#e8eaf0"):
        return (f'<div class="gw-stat">'
                f'<div class="gw-stat-val" style="color:{color}">{val}</div>'
                f'<div class="gw-stat-lbl">{lbl}</div></div>')

    s1, s2, s3, s4, s5, s6 = st.columns(6)
    with s1: st.markdown(_gw_stat(f"{n_correct}/{n}", "CORRECT H/D/A", acc_col), unsafe_allow_html=True)
    with s2: st.markdown(_gw_stat(f"{n_correct/n*100:.0f}%", "ACCURACY"), unsafe_allow_html=True)
    with s3: st.markdown(_gw_stat(f"{n_ou}/{n}", "O/U 2.5 CORRECT", ou_col), unsafe_allow_html=True)
    with s4: st.markdown(_gw_stat(f"{total_goals}", "ACTUAL GOALS"), unsafe_allow_html=True)
    with s5: st.markdown(_gw_stat(f"{exp_goals:.1f}", "EXPECTED GOALS"), unsafe_allow_html=True)
    with s6: st.markdown(_gw_stat(f"±{goals_err:.1f}", "AVG GOALS OFF"), unsafe_allow_html=True)

    best  = max(records, key=lambda r: r["prob_actual"])
    upset = min(records, key=lambda r: r["prob_actual"])
    pred_labels = {"H": "Home Win", "D": "Draw", "A": "Away Win"}

    hi1, hi2 = st.columns(2)
    with hi1:
        st.markdown(
            f'<div style="background:rgba(0,230,118,0.07);border:1px solid rgba(0,230,118,0.2);'
            f'border-radius:12px;padding:0.8rem 1.1rem;margin:1rem 0 0.3rem;font-size:0.82rem;color:#aab">'
            f'🎯 <b style="color:#00e676">Best call:</b> {tb(best["home"], 24)} vs {tb(best["away"], 24)} — '
            f'predicted {pred_labels[best["pred_ftr"]]} with '
            f'<b style="color:#e8eaf0">{best["prob_actual"]*100:.0f}% confidence</b> · '
            f'Actual: {best["hg"]}–{best["ag"]}</div>',
            unsafe_allow_html=True,
        )
    with hi2:
        st.markdown(
            f'<div style="background:rgba(255,64,129,0.07);border:1px solid rgba(255,64,129,0.2);'
            f'border-radius:12px;padding:0.8rem 1.1rem;margin:1rem 0 0.3rem;font-size:0.82rem;color:#aab">'
            f'😱 <b style="color:#ff6fa1">Biggest surprise:</b> {tb(upset["home"], 24)} vs {tb(upset["away"], 24)} — '
            f'only gave the actual result <b style="color:#e8eaf0">{upset["prob_actual"]*100:.0f}% probability</b> · '
            f'Actual: {upset["hg"]}–{upset["ag"]}</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="divider" style="margin:1rem 0"></div>', unsafe_allow_html=True)

    mkt_colors  = {"H": "#3d6eff", "D": "#ffd600", "A": "#ff4081"}
    current_date = None
    for r in records:
        r_date = r.get("date", "")
        if r_date != current_date:
            current_date = r_date
            st.markdown(
                f'<p style="font-size:0.8rem;font-weight:700;color:#b8c0d0;'
                f'text-transform:uppercase;letter-spacing:2px;margin:0.8rem 0 0.3rem">'
                f'{pd.to_datetime(r_date).strftime("%A %-d %B")}</p>',
                unsafe_allow_html=True,
            )

        # Graded by the probability given to what happened, not by whether the
        # top pick won: a 36% draw that lands was a good forecast, and a draw
        # model would otherwise read "wrong" on nearly every correct draw call.
        _pa = r["prob_actual"]
        card_cls  = "res-correct" if _pa >= 0.40 else ("res-wrong" if _pa < 0.25 else "")
        badge_cls = "res-win" if _pa >= 0.40 else ("res-loss" if _pa < 0.25 else "")
        badge_txt = f"{_pa*100:.0f}% on the result"
        pred_col  = mkt_colors[r["pred_ftr"]]
        act_label = pred_labels[r["actual_ftr"]]

        bw_h = int(r["p_h"] * 100)
        bw_d = int(r["p_d"] * 100)
        bw_a = 100 - bw_h - bw_d

        # Per-team xG chip — matches the "Total Expected Goals" treatment
        xg_txt = ""
        if r.get("xg_h") is not None and r.get("xg_a") is not None:
            xg_txt = (
                '<span class="res-xg-chip" '
                f'title="Per-team Expected Goals based on shot quality from Understat. '
                f'{r["home"]}: {r["xg_h"]:.2f} · {r["away"]}: {r["xg_a"]:.2f}">'
                '<span class="res-xg-lbl">Match xG</span>'
                f'<span class="res-xg-val res-xg-h">{r["xg_h"]:.1f}</span>'
                '<span class="res-xg-dash">–</span>'
                f'<span class="res-xg-val res-xg-a">{r["xg_a"]:.1f}</span>'
                '</span>'
            )

        goal_diff = r["total"] - r["exp_total"]
        goal_diff_txt = f'+{goal_diff:.1f}' if goal_diff > 0 else f'{goal_diff:.1f}'

        # Goal-diff colour: green if within 0.5, amber if 0.5-1.0, red if more
        if abs(goal_diff) < 0.5:    diff_col = "#00e676"
        elif abs(goal_diff) < 1.0:  diff_col = "#ffd600"
        else:                       diff_col = "#ff4081"

        st.markdown(f"""
        <div class="res-card {card_cls}">
            <div class="res-teams">
                <span class="res-team">{tb(r['home'], 36)}</span>
                <span class="res-score">{r['hg']}–{r['ag']}</span>
                <span class="res-team">{tb(r['away'], 36)}</span>
                <span class="res-badge {badge_cls}">{badge_txt}</span>
            </div>
            <div class="res-prob-bar">
                <div class="bar-home bar-sm" style="width:{bw_h}%">{r['p_h']*100:.0f}%</div>
                <div class="bar-draw bar-sm" style="width:{bw_d}%">{r['p_d']*100:.0f}%</div>
                <div class="bar-away bar-sm" style="width:{bw_a}%">{r['p_a']*100:.0f}%</div>
            </div>
            <div class="res-headline">
                <div class="res-headline-item">
                    <span class="res-headline-label">Predicted</span>
                    <span class="res-headline-value" style="color:{pred_col}">
                        {pred_labels[r['pred_ftr']]}</span>
                </div>
                <div class="res-headline-item">
                    <span class="res-headline-label">Actual</span>
                    <span class="res-headline-value">{act_label}</span>
                </div>
                <div class="res-goals">
                    <div class="res-goals-block">
                        <span class="res-goals-lbl">Model goals</span>
                        <span class="res-goals-val">{r['exp_total']:.1f}</span>
                    </div>
                    <span class="res-goals-vs">vs</span>
                    <div class="res-goals-block">
                        <span class="res-goals-lbl">Actual goals</span>
                        <span class="res-goals-val">{r['total']}</span>
                    </div>
                    <span style="color:{diff_col};font-weight:800;font-size:0.86rem;
                          font-variant-numeric:tabular-nums">({goal_diff_txt})</span>
                </div>
            </div>
            <div class="res-meta">
                {xg_txt}
                <span>O/U 2.5: <b style="color:{'#00e676' if r['ou_correct'] else '#ff4081'}">
                {'✓ correct' if r['ou_correct'] else '✗ wrong'}</b></span>
            </div>
        </div>""", unsafe_allow_html=True)


def _prediction_stamp(df, models_, elo_dict) -> str:
    """Changes whenever a prediction could: the match data itself (a corrected
    score or xG keeps the row count), either ratings set, Elo, or a refit."""
    import hashlib
    dc_r, dc_draw_r, xgb_m, _, draw_xgb_m, _ = models_
    h = hashlib.md5(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    h.update(json.dumps([dc_r, dc_draw_r, elo_dict], sort_keys=True, default=str).encode())
    return f"{h.hexdigest()}_{id(xgb_m)}_{id(draw_xgb_m)}"


@st.cache_data(show_spinner=False, max_entries=8)
def cached_matchday_predictions(pairs: tuple, stamp: str, _df, _models, _elo) -> dict:
    """(home, away) -> (Dixon-Coles, final blend). `stamp` describes every
    underscored argument, which Streamlit does not hash."""
    dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m, draw_fc = _models
    out = {}
    for home, away in pairs:
        dc, _, final = full_predict(
            home, away, dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m, draw_fc,
            get_current_stats(_df, home, elo_dict=_elo),
            get_current_stats(_df, away, elo_dict=_elo))
        out[(home, away)] = (dc, final)
    return out


def tab_results(df, dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m, draw_fc, teams, elo_dict):
    current_season = df["Season"].max()
    season_df = df[df["Season"] == current_season].copy()

    if season_df.empty:
        st.info("No results available yet for the current season.")
        return

    # Last gameweek = matches within 4 days of the most recent completed date
    latest_date = season_df["Date"].max()
    cutoff_date = latest_date - pd.Timedelta(days=4)
    last_gw = season_df[season_df["Date"] >= cutoff_date].sort_values("Date")

    if last_gw.empty:
        st.info("No recent results found.")
        return

    # ── Run predictions for the latest gameweek ───────────────────────────
    prematch = md.load_prematch()
    pairs = tuple((r["HomeTeam"], r["AwayTeam"]) for _, r in last_gw.iterrows()
                  if r["HomeTeam"] in teams and r["AwayTeam"] in teams)
    models_ = (dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m, draw_fc)
    preds = cached_matchday_predictions(
        pairs, _prediction_stamp(df, models_, elo_dict), df, models_, elo_dict)
    records = []
    for _, row in last_gw.iterrows():
        home, away = row["HomeTeam"], row["AwayTeam"]
        if home not in teams or away not in teams:
            continue

        dc_pred, blended = preds[(home, away)]

        p_h, p_d, p_a = blended["home_win"], blended["draw"], blended["away_win"]
        # Grade with what the model said BEFORE kickoff when it was logged.
        # The current model has been refitted on these very results, so
        # grading with it flatters the model ("hindsight").
        _pm = prematch.get(f"{row['Date'].strftime('%Y-%m-%d')}|{home}|{away}")
        source = "pre-match" if _pm else "hindsight"
        if _pm:
            p_h, p_d, p_a = _pm["p_h"], _pm["p_d"], _pm["p_a"]
        pred_ftr = "H" if p_h >= p_d and p_h >= p_a else ("A" if p_a >= p_h and p_a >= p_d else "D")
        actual_ftr = row["FTR"]
        correct = pred_ftr == actual_ftr

        hg, ag = int(row["FTHG"]), int(row["FTAG"])
        total  = hg + ag
        lam_h  = dc_pred["lambda_home"]
        lam_a  = dc_pred["lambda_away"]
        exp_total = lam_h + lam_a

        p_o25 = _pm["p_o25"] if _pm else dc_pred.get("over_25", 0.5)
        ou_correct = (total > 2) == (p_o25 > 0.5)

        top1 = dc_pred["top5"][0] if dc_pred.get("top5") else None
        pred_score = f"{top1[0]}-{top1[1]}" if top1 else f"{round(lam_h)}-{round(lam_a)}"

        xg_h = float(row["xg_h"]) if "xg_h" in row.index and pd.notna(row["xg_h"]) else None
        xg_a = float(row["xg_a"]) if "xg_a" in row.index and pd.notna(row["xg_a"]) else None

        records.append({
            "home": home, "away": away,
            "hg": hg, "ag": ag, "total": total,
            "date": row["Date"].strftime("%Y-%m-%d"),
            "actual_ftr": actual_ftr, "pred_ftr": pred_ftr,
            "correct": correct,
            "p_h": round(p_h, 4), "p_d": round(p_d, 4), "p_a": round(p_a, 4),
            "prob_actual": round({"H": p_h, "D": p_d, "A": p_a}[actual_ftr], 4),
            "exp_total": round(exp_total, 2),
            "pred_score": pred_score,
            "ou_correct": bool(ou_correct),
            "xg_h": xg_h, "xg_a": xg_a,
            "source": source,
        })

    if not records:
        st.info("No results found for current season teams.")
        return

    # ── Save gameweek to history if new ───────────────────────────────────
    history = _load_gw_history()
    current_label = _gw_date_label(records)
    existing_labels = [gw["label"] for gw in history]
    if current_label not in existing_labels:
        history.insert(0, {"label": current_label, "matches": records})
        _save_gw_history(history)

    # ── Gameweek selector ─────────────────────────────────────────────────
    if len(history) > 1:
        options = [gw["label"] for gw in history]
        options[0] = options[0] + "  (latest)"
        sel = st.selectbox("Gameweek", options, index=0, label_visibility="collapsed",
                           format_func=lambda x: x.replace("–", "to"))   # saved labels keep their dash
        sel_idx = next(i for i, gw in enumerate(history) if gw["label"] in sel)
        display_records = history[sel_idx]["matches"]
        display_label   = history[sel_idx]["label"]
    else:
        display_records = records
        display_label   = current_label

    n_draw = sum(1 for r in display_records if r["hg"] == r["ag"])
    settled = [b for b in pf.load_portfolio()["bets"] if b.get("type") != "acca" and b["status"] in ("won", "lost")]
    _scene(scenes.result_wall(display_records, settled, _BADGE_URL,
                              f"{n_draw} draw{'' if n_draw == 1 else 's'} in {len(display_records)} matches"))
    if not _detail("results", "Show how the model did, match by match"):
        return

    st.markdown(
        f'<p class="section-label" style="margin-top:0.5rem">'
        f'{display_label.replace(chr(8211), "to")} · {len(display_records)} matches</p>',
        unsafe_allow_html=True,
    )

    # ── The bets come first: the strategy is draws, not top-pick accuracy ──
    _render_gw_bets(display_records)
    n_hind = sum(1 for r in display_records if r.get("source", "hindsight") == "hindsight")
    if n_hind:
        st.markdown(
            f'<div class="scan-explainer">{n_hind} of {len(display_records)} matches are graded '
            f'with <b>today\'s model</b>, which has already been refitted on these results, so it '
            f'looks better than it was. From the next matchday the app logs every pre-kickoff '
            f'prediction and grades against that. The bets above always use the price and '
            f'probability recorded when they were placed.</div>', unsafe_allow_html=True)

    # ── Model recap header — story summary above the per-match rows ───────
    _render_gw_recap(display_records)

    _render_gw_records(display_records, display_label)


def _render_gw_bets(records: list[dict]) -> None:
    """Both lines' bets on this gameweek: wins against expected, P&L, CLV."""
    if not records:
        return
    dates = {r["date"] for r in records}
    lines = []
    for name, p, accent in (("Our bets", pf.load_portfolio(), "#7ea2ff"),):
        bets = [b for b in p["bets"] if b.get("type") != "acca"
                and str(b.get("date"))[:10] in dates and b["status"] in ("won", "lost")]
        if not bets:
            continue
        won = sum(1 for b in bets if b["status"] == "won")
        exp = sum(float(b.get("model_prob") or 0) for b in bets)
        pl = sum(float(b.get("profit") or 0) for b in bets)
        clvs = [b["clv"] for b in bets if b.get("clv") is not None]
        med = float(np.median(clvs)) * 100 if clvs else None
        rows = "".join(
            f'<div class="gwb-row"><span>{tb(b["home"], 18)} v {tb(b["away"], 18)}</span>'
            f'<span>{md.MARKET_LABELS.get(b["market"], b["market"])} @{b["odds"]:.2f}</span>'
            f'<span>raw {float(b.get("model_prob") or 0)*100:.0f}%</span>'
            f'<span style="color:{"#00e676" if b["status"] == "won" else "#ff6fa1"};font-weight:800">'
            f'{md.fmt_money(b.get("profit") or 0)}</span></div>' for b in bets)
        lines.append(
            f'<div class="gwb-card"><div class="gwb-head"><span class="ch-lbl" style="color:{accent}">{name}</span>'
            f'<span class="gwb-stat"><b>{won}</b> of {len(bets)} won · model expected <b>{exp:.1f}</b></span>'
            f'<span class="gwb-stat" style="color:{"#00e676" if pl >= 0 else "#ff6fa1"}"><b>{md.fmt_money(pl)}</b></span>'
            f'<span class="gwb-stat">CLV {"–" if med is None else f"{med:+.1f}%"}</span></div>{rows}</div>')
    st.markdown('<p class="section-label">Bets on this gameweek</p>', unsafe_allow_html=True)
    if not lines:
        st.markdown('<div class="scan-explainer">No bets settled on this gameweek.</div>',
                    unsafe_allow_html=True)
        return
    st.markdown('<div class="gwb">' + "".join(lines) + '</div>', unsafe_allow_html=True)


def _render_gw_recap(records: list[dict]) -> None:
    """A 4-block summary banner above the gameweek result cards.
    Tells the model's story for the week: how often it called the right side,
    its biggest correct conviction, its biggest surprise, and average
    confidence on the outcome that actually happened."""
    if not records:
        return

    n_total   = len(records)
    n_correct = sum(1 for r in records if r["correct"])
    win_pct   = (n_correct / n_total * 100) if n_total else 0
    record_col = ("#00e676" if win_pct >= 50 else
                  "#ffd600" if win_pct >= 33 else "#ff6fa1")

    # Average model probability assigned to the outcome that actually occurred
    # — a quick calibration / confidence read for the week.
    avg_conf = sum(r["prob_actual"] for r in records) / n_total
    conf_col = ("#00e676" if avg_conf >= 0.45 else
                "#ffd600" if avg_conf >= 0.34 else "#ff6fa1")

    # Biggest hit — correct prediction with the highest model conviction
    correct_hits = [r for r in records if r["correct"]]
    biggest_hit  = max(correct_hits, key=lambda r: r["prob_actual"]) if correct_hits else None

    # Biggest miss — wrong prediction with the lowest probability assigned to
    # the actual result (i.e. outcome that surprised the model the most)
    wrong = [r for r in records if not r["correct"]]
    biggest_miss = min(wrong, key=lambda r: r["prob_actual"]) if wrong else None

    pred_lbl = {"H": "Home", "D": "Draw", "A": "Away"}

    def _block(icon, label, value_html, sub_html, color="#7c4dff"):
        return (
            f'<div class="gw-recap-block" style="border-left-color:{color}">'
              f'<div class="gw-recap-icon">{icon}</div>'
              f'<div class="gw-recap-lbl">{label}</div>'
              f'<div class="gw-recap-val">{value_html}</div>'
              f'<div class="gw-recap-sub">{sub_html}</div>'
            f'</div>'
        )

    # Build each block
    record_block = _block(
        "✅", "MODEL RECORD",
        f'<span style="color:{record_col}">{n_correct}<span style="color:#b8c0d0">/</span>{n_total}</span>',
        f'{win_pct:.0f}% correct on H/D/A this week',
        record_col,
    )

    if biggest_hit:
        h, a = biggest_hit["home"], biggest_hit["away"]
        _bh_actual = pred_lbl[biggest_hit["actual_ftr"]]
        hit_html = (
            f'<span style="font-size:1.18rem">{tb(h, 28)} <span style="color:#b8c0d0">vs</span> {tb(a, 28)}</span>'
        )
        sub_html = (f'<b style="color:#00e676">{_bh_actual} Win</b> ·  model had '
                    f'<b>{biggest_hit["prob_actual"]*100:.0f}%</b> on the outcome — and it landed')
        hit_block = _block("🎯", "BIGGEST HIT", hit_html, sub_html, "#00e676")
    else:
        hit_block = _block("🎯", "BIGGEST HIT",
                            "<span style='color:#b8c0d0'>—</span>",
                            "no correct calls this week", "#445")

    if biggest_miss:
        h, a = biggest_miss["home"], biggest_miss["away"]
        _miss_actual = pred_lbl[biggest_miss["actual_ftr"]]
        _miss_pred   = pred_lbl[biggest_miss["pred_ftr"]]
        miss_html = (
            f'<span style="font-size:1.18rem">{tb(h, 28)} <span style="color:#b8c0d0">vs</span> {tb(a, 28)}</span>'
        )
        sub_html = (f'model picked <b>{_miss_pred}</b>, actual was '
                    f'<b style="color:#ff6fa1">{_miss_actual}</b> · '
                    f'model only had <b>{biggest_miss["prob_actual"]*100:.0f}%</b> on it')
        miss_block = _block("💥", "BIGGEST MISS", miss_html, sub_html, "#ff4081")
    else:
        miss_block = _block("💥", "BIGGEST MISS",
                             "<span style='color:#b8c0d0'>—</span>",
                             "no surprises this week", "#445")

    conf_block = _block(
        "📊", "AVG CONFIDENCE",
        f'<span style="color:{conf_col}">{avg_conf*100:.0f}%</span>',
        f'mean probability the model gave the<br>result that happened. Higher is sharper',
        conf_col,
    )

    st.markdown(
        '<div class="gw-recap">'
        + record_block + hit_block + miss_block + conf_block +
        '</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 5 — Mock Portfolio
# ─────────────────────────────────────────────────────────────────────────────

def _ev_badge_html(ev_val: float, min_ev: float) -> str:
    if ev_val >= 0.10:
        return f'<span class="ev-tag ev-strong">EV +{ev_val*100:.1f}%</span>'
    elif ev_val >= min_ev:
        return f'<span class="ev-tag ev-mild">EV +{ev_val*100:.1f}%</span>'
    elif ev_val >= 0:
        return f'<span class="ev-tag ev-neutral">EV +{ev_val*100:.1f}%</span>'
    else:
        return f'<span class="ev-tag ev-neg">EV {ev_val*100:.1f}%</span>'


def _hex_to_rgb(hex_str: str) -> str:
    """'#00e676' → '0,230,118'  (string for use in CSS rgba())."""
    hex_str = hex_str.lstrip("#")
    return f"{int(hex_str[0:2], 16)},{int(hex_str[2:4], 16)},{int(hex_str[4:6], 16)}"


def _section_header(title: str, subtitle: str = "") -> None:
    """Visual section header inside settings expanders — vibrant accent + small subtitle."""
    sub = (f'<div style="font-size:0.86rem;color:#b8c0d0;margin-top:0.1rem;'
           f'line-height:1.4">{subtitle}</div>' if subtitle else '')
    st.markdown(
        f'<div style="margin:1.1rem 0 0.6rem 0;padding-top:0.7rem;'
        f'border-top:1px solid #2d3148">'
        f'<div style="font-size:0.86rem;color:#a78bfa;font-weight:700;'
        f'letter-spacing:1px">{title}</div>{sub}</div>',
        unsafe_allow_html=True,
    )


def _render_settings_chip(port: dict, label_prefix: str = "port") -> None:
    """One-line summary of the current live config — surfaces all key params
    above the expander so users see state at a glance without expanding.
    """
    s = port["settings"]
    auto_on = s.get("auto_bet_enabled", False)
    mkts    = s.get("auto_markets", [])
    mkt_str = "+".join(mkts) if mkts else "(none)"
    mp      = int(s.get("min_prob", 0.30) * 100)
    mev     = int(s.get("auto_bet_threshold", s.get("min_ev", 0.40)) * 100)
    kel     = int(s.get("kelly_fraction", 1.0) * 100)
    maxs    = int(s.get("max_stake_pct", 0.33) * 100)
    skip_l  = s.get("skip_late_season", False)
    skip_t  = s.get("skip_home_title_race", False)
    sim     = s.get("use_simultaneous_kelly", False)
    has_u25 = "under25" in (s.get("market_gates") or {})

    chip = lambda txt, color="#2d3148", bg="rgba(124,77,255,0.07)": (
        f'<span style="display:inline-block;padding:0.2rem 0.55rem;'
        f'margin:0.15rem 0.25rem 0.15rem 0;border-radius:14px;'
        f'background:{bg};border:1px solid {color};'
        f'font-size:0.84rem;color:#e8eaf0;letter-spacing:0.3px">{txt}</span>'
    )
    on_chip  = lambda txt: chip(txt, "#00e676", "rgba(0,230,118,0.10)")
    off_chip = lambda txt: chip(txt, "#445",    "rgba(0,0,0,0.18)")
    auto_chip = (chip("🤖 Auto-Bet ON", "#00e676", "rgba(0,230,118,0.14)")
                 if auto_on else chip("🤖 Auto-Bet OFF", "#445", "rgba(0,0,0,0.18)"))

    # Only gates that are ON, in plain words: every chip is something the
    # auto-bet actually checks. The old row listed switched-off filters too
    # and said "Mar-May" for a filter that skips March and April.
    floor = s.get("min_raw_draw_prob")
    dows = s.get("main_banned_dows") or s.get("v2_banned_dows") or []
    mk_words = " + ".join(md.MARKET_LABELS.get(m, m) for m in mkts) or "No markets"
    chips = [chip(f"📊 {mk_words}", "#b39dff", "rgba(124,77,255,0.10)")]
    if floor:
        chips.append(chip(f"Raw draw ≥ {float(floor):.0%}", "#ffd600", "rgba(255,214,0,0.10)"))
    chips += [chip(f"Calibrated ≥ {mp}%"),
              chip(f"EV ≥ {float(s.get('auto_bet_threshold', s.get('min_ev', 0.40))):.1%}"),
              chip(f"{float(s.get('kelly_fraction', 1.0)):g}x Kelly"),
              chip(f"Max stake {maxs}%")]
    if dows:
        chips.append(chip(" and ".join(dows) + " skipped"))
    if skip_l:
        chips.append(chip("Mar and Apr skipped"))
    if skip_t:
        chips.append(chip("Title-race hosts skipped"))
    if s.get("detect_source") == "PS":
        chips.append(chip("Needs a Pinnacle price"))
    if sim:
        chips.append(chip("Same-day stake correction"))
    chips.append(auto_chip)
    st.markdown(
        '<div style="margin:0.4rem 0 0.5rem 0;line-height:1.7">'
        + "".join(chips) + '</div>',
        unsafe_allow_html=True,
    )


# ── Preset configurations ─────────────────────────────────────────────────
# Three named presets for one-click switching. Each is a complete settings
# dict patch — keys not listed are left as-is on the existing portfolio.
SETTINGS_PRESETS = {
    "recommended": {
        "label": "🎯 Recommended", "color": "#7c4dff",
        "tooltip": ("WF-validated optimal · highest OOS profit across 60 random configs. "
                    "Draws + U2.5 with separate gates."),
        "patch": {
            "min_prob": 0.30, "auto_bet_threshold": 0.40, "min_ev": 0.40,
            "kelly_fraction": 1.00, "max_stake_pct": 0.33,
            "auto_markets": ["D", "under25"],
            "skip_late_season": True, "skip_home_title_race": False,
            "use_simultaneous_kelly": True, "use_calibrated_probs": True,
            "market_gates": {"under25": {"min_prob": 0.50, "min_ev": 0.05}},
        },
    },
    "aggressive": {
        "label": "🚀 Aggressive", "color": "#ff4081",
        "tooltip": ("Max upside, more variance. Looser draw gates, larger max stake, "
                    "adds Over 2.5. Higher in-sample profit; less proven OOS."),
        "patch": {
            "min_prob": 0.25, "auto_bet_threshold": 0.35, "min_ev": 0.35,
            "kelly_fraction": 1.00, "max_stake_pct": 0.50,
            "auto_markets": ["D", "under25", "over25"],
            "skip_late_season": True, "skip_home_title_race": False,
            "use_simultaneous_kelly": True, "use_calibrated_probs": True,
            "market_gates": {
                "under25": {"min_prob": 0.50, "min_ev": 0.04},
                "over25":  {"min_prob": 0.50, "min_ev": 0.05},
            },
        },
    },
    "conservative": {
        "label": "🛡️ Conservative", "color": "#00e676",
        "tooltip": ("Sharper edge, fewer bets, lower variance. Half-Kelly base, draws-only, "
                    "tighter max stake, both filters on."),
        "patch": {
            "min_prob": 0.32, "auto_bet_threshold": 0.45, "min_ev": 0.45,
            "kelly_fraction": 0.50, "max_stake_pct": 0.20,
            "auto_markets": ["D"],
            "skip_late_season": True, "skip_home_title_race": True,
            "use_simultaneous_kelly": True, "use_calibrated_probs": True,
            "market_gates": {},
        },
    },
}


def _render_preset_buttons(port: dict, key_prefix: str, save_fn) -> None:
    """One-click preset loader — swaps in a complete validated settings patch."""
    st.markdown(
        '<div style="font-size:0.86rem;color:#a78bfa;font-weight:700;'
        'letter-spacing:1px;margin-bottom:0.4rem">⚡  QUICK PRESETS</div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(len(SETTINGS_PRESETS))
    for col, (preset_key, preset) in zip(cols, SETTINGS_PRESETS.items()):
        with col:
            if st.button(preset["label"],
                         key=f"{key_prefix}_preset_{preset_key}",
                         help=preset["tooltip"],
                         use_container_width=True):
                for k, v in preset["patch"].items():
                    port["settings"][k] = v
                if not port["settings"].get("market_gates"):
                    port["settings"].pop("market_gates", None)
                save_fn(port)
                st.success(f"✅ Applied preset: {preset['label']}")
                st.rerun()
    st.markdown(
        '<div style="font-size:0.84rem;color:#b8c0d0;margin:0.4rem 0 0.7rem 0">'
        'Click a preset to overwrite all settings below in one click. '
        'Bet history and bankroll are preserved.</div>',
        unsafe_allow_html=True,
    )


# ── Backtest presets — set the slider/checkbox session state in one click ──
BACKTEST_PRESETS = {
    "recommended": {
        "label": "🎯 Recommended", "tooltip": "WF-validated D+U2.5 config",
        "values": {
            "minev": 40, "minprob": 30, "kelly": 1.0, "maxstake": 33,
            "skip_late": True, "skip_title": False, "sim": True,
            "odds_src": "B365", "detect_src": "(same as place)",
            "u25_gates": True,
        },
    },
    "aggressive": {
        "label": "🚀 Aggressive", "tooltip": "Looser gates, max stake 50%, more bets",
        "values": {
            "minev": 35, "minprob": 25, "kelly": 1.0, "maxstake": 50,
            "skip_late": True, "skip_title": False, "sim": True,
            "odds_src": "B365", "detect_src": "(same as place)",
            "u25_gates": True,
        },
    },
    "conservative": {
        "label": "🛡️ Conservative", "tooltip": "Sharp edge, half-Kelly, draws-only, both filters",
        "values": {
            "minev": 45, "minprob": 32, "kelly": 0.5, "maxstake": 20,
            "skip_late": True, "skip_title": True, "sim": True,
            "odds_src": "B365", "detect_src": "(same as place)",
            "u25_gates": False,
        },
    },
    "research_ps_max": {
        "label": "🔬 Research (F_PS_Max)", "tooltip": "Detect at Pinnacle, place at Max — best CLV",
        "values": {
            "minev": 40, "minprob": 30, "kelly": 1.0, "maxstake": 33,
            "skip_late": True, "skip_title": False, "sim": True,
            "odds_src": "Max", "detect_src": "PS",
            "u25_gates": True,
        },
    },
}


def _render_backtest_presets(key_prefix: str) -> None:
    """One-click preset loader for backtest sliders — writes to session state then reruns."""
    st.markdown(
        '<div style="font-size:0.86rem;color:#a78bfa;font-weight:700;'
        'letter-spacing:1px;margin:0 0 0.4rem 0">⚡  QUICK PRESETS</div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(len(BACKTEST_PRESETS))
    for col, (preset_key, preset) in zip(cols, BACKTEST_PRESETS.items()):
        with col:
            if st.button(preset["label"],
                         key=f"{key_prefix}_bt_preset_{preset_key}",
                         help=preset["tooltip"],
                         use_container_width=True):
                for slot, val in preset["values"].items():
                    st.session_state[f"{key_prefix}_{slot}"] = val
                st.rerun()
    st.markdown(
        '<div style="font-size:0.84rem;color:#b8c0d0;margin:0.4rem 0 0.7rem 0">'
        'Click a preset to set all sliders below in one click.</div>',
        unsafe_allow_html=True,
    )


def _render_clv_trend(port: dict, key_prefix: str = "") -> None:
    """Rolling CLV panel — last 5/10/20 medians + sparkline + edge-status banner.

    Surfaces the most actionable signal: is our edge alive RIGHT NOW, or has the
    market caught up? CLV stabilises in ~50 bets but the rolling window flags
    drift much earlier than aggregate medians do.
    """
    rolling = pf.clv_rolling(port, windows=(5, 10, 20))
    if rolling["alert"] == "insufficient":
        return  # not enough tagged bets to show anything useful

    st.markdown(
        '<div style="margin-top:0.9rem;font-size:0.86rem;letter-spacing:2px;'
        'color:#a78bfa;font-weight:700;text-transform:uppercase">'
        'CLV TREND · last N bets</div>',
        unsafe_allow_html=True,
    )

    col_specs = []
    for w in (5, 10, 20):
        wd = rolling["windows"].get(w)
        if wd is None:
            col_specs.append((f"—", f"LAST {w}", "#445", "—"))
            continue
        med = wd["median"] * 100
        col = "#00e676" if med >= 1.0 else ("#ffd600" if med >= 0 else "#ff6fa1")
        col_specs.append((f"{med:+.2f}%", f"LAST {w}", col, f"{wd['pct_pos']:.0f}% pos"))

    cols = st.columns(3)
    for c, (val, label, color, sub) in zip(cols, col_specs):
        with c:
            st.markdown(
                f'<div style="background:#1a1d27;border:1px solid #2d3148;'
                f'border-radius:8px;padding:0.75rem 1rem">'
                f'<div style="font-size:1.4rem;font-weight:700;color:{color};'
                f'line-height:1.1">{val}</div>'
                f'<div style="font-size:0.84rem;color:#c9d0dc;letter-spacing:2px;'
                f'margin-top:0.25rem">{label}  <span style="color:#b8c0d0">·  {sub}</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Sparkline of all CLVs over time (rolling-mean smoothed for clarity)
    series = rolling["series"]
    if len(series) >= 5:
        clvs_pct = [c * 100 for _, c in series]
        # Rolling-5 mean for the sparkline so it's readable
        roll = []
        for i in range(len(clvs_pct)):
            start = max(0, i - 4)
            roll.append(sum(clvs_pct[start:i+1]) / (i - start + 1))
        fig = go.Figure()
        fig.add_hline(y=0, line_color="rgba(255,255,255,0.15)", line_dash="dot")
        fig.add_trace(go.Scatter(
            x=list(range(1, len(roll) + 1)), y=roll,
            mode="lines", line=dict(color="#7c4dff", width=2),
            fill="tozeroy", fillcolor="rgba(124,77,255,0.10)",
            hovertemplate="Bet %{x}: %{y:+.2f}% (5-bet rolling avg)<extra></extra>",
        ))
        fig.update_layout(
            **{k: v for k, v in DARK.items() if k != "margin"},
            height=140, margin=dict(t=8, b=8, l=0, r=0),
            xaxis=dict(title="bet # (chronological)", gridcolor="rgba(255,255,255,0.04)",
                       title_font=dict(size=10), tickfont=dict(size=9)),
            yaxis=dict(title="CLV % (rolling 5)", gridcolor="rgba(255,255,255,0.04)",
                       title_font=dict(size=10), tickfont=dict(size=9), zeroline=False),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True,
                        key=f"clv_spark_{key_prefix}_{len(series)}")

    # Edge-status banner
    alert = rolling["alert"]
    msg, color = {
        "ok":    ("✅  Edge looks alive — recent median CLV positive. Keep auto-bet running.",     "#00e676"),
        "watch": ("⚠️  Watch — recent CLV near zero. Edge is marginal; another 5-10 bets will tell.", "#ffd600"),
        "drift": ("🚨  Drift — recent median CLV is negative. Edge has narrowed or reversed; "
                  "consider pausing auto-bet and reviewing.",                                       "#ff4081"),
    }.get(alert, ("", "#445"))
    if msg:
        st.markdown(
            f'<div style="padding:0.6rem 1rem;margin-top:0.5rem;'
            f'background:rgba(124,77,255,0.04);border-left:3px solid {color};'
            f'border-radius:6px;font-size:0.8rem;color:#e8eaf0">{msg}</div>',
            unsafe_allow_html=True,
        )


def _elo_sparkline_svg(values: list[float], width: int = 110, height: int = 36,
                        color: str = "#7c4dff") -> str:
    """Tiny SVG sparkline for a list of Elo values (chronological).
    Returns an inline SVG string with a polyline + endpoint dot.
    """
    if not values or len(values) < 2:
        return f'<svg width="{width}" height="{height}"><text x="4" y="{height//2+4}" fill="#445" font-size="10">no data</text></svg>'
    vmin, vmax = min(values), max(values)
    span = max(vmax - vmin, 1.0)
    # Pad y by 15% so endpoints don't sit on the edges
    pad = 6
    n = len(values)
    pts = []
    for i, v in enumerate(values):
        x = int((i / (n - 1)) * (width - 2 * pad)) + pad
        y = int((1.0 - (v - vmin) / span) * (height - 2 * pad)) + pad
        pts.append(f"{x},{y}")
    polyline = " ".join(pts)
    last_x, last_y = pts[-1].split(",")
    rising = values[-1] >= values[0]
    line_col = "#00e676" if rising else "#ff6fa1"
    fill_col = "rgba(0,230,118,0.10)" if rising else "rgba(255,64,129,0.10)"
    # Build a closed area for fill underneath the line
    area_pts = polyline + f" {width-pad},{height-pad} {pad},{height-pad}"
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<polyline points="{area_pts}" fill="{fill_col}" stroke="none" />'
        f'<polyline points="{polyline}" fill="none" stroke="{line_col}" stroke-width="2" '
        f'stroke-linejoin="round" stroke-linecap="round" />'
        f'<circle cx="{last_x}" cy="{last_y}" r="2.5" fill="{line_col}" />'
        f'</svg>'
    )


def tab_elo(df: pd.DataFrame, teams: list) -> None:
    """Live Elo table — current rating + week delta + form % over last 5 + sparkline."""
    from data import _compute_elo_series

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    max_date = df["Date"].max()

    # Full Elo trajectory across all data
    records, current_elo = _compute_elo_series(df)
    records["Date"] = pd.to_datetime(records["Date"])

    # Snapshot: Elo as of one week ago (filter df to ≤ max_date − 7d, recompute)
    cutoff_week = max_date - pd.Timedelta(days=7)
    df_week_ago = df[df["Date"] <= cutoff_week]
    _, elo_week_ago = _compute_elo_series(df_week_ago) if not df_week_ago.empty else ({}, {})

    # Per-team: collect their last 5 PRE-MATCH Elos (chronological) + last 5 results
    rows = []
    for team in teams:
        team_records = records[
            (records["HomeTeam"] == team) | (records["AwayTeam"] == team)
        ].sort_values("Date")
        if len(team_records) == 0:
            continue
        elo_series = []
        for _, r in team_records.iterrows():
            elo_series.append(r["home_elo"] if r["HomeTeam"] == team else r["away_elo"])
        # Append the post-final-match Elo so the sparkline ends at "current"
        elo_series.append(current_elo.get(team, 1500.0))
        last_5 = elo_series[-6:]  # 5 pre-match + 1 post = 6 points total

        cur     = current_elo.get(team, 1500.0)
        wk_ago  = elo_week_ago.get(team, cur)
        delta_w = cur - wk_ago
        # 5-game form: % change from 5 matches ago to current
        five_ago = elo_series[-6] if len(elo_series) >= 6 else elo_series[0]
        form_pct = (cur - five_ago) / five_ago * 100 if five_ago else 0.0

        rows.append({
            "team":     team,
            "elo":      cur,
            "delta_w":  delta_w,
            "form_pct": form_pct,
            "spark":    last_5,
        })

    rows.sort(key=lambda r: r["elo"], reverse=True)
    if not rows:
        st.warning("No Elo data available — check the match dataset.")
        return

    _scene(scenes.podium(
        [(r["team"], f"{r['elo']:.0f}", f"rating, {r['delta_w']:+.0f} this week") for r in rows[:3]],
        _BADGE_URL, floodlights.load_faces(), "The strongest teams right now"))

    # ── Table styling ──────────────────────────────────────────────────
    st.markdown("""
    <style>
    .elo-row {
        display: grid;
        grid-template-columns: 40px 56px 1.6fr 1.1fr 1.1fr 1.1fr 130px;
        gap: 1rem;
        align-items: center;
        padding: 0.7rem 1rem;
        border-bottom: 1px solid #1a1d27;
        transition: background-color 0.18s ease;
    }
    .elo-row:hover { background: rgba(124,77,255,0.06); }
    .elo-row.header {
        font-size: 0.8rem; letter-spacing: 2px; color: #b8c0d0;
        font-weight: 700; text-transform: uppercase;
        border-bottom: 1px solid #2d3148;
    }
    .elo-rank   { font-size: 1rem; font-weight: 700; color: #b8c0d0; text-align: right; }
    .elo-rank.top    { color: #00e676; }
    .elo-rank.bottom { color: #ff6fa1; }
    .elo-badge img   { width: 40px; height: 40px; object-fit: contain;
                       filter: drop-shadow(0 2px 4px rgba(0,0,0,0.4)); transition: transform 0.18s; }
    .elo-row:hover .elo-badge img { transform: scale(1.12); }
    .elo-team        { font-size: 0.96rem; font-weight: 600; color: #e8eaf0; }
    .elo-value       { font-size: 1.1rem; font-weight: 700; color: #e8eaf0;
                       font-variant-numeric: tabular-nums; }
    .elo-delta       { font-size: 0.86rem; font-weight: 600;
                       font-variant-numeric: tabular-nums; }
    .elo-up   { color: #00e676; }
    .elo-down { color: #ff6fa1; }
    .elo-flat { color: #b8c0d0; }
    .elo-spark { line-height: 0; }

    @media (max-width: 900px) {
        .elo-row {
            grid-template-columns: 30px 44px 1fr 80px 70px;
            gap: 0.5rem; padding: 0.55rem 0.7rem;
        }
        .elo-row > :nth-child(6),
        .elo-row > :nth-child(7) { display: none; }
        .elo-row.header { font-size: 0.8rem; letter-spacing: 1.2px; }
        .elo-team { font-size: 0.86rem; }
        .elo-badge img { width: 32px; height: 32px; }
    }
    @media (max-width: 600px) {
        .elo-row {
            grid-template-columns: 26px 36px 1fr 64px;
            gap: 0.4rem; padding: 0.5rem 0.55rem;
        }
        .elo-row > :nth-child(5),
        .elo-row > :nth-child(6),
        .elo-row > :nth-child(7) { display: none; }
        .elo-team { font-size: 0.82rem; }
        .elo-badge img { width: 28px; height: 28px; }
    }
    </style>
    """, unsafe_allow_html=True)

    # ── Header row ──────────────────────────────────────────────────────
    st.markdown(
        '<div class="elo-row header">'
        '<div>#</div>'
        '<div></div>'
        '<div>Team</div>'
        '<div>Elo</div>'
        '<div>Δ Week</div>'
        '<div>Form (5g)</div>'
        '<div>Trajectory</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # ── Body rows ───────────────────────────────────────────────────────
    n_rows = len(rows)
    for i, r in enumerate(rows):
        rank = i + 1
        rank_cls = "top" if rank <= 4 else ("bottom" if rank > n_rows - 3 else "")
        # Delta this week
        if r["delta_w"] >  0.5:  d_cls, d_arrow = "elo-up",   "▲"
        elif r["delta_w"] < -0.5: d_cls, d_arrow = "elo-down", "▼"
        else:                     d_cls, d_arrow = "elo-flat", "→"
        # Form
        if r["form_pct"] >  0.1:  f_cls, f_arrow = "elo-up",   "▲"
        elif r["form_pct"] < -0.1: f_cls, f_arrow = "elo-down", "▼"
        else:                     f_cls, f_arrow = "elo-flat", "→"
        spark = _elo_sparkline_svg(r["spark"])

        badge_url = _BADGE_URL.get(r["team"], "")
        badge_img = (f'<img class="team-badge" src="{badge_url}" alt="{r["team"]}">'
                     if badge_url else '<span style="color:#b8c0d0">—</span>')
        st.markdown(
            f'<div class="elo-row">'
            f'<div class="elo-rank {rank_cls}">{rank}</div>'
            f'<div class="elo-badge">{badge_img}</div>'
            f'<div class="elo-team">{r["team"]}</div>'
            f'<div class="elo-value">{r["elo"]:.0f}</div>'
            f'<div class="elo-delta {d_cls}">{d_arrow} {abs(r["delta_w"]):.0f}</div>'
            f'<div class="elo-delta {f_cls}">{f_arrow} {abs(r["form_pct"]):.2f}%</div>'
            f'<div class="elo-spark">{spark}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── Footer note ─────────────────────────────────────────────────────
    st.markdown(
        '<div style="margin-top:1rem;font-size:0.86rem;color:#b8c0d0;line-height:1.6">'
        'Elo computed from full PL match history (2021-22 onwards). K-factor 32, '
        'home advantage 100 pts. Δ Week = current Elo − Elo seven days ago. '
        'Form (5g) = % change in Elo over the last 5 league matches.'
        '</div>',
        unsafe_allow_html=True,
    )


def tab_team_deepdive(df, df_features, dc_r, dc_draw_r, xgb_m, feat_cols,
                      draw_xgb_m, draw_fc, teams, elo_dict):
    """All-data-on-one-team view. Picker → big hero → fixtures, results,
    Elo trajectory, portfolio bets involving the team, lifetime CLV."""
    from data import _compute_elo_series

    # ── Team picker ──────────────────────────────────────────────────────
    default = "Arsenal" if "Arsenal" in teams else teams[0]
    pick_col1, pick_col2 = st.columns([3, 1])
    with pick_col1:
        sel = st.selectbox("Team", teams,
                           index=teams.index(default) if default in teams else 0,
                           key="td_team", label_visibility="collapsed")
    if not sel:
        return

    # ── Pre-compute the building blocks ──────────────────────────────────
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    # Elo trajectory
    records, current_elo = _compute_elo_series(df)
    records["Date"] = pd.to_datetime(records["Date"])
    elo_now = current_elo.get(sel, 1500.0)
    team_recs = records[
        (records["HomeTeam"] == sel) | (records["AwayTeam"] == sel)
    ].sort_values("Date")
    elo_series = []
    for _, r in team_recs.iterrows():
        elo_series.append(r["home_elo"] if r["HomeTeam"] == sel else r["away_elo"])
    elo_series.append(elo_now)
    elo_form_5g = elo_series[-6:] if len(elo_series) >= 6 else elo_series
    delta_5g = (elo_form_5g[-1] - elo_form_5g[0]) if len(elo_form_5g) >= 2 else 0

    # Current league position + points
    try:
        table_df = get_current_table(df)
        team_row = table_df[table_df["Team"] == sel]
        if len(team_row):
            cur_pos    = int(team_row.index[0]) + 1
            cur_pts    = int(team_row.iloc[0]["Pts"])
            cur_played = int(team_row.iloc[0]["Played"])
            cur_gd     = int(team_row.iloc[0].get("GD", 0))
        else:
            cur_pos = cur_pts = cur_played = cur_gd = 0
    except Exception:
        cur_pos = cur_pts = cur_played = cur_gd = 0

    # Last 5 results
    last5 = team_recs.tail(5)
    last5_results = []
    for _, r in last5.iterrows():
        is_home = r["HomeTeam"] == sel
        opp = r["AwayTeam"] if is_home else r["HomeTeam"]
        # Find actual result
        actual = df[(df["Date"] == r["Date"]) & (df["HomeTeam"] == r["HomeTeam"]) &
                    (df["AwayTeam"] == r["AwayTeam"])]
        if len(actual) == 0:
            continue
        a = actual.iloc[0]
        ftr = a["FTR"]
        won = (is_home and ftr == "H") or (not is_home and ftr == "A")
        drew = ftr == "D"
        result_lbl = "W" if won else ("D" if drew else "L")
        score = f"{int(a['FTHG'])}-{int(a['FTAG'])}"
        last5_results.append({
            "date":  r["Date"].strftime("%-d %b %y"),
            "opp":   opp,
            "venue": "H" if is_home else "A",
            "score": score,
            "result": result_lbl,
        })

    # Upcoming fixtures involving this team
    try:
        all_fixtures = fetch_upcoming_fixtures(lookahead_days=45)
    except Exception:
        all_fixtures = []
    team_fixtures = [f for f in all_fixtures if sel in (f.get("home"), f.get("away"))][:8]

    # Predictions for upcoming fixtures
    fixture_predictions = []
    for fix in team_fixtures:
        h, a = fix["home"], fix["away"]
        if h not in teams or a not in teams:
            continue
        try:
            hs  = get_current_stats(df, h, elo_dict=elo_dict)
            as_ = get_current_stats(df, a, elo_dict=elo_dict)
            _, _, blended = full_predict(h, a, dc_r, dc_draw_r, xgb_m, feat_cols,
                                          draw_xgb_m, draw_fc, hs, as_)
        except Exception:
            continue
        fixture_predictions.append({
            "date": fix["date"],
            "home": h, "away": a,
            "is_home": h == sel,
            "p_h": blended["home_win"],
            "p_d": blended["draw"],
            "p_a": blended["away_win"],
        })

    # Portfolio bets involving this team
    try:
        main_p = pf.load_portfolio()
    except Exception:
        main_p = {"bets": []}

    def _team_bets(p_bets):
        return [b for b in p_bets
                if b.get("type") != "acca"
                and (b.get("home") == sel or b.get("away") == sel)]
    main_bets = _team_bets(main_p.get("bets", []))
    all_bets  = [(b, "Main") for b in main_bets]

    # Lifetime stats
    settled_bets = [(b, src) for b, src in all_bets if b["status"] in ("won", "lost")]
    n_won  = sum(1 for b, _ in settled_bets if b["status"] == "won")
    n_lost = len(settled_bets) - n_won
    total_pl = sum((b.get("profit") or 0) for b, _ in settled_bets)
    clv_vals = [b["clv"] for b, _ in settled_bets if b.get("clv") is not None]
    median_clv = (np.median(clv_vals) * 100) if clv_vals else None
    pending_bets_team = [(b, src) for b, src in all_bets if b["status"] == "pending"]

    _ord = "th" if 10 <= cur_pos % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(cur_pos % 10, "th")
    _scene(scenes.club(sel, f"{cur_pos}{_ord}, {cur_pts} points from {cur_played}. Goal difference {cur_gd:+d}. Rating {elo_now:.0f}.",
                       [r["result"] for r in last5_results], _BADGE_URL, floodlights.load_faces()))

    # ── Last 5 results strip ─────────────────────────────────────────────
    if last5_results:
        st.markdown('<p class="section-label">RECENT FORM (LAST 5)</p>',
                    unsafe_allow_html=True)
        chips = []
        for r in last5_results:
            res_col = "#00e676" if r["result"] == "W" else ("#ffd600" if r["result"] == "D" else "#ff6fa1")
            opp_url = _BADGE_URL.get(r["opp"], "")
            opp_badge = (f'<img class="team-badge" src="{opp_url}" '
                         f'style="width:34px;height:34px" />' if opp_url else "")
            chips.append(
                f'<div class="td-result-chip">'
                f'<div class="td-result-circle" style="background:rgba({_hex_to_rgb(res_col)},0.15);'
                f'border-color:{res_col};color:{res_col}">{r["result"]}</div>'
                f'<div class="td-result-meta">'
                f'<div class="td-result-score">{r["score"]}</div>'
                f'<div class="td-result-opp">{r["venue"]} vs {r["opp"]}</div>'
                f'<div class="td-result-date">{r["date"]}</div>'
                f'</div>'
                f'{opp_badge}'
                f'</div>'
            )
        st.markdown('<div class="td-results-row">' + ''.join(chips) + '</div>',
                    unsafe_allow_html=True)

    # ── Upcoming fixtures with predictions ───────────────────────────────
    # The next matchday uses the shared card (model v market, verdicts);
    # fixtures beyond it keep the compact bar below.
    _md_state = matchday_state(df, dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m,
                               draw_fc, teams, elo_dict)
    _next_q = [q for q in _md_state["preds"] if sel in (q["home"], q["away"])]
    if _next_q:
        st.markdown('<p class="section-label">NEXT MATCH · MODEL AND MARKET</p>',
                    unsafe_allow_html=True)
        for q in _next_q:
            _fixture_card(q, _md_state, key="td")
        _shown = {(q["home"], q["away"]) for q in _next_q}
        fixture_predictions = [fp for fp in fixture_predictions
                               if (fp["home"], fp["away"]) not in _shown]
    if fixture_predictions:
        st.markdown('<p class="section-label">LATER FIXTURES · MODEL PREDICTIONS</p>',
                    unsafe_allow_html=True)
        for fp in fixture_predictions:
            h, a = fp["home"], fp["away"]
            h_pct = round(fp["p_h"] * 100, 1)
            d_pct = round(fp["p_d"] * 100, 1)
            a_pct = round(fp["p_a"] * 100, 1)
            try:
                date_str = fp["date"].strftime("%a %-d %b")
            except Exception:
                date_str = ""

            # Model verdict for this team
            if fp["is_home"]:
                team_p = fp["p_h"]
                opp_p  = fp["p_a"]
            else:
                team_p = fp["p_a"]
                opp_p  = fp["p_h"]
            if team_p > 0.5:    verdict = "FAVOURED"; v_col = "#00e676"
            elif team_p > 0.35: verdict = "EVEN";     v_col = "#ffd600"
            else:               verdict = "UNDERDOG"; v_col = "#ff4081"

            st.markdown(f"""
            <div class="td-fix-card">
              <div class="td-fix-top">
                <span class="td-fix-date">📅 {date_str}</span>
                <span class="td-fix-verdict" style="color:{v_col};border-color:{v_col}55;background:rgba({_hex_to_rgb(v_col)},0.10)">{verdict} · {team_p*100:.0f}%</span>
              </div>
              <div class="td-fix-row">
                <div class="fixture-team-name fixture-team-home">{tb(h, 44)}</div>
                <div class="fixture-prob-bar" style="height:38px">
                  <div class="bar-home" style="width:{h_pct}%">{h_pct:.0f}%</div>
                  <div class="bar-draw" style="width:{d_pct}%">{d_pct:.0f}%</div>
                  <div class="bar-away" style="width:{a_pct}%">{a_pct:.0f}%</div>
                </div>
                <div class="fixture-team-name fixture-team-away">{tb(a, 44)}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)
    elif not _next_q:
        st.markdown(
            '<div style="padding:1rem;color:#c9d0dc;text-align:center">'
            'No upcoming fixtures found in the next 45 days.</div>',
            unsafe_allow_html=True,
        )

    # ── Portfolio history involving this team ────────────────────────────
    if all_bets:
        st.markdown('<p class="section-label">PORTFOLIO BETS · ALL-TIME</p>',
                    unsafe_allow_html=True)
        # Stats row
        clv_col = "#00e676" if (median_clv or 0) >= 1 else (
                  "#ffd600" if (median_clv or 0) >= 0 else "#ff6fa1")
        pl_col  = "#00e676" if total_pl >= 0 else "#ff6fa1"
        clv_html = f'{median_clv:+.2f}%' if median_clv is not None else '—'
        st.markdown(f"""
        <div class="td-portfolio-stats">
          <div class="td-stat-card">
            <div class="td-stat-lbl">SETTLED</div>
            <div class="td-stat-val">{n_won}<span style="color:#b8c0d0">/{len(settled_bets)}</span></div>
            <div class="td-stat-sub">{n_won} won · {n_lost} lost</div>
          </div>
          <div class="td-stat-card">
            <div class="td-stat-lbl">P&amp;L</div>
            <div class="td-stat-val" style="color:{pl_col}">{md.fmt_money(total_pl)}</div>
            <div class="td-stat-sub">all bets</div>
          </div>
          <div class="td-stat-card">
            <div class="td-stat-lbl">MEDIAN CLV</div>
            <div class="td-stat-val" style="color:{clv_col}">{clv_html}</div>
            <div class="td-stat-sub">{len(clv_vals)} tagged bet{'s' if len(clv_vals) != 1 else ''}</div>
          </div>
          <div class="td-stat-card">
            <div class="td-stat-lbl">PENDING</div>
            <div class="td-stat-val">{len(pending_bets_team)}</div>
            <div class="td-stat-sub">£{sum(b["stake"] for b, _ in pending_bets_team):,.0f} at risk</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Bet list (newest first)
        bet_rows = []
        for b, src in sorted(all_bets,
                             key=lambda x: x[0].get("date") or x[0].get("placed_at") or "",
                             reverse=True):
            try:
                d = pd.to_datetime(b.get("date") or b.get("placed_at"))
                date_short = d.strftime("%-d %b %y")
            except Exception:
                date_short = (b.get("date") or "")[:10]
            opp = b["away"] if b["home"] == sel else b["home"]
            venue = "H" if b["home"] == sel else "A"
            status = b["status"]
            if status == "won":      result_html = '<span class="td-bet-status td-won">✅ Won</span>'
            elif status == "lost":   result_html = '<span class="td-bet-status td-lost">❌ Lost</span>'
            else:                    result_html = '<span class="td-bet-status td-pend">⏳ Pending</span>'
            profit = b.get("profit") or 0
            if status == "pending":  pl_str = "—"
            else:
                pl_str = md.fmt_money(profit)
            pl_color = "#00e676" if profit > 0 else ("#ff6fa1" if profit < 0 else "#c9d0dc")
            bet_rows.append(
                f'<div class="td-bet-row">'
                f'<div class="td-bet-date">{date_short}</div>'
                f'<div class="td-bet-port">{src}</div>'
                f'<div class="td-bet-match">{venue} vs {opp}</div>'
                f'<div class="td-bet-sel">{b.get("selection", "")}</div>'
                f'<div class="td-bet-odds">{b.get("odds", 0):.2f}</div>'
                f'<div class="td-bet-stake">£{b.get("stake", 0):,.0f}</div>'
                f'<div class="td-bet-result">{result_html}</div>'
                f'<div class="td-bet-pl" style="color:{pl_color}">{pl_str}</div>'
                f'</div>'
            )
        header = (
            '<div class="td-bet-row td-bet-header">'
            '<div>DATE</div><div>WHERE</div><div>OPPONENT</div>'
            '<div>SELECTION</div><div>ODDS</div><div>STAKE</div>'
            '<div>RESULT</div><div>P&amp;L</div></div>'
        )
        st.markdown(
            '<div class="td-bet-table">' + header + ''.join(bet_rows) + '</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="padding:1rem;color:#c9d0dc;text-align:center;font-size:0.96rem">'
            f'No portfolio bets involving {sel} yet.</div>',
            unsafe_allow_html=True,
        )


def _render_bankroll_chart(port: dict, pending_bets: list, bankroll: float, *,
                           now_label: str = "NOW",
                           season_marks: list | None = None,
                           chart_key: str = "br_chart") -> None:
    """Main portfolio's bankroll line: fills around the start, win/loss markers,
    Peak/Low/NOW chips, and the pending-bet projection when there are pending
    bets. `now_label` reads FINAL for a closed season; `season_marks` draws
    season boundaries on the all-time view."""
    history = pf.bankroll_history(port)
    init_br = port["initial_bankroll"]
    if len(history) > 1:
        y_vals  = history["bankroll"].tolist()
        x_vals  = list(range(len(y_vals)))
        labels  = history["match"].tolist()
    else:
        # No settled bets yet — show starting bankroll + pending stakes
        y_vals = [init_br]
        labels = ["Start"]
        running = init_br
        for pb in sorted(pending_bets, key=lambda b: b.get("placed_at", "")):
            running -= pb["stake"]
            y_vals.append(round(running, 2))
            if pb.get("type") == "acca":
                lbl = f"ACCA £{pb['stake']:.0f}"
            else:
                lbl = f"{pb.get('selection', '?')} £{pb['stake']:.0f}"
            labels.append(lbl)
        if pending_bets:
            best_return = running + sum(
                pb["stake"] * pb["odds"] for pb in pending_bets
            )
            y_vals.append(round(best_return, 2))
            labels.append("If all win")
        x_vals = list(range(len(y_vals)))

    line_col = "#00e676" if y_vals[-1] >= init_br else "#ff6fa1"
    fig_br = go.Figure()

    if len(history) > 1:
        # ── Red/green fill zones around the initial-bankroll baseline ──
        # Insert interpolated points wherever the bankroll line CROSSES the
        # baseline. Without this, fills bleed past the actual line because
        # Plotly draws straight segments between data points.
        x_exp: list[float] = [x_vals[0]]
        y_exp: list[float] = [y_vals[0]]
        for i in range(1, len(y_vals)):
            y_prev, y_cur = y_vals[i - 1], y_vals[i]
            # Sign change relative to baseline → insert crossing point
            if (y_prev - init_br) * (y_cur - init_br) < 0:
                t = (init_br - y_prev) / (y_cur - y_prev)
                x_cross = x_vals[i - 1] + t * (x_vals[i] - x_vals[i - 1])
                x_exp.append(x_cross); y_exp.append(init_br)
            x_exp.append(x_vals[i]); y_exp.append(y_cur)

        y_up = [max(v, init_br) for v in y_exp]
        y_dn = [min(v, init_br) for v in y_exp]
        baseline = [init_br] * len(y_exp)

        # Baseline (invisible anchor for green fill)
        fig_br.add_trace(go.Scatter(
            x=x_exp, y=baseline,
            mode="lines", line=dict(width=0, color="rgba(0,0,0,0)"),
            hoverinfo="skip", showlegend=False,
        ))
        # Green: from baseline up to bankroll curve where bankroll ≥ baseline
        fig_br.add_trace(go.Scatter(
            x=x_exp, y=y_up,
            mode="lines", line=dict(width=0, color="rgba(0,0,0,0)"),
            fill="tonexty", fillcolor="rgba(0,230,118,0.22)",
            hoverinfo="skip", showlegend=False,
        ))
        # Baseline again (anchor for red fill)
        fig_br.add_trace(go.Scatter(
            x=x_exp, y=baseline,
            mode="lines", line=dict(width=0, color="rgba(0,0,0,0)"),
            hoverinfo="skip", showlegend=False,
        ))
        # Red: from baseline down to bankroll curve where bankroll ≤ baseline
        fig_br.add_trace(go.Scatter(
            x=x_exp, y=y_dn,
            mode="lines", line=dict(width=0, color="rgba(0,0,0,0)"),
            fill="tonexty", fillcolor="rgba(255,64,129,0.22)",
            hoverinfo="skip", showlegend=False,
        ))

        # Baseline line on top of fills
        fig_br.add_hline(
            y=init_br, line_color="rgba(255,255,255,0.30)", line_dash="dot",
            annotation_text=f"Start £{init_br:,.0f}",
            annotation_font=dict(color="#c9d0dc", size=14, family="Inter"),
            annotation_position="top left",
        )

        # Main bankroll line with direction arrows per bet
        # (triangle-up = win / bankroll rose, triangle-down = loss / fell)
        deltas = [0.0] + [y_vals[i] - y_vals[i - 1] for i in range(1, len(y_vals))]
        marker_symbols = ["circle"] + [
            "triangle-up" if d > 0 else ("triangle-down" if d < 0 else "circle-open")
            for d in deltas[1:]
        ]
        marker_colors = ["#8892a4"] + [
            "#00e676" if d > 0 else ("#ff6fa1" if d < 0 else "#c9d0dc")
            for d in deltas[1:]
        ]
        marker_sizes = [0] + [13 if d != 0 else 6 for d in deltas[1:]]
        # Hover label tells you won/lost and delta
        hover_texts = ["Start"] + [
            ("▲ WON "  + f"+£{d:,.2f}") if d > 0 else
            ("▼ LOST " + f"−£{abs(d):,.2f}") if d < 0 else
            "No change"
            for d in deltas[1:]
        ]

        # Soft halo line beneath the main line for a subtle glow effect
        fig_br.add_trace(go.Scatter(
            x=x_vals, y=y_vals,
            mode="lines",
            line=dict(color=f"rgba({_hex_to_rgb(line_col)},0.30)", width=10),
            hoverinfo="skip", showlegend=False,
        ))
        fig_br.add_trace(go.Scatter(
            x=x_vals, y=y_vals,
            mode="lines+markers",
            line=dict(color=line_col, width=3.5, shape="linear"),
            marker=dict(
                symbol=marker_symbols,
                size=marker_sizes,
                color=marker_colors,
                line=dict(color="#0a0e1a", width=1.5),
            ),
            text=hover_texts,
            hovertemplate=("<b>Bet %{x}</b><br>%{text}<br>"
                           "<b style='font-size:14px'>Bankroll £%{y:,.2f}</b><extra></extra>"),
            hoverlabel=dict(
                bgcolor="#1a1d27",
                bordercolor=line_col,
                font=dict(size=14, family="Inter", color="#e8eaf0"),
            ),
            showlegend=False,
        ))

        # ── Peak / trough / current annotations ───────────────────────
        peak_idx   = int(np.argmax(y_vals))
        trough_idx = int(np.argmin(y_vals))
        # Peak marker (only annotate if it's not the start AND meaningfully above start)
        # When the peak is the latest bet or sits just behind it, the NOW
        # badge covers that spot; a second chip there made the labels pile up.
        # ~850px of plot width, so each bet is 850/n px wide.
        _peak_near_now = (len(y_vals) - 1 - peak_idx) * 850 / max(len(y_vals), 1) < 170
        if peak_idx > 0 and not _peak_near_now and y_vals[peak_idx] > init_br * 1.05:
            fig_br.add_annotation(
                x=x_vals[peak_idx], y=y_vals[peak_idx],
                text=f"<b>Peak</b><br>£{y_vals[peak_idx]:,.0f}",
                showarrow=True, arrowhead=2, arrowcolor="#00e676",
                arrowsize=1.2, arrowwidth=1.5,
                ax=0, ay=-38,
                font=dict(size=12, color="#00e676", family="Inter"),
                bgcolor="rgba(0,230,118,0.10)",
                bordercolor="rgba(0,230,118,0.4)",
                borderpad=4, borderwidth=1,
            )
        if trough_idx > 0 and y_vals[trough_idx] < init_br * 0.95 and trough_idx != peak_idx:
            fig_br.add_annotation(
                x=x_vals[trough_idx], y=y_vals[trough_idx],
                text=f"<b>Low</b><br>£{y_vals[trough_idx]:,.0f}",
                showarrow=True, arrowhead=2, arrowcolor="#ff4081",
                arrowsize=1.2, arrowwidth=1.5,
                ax=0, ay=38,
                font=dict(size=12, color="#ff4081", family="Inter"),
                bgcolor="rgba(255,64,129,0.10)",
                bordercolor="rgba(255,64,129,0.4)",
                borderpad=4, borderwidth=1,
            )
        # Current bankroll badge. With pending bets the projection lines and
        # their chips own the space to the right, so NOW moves up-left or
        # down-left with a pointer, away from the line coming into it.
        if pending_bets:
            _ax, _ay = now_badge_offset(
                rising=len(y_vals) < 2 or y_vals[-1] >= y_vals[-2])
            fig_br.add_annotation(
                x=x_vals[-1], y=y_vals[-1],
                text=f"<b>{now_label} · £{y_vals[-1]:,.0f}</b>",
                showarrow=True, ax=_ax, ay=_ay, arrowcolor=line_col,
                arrowwidth=1.5, arrowhead=0, xanchor="right",
                font=dict(size=14, color="#fff", family="Inter"),
                bgcolor=line_col, bordercolor=line_col,
                borderpad=8, borderwidth=2,
            )
        else:
            fig_br.add_annotation(
                x=x_vals[-1], y=y_vals[-1],
                text=f"<b>{now_label} · £{y_vals[-1]:,.0f}</b>",
                showarrow=False, xshift=15,
                font=dict(size=14, color="#fff", family="Inter"),
                bgcolor=line_col,
                bordercolor=line_col,
                borderpad=8, borderwidth=2,
                xanchor="left",
            )

        # ── Pending bets projection ───────────────────────────────────
        # Three dotted forks extending from the LAST SETTLED bet point:
        #   - Best case (all pending win)        → green
        #   - Expected case (model-weighted)     → cyan
        #   - Worst case (all lose)              → pink
        #
        # Visually attaching to the last settled bet is more intuitive than
        # attaching to "now" (which already has pending stakes deducted, so
        # the curves would start lower than they should). The TERMINAL
        # values (final if-all-win / expected / if-all-lose) are identical
        # to the old math — just expressed as profit-from-last-settled
        # rather than gross-return-from-current-cash.
        if pending_bets:
            n_pending = len(pending_bets)

            pending_sorted = sorted(
                pending_bets,
                key=lambda b: (b.get("date") or "", b.get("placed_at") or ""),
            )

            # Baseline = bankroll BEFORE pending stakes were deducted.
            # = current cash (`bankroll`) + sum of pending stakes still at risk.
            total_pending_stake = sum(float(b["stake"]) for b in pending_sorted)
            last_settled_br = bankroll + total_pending_stake

            x_proj = list(range(x_vals[-1], x_vals[-1] + n_pending + 1))
            best_y  = [last_settled_br]
            exp_y   = [last_settled_br]
            worst_y = [last_settled_br]
            for b in pending_sorted:
                stake = float(b["stake"])
                odds  = float(b["odds"])
                p_win = float(b.get("model_prob") or 0.0)
                # Profit if bet wins  = stake * (odds - 1)
                # Loss if bet loses   = -stake
                profit_win  = stake * (odds - 1)
                profit_loss = -stake
                exp_change  = p_win * profit_win + (1.0 - p_win) * profit_loss
                best_y.append(round(best_y[-1]   + profit_win,  2))
                worst_y.append(round(worst_y[-1] + profit_loss, 2))
                exp_y.append (round(exp_y[-1]    + exp_change,  2))

            # Best case (all pending win)
            fig_br.add_trace(go.Scatter(
                x=x_proj, y=best_y,
                mode="lines+markers",
                line=dict(color="#00e676", width=2.2, dash="dot"),
                marker=dict(size=[0] + [8] * n_pending,
                            color="#00e676", symbol="diamond"),
                hovertemplate=("<b>Pending #%{x}</b><br>"
                               "If all wins from here → £%{y:,.2f}<extra></extra>"),
                name="If all pending WIN",
                showlegend=False,
            ))

            # Expected case (probability-weighted)
            fig_br.add_trace(go.Scatter(
                x=x_proj, y=exp_y,
                mode="lines+markers",
                line=dict(color="#00e5ff", width=2.5, dash="dash"),
                marker=dict(size=[0] + [8] * n_pending,
                            color="#00e5ff", symbol="circle"),
                hovertemplate=("<b>Pending #%{x}</b><br>"
                               "Expected (model-weighted) → £%{y:,.2f}<extra></extra>"),
                name="Expected (model-weighted)",
                showlegend=False,
            ))

            # Worst case (all lose) — flat at current bankroll
            fig_br.add_trace(go.Scatter(
                x=x_proj, y=worst_y,
                mode="lines+markers",
                line=dict(color="#ff4081", width=2.2, dash="dot"),
                marker=dict(size=[0] + [8] * n_pending,
                            color="#ff4081", symbol="x"),
                hovertemplate=("<b>Pending #%{x}</b><br>"
                               "If all losses from here → £%{y:,.2f}<extra></extra>"),
                name="If all pending LOSE",
                showlegend=False,
            ))

            # Endpoint chips share one x, so spread them vertically when two
            # outcomes are close in money (they used to draw over each other).
            _all_y = list(y_vals) + best_y + worst_y + exp_y
            _lo, _hi = min(_all_y), max(_all_y)
            _pad = (_hi - _lo) * 0.06
            _ends = [(best_y[-1], "#00e676", "If all win"),
                     (exp_y[-1], "#00e5ff", "Model expects"),
                     (worst_y[-1], "#ff4081", "If all lose")]
            _shifts = spread_label_shifts([e[0] for e in _ends],
                                          _lo - _pad, _hi + _pad,
                                          plot_px=400, min_gap_px=46)
            for (_y, _c, _lbl), _sh in zip(_ends, _shifts):
                fig_br.add_annotation(
                    x=x_proj[-1], y=_y, yshift=_sh,
                    text=f"<b>{_lbl}<br>£{_y:,.0f}</b>",
                    showarrow=False, xshift=12,
                    font=dict(size=12, color=_c, family="Inter"),
                    bgcolor=f"rgba({_hex_to_rgb(_c)},0.10)",
                    bordercolor=f"rgba({_hex_to_rgb(_c)},0.4)",
                    borderpad=5, borderwidth=1,
                    xanchor="left",
                )

            # Vertical separator between settled and pending
            fig_br.add_vline(
                x=x_vals[-1], line_color="rgba(255,255,255,0.15)",
                line_dash="dot",
            )
            # Right-aligned to the left of the separator: the projection chips
            # own the space to its right and "If all win" often sits at the top.
            fig_br.add_annotation(
                x=x_vals[-1], y=1.0, yref="paper",
                text="settled  →  pending",
                showarrow=False, yshift=-6, xshift=-6, xanchor="right",
                font=dict(size=11, color="#7c4dff", family="Inter"),
            )
    else:
        # Pending-only view — dashed line with labeled dots
        fig_br.add_hline(
            y=init_br, line_color="rgba(255,255,255,0.25)", line_dash="dot",
            annotation_text=f"Start £{init_br:,.0f}",
            annotation_font=dict(color="#c9d0dc", size=11),
            annotation_position="top left",
        )
        n_pts = len(y_vals)
        _mk_colors = ["#7c4dff"] + ["#ffd600"] * (n_pts - 2) + ["#00e676"] if n_pts > 2 else ["#7c4dff"] * n_pts
        _mk_sizes = [10] + [8] * (n_pts - 2) + [10] if n_pts > 2 else [10] * n_pts
        fig_br.add_trace(go.Scatter(
            x=x_vals[:-1] if n_pts > 2 else x_vals,
            y=y_vals[:-1] if n_pts > 2 else y_vals,
            mode="lines+markers+text",
            line=dict(color="#ffd600", width=2, dash="dot"),
            marker=dict(size=_mk_sizes[:-1] if n_pts > 2 else _mk_sizes,
                        color=_mk_colors[:-1] if n_pts > 2 else _mk_colors),
            text=labels[:-1] if n_pts > 2 else labels,
            textposition="top center",
            textfont=dict(size=10, color="#c9d0dc"),
            hovertemplate="%{text}<br>£%{y:,.2f}<extra></extra>",
            name="Staked",
        ))
        if n_pts > 2:
            fig_br.add_trace(go.Scatter(
                x=[x_vals[-2], x_vals[-1]],
                y=[y_vals[-2], y_vals[-1]],
                mode="lines+markers+text",
                line=dict(color="#00e676", width=2, dash="dot"),
                marker=dict(size=[0, 12], color=["#00e676", "#00e676"],
                            symbol=["circle", "star"]),
                text=["", f"£{y_vals[-1]:,.0f}"],
                textposition="top center",
                textfont=dict(size=11, color="#00e676"),
                hovertemplate="If all win<br>£%{y:,.2f}<extra></extra>",
                name="Potential",
            ))

    fig_br.update_layout(
        **{k: v for k, v in DARK.items() if k != "margin"},
        height=520, showlegend=False,
        margin=dict(t=40, b=40, l=20, r=140),
        xaxis=dict(
            title=dict(text="BET NUMBER", font=dict(size=12, color="#7c4dff", family="Inter"),
                       standoff=18),
            showgrid=False, showticklabels=True,
            tickfont=dict(size=13, color="#c9d0dc", family="Inter"),
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(text="BANKROLL", font=dict(size=12, color="#7c4dff", family="Inter"),
                       standoff=14),
            gridcolor="rgba(255,255,255,0.05)",
            tickprefix="£",
            tickfont=dict(size=14, color="#cdd", family="Inter"),
            zeroline=False,
            tickformat=",.0f",
        ),
    )
    # Season boundaries on the all-time view: a faint line where each season's
    # first settled bet sits, labelled at the foot so it clears the top chips.
    for _mx, _mlabel in (season_marks or []):
        if _mx <= 0 or _mx >= len(y_vals) - 1:
            continue
        fig_br.add_vline(x=_mx, line_color="rgba(167,139,250,0.35)", line_dash="dash")
        fig_br.add_annotation(
            x=_mx, y=0, yref="paper", yanchor="bottom", xanchor="left",
            text=f"<b>{_mlabel}</b>", showarrow=False, xshift=6, yshift=6,
            font=dict(size=12, color="#a78bfa", family="Inter"),
        )
    st.plotly_chart(fig_br, use_container_width=True, config={"displayModeBar": False},
                    key=chart_key)


@st.fragment
def _bankroll_chart_scopes(port: dict, pending_bets: list, bankroll: float) -> None:
    """Previous season / This season / All time switch over the bankroll chart.
    A fragment, so flicking between them redraws only the chart."""
    live = port.get("season")
    prev = sa.previous_season(live)
    options = (["Previous season"] if prev else []) + ["This season", "All time"]
    scope = st.segmented_control(
        "Bankroll range", options, default="This season",
        key="br_scope_main", label_visibility="collapsed",
    ) or "This season"

    if scope == "Previous season" and prev:
        old = sa.load_archived_season(prev)["main"]
        st.caption(f"{prev} · closed on £{old['bankroll']:,.2f} from £{old['initial_bankroll']:,.0f}")
        _render_bankroll_chart(old, [], old["bankroll"], now_label="FINAL",
                               chart_key="br_chart_prev")
    elif scope == "All time":
        archived = [(s, sa.load_archived_season(s)["main"])
                    for s in sorted(sa.list_archived_seasons()) if s != live]
        merged, marks = sa.all_time_portfolio(archived, (live or "This season", port))
        _render_bankroll_chart(merged, pending_bets, bankroll,
                               season_marks=marks, chart_key="br_chart_all")
    else:
        _render_bankroll_chart(port, pending_bets, bankroll, chart_key="br_chart_now")


# The three Main bets the duplicate tab loop placed on 22 Sep 2026 at 12:08,
# seconds after the shared run found no fixtures. Left in place (bets are
# sacred); labelled so they are not mistaken for the strategy's own picks.
_RETIRED_LOOP_WINDOW = ("2026-09-22T12:08:40", "2026-09-22T12:08:55")


def _track_settings_change(line: str, port: dict) -> None:
    """Log any change to a line's live settings, wherever it was made.

    Compares against the snapshot this session last saw; a difference is
    written to activity.log as settings_changed with each key's old and new
    value, so a loosened gate can always be traced.
    """
    key = f"_settings_snapshot_{line}"
    cur = {k: v for k, v in port.get("settings", {}).items() if k != "odds_api_key"}
    prev = st.session_state.get(key)
    if prev is not None and prev != cur:
        diff = {k: [prev.get(k), cur.get(k)] for k in set(prev) | set(cur) if prev.get(k) != cur.get(k)}
        if diff:
            _log_activity_event("settings_changed", portfolio=line,
                                changes=json.dumps(diff, default=str))
            st.toast(f"Live settings changed: {', '.join(sorted(diff))}")
    st.session_state[key] = json.loads(json.dumps(cur, default=str))


def _settings_lock(line: str, port: dict) -> bool:
    """Live settings open read-only. Returns True only while editing is unlocked.

    The panel holds sliders that move a money-making config; one stray drag
    used to change live gates. Editing now takes a deliberate switch, and every
    change lands in the log shown underneath.
    """
    title, accent = ("MAIN", "#7ea2ff") if line == "main" else ("MOCK TWO", "#b39dff")
    unlocked = st.toggle("Edit live settings", key=f"_unlock_{line}", value=False,
                         help="Changes apply to the live auto-bet on its next run.")
    if unlocked:
        st.warning("Editing the LIVE config. The next auto-bet run uses whatever is saved here. "
                   "Tightening is fine; loosening a gate needs a backtest first.")
    else:
        st.markdown(_preflight_portfolio_card(port, title, accent), unsafe_allow_html=True)
    changes = [e for e in _read_activity_log(400)
               if e.get("type") == "settings_changed" and e.get("portfolio") == line][:8]
    if changes:
        rows = []
        for e in changes:
            try:
                d = json.loads(e.get("changes", "{}"))
            except Exception:
                d = {}
            txt = " · ".join(f"{k}: {v[0]} → {v[1]}" for k, v in d.items())
            rows.append(f'<div class="hf-evt"><div class="hf-evt-time">{_humanize_age(e["ts"])}</div>'
                        f'<div class="hf-evt-body">{txt}</div><div></div></div>')
        st.markdown('<p class="section-label">Settings change log</p><div class="hf-feed-list">'
                    + "".join(rows) + '</div>', unsafe_allow_html=True)
    return unlocked


def _risk_numbers(p: dict) -> dict:
    """Drawdown, losing streak and CLV trend for one portfolio's settled bets."""
    chrono = sorted((b for b in p["bets"] if b.get("type") != "acca" and b["status"] in ("won", "lost")),
                    key=lambda b: (b.get("settled_at") or b.get("date") or ""))
    run, peak, max_dd = float(p["initial_bankroll"]), float(p["initial_bankroll"]), 0.0
    streak = best = 0
    for b in chrono:
        run += float(b.get("profit") or 0)
        peak = max(peak, run)
        max_dd = max(max_dd, (peak - run) / peak if peak else 0)
        streak = streak + 1 if b["status"] == "lost" else 0
        best = max(best, streak)
    pend = sum(b["stake"] for b in p["bets"] if b["status"] == "pending")
    clv = [float(b["clv"]) for b in chrono if b.get("clv") is not None]
    cum = list(np.cumsum(clv) / np.arange(1, len(clv) + 1)) if clv else []
    return {"max_dd": max_dd, "cur_dd": (peak - run) / peak if peak else 0, "streak": streak,
            "longest": best, "exposure": pend / (p["bankroll"] + pend) if (p["bankroll"] + pend) else 0,
            "clv_n": len(clv), "clv_pos": (sum(1 for c in clv if c > 0) / len(clv)) if clv else 0,
            "clv_cum": cum}


def _render_risk_edge_strip(p: dict) -> None:
    """Risk beside reward: drawdown, streaks, exposure, and CLV, which settles
    long before P&L does. Paper money, but the same cues a real book needs."""
    r = _risk_numbers(p)
    spark = _elo_sparkline_svg([c * 100 for c in r["clv_cum"]], width=220, height=44) if len(r["clv_cum"]) > 1 else ""
    tiles = [
        ("Max drawdown", f"{r['max_dd']:.0%}", "peak to trough this season"),
        ("From peak now", f"{r['cur_dd']:.0%}", "below the season high"),
        ("Losing run", f"{r['streak']}", f"longest {r['longest']}"),
        ("Riding on open bets", f"{r['exposure']:.0%}", "of wealth, cap 50%"),
    ]
    html = "".join(f'<div class="rk-tile"><div class="ch-lbl">{a}</div><div class="rk-val">{b}</div>'
                   f'<div class="ch-sub2">{c}</div></div>' for a, b, c in tiles)
    clv_tile = (f'<div class="rk-tile rk-clv"><div class="ch-lbl">Average CLV, over time</div>'
                f'<div class="rk-val">{(r["clv_cum"][-1] * 100 if r["clv_cum"] else 0):+.1f}%</div>'
                f'<div class="ch-sub2">{r["clv_pos"]:.0%} of {r["clv_n"]} bets beat the close</div>'
                f'<div>{spark}</div></div>')
    st.markdown('<p class="section-label">RISK AND EDGE</p><div class="rk-strip">'
                + html + clv_tile + '</div>', unsafe_allow_html=True)


def _odds_move_html(bet: dict) -> str:
    """Price taken against the best price now: a CLV preview before kickoff."""
    state = st.session_state.get("_matchday_state") or {}
    api = (state.get("odds") or {}).get((bet["home"], bet["away"])) or {}
    now = api.get(bet.get("market"))
    if not now or now <= 1:
        return '<div class="pend-v2-tags" hidden></div>'
    move = float(bet["odds"]) / float(now) - 1
    col = "#00e676" if move > 0.005 else ("#ff6fa1" if move < -0.005 else "#c9d0dc")
    word = "beating" if move > 0.005 else ("behind" if move < -0.005 else "level with")
    return (f'<div class="pend-v2-move">Now @{float(now):.2f} · taken @{float(bet["odds"]):.2f} · '
            f'<b style="color:{col}">{word} the market {move:+.1%}</b></div>')


def _mt_sizing_blurb(p2: dict) -> str:
    """What actually differs in Mock Two's live sizing, read from its settings."""
    s2 = p2.get("settings", {})
    if s2.get("v2_flat_stake_pct") is not None:
        parts = [f"flat {float(s2['v2_flat_stake_pct']):.1%} of cash on every bet"]
    else:
        parts = [f"{float(s2.get('kelly_fraction', 1.0)):g}x Kelly",
                 f"max stake {float(s2.get('max_stake_pct', 0.25)):.0%}"]
        if s2.get("use_uncertainty_kelly"):
            parts.append("Baker-McHale uncertainty-shrunk Kelly")
        if s2.get("use_simultaneous_kelly"):
            parts.append("simultaneous-bet correction")
    if s2.get("detect_source") == "PS":
        parts.append("edge measured at Pinnacle, placed at best price")
    return " &nbsp;·&nbsp; ".join(parts)


def _bet_tags_html(bet: dict, port: dict) -> str:
    """Warning chips for a pending bet that today's gates would not place."""
    tags = []
    placed = str(bet.get("placed_at") or "")
    if _RETIRED_LOOP_WINDOW[0] <= placed <= _RETIRED_LOOP_WINDOW[1]:
        tags.append("Placed by the retired tab loop, 22 Sep")
    floor = (port or {}).get("settings", {}).get("min_raw_draw_prob")
    if (floor and bet.get("market") == "D"
            and float(bet.get("model_prob") or 0) < float(floor)):
        tags.append(f"Raw {float(bet['model_prob'])*100:.1f}% would fail today's "
                    f"{float(floor):.0%} floor")
    if not tags:
        # Never an empty string: this sits inside a multi-line st.markdown card,
        # and a whitespace-only line ends the HTML block (the rest then renders
        # as literal text).
        return '<div class="pend-v2-tags" hidden></div>'
    return ('<div class="pend-v2-tags">' + "".join(
        f'<span class="pend-v2-tag">{t}</span>' for t in tags) + '</div>')


_PEND_MKT_COLOURS = {"H": "#7ea2ff", "D": "#ffd600", "A": "#ff6fa1",
                     "over25": "#b39dff", "under25": "#00e5ff"}


def _bet_history(port: dict, key: str, title: str) -> None:
    """Settled singles, newest first, numbered to match the bankroll chart.

    Shared by Main and Mock Two; the two copies had drifted apart.
    """
    # ── Bet History — singles only; accas have their own section above ────
    settled_hist = [b for b in port["bets"]
                    if b["status"] in ("won", "lost") and b.get("type") != "acca"]
    if settled_hist:
        st.markdown(f'<p class="section-label">{title}</p>',
                    unsafe_allow_html=True)

        # Build numbered rows in chronological order so bet # matches the chart,
        # then render newest first
        chrono = sorted(settled_hist, key=lambda b: (b.get("settled_at") or b.get("date") or "", b.get("placed_at") or ""))
        chrono_with_idx = [(i + 1, b) for i, b in enumerate(chrono)]

        rows_html = []
        for bet_idx, b in reversed(chrono_with_idx):
            profit_b = b["profit"] or 0.0
            stake_b  = b["stake"]
            odds_b   = b["odds"]
            model_p  = b.get("model_prob") or 0.0
            implied  = (1.0 / odds_b) if odds_b > 0 else 0.0
            edge_pp  = (model_p - implied) * 100  # percentage-point edge

            # Date — short format e.g. "02-May-26"
            try:
                d = pd.to_datetime(b.get("date") or b.get("placed_at"))
                date_short = d.strftime("%-d %b %y")
            except Exception:
                date_short = (b.get("date") or "")[:10]

            home, away = b["home"], b["away"]
            sel_label = b["selection"]

            # Result chip
            won = b["status"] == "won"
            res_html = (f'<span class="bh-result bh-won">✅ WON</span>'
                        if won else
                        f'<span class="bh-result bh-lost">❌ LOST</span>')
            if b.get("provisional"):
                res_html += ('<span style="display:block;margin-top:4px;font-size:0.8rem;'
                             'color:#ffd600" title="Settled from ESPN\'s score. '
                             'football-data.co.uk confirms or corrects it when it '
                             'publishes the result.">provisional · ESPN</span>')
            elif b.get("resettled_from"):
                res_html += ('<span style="display:block;margin-top:4px;font-size:0.8rem;'
                             'color:#ff6fa1" title="ESPN and football-data.co.uk '
                             'disagreed; football-data\'s result was used.">'
                             f'corrected (was {b["resettled_from"]})</span>')

            # P&L chip with strong colour
            pnl_cls = "bh-pnl-pos" if profit_b > 0 else ("bh-pnl-neg" if profit_b < 0 else "bh-pnl-flat")
            pnl_sign = "+" if profit_b >= 0 else "−"
            pnl_html = (f'<span class="bh-pnl {pnl_cls}">'
                        f'{md.fmt_money(profit_b, pence=True)}</span>')

            # Edge cell — model_prob vs market implied prob
            edge_col  = "#00e676" if edge_pp >= 5 else ("#ffd600" if edge_pp >= 0 else "#ff6fa1")
            edge_html = (
                f'<div class="bh-edge" title="Model probability vs bookmaker implied probability. '
                f'A bigger gap means we thought the bet was more underpriced.">'
                f'  <div class="bh-edge-row">'
                f'    <span class="bh-edge-lbl">model raw</span>'
                f'    <span class="bh-edge-num" style="color:#a78bfa">{model_p*100:.1f}%</span>'
                f'  </div>'
                f'  <div class="bh-edge-row">'
                f'    <span class="bh-edge-lbl">bookie</span>'
                f'    <span class="bh-edge-num">{implied*100:.1f}%</span>'
                f'  </div>'
                f'  <div class="bh-edge-gap" style="color:{edge_col}">+{edge_pp:.1f}pp edge</div>'
                f'</div>'
            )

            # Highlight if user clicked through from chart
            highlight_idx = st.session_state.get(f"_bh_highlight_{key}")
            row_cls = "bh-row" + (" bh-row-highlight" if highlight_idx == bet_idx else "")

            rows_html.append(
                f'<div class="{row_cls}" id="bet-row-{bet_idx}">'
                f'  <div class="bh-meta"><div class="bh-num">#{bet_idx}</div>'
                f'    <div class="bh-date">{date_short}</div></div>'
                f'  <div class="bh-team bh-home"><div class="bh-team-inner">{badge(home, 36)}'
                f'<span class="bh-name">{home}</span></div></div>'
                f'  <div class="bh-team bh-away"><div class="bh-team-inner">{badge(away, 36)}'
                f'<span class="bh-name">{away}</span></div></div>'
                f'  <div class="bh-pick"><div class="bh-sel">{sel_label}</div>'
                f'    <div class="bh-odds">{odds_b:.2f}</div></div>'
                f'  {edge_html}'
                f'  <div class="bh-stake">£{stake_b:,.2f}</div>'
                f'  <div class="bh-cell-result">{res_html}</div>'
                f'  <div class="bh-cell-pnl">{pnl_html}</div>'
                f'</div>'
            )

        # Header row
        header_html = (
            '<div class="bh-row bh-header">'
            '<div class="bh-num"># · DATE</div>'
            '<div class="bh-team">HOME</div>'
            '<div class="bh-team">AWAY</div>'
            '<div class="bh-sel">PICK</div>'
            '<div>WHY WE BET</div>'
            '<div class="bh-stake">STAKE</div>'
            '<div class="bh-cell-result">RESULT</div>'
            '<div class="bh-cell-pnl">P&amp;L</div>'
            '</div>'
        )

        # Optional jump-to-bet input — lets user navigate from chart bet # to row
        jc1, jc2, _ = st.columns([1.5, 5, 4])
        with jc1:
            jump_to = st.number_input(
                "Jump to bet #", min_value=1, max_value=len(chrono),
                value=int(st.session_state.get(f"_bh_highlight_{key}") or len(chrono)),
                key=f"bh_jump_{key}", step=1,
                help="Type a bet number from the chart to highlight it in the table below.",
            )
        with jc2:
            if st.button("🎯  Highlight bet", key=f"bh_jump_btn_{key}"):
                st.session_state[f"_bh_highlight_{key}"] = int(jump_to)
                st.rerun()

        st.markdown(
            '<div class="bh-scroll"><div class="bh-table">'
            + header_html + "".join(rows_html)
            + '</div></div>',
            unsafe_allow_html=True,
        )


def _clv_section(port: dict, df) -> None:
    """CLV against the close, its trend and drift, and the per-bet trail.

    One renderer for Main and Mock Two; Mock Two had a cut-down copy.
    """
    # ── Sharpness diagnostics: CLV vs the closing price + calibration drift ──
    # CLV is the strongest forward-looking signal of long-run profitability —
    # ROI is too high-variance on draws to read in <100 bets. CLV stabilises
    # in ~50 bets. Median ≥ +1% on draws is competitive; ≥ +2% is sharp-tier.
    _clv = pf.clv_summary(port)
    _drift = pf.compute_brier_drift(port)
    _rolling = pf.clv_rolling(port, windows=(5, 10, 20))
    st.markdown('<p class="section-label">SHARPNESS · CLV vs the closing price</p>',
                unsafe_allow_html=True)

    if _clv["n"] == 0:
        st.markdown(
            '<div style="padding:0.9rem 1rem;background:rgba(124,77,255,0.08);'
            'border-left:3px solid #7c4dff;border-radius:6px;font-size:0.84rem;color:#c9d0dc">'
            'No CLV data yet — settled bets will be tagged with closing-line value automatically '
            'once football-data publishes closing prices (Pinnacle close, else the Betfair Exchange close, '
            'else the panel-average close). Betfair prices are before commission and ran about 3% above '
            'Pinnacle\'s close in 2025-26, so this season\'s figure is a strict yardstick.</div>',
            unsafe_allow_html=True,
        )
    else:
        _med  = _clv["median_clv"] * 100
        _mean = _clv["mean_clv"] * 100
        _pos  = _clv["pct_positive"]
        _n    = _clv["n"]
        _med_col = "#00e676" if _med >= 1.0 else ("#ffd600" if _med >= 0 else "#ff6fa1")
        _pos_col = "#00e676" if _pos >= 55 else ("#ffd600" if _pos >= 45 else "#ff6fa1")
        _all_verdict = (
            ("🎯 Sharp-tier — beating the closing line consistently", "#00e676") if _med >= 2.0 else
            ("✅ Competitive edge — positive CLV, monitor sample",     "#00e676") if _med >= 1.0 else
            ("⚠️ Marginal — hovering around break-even vs close",      "#ffd600") if _med >= 0 else
            ("🚨 Below close — current profit is likely variance",     "#ff4081")
        )
        # Rolling/recent
        rolling_alert = _rolling.get("alert", "insufficient")
        recent_msg, recent_col = {
            "ok":    ("✅ Recent trend looks alive — last bets median CLV positive",  "#00e676"),
            "watch": ("⚠️ Recent trend marginal — recent CLV near zero",               "#ffd600"),
            "drift": ("🚨 Recent trend drifting negative — review before more bets",   "#ff4081"),
            "insufficient": ("ℹ️  Need a few more settled bets for a recent-trend read", "#7c4dff"),
        }.get(rolling_alert, ("", "#7c4dff"))

        # Build the per-window mini blocks for the Recent panel
        win_blocks = []
        for w in (5, 10, 20):
            wd = _rolling["windows"].get(w)
            if wd is None:
                win_blocks.append(
                    f'<div class="clv-win"><div class="clv-win-lbl">LAST {w}</div>'
                    f'<div class="clv-win-val clv-win-na">—</div></div>'
                )
                continue
            wmed = wd["median"] * 100
            wpos = wd["pct_pos"]
            wcol = "#00e676" if wmed >= 1.0 else ("#ffd600" if wmed >= 0 else "#ff6fa1")
            win_blocks.append(
                f'<div class="clv-win">'
                f'  <div class="clv-win-lbl">LAST {w}</div>'
                f'  <div class="clv-win-val" style="color:{wcol}">{wmed:+.2f}%</div>'
                f'  <div class="clv-win-pos">{wpos:.0f}% positive</div>'
                f'</div>'
            )

        # ── Hero CLV panel: All-Time | Recent Trend ──────────────────
        # Built as a single flat HTML string — Streamlit's markdown treats
        # blank lines inside HTML as paragraph breaks and breaks the output,
        # so we collapse all newlines and indentation.
        _sample_note = ("sufficient" if _n >= 30 else "small, treat as preliminary")
        _all_html = (
            '<div class="clv-hero-side clv-hero-all">'
            f'<div class="clv-hero-side-lbl">📈  ALL-TIME ({_n} settled bets)</div>'
            '<div class="clv-hero-row">'
                '<div class="clv-hero-block">'
                    '<div class="clv-hero-lbl">Median CLV</div>'
                    f'<div class="clv-hero-val" style="color:{_med_col}">{_med:+.2f}%</div>'
                '</div>'
                '<div class="clv-hero-block">'
                    '<div class="clv-hero-lbl">% Positive</div>'
                    f'<div class="clv-hero-val" style="color:{_pos_col}">{_pos:.0f}%</div>'
                '</div>'
                '<div class="clv-hero-block">'
                    '<div class="clv-hero-lbl">Mean CLV</div>'
                    f'<div class="clv-hero-val">{_mean:+.2f}%</div>'
                '</div>'
            '</div>'
            f'<div class="clv-hero-status" style="border-left-color:{_all_verdict[1]}">'
                f'<b style="color:{_all_verdict[1]}">{_all_verdict[0]}</b>'
                f'<div class="clv-hero-note">CLV stabilises in ~50 bets — sample is currently {_sample_note}.</div>'
            '</div>'
            '</div>'
        )
        # Flatten win_blocks (they may include multi-line indentation)
        _win_blocks_flat = "".join(b.replace("\n", "").replace("  ", "") for b in win_blocks)
        _recent_html = (
            '<div class="clv-hero-side clv-hero-recent">'
            '<div class="clv-hero-side-lbl">⏱️  RECENT TREND</div>'
            f'<div class="clv-hero-row">{_win_blocks_flat}</div>'
            f'<div class="clv-hero-status" style="border-left-color:{recent_col}">'
                f'<b style="color:{recent_col}">{recent_msg}</b>'
            '</div>'
            '</div>'
        )
        st.markdown(
            '<div class="clv-hero"><div class="clv-hero-grid">'
            + _all_html + _recent_html
            + '</div></div>',
            unsafe_allow_html=True,
        )

        # ── Sparkline trend (rolling-5 mean) ──────────────────────────
        _series = _rolling.get("series", [])
        if len(_series) >= 5:
            clvs_pct = [c * 100 for _, c in _series]
            roll = []
            for i in range(len(clvs_pct)):
                start = max(0, i - 4)
                roll.append(sum(clvs_pct[start:i+1]) / (i - start + 1))
            fig_clv = go.Figure()
            fig_clv.add_hline(y=0, line_color="rgba(255,255,255,0.18)", line_dash="dot")
            fig_clv.add_trace(go.Scatter(
                x=list(range(1, len(roll) + 1)), y=roll,
                mode="lines", line=dict(color="#7c4dff", width=3),
                fill="tozeroy", fillcolor="rgba(124,77,255,0.14)",
                hovertemplate="Bet %{x}: %{y:+.2f}% (5-bet rolling avg)<extra></extra>",
            ))
            fig_clv.update_layout(
                **{k: v for k, v in DARK.items() if k != "margin"},
                height=160, margin=dict(t=20, b=30, l=10, r=10),
                xaxis=dict(title="bet # (chronological)",
                           gridcolor="rgba(255,255,255,0.04)",
                           title_font=dict(size=12, color="#c9d0dc"),
                           tickfont=dict(size=12, color="#c9d0dc")),
                yaxis=dict(title="rolling CLV %",
                           gridcolor="rgba(255,255,255,0.04)",
                           title_font=dict(size=12, color="#c9d0dc"),
                           tickfont=dict(size=12, color="#c9d0dc"),
                           zeroline=False),
                showlegend=False,
            )
            st.plotly_chart(fig_clv, use_container_width=True,
                            config={"displayModeBar": False})
        # ── Glossary expander — what each metric is and what to aim for ──
        with st.expander("ℹ️  What do these numbers mean? — quick guide", expanded=False):
            st.markdown(
                '<div class="clv-guide">'

                # ── Hero explainer card — what is CLV ──
                '<div class="clv-guide-hero">'
                  '<div class="clv-guide-hero-icon">📐</div>'
                  '<div>'
                    '<div class="clv-guide-hero-title">Closing-Line Value (CLV)</div>'
                    '<div class="clv-guide-hero-sub">'
                      'The single best predictor of long-run profitability in sports betting research.'
                    '</div>'
                  '</div>'
                '</div>'

                # ── Worked example ──
                '<div class="clv-guide-example">'
                  '<div class="clv-guide-example-title">📖 Example</div>'
                  '<div class="clv-guide-example-row">'
                    '<div class="clv-guide-example-block">'
                      '<div class="clv-guide-eg-lbl">YOU TOOK</div>'
                      '<div class="clv-guide-eg-val clv-guide-eg-took">£10 @ 4.00</div>'
                    '</div>'
                    '<div class="clv-guide-example-arrow">→</div>'
                    '<div class="clv-guide-example-block">'
                      '<div class="clv-guide-eg-lbl">MARKET CLOSED AT</div>'
                      '<div class="clv-guide-eg-val clv-guide-eg-close">3.80</div>'
                    '</div>'
                    '<div class="clv-guide-example-arrow">=</div>'
                    '<div class="clv-guide-example-block">'
                      '<div class="clv-guide-eg-lbl">YOUR CLV</div>'
                      '<div class="clv-guide-eg-val clv-guide-eg-result">+5.3%</div>'
                    '</div>'
                  '</div>'
                  '<div class="clv-guide-example-note">'
                    "Calc: <b>4.00 / 3.80 − 1 = +5.3%</b>. You beat the sharpest-pricing book "
                    "in the world by 5.3% on this bet. That gap, measured across many bets, "
                    "is the closest thing in betting to a real-world skill score."
                  '</div>'
                '</div>'

                # ── Why CLV instead of ROI ──
                '<div class="clv-guide-vs">'
                  '<div class="clv-guide-vs-card clv-guide-roi">'
                    '<div class="clv-guide-vs-icon">📊</div>'
                    '<div class="clv-guide-vs-title">ROI</div>'
                    '<div class="clv-guide-vs-body">'
                      'How much money you actually made. <b>Pure variance noise</b> '
                      'until ~100 settled draw bets. A 30% win rate at 4.0 odds takes '
                      'hundreds of trials to confirm.'
                    '</div>'
                  '</div>'
                  '<div class="clv-guide-vs-vs">VS</div>'
                  '<div class="clv-guide-vs-card clv-guide-clv">'
                    '<div class="clv-guide-vs-icon">🎯</div>'
                    '<div class="clv-guide-vs-title">CLV</div>'
                    '<div class="clv-guide-vs-body">'
                      'Whether <b>the prices you took had edge</b>, independent of '
                      'whether the bet won or lost. Stabilises in <b>~50 bets</b> — half '
                      "the sample size. That's why we watch CLV first."
                    '</div>'
                  '</div>'
                '</div>'

                # ── The four metrics ──
                '<div class="clv-guide-metric-title">📋 The four numbers above explained</div>'

                '<div class="clv-guide-metric">'
                  '<div class="clv-guide-metric-name">Median CLV</div>'
                  '<div class="clv-guide-metric-desc">'
                    'The <b>middle bet</b> — half your bets had a better CLV than this, '
                    'half had worse. Robust against one or two big outliers.'
                  '</div>'
                  '<div class="clv-guide-bands">'
                    '<div class="clv-guide-band clv-band-sharp">'
                      '<span class="clv-guide-band-tier">≥ +2%</span>'
                      '<span>🎯 SHARP-TIER · beating Pinnacle consistently</span>'
                    '</div>'
                    '<div class="clv-guide-band clv-band-good">'
                      '<span class="clv-guide-band-tier">+1% to +2%</span>'
                      '<span>✅ COMPETITIVE EDGE · positive CLV, monitor sample</span>'
                    '</div>'
                    '<div class="clv-guide-band clv-band-warn">'
                      '<span class="clv-guide-band-tier">0% to +1%</span>'
                      '<span>⚠️ MARGINAL · hovering around break-even vs close</span>'
                    '</div>'
                    '<div class="clv-guide-band clv-band-bad">'
                      '<span class="clv-guide-band-tier">below 0%</span>'
                      '<span>🚨 BELOW CLOSE · profit is likely variance, not skill</span>'
                    '</div>'
                  '</div>'
                '</div>'

                '<div class="clv-guide-metric">'
                  '<div class="clv-guide-metric-name">Mean CLV</div>'
                  '<div class="clv-guide-metric-desc">'
                    'The arithmetic average. <b>If mean ≫ median</b>, you have a '
                    'long tail of big-CLV wins (rare big edges). <b>If mean ≪ median</b>, '
                    "a few big-CLV losses are dragging things down (you're chasing)."
                  '</div>'
                '</div>'

                '<div class="clv-guide-metric">'
                  '<div class="clv-guide-metric-name">% Positive</div>'
                  '<div class="clv-guide-metric-desc">'
                    'The share of bets where you got a price <b>better than the close</b>. '
                    'Sharp bettors typically run ≥ 55%. The market is a coin flip if '
                    "you're at 50%. Below 45% means lines are moving against your picks "
                    'more often than for them — a bad sign.'
                  '</div>'
                '</div>'

                '<div class="clv-guide-metric">'
                  '<div class="clv-guide-metric-name">Tagged Bets</div>'
                  '<div class="clv-guide-metric-desc">'
                    'How many settled bets we have closing-odds data for. Closing prices '
                    'arrive in the football-data CSV a day or two after the match (Pinnacle '
                    'when published; 2026-27 uses the Betfair Exchange close). '
                    'The signal stabilises around <b>50 tagged bets</b>.'
                  '</div>'
                '</div>'

                # ── What we are looking for ──
                '<div class="clv-guide-target">'
                  '<div class="clv-guide-target-title">🎯 What success looks like in this portfolio</div>'
                  '<div class="clv-guide-target-body">'
                    'We want <b style="color:#00e676">median CLV ≥ +1%</b> and '
                    '<b style="color:#00e676">% positive ≥ 55%</b> — sustained across '
                    'at least <b>50 settled bets</b>. Until then, profitable runs may '
                    'just be soft-pricing-window variance and will revert.'
                  '</div>'
                '</div>'

                '</div>',
                unsafe_allow_html=True,
            )
        # CLV-by-market mini table
        _by_mkt = _clv.get("by_market", {})
        if _by_mkt:
            with st.expander("📊  CLV by market", expanded=False):
                _mkt_label = {"H": "Home Win", "D": "Draw", "A": "Away Win",
                              "over25": "Over 2.5", "under25": "Under 2.5"}
                _rows = []
                for _m, _data in _by_mkt.items():
                    _rows.append({
                        "Market":     _mkt_label.get(_m, _m),
                        "N":          _data["n"],
                        "Median CLV": f"{_data['median']*100:+.2f}%",
                        "Mean CLV":   f"{_data['mean']*100:+.2f}%",
                        "% Positive": f"{_data['pct_pos']:.0f}%",
                    })
                st.dataframe(pd.DataFrame(_rows), use_container_width=True, hide_index=True)
        # Per-bet CLV trail
        with st.expander("📜  Per-bet CLV trail", expanded=False):
            _clv_rows = []
            for _b in port["bets"]:
                if _b.get("type") == "acca" or _b.get("clv") is None:
                    continue
                # Look up final scoreline from the match data — useful context for
                # losing draw bets (was it 1-0? 4-3?) and winners alike.
                _score = "—"
                try:
                    _md = pd.to_datetime(_b.get("date")).normalize()
                    _r  = df[(df["HomeTeam"] == _b["home"]) &
                             (df["AwayTeam"] == _b["away"]) &
                             (df["Date"]     == _md)]
                    if len(_r) > 0:
                        _score = f"{int(_r.iloc[0]['FTHG'])}-{int(_r.iloc[0]['FTAG'])}"
                except Exception:
                    pass
                _clv_rows.append({
                    "Match":   f"{_b['home']} v {_b['away']}",
                    "Score":   _score,
                    "Date":    (_b.get("date") or "")[:10],
                    "Mkt":     _b.get("market", ""),
                    "Taken":   f"{_b['odds']:.2f}",
                    "Close":   f"{_b['closing_odds']:.2f}",
                    "CLV":     f"{_b['clv']*100:+.2f}%",
                    "Result":  _b["status"].title(),
                })
            if _clv_rows:
                st.dataframe(pd.DataFrame(_clv_rows), use_container_width=True, hide_index=True)
            else:
                st.markdown('<div style="color:#b8c0d0;font-size:0.82rem">No tagged bets yet.</div>',
                            unsafe_allow_html=True)

    # Drift signal — small banner that flags when recent calibration has shifted
    if _drift["drift_signal"] not in ("insufficient", "insufficient_baseline"):
        _ds = _drift["drift_signal"]
        _delta = _drift["delta"]
        _drift_col = ("#ff6fa1" if _ds == "drift_worse" else
                      "#00e676" if _ds == "drift_better" else "#445")
        _drift_msg = ("⚠️ Recent Brier {:+.3f} vs baseline — calibration drifting worse, "
                      "consider refitting isotonic" if _ds == "drift_worse" else
                      "✓ Recent Brier {:+.3f} vs baseline — calibration drifting better"
                      if _ds == "drift_better" else
                      "● Recent Brier {:+.3f} vs baseline — calibration stable")
        st.markdown(
            f'<div style="padding:0.55rem 1rem;margin-top:0.5rem;'
            f'background:rgba(124,77,255,0.05);'
            f'border-left:3px solid {_drift_col};border-radius:6px;font-size:0.8rem;color:#e8eaf0">'
            f'{_drift_msg.format(_delta)} '
            f'&nbsp;·&nbsp; <span style="color:#b8c0d0">recent {_drift["n_recent"]} vs '
            f'baseline {_drift["n_baseline"]} bets</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="divider" style="margin:1.5rem 0"></div>', unsafe_allow_html=True)


def _pending_card(bet: dict, port: dict, save, line: str) -> None:
    """One open bet, identical on Main and Mock Two (the two copies had drifted).

    Mock Two's sizing audit (Kelly shrink, same-day factor) shows only when the
    stack actually adjusted the stake. Built as one line of HTML: an empty
    audit slot in the old multi-line card ended the HTML block early.
    """
    ev_pct = float(bet.get("ev", 0)) * 100
    pot_ret = round(bet["stake"] * bet["odds"], 2)
    pot_profit = round(pot_ret - bet["stake"], 2)
    mc = _PEND_MKT_COLOURS.get(bet["market"], "#c9d0dc")
    try:
        date_short = pd.to_datetime(bet.get("date") or bet.get("placed_at")).strftime("%a %-d %b")
    except Exception:
        date_short = (bet.get("date") or "")[:10]
    profit_pct = round(pot_profit / max(bet["stake"], 0.01) * 100)
    audit = ""
    if bet.get("v2_kelly_shrinkage") is not None:
        audit += (f'<div class="pend-v2-stat"><div class="pend-v2-stat-lbl">SHRINK</div>'
                  f'<div class="pend-v2-stat-val pend-v2-model">{bet["v2_kelly_shrinkage"]:.2f}</div></div>')
    sim = bet.get("v2_sim_factor", bet.get("sim_factor"))
    if sim is not None and abs(float(sim) - 1.0) > 0.001:
        audit += (f'<div class="pend-v2-stat"><div class="pend-v2-stat-lbl">SAME-DAY ×</div>'
                  f'<div class="pend-v2-stat-val pend-v2-model">{float(sim):.2f}</div></div>')
    html = f"""
    <div class="pend-card-v2">
      <div class="pend-v2-top"><span class="pend-v2-date">📅 {date_short}</span>
        <span class="pend-v2-badge" style="color:{mc};border-color:{mc}55;background:rgba({_hex_to_rgb(mc)},0.10)">{md.MARKET_LABELS.get(bet['market'], bet['market']).upper()}</span></div>
      <div class="pend-v2-teams">
        <div class="pend-v2-team">{badge(bet['home'], 56)}<span>{bet['home']}</span></div>
        <div class="pend-v2-vs">VS</div>
        <div class="pend-v2-team">{badge(bet['away'], 56)}<span>{bet['away']}</span></div></div>
      <div class="pend-v2-pick" style="color:{mc}">🎯 {bet['selection']} <span class="pend-v2-at">@</span> <span class="pend-v2-odds">{bet['odds']:.2f}</span></div>
      {_bet_tags_html(bet, port)}
      {_odds_move_html(bet)}
      <div class="pend-v2-stats">
        <div class="pend-v2-stat"><div class="pend-v2-stat-lbl">STAKE</div><div class="pend-v2-stat-val">{md.fmt_money(bet['stake'], signed=False, pence=True)}</div></div>
        <div class="pend-v2-stat"><div class="pend-v2-stat-lbl">MODEL (RAW)</div><div class="pend-v2-stat-val pend-v2-model">{float(bet.get('model_prob', 0))*100:.1f}%</div></div>
        <div class="pend-v2-stat"><div class="pend-v2-stat-lbl">EV</div><div class="pend-v2-stat-val pend-v2-ev">{ev_pct:+.1f}%</div></div>
        {audit}</div>
      <div class="pend-v2-return">
        <div class="pend-v2-return-block"><div class="pend-v2-return-lbl">IF IT WINS</div><div class="pend-v2-return-val">{md.fmt_money(pot_ret, signed=False, pence=True)}</div></div>
        <div class="pend-v2-arrow">→</div>
        <div class="pend-v2-return-block"><div class="pend-v2-return-lbl">PROFIT</div><div class="pend-v2-return-profit">{md.fmt_money(pot_profit, pence=True)}</div><div class="pend-v2-return-pct">+{profit_pct:.0f}% on stake</div></div>
      </div>
    </div>"""
    st.markdown("".join(seg.strip() for seg in html.splitlines()), unsafe_allow_html=True)
    _cancel_bet_control(bet, port, save, line,
                        f"{'cancel' if line == 'main' else 'p2_cancel'}_{bet['id']}")


def _cancel_bet_control(bet: dict, port: dict, save, line: str, key: str) -> None:
    """A quiet "Cancel bet" that asks first and leaves a trail.

    It used to be a full-width gradient button that deleted the bet on one
    click. Bets are sacred, so cancelling now takes two deliberate clicks and
    is written to the activity log.
    """
    with st.popover("Cancel bet", use_container_width=False):
        st.markdown(
            f'<div style="font-size:0.9rem;color:#eef1f5;margin-bottom:0.5rem">'
            f'Cancel <b>{bet.get("selection", bet.get("market"))}</b> on '
            f'{bet["home"]} v {bet["away"]}? The {md.fmt_money(bet["stake"], signed=False, pence=True)} '
            f'stake returns to the bankroll and the bet leaves the history.</div>',
            unsafe_allow_html=True)
        if st.button("Yes, cancel this bet", key=key + "_confirm", type="primary"):
            pf.remove_pending_bet(port, bet["id"])
            save(port)
            _log_activity_event("bet_cancelled", portfolio=line,
                                match=f"{bet['home']} vs {bet['away']}",
                                market=bet.get("market"), stake=bet["stake"])
            st.rerun()


_VERDICT_CHIP = {
    "bet": ("go", "WOULD BET"), "placed": ("info", "BACKED"), "held": ("hold", "HELD"),
    "blocked": ("pass", "PASS"), "window": ("pass", "NOT YET"), "no_odds": ("pass", "NO PRICE"),
}


def _verdict_chip(v: dict | None, line_label: str = "") -> str:
    """Verdict pill plus its one-line reason, for one portfolio line."""
    if not v:
        return ""
    tone, label = _VERDICT_CHIP.get(v["status"], ("pass", v["status"].upper()))
    prefix = f"{line_label} · " if line_label else ""
    return (f'<span class="fx-verdict">{_preflight_chip(prefix + label, tone)}'
            f'<span class="fx-verdict-text">{v["text"]}</span></span>')


def _fixture_card_html(q: dict, v_main: dict | None, v_mt: dict | None,
                       api_o: dict | None, lines: tuple = ("main", "mt")) -> str:
    """The one fixture card every page uses (Next Matchday, Portfolio, Team dossier).

    Model bar on top, the margin-free market bar under it at the same scale, so
    the eye compares lengths directly. The draw gets its own line because the
    draw is the strategy. Returned as ONE line of HTML (see the markdown trap
    in the Streamlit skill).
    """
    h, a = q["home"], q["away"]
    res = q["main"]
    ph, pd_, pa = res["home_win"], res["draw"], res["away_win"]
    mkt = md.market_probs(api_o)
    ko = md.kickoff_local(q.get("time_utc"))
    fdate = q.get("fix_date")
    when = (ko.strftime("%a %-d %b · %H:%M") if ko
            else (fdate.strftime("%a %-d %b") if hasattr(fdate, "strftime") else str(q.get("date", ""))[:10]))

    def bar(hp, dp, ap, cls):
        H, D, A = round(hp * 100), round(dp * 100), round(ap * 100)
        return (f'<div class="fx-bar {cls}"><div class="bar-home" style="width:{hp*100:.1f}%">{H}%</div>'
                f'<div class="bar-draw" style="width:{dp*100:.1f}%">{D}%</div>'
                f'<div class="bar-away" style="width:{ap*100:.1f}%">{A}%</div></div>')

    market_html = ""
    draw_line = f'Draw <b>{pd_*100:.1f}%</b> in the model'
    if mkt:
        market_html = (f'<div class="fx-bar-row"><span class="fx-bar-lbl">Market</span>'
                       f'{bar(mkt["H"], mkt["D"], mkt["A"], "fx-bar-mkt")}</div>')
        edge = (pd_ - mkt["D"]) * 100
        ecol = "#00e676" if edge >= 3 else ("#ffd600" if edge >= 0 else "#ff6fa1")
        draw_line = (f'Draw <b>{pd_*100:.1f}%</b> model · <b>{mkt["D"]*100:.1f}%</b> market '
                     f'({mkt["source"]}) · <b style="color:{ecol}">{edge:+.1f}pp</b>'
                     f'<span class="fx-freq">About {round(pd_*100)} in 100 matches like this '
                     f'end level; the market expects {round(mkt["D"]*100)}.</span>')
    verdicts = ""
    if "main" in lines:
        verdicts += _verdict_chip(v_main, "Main")
    if "mt" in lines:
        verdicts += _verdict_chip(v_mt, "Mock Two")
    html = (f'<div class="fx-card fx-{(v_main or {}).get("status", "none")}">'
            f'<div class="fx-top"><span class="fx-when">{when}</span></div>'
            f'<div class="fx-row"><div class="fx-team fx-home">{tb(h, 40)}</div>'
            f'<div class="fx-bars"><div class="fx-bar-row"><span class="fx-bar-lbl">Model</span>'
            f'{bar(ph, pd_, pa, "fx-bar-model")}</div>{market_html}</div>'
            f'<div class="fx-team fx-away">{tb(a, 40)}</div></div>'
            f'<div class="fx-draw">{draw_line}</div>'
            f'<div class="fx-verdicts">{verdicts}</div></div>')
    return html


def _fixture_card(q: dict, state: dict, key: str, lines: tuple = ("main",)) -> None:
    """Render one fixture card plus its Open-in-Predict link."""
    k = (q["home"], q["away"])
    st.markdown(_fixture_card_html(q, state["verdicts"]["main"].get(k),
                                   state["verdicts"]["mt"].get(k),
                                   state["odds"].get(k), lines),
                unsafe_allow_html=True)
    if st.button("Open in Predict →", key=f"fxp_{key}_{q['home']}_{q['away']}", type="tertiary"):
        st.session_state["pred_home"] = q["home"]
        st.session_state["pred_away"] = q["away"]
        st.session_state["_active_view"] = "predict"
        st.rerun()


def _market_grid_html(home, away, p_h, p_d, p_a, p_o25, api_odds) -> str:
    """Every priced market, model against best price, for information only."""
    cells = []
    for code, prob, name in [("H", p_h, home), ("D", p_d, "Draw"), ("A", p_a, away),
                             ("over25", p_o25, "Over 2.5"), ("under25", 1 - p_o25, "Under 2.5")]:
        o = api_odds.get(code)
        if not o or o <= 1:
            continue
        edge = (prob - 1.0 / o) * 100
        cells.append(f'<span class="scan-mkt"><b>{name}</b> @{o:.2f} · model {prob*100:.0f}% '
                     f'vs {100/o:.0f}% ({edge:+.0f}pp)</span>')
    return f'<div class="scan-mkts">{"".join(cells)}</div>'


def tab_portfolio(df, df_features, dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m, draw_fc, teams, elo_dict):
    # ── Auto-settle pending bets ─────────────────────────────────────────
    # Settle and back-fill closing-line value (adds `closing_odds` / `clv` only);
    # saved only if something changed, and only under the auto-bet lock.
    port, n_settled = pf.settle_and_save(df, "main")

    stats    = pf.portfolio_stats(port)
    settings = port["settings"]
    min_ev        = float(settings.get("min_ev", 0.05))
    kelly_frac    = float(settings.get("kelly_fraction", 0.5))
    max_stake_pct = float(settings.get("max_stake_pct", 0.10))
    api_key       = pf.resolve_odds_api_key(settings.get("odds_api_key", ""))

    # Fit isotonic calibrators once per session (shares cache with Backtesting tab)
    try:
        with st.spinner("Fitting probability calibration…"):
            calibrators = cached_calibrators(len(df))
    except Exception:
        calibrators = {}

    _track_settings_change("main", port)
    _t_over, _t_open, _t_hist, _t_set = st.tabs(
        ["Overview", "Open bets and next matchday", "History and CLV", "Settings and research"])

    with _t_set:
        # ── Status chip — current config at a glance ─────────────────────────
        _render_settings_chip(port, label_prefix="port")

        # ── Settings expander ────────────────────────────────────────────────
        if _settings_lock("main", port):
            with st.expander("⚙️  Portfolio Settings", expanded=False):

                # ── Quick presets ──────────────────────────────────────────────
                _render_preset_buttons(port, key_prefix="port", save_fn=pf.save_portfolio)

                # ── Section: Stake & Bankroll ──────────────────────────────────
                _section_header("💰  Stake & Bankroll", "How much you bet, sized by Kelly")
                sb1, sb2, sb3 = st.columns(3)
                with sb1:
                    new_initial = st.number_input(
                        "Starting Budget (£)", 100.0, 100_000.0,
                        float(port["initial_bankroll"]), 100.0, key="port_budget",
                    )
                with sb2:
                    new_kelly = st.select_slider(
                        "Kelly Fraction",
                        # The saved value is always an option: a fraction set outside
                        # the presets (Mock Two's 0.45) would otherwise crash the page.
                        options=sorted({0.25, 0.45, 0.5, 0.75, 1.0, float(kelly_frac)}),
                        value=kelly_frac, key="port_kelly",
                        format_func=lambda x: f"{int(x*100)}%",
                    )
                with sb3:
                    new_max_stake = st.slider(
                        "Max Stake (% of bankroll)", 5, 50,
                        int(settings.get("max_stake_pct", 0.33) * 100),
                        key="port_maxstake",
                        help="Hard cap on a single bet. WF-validated saturation: 33%.",
                    )

                # ── Section: Edge Gates ────────────────────────────────────────
                _section_header("🎯  Edge Gates",
                                "Default thresholds — per-market overrides set in Markets section below")
                eg1, eg2, eg3 = st.columns([2, 2, 3])
                with eg1:
                    new_min_ev = st.slider("Min EV (default, %)", 1, 60,
                        int(min_ev * 100), key="port_minev")
                with eg2:
                    new_min_prob = st.slider("Min Prob Gate (%)", 10, 80,
                        int(settings.get("min_prob", 0.30) * 100), key="port_minprob",
                        help="Reject long-shots even with +EV. WF-validated optimum: 30%.")
                with eg3:
                    _raw_floor_now = settings.get("min_raw_draw_prob")
                    new_raw_floor = st.slider("Raw Draw Floor (%)", 0, 45,
                        int(round(float(_raw_floor_now or 0) * 100)), key="port_rawfloor",
                        help="Floor on the model's OWN draw probability, before the trailing "
                             "calibrator touches it. 0 = off. Validated at 30% on 22 Sep 2026: "
                             "worst season -6.3k -> -2.1k, max drawdown 83% -> 66%.")
                    st.markdown(
                        f'<div style="font-size:0.8rem;color:#c9d0dc;line-height:1.5">'
                        f'📋 A bet must clear: probability ≥ <b style="color:#a78bfa">{new_min_prob}%</b> '
                        f'AND EV ≥ <b style="color:#a78bfa">+{new_min_ev}%</b>'
                        + (f' AND raw draw ≥ <b style="color:#a78bfa">{new_raw_floor}%</b>' if new_raw_floor else '')
                        + ' (unless market_gates overrides for U2.5/etc.)</div>',
                        unsafe_allow_html=True,
                    )

                # ── Section: Markets ───────────────────────────────────────────
                _section_header("📊  Markets",
                                "Which markets auto-bet considers + per-market gates")
                _all_markets = {"D": "Draw", "over25": "Over 2.5", "under25": "Under 2.5",
                                "H": "Home Win", "A": "Away Win"}
                _current_auto_mkts = settings.get("auto_markets", list(pf.PROFITABLE_MARKETS))
                mk1, mk2, mk3, mk4, mk5 = st.columns(5)
                _new_auto_mkts = []
                for col, (code, label) in zip([mk1, mk2, mk3, mk4, mk5], _all_markets.items()):
                    with col:
                        checked = st.checkbox(
                            label, value=code in _current_auto_mkts, key=f"mkt_toggle_{code}",
                            help="Profitable" if code in pf.PROFITABLE_MARKETS else "Loses money in backtest",
                        )
                        if checked:
                            _new_auto_mkts.append(code)

                _existing_gates = settings.get("market_gates") or {}
                new_u25_gates = st.toggle(
                    "🎚️ Use separate Under 2.5 gates (mp=50%, mev=5%)",
                    value="under25" in _existing_gates,
                    key="port_u25_gates",
                    help=("Adds U2.5 to auto-bet with its own thresholds — raw U2.5 wins "
                          "~52% but its EV distribution is much tighter than draws; the "
                          "40% global EV gate would exclude all U2.5 candidates."),
                )

                # ── Section: Filters ───────────────────────────────────────────
                _section_header("🚫  Filters",
                                "Skip systematically losing patterns identified in walk-forward")
                f1, f2, _ = st.columns([1, 1.5, 2])
                with f1:
                    new_skip_late = st.toggle(
                        "Skip Mar-Apr",
                        value=bool(settings.get("skip_late_season", True)),
                        key="port_skip_late",
                        help="0/7 wins across 2024-25 + 2025-26 in March-April. "
                             "(May was previously bundled in but is now allowed.)",
                    )
                with f2:
                    new_skip_title = st.toggle(
                        "Skip home_title_race",
                        value=bool(settings.get("skip_home_title_race", False)),
                        key="port_skip_title",
                        help="Title-chasing home teams almost never draw.",
                    )

                # ── Section: Optional Phase 4 / multi-season filters (Main) ─────
                _section_header("🧠  Optional escape-hatch filters (defaults OFF)",
                                "Toggle ON if you want to trade peak profit for floor protection. "
                                "Current Main produces £85k 2025-26 peak with all OFF; "
                                "ELO floor 1500 caps that to £35k but never crashes.")
                _all_dows_m   = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
                _all_months_m = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                 "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                mf1, mf2 = st.columns(2)
                with mf1:
                    new_main_banned_dows = st.multiselect(
                        "Banned days of week",
                        options=_all_dows_m,
                        default=list(settings.get("main_banned_dows", [])),
                        key="port_main_banned_dows",
                        help="Mon+Fri were validated as losing on Mock Two but didn't "
                             "transfer cleanly to Main on multi-season; OFF by default.",
                    )
                    new_main_banned_months = st.multiselect(
                        "Banned months",
                        options=_all_months_m,
                        default=list(settings.get("main_banned_months", [])),
                        key="port_main_banned_months",
                        help="Octoberban was overfit; left as opt-in.",
                    )
                with mf2:
                    _main_max_ev_cur = settings.get("main_max_ev_pct")
                    new_main_max_ev_on = st.toggle(
                        "Cap claimed EV (overconfidence guard)",
                        value=_main_max_ev_cur is not None,
                        key="port_main_max_ev_on",
                        help="Phase 1 found high-EV bets calibrate worst.",
                    )
                    new_main_max_ev = (
                        st.slider("Max EV cap (%)", 40, 200,
                                  int((_main_max_ev_cur or 1.0) * 100), 5,
                                  key="port_main_max_ev_val")
                        if new_main_max_ev_on else None
                    )

                # Main ELO-profile filter
                st.markdown(
                    '<div style="margin-top:0.7rem;padding-top:0.5rem;'
                    'border-top:1px dashed rgba(0,229,255,0.20);'
                    'font-size:0.8rem;font-weight:800;letter-spacing:1.4px;'
                    'text-transform:uppercase;color:#00e5ff">'
                    '🎯 ELO-profile filter (Mock Two grid winner: min team ELO 1500)'
                    '</div>', unsafe_allow_html=True,
                )
                mec1, mec2 = st.columns(2)
                with mec1:
                    _mte_cur = settings.get("main_min_team_elo")
                    new_main_min_te_on = st.toggle(
                        "Min team ELO floor",
                        value=_mte_cur is not None,
                        key="port_main_min_te_on",
                        help="Skip if either team's ELO is below this. Mock Two grid "
                             "winner: 1500. Caps Main's £85k peak at ~£35k but eliminates crashes.",
                    )
                    new_main_min_te = (
                        st.slider("Min ELO", 1300, 1700, int(_mte_cur or 1500), 10,
                                  key="port_main_min_te_val")
                        if new_main_min_te_on else None
                    )
                    _mgmin_cur = settings.get("main_elo_gap_min")
                    new_main_gap_min_on = st.toggle(
                        "Min |ΔELO| (skip too-close)",
                        value=_mgmin_cur is not None, key="port_main_gap_min_on",
                    )
                    new_main_gap_min = (
                        st.slider("Min gap", 20, 200, int(_mgmin_cur or 80), 10,
                                  key="port_main_gap_min_val")
                        if new_main_gap_min_on else None
                    )
                with mec2:
                    _mxte_cur = settings.get("main_max_team_elo")
                    new_main_max_te_on = st.toggle(
                        "Max team ELO ceiling",
                        value=_mxte_cur is not None, key="port_main_max_te_on",
                    )
                    new_main_max_te = (
                        st.slider("Max ELO", 1700, 2100, int(_mxte_cur or 1900), 10,
                                  key="port_main_max_te_val")
                        if new_main_max_te_on else None
                    )
                    _mgmax_cur = settings.get("main_elo_gap_max")
                    new_main_gap_max_on = st.toggle(
                        "Max |ΔELO| (skip lopsided)",
                        value=_mgmax_cur is not None, key="port_main_gap_max_on",
                    )
                    new_main_gap_max = (
                        st.slider("Max gap", 100, 500, int(_mgmax_cur or 300), 20,
                                  key="port_main_gap_max_val")
                        if new_main_gap_max_on else None
                    )

                # ── Section: Auto-Bet ──────────────────────────────────────────
                _section_header("🤖  Auto-Bet",
                                "Automatic placement when gates and market filter pass")
                ab1, ab2 = st.columns(2)
                with ab1:
                    new_auto_enabled = st.toggle(
                        "Auto-Bet enabled",
                        value=settings.get("auto_bet_enabled", False),
                        key="port_auto_enabled",
                        help="Automatically place Kelly bets when all gates pass",
                    )
                with ab2:
                    new_auto_thresh = st.slider(
                        "Auto-Bet EV Threshold (%)", 1, 60,
                        int(settings.get("auto_bet_threshold", 0.40) * 100),
                        key="port_auto_thresh",
                        help="Only auto-bet when model EV is this high. Optimum: 40%.",
                    )
                new_use_sim = st.toggle(
                    "Sim-bet correction (reduce stakes when ≥2 bets settle same day)",
                    value=bool(settings.get("use_simultaneous_kelly", True)),
                    key="port_use_sim",
                    help="Mock Two has it built-in; this enables on Main.",
                )
                if new_auto_enabled:
                    st.markdown(
                        f'<div style="padding:0.5rem 0.8rem;background:rgba(0,230,118,0.06);'
                        f'border-left:3px solid #00e676;border-radius:6px;font-size:0.8rem;color:#e8eaf0">'
                        f'✅ Auto-bet ON — will place Kelly bets when EV ≥ +{new_auto_thresh}%, '
                        f'prob ≥ {new_min_prob}% (or per-market overrides), market in '
                        f'{{{", ".join(_new_auto_mkts) or "(none)"}}}, plus filters.</div>',
                        unsafe_allow_html=True,
                    )

                # ── Section: Calibration ───────────────────────────────────────
                _section_header("📐  Calibration", "Probability adjustment from backtest fit")
                new_use_cal = st.toggle(
                    "Apply isotonic probability calibration",
                    value=settings.get("use_calibrated_probs", True),
                    key="port_use_cal",
                    help="Fit on backtest data — corrects systematic over/under-confidence.",
                )

                # ── Section: API ───────────────────────────────────────────────
                _section_header("🔌  Live Odds API",
                                "The Odds API key (free tier — 500 req/month)")
                api_c1, api_c2 = st.columns([2, 3])
                with api_c1:
                    new_api_key = st.text_input(
                        "API Key", value=api_key, type="password", key="port_apikey",
                        help="Free key from the-odds-api.com",
                        label_visibility="collapsed",
                    )
                with api_c2:
                    _usage = pf.get_api_usage()
                    _usage_pct = _usage["count"] / _usage["cap"] * 100 if _usage["cap"] > 0 else 0
                    _usage_col = "#00e676" if _usage_pct < 50 else ("#ffd600" if _usage_pct < 80 else "#ff6fa1")
                    st.markdown(
                        f'<div style="font-size:0.8rem;color:#c9d0dc;padding-top:0.5rem">'
                        f'<span style="color:{_usage_col};font-weight:700">'
                        f'📊 {_usage["count"]}/{_usage["cap"]} calls this month '
                        f'({_usage["remaining"]} left)</span> · Cache: {pf._CACHE_HOURS}h</div>',
                        unsafe_allow_html=True,
                    )

                st.markdown('<div style="margin-top:1rem"></div>', unsafe_allow_html=True)
                save_c, reset_c, _ = st.columns([1, 1, 4])
                with save_c:
                    if st.button("💾 Save Settings", key="save_port_settings"):
                        port["settings"]["min_ev"]              = new_min_ev / 100
                        port["settings"]["kelly_fraction"]      = new_kelly
                        port["settings"]["odds_api_key"]        = new_api_key
                        port["settings"]["auto_bet_enabled"]    = new_auto_enabled
                        port["settings"]["auto_bet_threshold"]  = new_auto_thresh / 100
                        port["settings"]["auto_markets"]        = _new_auto_mkts
                        port["settings"]["min_prob"]            = new_min_prob / 100
                        port["settings"]["min_raw_draw_prob"]   = (new_raw_floor / 100) if new_raw_floor else None
                        port["settings"]["use_calibrated_probs"] = new_use_cal
                        port["settings"]["max_stake_pct"]       = new_max_stake / 100
                        port["settings"]["skip_late_season"]    = new_skip_late
                        port["settings"]["skip_home_title_race"] = new_skip_title
                        port["settings"]["use_simultaneous_kelly"] = new_use_sim
                        # Optional Main filters (default OFF — escape hatches)
                        port["settings"]["main_banned_dows"]   = list(new_main_banned_dows)
                        port["settings"]["main_banned_months"] = list(new_main_banned_months)
                        port["settings"]["main_max_ev_pct"]    = (
                            float(new_main_max_ev) / 100 if new_main_max_ev is not None else None
                        )
                        port["settings"]["main_min_team_elo"]  = (
                            float(new_main_min_te) if new_main_min_te is not None else None
                        )
                        port["settings"]["main_max_team_elo"]  = (
                            float(new_main_max_te) if new_main_max_te is not None else None
                        )
                        port["settings"]["main_elo_gap_min"]   = (
                            float(new_main_gap_min) if new_main_gap_min is not None else None
                        )
                        port["settings"]["main_elo_gap_max"]   = (
                            float(new_main_gap_max) if new_main_gap_max is not None else None
                        )
                        # Per-market gates: when U2.5 is enabled, register its own gates
                        # AND add it to the auto_markets list so it can clear the market filter.
                        if new_u25_gates:
                            port["settings"]["market_gates"] = {
                                "under25": {"min_prob": 0.50, "min_ev": 0.05},
                            }
                            if "under25" not in _new_auto_mkts:
                                _new_auto_mkts.append("under25")
                            port["settings"]["auto_markets"] = _new_auto_mkts
                        else:
                            port["settings"].pop("market_gates", None)
                        # Only rebase an untouched portfolio. This used to check for
                        # settled bets alone, so saving settings with money still on
                        # the table reset the bankroll and silently refunded every
                        # pending stake — observed 2026-08-09, £1,042.64 handed back
                        # while the bet was still live.
                        if not port["bets"]:
                            port["initial_bankroll"] = new_initial
                            port["bankroll"]         = new_initial
                        pf.save_portfolio(port)
                        st.success("Settings saved!")
                        st.rerun()
                with reset_c:
                    if st.button("🗑️ Reset Portfolio", key="reset_port", type="secondary"):
                        st.session_state["_port_confirm_reset"] = True
                if st.session_state.get("_port_confirm_reset"):
                    st.warning("⚠️ This will delete ALL bets and reset your bankroll. Are you sure?")
                    cy, cn, _ = st.columns([1, 1, 4])
                    with cy:
                        if st.button("Yes, reset", key="port_yes"):
                            fresh = {
                                "initial_bankroll": new_initial,
                                "bankroll":         new_initial,
                                "bets":             [],
                                "settings": {
                                    "min_ev":          new_min_ev / 100,
                                    "kelly_fraction":  new_kelly,
                                    "max_stake_pct":   0.10,
                                    "odds_api_key":    new_api_key,
                                },
                            }
                            pf.save_portfolio(fresh)
                            st.session_state["_port_confirm_reset"] = False
                            st.rerun()
                    with cn:
                        if st.button("Cancel", key="port_no"):
                            st.session_state["_port_confirm_reset"] = False
                            st.rerun()

        if n_settled > 0:
            st.success(f"✅ Auto-settled {n_settled} bet{'s' if n_settled > 1 else ''}!")

    # ── Auto-bet (fires on every page load if enabled + API key set) ──────
    auto_enabled   = settings.get("auto_bet_enabled", False)
    auto_threshold = float(settings.get("auto_bet_threshold", 0.15))
    # Auto-bet no longer fires from inside this tab. Until 22 Sep 2026 a second,
    # unlogged copy of the placement loop lived here: it took no auto-bet lock,
    # wrote nothing to activity.log, skipped the no-history gate, priced only
    # Main, and read fixtures 30 days ahead where the shared run reads 7. On
    # 22 Sep it placed three Main bets on fixtures 18 days away that the shared
    # run had just reported as "No upcoming fixtures". Every placement now goes
    # through _session_auto_bet_run (app load and the hourly runner), so there
    # is exactly one gate list, one lock and one log.

    with _t_over:
        # ── P&L Hero ─────────────────────────────────────────────────────────
        profit   = stats["profit"]
        bankroll = stats["bankroll"]
        roi      = stats["roi"]
        pending_bets  = [b for b in port["bets"] if b["status"] == "pending"]
        pending_stake = sum(b["stake"] for b in pending_bets)

        if stats["n_settled"] == 0 and not pending_bets:
            hero_class = "pnl-neutral"
        elif profit >= 0:
            hero_class = "pnl-profit"
        else:
            hero_class = "pnl-loss"

        sign   = "+" if profit >= 0 else ""
        arrow  = "▲" if profit >= 0 else "▼"

        # ── Story-driven journey: Started → Now → Potential ──────────────────
        initial = port["initial_bankroll"]
        wealth_now = bankroll + pending_stake  # cash + capital locked in pending
        # Best case: all pending win → bankroll + sum(stake * odds)
        best_case  = bankroll + sum(b["stake"] * b["odds"] for b in pending_bets)
        # Worst case: all pending lose → bankroll stays as-is (stakes already deducted)
        worst_case = bankroll
        profit_pct = (profit / initial * 100) if initial else 0
        delta_col  = "#00e676" if profit >= 0 else "#ff6fa1"
        delta_arrow = "▲" if profit >= 0 else "▼"

        st.markdown(f"""
        <div class="pnl-hero {hero_class}">
            <div class="pnl-tag">📊 MOCK PORTFOLIO · PAPER BETS ONLY · NOT REAL MONEY</div>
            <div class="pnl-amount">{md.fmt_money(profit, pence=True)}</div>
            <div class="pnl-subtitle">
                {arrow} {sign}{roi:.1f}% ROI on settled bets
            </div>
        </div>

        <div class="pnl-journey">
          <div class="pj-step pj-start">
            <div class="pj-lbl">STARTED WITH</div>
            <div class="pj-val">£{initial:,.0f}</div>
            <div class="pj-sub">initial bankroll</div>
          </div>
          <div class="pj-arrow"><span style="color:{delta_col}">{delta_arrow}</span>
            <span class="pj-arrow-sub" style="color:{delta_col}">
              {md.fmt_money(profit)}<br>({sign}{profit_pct:.1f}%)
            </span>
          </div>
          <div class="pj-step pj-now">
            <div class="pj-lbl">CURRENT WEALTH</div>
            <div class="pj-val">£{wealth_now:,.0f}</div>
            <div class="pj-sub">
              £{bankroll:,.0f} cash &nbsp;+&nbsp;
              <span style="color:#ffd600">£{pending_stake:,.0f} pending</span>
            </div>
          </div>
          <div class="pj-arrow pj-arrow-future">
            <div class="pj-future-lbl">{stats['n_pending']} bet{'s' if stats['n_pending']!=1 else ''} could resolve to</div>
          </div>
          <div class="pj-step pj-future">
            <div class="pj-future-row">
              <div class="pj-future-half pj-future-win">
                <div class="pj-future-lbl-small">IF ALL WIN</div>
                <div class="pj-future-val pj-future-win-val">£{best_case:,.0f}</div>
              </div>
              <div class="pj-future-half pj-future-lose">
                <div class="pj-future-lbl-small">IF ALL LOSE</div>
                <div class="pj-future-val pj-future-lose-val">£{worst_case:,.0f}</div>
              </div>
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

        # ── Stats row ─────────────────────────────────────────────────────────
        def _stat(val, lbl, color="#e8eaf0"):
            return (f'<div class="pstat-card">'
                    f'<div class="pstat-val" style="color:{color}">{val}</div>'
                    f'<div class="pstat-lbl">{lbl}</div></div>')

        roi_col  = "#00e676" if roi >= 0 else "#ff6fa1"
        ev_col   = "#b39dff"
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1: st.markdown(_stat(f"£{bankroll:,.0f}", "BANKROLL"), unsafe_allow_html=True)
        with c2: st.markdown(_stat(str(stats["n_settled"]), "SETTLED"), unsafe_allow_html=True)
        with c3: st.markdown(_stat(f"{stats['win_rate']:.0f}%", "WIN RATE"), unsafe_allow_html=True)
        with c4: st.markdown(_stat(f"{sign}{roi:.1f}%", "ROI", roi_col), unsafe_allow_html=True)
        with c5: st.markdown(_stat(f"+{stats['avg_ev_pct']:.1f}%" if stats["avg_ev_pct"] >= 0 else f"{stats['avg_ev_pct']:.1f}%", "MODEL EXPECTED", ev_col), unsafe_allow_html=True)

        st.markdown('<div class="divider" style="margin:1.2rem 0"></div>', unsafe_allow_html=True)

        # ── Bankroll chart (full width) ───────────────────────────────────────
        st.markdown('<p class="section-label">BANKROLL HISTORY</p>', unsafe_allow_html=True)
        _bankroll_chart_scopes(port, pending_bets, bankroll)

        _render_risk_edge_strip(port)

    with _t_open:
        # ── Pending bets — singles only; accas live in their own section below ──
        pending_singles = [b for b in pending_bets if b.get("type") != "acca"]
        pending_accas   = [b for b in pending_bets if b.get("type") == "acca"]

        st.markdown('<div class="divider" style="margin:1.5rem 0 1rem"></div>', unsafe_allow_html=True)
        st.markdown('<p class="section-label">PENDING BETS · Singles</p>', unsafe_allow_html=True)

        if pending_singles:
            mkt_colors = {"H": "#3d6eff", "D": "#ffd600", "A": "#ff4081",
                          "over25": "#7c4dff", "under25": "#00e5ff"}

            def _render_pending_card(bet: dict) -> None:
                _pending_card(bet, port, pf.save_portfolio, "main")

            # Most-recent 8 single bets, rendered two per row
            recent = pending_singles[-8:]
            for i in range(0, len(recent), 2):
                cols = st.columns(2)
                with cols[0]:
                    _render_pending_card(recent[i])
                if i + 1 < len(recent):
                    with cols[1]:
                        _render_pending_card(recent[i + 1])
        else:
            st.markdown(
                '<p style="color:#9aa6ba;font-size:0.9rem;text-align:center;padding:2.5rem 0">'
                'No pending single bets</p>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="divider" style="margin:1.5rem 0"></div>', unsafe_allow_html=True)

        # ── Next matchday · what Main would bet ─────────────────────────────
        # Rebuilt 25 Sep 2026. The old Value Bet Scanner repriced every market with
        # no gates, so it offered home/away/over "value" with Kelly stakes the
        # strategy never places, and draws that fail the raw floor. Verdicts now
        # come from matchday_state, a dry run of the real auto-bet.
        st.markdown('<p class="section-label">NEXT MATCHDAY · WHAT MAIN WOULD BET</p>',
                    unsafe_allow_html=True)
        _mk = " and ".join(md.MARKET_LABELS.get(m, m) for m in settings.get("auto_markets", []))
        st.markdown(
            '<div class="scan-explainer">Each verdict is a dry run of the live auto-bet '
            f'on a copy of this portfolio: the same gates, caps and stakes. The strategy '
            f'bets <b>{_mk}</b> only. Other markets appear when you switch on '
            '"Show every market", for information, with no stake.</div>',
            unsafe_allow_html=True)
        show_all = st.toggle("Show every market", key="scan_show_all", value=False)

        state = matchday_state(df, dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m,
                               draw_fc, teams, elo_dict)
        verdicts = state["verdicts"]["main"]
        live_odds = state["odds"]
        if not state["preds"]:
            st.info("No upcoming fixtures in the next 30 days.")
        else:
            current_date = None
            for q in state["preds"]:
                home, away = q["home"], q["away"]
                p_h, p_d, p_a = q["main"]["home_win"], q["main"]["draw"], q["main"]["away_win"]
                p_o25 = q["p_o25"]
                api_odds = live_odds.get((home, away), {})
                fix_key = f"{home}_{away}".replace(" ", "").replace("'", "").replace("-", "")
                date_str = q["date"]
                fdate = q["fix_date"]
                if fdate != current_date:
                    current_date = fdate
                    st.markdown(
                        f'<p class="scan-day">{current_date.strftime("%A %-d %B")}</p>',
                        unsafe_allow_html=True)
                _fixture_card(q, state, key="pf", lines=("main",))
                if show_all and api_odds:
                    st.markdown(_market_grid_html(home, away, p_h, p_d, p_a, p_o25, api_odds),
                                unsafe_allow_html=True)

                # Bet slip expander — bigger, more prominent label
                with st.expander(f"✍️  Manual bet · {home} v {away}", expanded=False):
                    mkt_options = [
                        f"Home Win ({home})", "Draw", f"Away Win ({away})",
                        "Over 2.5 Goals", "Under 2.5 Goals",
                    ]
                    # Pre-select the best EV market
                    _mkt_evs = [
                        ("H",      p_h,     api_odds.get("H", 2.0)),
                        ("D",      p_d,     api_odds.get("D", 3.0)),
                        ("A",      p_a,     api_odds.get("A", 3.0)),
                        ("over25", p_o25,   api_odds.get("over25", 2.0)),
                        ("under25",1-p_o25, api_odds.get("under25", 2.0)),
                    ]
                    _best_idx = max(range(len(_mkt_evs)),
                                    key=lambda i: pf.compute_ev(_mkt_evs[i][1], _mkt_evs[i][2]))
                    bc1, bc2, bc3, bc4 = st.columns([3, 2, 2, 2])
                    with bc1:
                        mkt_sel = st.selectbox("Market", mkt_options, index=_best_idx, key=f"mkt_{fix_key}")
                        if "Home" in mkt_sel:
                            mkt_code, prob_sel, sel_label = "H",       p_h,       f"Home Win ({home})"
                        elif "Away" in mkt_sel:
                            mkt_code, prob_sel, sel_label = "A",       p_a,       f"Away Win ({away})"
                        elif "Over" in mkt_sel:
                            mkt_code, prob_sel, sel_label = "over25",  p_o25,     "Over 2.5 Goals"
                        elif "Under" in mkt_sel:
                            mkt_code, prob_sel, sel_label = "under25", 1-p_o25,   "Under 2.5 Goals"
                        else:
                            mkt_code, prob_sel, sel_label = "D",       p_d,       "Draw"
                    with bc2:
                        _ou_key = "over25" if "Over" in mkt_sel else "under25"
                        _default_o = float(api_odds.get(mkt_code, api_odds.get(_ou_key, 2.0))) if api_odds else 2.0
                        odds_inp = st.number_input(
                            "Decimal Odds", 1.01, 200.0, _default_o, 0.05,
                            key=f"odds_{fix_key}", format="%.2f",
                        )
                    with bc3:
                        ev_val    = pf.compute_ev(prob_sel, odds_inp)
                        kelly_rec = pf.kelly_stake_amount(prob_sel, odds_inp, bankroll,
                                                          kelly_frac, max_stake_pct)
                        stake_inp = st.number_input(
                            "Stake (£)", 1.0, max(float(bankroll), 1.0),
                            max(float(kelly_rec), 1.0), 1.0,
                            key=f"stake_{fix_key}", format="%.2f",
                        )
                    with bc4:
                        ev_color = "#00e676" if ev_val >= min_ev else ("#ffd600" if ev_val >= 0 else "#ff6fa1")
                        st.markdown(f"""
                        <div style="padding-top:0.25rem">
                            <div style="font-size:0.8rem;color:#b8c0d0;text-transform:uppercase;letter-spacing:1px">Model EV</div>
                            <div style="font-size:1.5rem;font-weight:800;color:{ev_color}">
                                {"+" if ev_val >= 0 else ""}{ev_val*100:.1f}%
                            </div>
                            <div style="font-size:0.8rem;color:#b8c0d0">Kelly: £{kelly_rec:.0f}</div>
                            <div style="font-size:0.8rem;color:#b8c0d0">Implied: {pf.implied_prob(odds_inp)*100:.1f}%</div>
                        </div>""", unsafe_allow_html=True)

                    if ev_val < 0:
                        st.warning("⚠️ Negative EV — model says these odds aren't value.")
                    elif 0 <= ev_val < min_ev:
                        st.info(f"ℹ️ Below your +{int(min_ev*100)}% threshold but still positive EV.")

                    already = any(
                        b.get("type") != "acca"
                        and b["status"] == "pending"
                        and b["home"] == home and b["away"] == away
                        and b["market"] == mkt_code
                        for b in port["bets"]
                    )
                    if already:
                        st.warning("⚠️ Already have a pending bet on this market.")
                    elif stake_inp > bankroll:
                        st.error(f"Insufficient bankroll — £{bankroll:.2f} available.")
                    else:
                        pot_return = round(stake_inp * odds_inp, 2)
                        pot_profit = round(pot_return - stake_inp, 2)
                        st.markdown(
                            f'<div class="bet-return-box">'
                            f'<div>'
                            f'<div style="font-size:0.88rem;color:#b8c0d0;text-transform:uppercase;letter-spacing:1px">Potential Return</div>'
                            f'<div class="bet-return-total">£{pot_return:,.2f}</div>'
                            f'</div>'
                            f'<div class="bet-return-detail">+£{pot_profit:,.2f} profit</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        if st.button(f"✅  Place £{stake_inp:.0f} on {sel_label}",
                                     key=f"place_{fix_key}_{mkt_code}", type="primary"):
                            pf.place_bet(port, home, away, date_str, mkt_code, sel_label,
                                         prob_sel, odds_inp, stake_inp)
                            pf.save_portfolio(port)
                            st.success(f"🎯 Bet placed! £{stake_inp:.0f} on {sel_label} @ {odds_inp:.2f}")
                            st.rerun()


        st.markdown('<div class="divider" style="margin:1.5rem 0"></div>', unsafe_allow_html=True)

    with _t_hist:
        _bet_history(port, "main", "BET HISTORY · Singles")

        st.markdown('<div class="divider" style="margin:1.5rem 0"></div>', unsafe_allow_html=True)

        _clv_section(port, df)

    with _t_set:
        # ── Historical EV Backtest ────────────────────────────────────────────
        with st.expander("📜  Historical EV Backtest — could you beat the bookies on past data?", expanded=False):
            st.markdown("""
            <div style="font-size:0.82rem;color:#b8c0d0;margin-bottom:1rem;line-height:1.6">
                Simulates what would have happened if you had placed Kelly-sized bets on every match
                where the <b style="color:#ccd">DC + XGB + Draw Specialist</b> ensemble identified a
                value opportunity vs actual <b style="color:#ccd">Bet365 closing odds</b> from our
                historical CSV data.
                Training is strictly cut off before each test window — no data leakage.
                Results directly answer: <i>does our model have long-run edge over the bookmaker?</i>
            </div>""", unsafe_allow_html=True)

            # ── Quick presets ─────────────────────────────────────────────
            _render_backtest_presets("hbt")

            # Multi-season note (matches Mock Two)
            st.markdown(
                '<div style="background:linear-gradient(135deg,rgba(0,229,255,0.07),rgba(124,77,255,0.04));'
                'border-left:3px solid #00e5ff;border-radius:8px;padding:0.7rem 1rem;'
                'margin-bottom:0.9rem;font-size:0.82rem;color:#cdd;line-height:1.5">'
                '💡 <b style="color:#00e5ff">Multi-season backtests:</b> '
                "test_weeks ≥ 80 spans more than one season. Recent seasons are "
                "the most representative — older data includes teams since "
                "relegated/promoted, and ELO ratings stabilise as more matches "
                "accumulate. <b>2025-26 is most predictive of next season's "
                "behaviour.</b> Defaults below match your saved live config."
                '</div>', unsafe_allow_html=True,
            )

            hc1, hc2, hc3, hc4, hc5, hc6 = st.columns(6)
            with hc1:
                hbt_weeks  = st.slider("Test Window (weeks)", 8, 200, 40,
                                        key="hbt_weeks",
                                        help="Default 40 ≈ one full season back from "
                                             "the latest match (Aug–May). 27 ≈ recent "
                                             "6 months (mid-season view). Beyond ~52 "
                                             "the single-split design goes stale — "
                                             "the model trains only on pre-window data.")
            with hc2:
                hbt_min_ev = st.slider("Min EV (%)", 1, 60,
                                        int(float(settings.get("min_ev", 0.40)) * 100),
                                        key="hbt_minev")
            with hc3:
                hbt_min_prob = st.slider(
                    "Min Prob Gate (%)", 0, 80,
                    int(settings.get("min_prob", 0.30) * 100),
                    key="hbt_minprob",
                    help="Reject candidates whose model probability is below this floor.",
                )
            with hc4:
                _kf = float(settings.get("kelly_fraction", 1.0))
                _kf_options = [0.25, 0.5, 0.75, 1.0]
                _kf_default = min(_kf_options, key=lambda x: abs(x - _kf))
                hbt_kelly  = st.select_slider(
                    "Kelly Fraction", _kf_options, _kf_default, key="hbt_kelly",
                    format_func=lambda x: f"{int(x*100)}%",
                )
            with hc5:
                hbt_max_stake = st.slider(
                    "Max Stake (% of bankroll)", 5, 50,
                    int(settings.get("max_stake_pct", 0.33) * 100),
                    key="hbt_maxstake",
                    help="Cap on a single bet. 33% = practical saturation.",
                )
            with hc6:
                hbt_bankroll = st.number_input(
                    "Bankroll (£)", 100.0, 100000.0, 10000.0, 1000.0,
                    key="hbt_bankroll", format="%.0f",
                )

            fc1, fc2, fc3, fc4 = st.columns([1.1, 1.3, 1.2, 1])
            with fc1:
                hbt_skip_late = st.checkbox(
                    "Skip Mar-Apr",
                    value=bool(settings.get("skip_late_season", True)),
                    key="hbt_skip_late",
                    help="0/7 wins across 2024-25 + 2025-26 in March-April. "
                         "(May was previously bundled in but is now allowed.)",
                )
            with fc2:
                hbt_skip_title = st.checkbox(
                    "Skip home_title_race",
                    value=bool(settings.get("skip_home_title_race", False)),
                    key="hbt_skip_title",
                    help="0/6 wins when home team chasing title (2025-26).",
                )
            with fc3:
                hbt_sim_main = st.checkbox(
                    "Sim-bet correction",
                    value=bool(settings.get("use_simultaneous_kelly", True)),
                    key="hbt_sim",
                    help="Reduce stake when multiple bets settle the same day.",
                )
            with fc4:
                _odds_options = ["B365", "Max", "Avg", "PS"]
                hbt_odds_src = st.selectbox(
                    "Place at",
                    options=_odds_options,
                    index=_odds_options.index("Max"),
                    key="hbt_odds_src",
                    help="The price you actually win at if your bet hits. "
                         "Multi-season grid optimum: Max (best CLV when paired with PS).",
                )

            # Markets row — U2.5 separate-gates toggle
            mc1, mc2 = st.columns([1.5, 3])
            with mc1:
                hbt_u25_gates = st.checkbox(
                    "Include Under 2.5 (separate gates)",
                    value="under25" in (settings.get("market_gates") or {}),
                    key="hbt_u25_gates",
                    help="Adds U2.5 to the simulated market set with mp=50%, mev=5%.",
                )
            with mc2:
                if hbt_u25_gates:
                    st.markdown(
                        '<div style="font-size:0.86rem;color:#a78bfa;padding-top:0.55rem">'
                        'Backtest will include <b>Draw + Under 2.5</b> with separate per-market gates '
                        '(U2.5: mp ≥ 50%, ev ≥ 5%).</div>',
                        unsafe_allow_html=True,
                    )

            _detect_options = ["(same as place)", "B365", "Max", "Avg", "PS"]
            hbt_detect_src = st.selectbox(
                "Detect EV against (optional — leave 'same as place' for single-source)",
                options=_detect_options,
                index=_detect_options.index("PS"),
                key="hbt_detect_src",
                help="Multi-season grid optimum: detect at PS, place at Max.",
            )

            # ── Optional Phase 4 / ELO filter controls — defaulted from settings ──
            st.markdown(
                '<div style="margin:0.7rem 0 0.4rem;padding-top:0.6rem;'
                'border-top:1px dashed rgba(0,229,255,0.25);'
                'font-size:0.8rem;font-weight:800;letter-spacing:1.4px;'
                'text-transform:uppercase;color:#00e5ff">'
                '🧠 Optional escape-hatch filters (defaults match saved live settings)'
                '</div>', unsafe_allow_html=True,
            )
            _all_dows_h   = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            _all_months_h = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                             "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            bf1, bf2, bf3 = st.columns([1.2, 1.2, 1.6])
            with bf1:
                hbt_banned_dows = st.multiselect(
                    "Banned days (DOW)",
                    options=_all_dows_h,
                    default=list(settings.get("main_banned_dows", [])),
                    key="hbt_banned_dows",
                )
            with bf2:
                hbt_banned_months = st.multiselect(
                    "Banned months",
                    options=_all_months_h,
                    default=list(settings.get("main_banned_months", [])),
                    key="hbt_banned_months",
                )
            with bf3:
                _max_ev_default = settings.get("main_max_ev_pct")
                hbt_max_ev_on = st.checkbox(
                    "Cap claimed EV (overconfidence guard)",
                    value=_max_ev_default is not None,
                    key="hbt_max_ev_on",
                )
                hbt_max_ev = (
                    st.slider("Max EV cap (%)", 40, 200,
                              int((_max_ev_default or 1.0) * 100), 5,
                              key="hbt_max_ev_val")
                    if hbt_max_ev_on else None
                )

            # ELO-profile filter row
            st.markdown(
                '<div style="margin-top:0.7rem;font-size:0.8rem;font-weight:700;'
                'color:#a78bfa">🎯 ELO-profile filter (Mock Two grid winner: 1500)</div>',
                unsafe_allow_html=True,
            )
            be1, be2, be3, be4 = st.columns(4)
            with be1:
                _mte = settings.get("main_min_team_elo")
                hbt_min_te_on = st.checkbox(
                    "Min team ELO floor", value=_mte is not None,
                    key="hbt_min_te_on",
                    help="Skip if either team is below this ELO. Trade peak £85k for £6k floor.",
                )
                hbt_min_te = (st.slider("Min ELO", 1300, 1700, int(_mte or 1500),
                                         10, key="hbt_min_te_val")
                              if hbt_min_te_on else None)
            with be2:
                _mxe = settings.get("main_max_team_elo")
                hbt_max_te_on = st.checkbox(
                    "Max team ELO ceiling", value=_mxe is not None,
                    key="hbt_max_te_on",
                )
                hbt_max_te = (st.slider("Max ELO", 1700, 2100, int(_mxe or 1900),
                                         10, key="hbt_max_te_val")
                              if hbt_max_te_on else None)
            with be3:
                _gmin = settings.get("main_elo_gap_min")
                hbt_gap_min_on = st.checkbox(
                    "Min |ΔELO|", value=_gmin is not None, key="hbt_gap_min_on",
                )
                hbt_gap_min = (st.slider("Min gap", 20, 200, int(_gmin or 80),
                                          10, key="hbt_gap_min_val")
                               if hbt_gap_min_on else None)
            with be4:
                _gmax = settings.get("main_elo_gap_max")
                hbt_gap_max_on = st.checkbox(
                    "Max |ΔELO|", value=_gmax is not None, key="hbt_gap_max_on",
                )
                hbt_gap_max = (st.slider("Max gap", 100, 500, int(_gmax or 300),
                                          20, key="hbt_gap_max_val")
                               if hbt_gap_max_on else None)

            if st.button("🔄  Run Simulation", key="run_hbt", type="primary"):
                with st.spinner("Running EV simulation on historical match data..."):
                    bt_df = backtest_models(df, df_features, test_weeks=hbt_weeks)
                    _bt_markets = set(settings.get("auto_markets", list(pf.PROFITABLE_MARKETS)))
                    _detect_main = None if hbt_detect_src == "(same as place)" else str(hbt_detect_src)
                    # When U2.5 toggle is on, force-add it to the market set and apply its gates
                    if hbt_u25_gates:
                        _bt_markets = set(_bt_markets) | {"under25"}
                        _market_gates = {"under25": {"min_prob": 0.50, "min_ev": 0.05}}
                    else:
                        _market_gates = settings.get("market_gates")
                    log_df, summary = pf.ev_backtest_simulate(
                        bt_df, df,
                        min_ev_pct=float(hbt_min_ev),
                        kelly_frac=float(hbt_kelly),
                        max_stake_pct=float(hbt_max_stake) / 100.0,
                        initial_bankroll=float(hbt_bankroll),
                        allowed_markets=_bt_markets,
                        min_prob=float(hbt_min_prob) / 100.0,
                        skip_late_season=bool(hbt_skip_late),
                        skip_home_title_race=bool(hbt_skip_title),
                        odds_source=str(hbt_odds_src),
                        detect_source=_detect_main,
                        enable_simultaneous_correction=bool(hbt_sim_main),
                        market_gates=_market_gates,
                        # Honest calibration: fitted strictly BEFORE the eval window
                        # (never the live cached_calibrators — those overlap it)
                        calibrators=cached_honest_calibrators(len(df), int(hbt_weeks)),
                        # Optional Phase 4 + ELO filters (default OFF)
                        banned_dows=set(hbt_banned_dows) if hbt_banned_dows else None,
                        banned_months=set(hbt_banned_months) if hbt_banned_months else None,
                        max_ev_pct=(hbt_max_ev / 100.0 if hbt_max_ev is not None else None),
                        min_team_elo=float(hbt_min_te) if hbt_min_te is not None else None,
                        max_team_elo=float(hbt_max_te) if hbt_max_te is not None else None,
                        elo_gap_min=float(hbt_gap_min) if hbt_gap_min is not None else None,
                        elo_gap_max=float(hbt_gap_max) if hbt_gap_max is not None else None,
                        # No-history gate, mirroring live so the backtest measures
                        # the gate as it actually runs
                        min_team_matches=settings.get("min_team_matches"),
                        df_features=df_features,
                    )
                    st.session_state["_hbt_log"]     = log_df
                    st.session_state["_hbt_summary"] = summary

            if "_hbt_summary" in st.session_state:
                summary = st.session_state["_hbt_summary"]
                log_df  = st.session_state["_hbt_log"]

                if "error" in summary:
                    st.error(summary["error"])
                else:
                    sim_profit = summary["profit"]
                    sim_roi    = summary["roi"]
                    sim_col    = "#00e676" if sim_profit >= 0 else "#ff6fa1"

                    ms1, ms2, ms3, ms4, ms5 = st.columns(5)
                    with ms1: st.metric("Final Bankroll", f"£{summary['final']:,.0f}",
                                        f"{md.fmt_money(sim_profit)}")
                    with ms2: st.metric("ROI", f"{'+'  if sim_roi >= 0 else ''}{sim_roi:.1f}%")
                    with ms3:
                        _skipped = summary.get("skipped_min_prob", 0)
                        st.metric(
                            "Total Bets", str(summary["n_bets"]),
                            f"−{_skipped} below min-prob" if _skipped else None,
                            delta_color="off",
                        )
                    with ms4: st.metric("Win Rate", f"{summary['win_rate']:.0f}%")
                    with ms5: st.metric("Avg Odds", f"{summary['avg_odds']:.2f}")

                    if not log_df.empty:
                        _init_br = summary["initial"]
                        x_h = list(range(len(log_df) + 1))
                        y_h = [float(_init_br)] + [float(v) for v in log_df["Bankroll"].tolist()]
                        line_col = "#00e676" if y_h[-1] >= _init_br else "#ff6fa1"

                        fig_hbt = go.Figure()

                        # Insert baseline-crossing points so green/red fills don't bleed
                        # past the actual line on segments that straddle the baseline.
                        x_exp: list[float] = [x_h[0]]
                        y_exp: list[float] = [y_h[0]]
                        for i in range(1, len(y_h)):
                            y_prev, y_cur = y_h[i - 1], y_h[i]
                            if (y_prev - _init_br) * (y_cur - _init_br) < 0:
                                t = (_init_br - y_prev) / (y_cur - y_prev)
                                x_cross = x_h[i - 1] + t * (x_h[i] - x_h[i - 1])
                                x_exp.append(x_cross); y_exp.append(_init_br)
                            x_exp.append(x_h[i]); y_exp.append(y_cur)

                        y_up = [max(v, _init_br) for v in y_exp]
                        y_dn = [min(v, _init_br) for v in y_exp]
                        baseline = [_init_br] * len(y_exp)

                        # Green fill from baseline up to bankroll where bankroll ≥ baseline
                        fig_hbt.add_trace(go.Scatter(
                            x=x_exp, y=baseline, mode="lines",
                            line=dict(width=0, color="rgba(0,0,0,0)"),
                            hoverinfo="skip", showlegend=False,
                        ))
                        fig_hbt.add_trace(go.Scatter(
                            x=x_exp, y=y_up, mode="lines",
                            line=dict(width=0, color="rgba(0,0,0,0)"),
                            fill="tonexty", fillcolor="rgba(0,230,118,0.22)",
                            hoverinfo="skip", showlegend=False,
                        ))
                        # Red fill from baseline down to bankroll where bankroll ≤ baseline
                        fig_hbt.add_trace(go.Scatter(
                            x=x_exp, y=baseline, mode="lines",
                            line=dict(width=0, color="rgba(0,0,0,0)"),
                            hoverinfo="skip", showlegend=False,
                        ))
                        fig_hbt.add_trace(go.Scatter(
                            x=x_exp, y=y_dn, mode="lines",
                            line=dict(width=0, color="rgba(0,0,0,0)"),
                            fill="tonexty", fillcolor="rgba(255,64,129,0.22)",
                            hoverinfo="skip", showlegend=False,
                        ))

                        # Baseline line + label
                        fig_hbt.add_hline(
                            y=_init_br, line_color="rgba(255,255,255,0.30)", line_dash="dot",
                            annotation_text=f"Start £{_init_br:,.0f}",
                            annotation_font=dict(color="#c9d0dc", size=14, family="Inter"),
                            annotation_position="top left",
                        )

                        # Soft halo + main line with win/loss markers
                        deltas = [0.0] + [y_h[i] - y_h[i - 1] for i in range(1, len(y_h))]
                        marker_symbols = ["circle"] + [
                            "triangle-up" if d > 0 else ("triangle-down" if d < 0 else "circle-open")
                            for d in deltas[1:]
                        ]
                        marker_colors = ["#8892a4"] + [
                            "#00e676" if d > 0 else ("#ff6fa1" if d < 0 else "#c9d0dc")
                            for d in deltas[1:]
                        ]
                        marker_sizes = [0] + [11 if d != 0 else 5 for d in deltas[1:]]
                        hover_texts = ["Start"] + [
                            ("▲ WON "  + f"+£{d:,.2f}") if d > 0 else
                            ("▼ LOST " + f"−£{abs(d):,.2f}") if d < 0 else
                            "No change"
                            for d in deltas[1:]
                        ]

                        fig_hbt.add_trace(go.Scatter(
                            x=x_h, y=y_h, mode="lines",
                            line=dict(color=f"rgba({_hex_to_rgb(line_col)},0.30)", width=10),
                            hoverinfo="skip", showlegend=False,
                        ))
                        fig_hbt.add_trace(go.Scatter(
                            x=x_h, y=y_h, mode="lines+markers",
                            line=dict(color=line_col, width=3.2, shape="linear"),
                            marker=dict(
                                symbol=marker_symbols, size=marker_sizes,
                                color=marker_colors,
                                line=dict(color="#0a0e1a", width=1.2),
                            ),
                            text=hover_texts,
                            hovertemplate=("<b>Bet %{x}</b><br>%{text}<br>"
                                           "<b style='font-size:14px'>Bankroll £%{y:,.2f}</b><extra></extra>"),
                            hoverlabel=dict(
                                bgcolor="#1a1d27", bordercolor=line_col,
                                font=dict(size=14, family="Inter", color="#e8eaf0"),
                            ),
                            showlegend=False,
                        ))

                        # Peak / Low / NOW badges
                        peak_idx   = int(np.argmax(y_h))
                        trough_idx = int(np.argmin(y_h))
                        if peak_idx > 0 and y_h[peak_idx] > _init_br * 1.05:
                            fig_hbt.add_annotation(
                                x=x_h[peak_idx], y=y_h[peak_idx],
                                text=f"<b>Peak</b><br>£{y_h[peak_idx]:,.0f}",
                                showarrow=True, arrowhead=2, arrowcolor="#00e676",
                                arrowsize=1.2, arrowwidth=1.5, ax=0, ay=-38,
                                font=dict(size=12, color="#00e676", family="Inter"),
                                bgcolor="rgba(0,230,118,0.10)",
                                bordercolor="rgba(0,230,118,0.4)",
                                borderpad=4, borderwidth=1,
                            )
                        if (trough_idx > 0 and y_h[trough_idx] < _init_br * 0.95
                                and trough_idx != peak_idx):
                            fig_hbt.add_annotation(
                                x=x_h[trough_idx], y=y_h[trough_idx],
                                text=f"<b>Low</b><br>£{y_h[trough_idx]:,.0f}",
                                showarrow=True, arrowhead=2, arrowcolor="#ff4081",
                                arrowsize=1.2, arrowwidth=1.5, ax=0, ay=38,
                                font=dict(size=12, color="#ff4081", family="Inter"),
                                bgcolor="rgba(255,64,129,0.10)",
                                bordercolor="rgba(255,64,129,0.4)",
                                borderpad=4, borderwidth=1,
                            )
                        fig_hbt.add_annotation(
                            x=x_h[-1], y=y_h[-1],
                            text=f"<b>NOW · £{y_h[-1]:,.0f}</b>",
                            showarrow=False, xshift=15,
                            font=dict(size=14, color="#fff", family="Inter"),
                            bgcolor=line_col, bordercolor=line_col,
                            borderpad=8, borderwidth=2, xanchor="left",
                        )

                        fig_hbt.update_layout(
                            **{k: v for k, v in DARK.items() if k != "margin"},
                            height=460, showlegend=False,
                            margin=dict(t=40, b=40, l=20, r=140),
                            xaxis=dict(
                                title=dict(text="BET NUMBER",
                                           font=dict(size=12, color="#7c4dff", family="Inter"),
                                           standoff=18),
                                showgrid=False, showticklabels=True,
                                tickfont=dict(size=13, color="#c9d0dc", family="Inter"),
                                zeroline=False,
                            ),
                            yaxis=dict(
                                title=dict(text="BANKROLL",
                                           font=dict(size=12, color="#7c4dff", family="Inter"),
                                           standoff=14),
                                gridcolor="rgba(255,255,255,0.05)",
                                tickprefix="£",
                                tickfont=dict(size=14, color="#cdd", family="Inter"),
                                zeroline=False, tickformat=",.0f",
                            ),
                        )
                        st.plotly_chart(fig_hbt, use_container_width=True, config={"displayModeBar": False})

                        _render_backtest_clv_trend(log_df, df, key_prefix="hbt")

                        disp_cols = ["Date", "Match", "Market", "Model%", "Implied%",
                                     "EV", "Odds", "Stake", "Result", "Profit", "Bankroll"]
                        st.dataframe(
                            log_df[[c for c in disp_cols if c in log_df.columns]],
                            use_container_width=True,
                            hide_index=True,
                            height=min(400, 60 + len(log_df) * 35),
                            column_config={
                                "Bankroll": st.column_config.NumberColumn("Bankroll", format="£%.2f"),
                                "Stake":    st.column_config.NumberColumn("Stake",    format="£%.2f"),
                                "Profit":   st.column_config.NumberColumn("P&L",      format="£%.2f"),
                            },
                        )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 7 — Mock Portfolio Two (research-track A/B vs main)
# ─────────────────────────────────────────────────────────────────────────────

def tab_portfolio_two(df, df_features, dc_r, dc_draw_r, xgb_m, feat_cols,
                      draw_xgb_m, draw_fc, teams, elo_dict):
    """Parallel paper-trading portfolio with the research-track stack:
    Dixon-Coles + Karlis-Ntzoufras diagonal inflation, Baker-McHale
    uncertainty-shrunk Kelly, and simultaneous-bet correction. Lives next to
    the main portfolio so end-of-season comparison decides what graduates.
    """
    # Fit K-N model (cached) and per-bin variances (cached on backtest)
    with st.spinner("Fitting research-track model…"):
        try:
            dc_kn_r = cached_dc_kn(f"{len(df)}_{df['Date'].max().date()}")
        except Exception as e:
            st.error(f"Could not fit K-N model: {e}")
            return
        try:
            bin_vars = cached_bin_variances(len(df))
        except Exception:
            bin_vars = {}

    # Load, settle and back-fill CLV for both lines so the comparison numbers
    # match. Each file is saved only when something changed, and only under the
    # auto-bet lock (this used to rewrite Main's file on every load, outside the
    # lock, which could overwrite a runner pass and forced a matchday recompute).
    port2, _     = pf.settle_and_save(df, "two")
    main_port, _ = pf.settle_and_save(df, "main")

    settings = port2["settings"]
    api_key  = pf.resolve_odds_api_key(main_port.get("settings", {}).get("odds_api_key", ""))

    try:
        with st.spinner("Fitting probability calibration…"):
            calibrators = cached_calibrators(len(df))
    except Exception:
        calibrators = {}

    _track_settings_change("mt", port2)
    _t_over, _t_open, _t_hist, _t_set = st.tabs(
        ["Overview", "Open bets", "History and CLV", "Settings and research"])

    with _t_over:
        # ── Header: research-track tagline + γ readout ────────────────────────
        gamma_val = dc_kn_r.get("gamma", 0.0)
        gamma_col = "#00e676" if gamma_val > 0.02 else ("#ffd600" if gamma_val > -0.02 else "#ff6fa1")
        if dc_kn_r.get("model_variant") == "dixon-coles-scaled-xg":
            _mt_model_blurb = (
                f'Dixon-Coles on <b>xG rescaled to goals</b>, '
                f'{dc_kn_r.get("decay_weeks", 26):.0f}-week memory (trial since 22 Nov 2026)')
        else:
            _mt_model_blurb = (
                f'Dixon-Coles <b>+ Karlis-Ntzoufras γ-inflation</b> (γ={gamma_val:+.4f} '
                f'<span style="color:{gamma_col}">'
                f'{"⬆ inflating draws" if gamma_val > 0.02 else "⬇ deflating draws" if gamma_val < -0.02 else "≈ near zero"}'
                f'</span>)')
        st.markdown(
            f'<div style="padding:0.9rem 1.1rem;border-radius:10px;'
            f'background:linear-gradient(135deg,rgba(124,77,255,0.10),rgba(0,229,255,0.04));'
            f'border:1px solid rgba(124,77,255,0.25);margin-bottom:1.2rem">'
            f'<div style="font-size:0.86rem;letter-spacing:3px;color:#a78bfa;font-weight:700;'
            f'text-transform:uppercase;margin-bottom:0.4rem">🧪  Research-Track Portfolio</div>'
            f'<div style="font-size:0.94rem;color:#e8eaf0;line-height:1.5">'
            f'{_mt_model_blurb} &nbsp;·&nbsp; '
            f'{_mt_sizing_blurb(port2)}</div>'
            f'<div style="font-size:0.82rem;color:#c9d0dc;margin-top:0.4rem">'
            f'Runs beside Main on the same fixtures. The end-of-season gap in CLV and '
            f'P&amp;L decides what graduates to Main.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ── A/B Comparison header — main vs Mock Two ──────────────────────────
        main_stats = pf.portfolio_stats(main_port)
        mt_stats   = pf.portfolio_stats(port2)
        main_clv   = pf.clv_summary(main_port)
        mt_clv     = pf.clv_summary(port2)

        st.markdown('<p class="section-label">A/B Compare · Main vs Research-Track</p>',
                    unsafe_allow_html=True)
        cmp_cols = st.columns(2)
        for col, label, color, st_dict, cl_dict, port_dict, accent in [
            (cmp_cols[0], "MAIN PORTFOLIO", "#3d6eff", main_stats, main_clv, main_port, "#3d6eff"),
            (cmp_cols[1], "MOCK TWO (research)", "#7c4dff", mt_stats, mt_clv, port2, "#7c4dff"),
        ]:
            profit = st_dict["profit"]
            roi    = st_dict["roi"]
            sign   = "+" if profit >= 0 else ""
            prof_col = "#00e676" if profit >= 0 else "#ff6fa1"
            clv_med  = (cl_dict["median_clv"] * 100) if cl_dict["n"] > 0 else None
            clv_col  = ("#00e676" if (clv_med or 0) >= 1 else "#ffd600" if (clv_med or 0) >= 0 else "#ff6fa1") if clv_med is not None else "#556"
            clv_str  = f"{clv_med:+.2f}%" if clv_med is not None else "—"
            with col:
                st.markdown(f"""<div style="padding:1rem 1.2rem;border-radius:10px;
                    background:rgba(255,255,255,0.02);border-left:4px solid {accent}">
                    <div style="font-size:0.84rem;letter-spacing:2px;color:{accent};font-weight:800">{label}</div>
                    <div style="display:flex;gap:1.4rem;align-items:baseline;margin-top:0.5rem;flex-wrap:wrap">
                        <div>
                            <div style="font-size:0.8rem;color:#b8c0d0;letter-spacing:1px">P&amp;L</div>
                            <div style="font-size:1.7rem;font-weight:900;color:{prof_col}">{md.fmt_money(profit)}</div>
                        </div>
                        <div>
                            <div style="font-size:0.8rem;color:#b8c0d0;letter-spacing:1px">ROI</div>
                            <div style="font-size:1.2rem;font-weight:700;color:{prof_col}">{sign}{roi:.1f}%</div>
                        </div>
                        <div>
                            <div style="font-size:0.8rem;color:#b8c0d0;letter-spacing:1px">SETTLED</div>
                            <div style="font-size:1.2rem;font-weight:700;color:#e8eaf0">{st_dict["n_settled"]}</div>
                        </div>
                        <div>
                            <div style="font-size:0.8rem;color:#b8c0d0;letter-spacing:1px">MEDIAN CLV</div>
                            <div style="font-size:1.2rem;font-weight:700;color:{clv_col}">{clv_str}</div>
                        </div>
                        <div>
                            <div style="font-size:0.8rem;color:#b8c0d0;letter-spacing:1px">BANKROLL</div>
                            <div style="font-size:1.2rem;font-weight:700;color:#e8eaf0">£{st_dict["bankroll"]:,.0f}</div>
                        </div>
                    </div>
                </div>""", unsafe_allow_html=True)
        # Verdict
        delta_roi = mt_stats["roi"] - main_stats["roi"]
        delta_clv = ((mt_clv["median_clv"] or 0) - (main_clv["median_clv"] or 0)) * 100
        if mt_stats["n_settled"] >= 5 or main_stats["n_settled"] >= 5:
            verd_col = "#00e676" if delta_roi > 0 else ("#ffd600" if delta_roi > -2 else "#ff6fa1")
            verd_msg = (
                f"Research track {'leading' if delta_roi > 0 else 'trailing'} main by "
                f"{abs(delta_roi):.1f}pp ROI &nbsp;·&nbsp; CLV gap {delta_clv:+.2f}pp"
            )
            sample_msg = (f"Both portfolios still small-sample — verdict needs ≥50 settled bets to mean much."
                          if min(mt_stats["n_settled"], main_stats["n_settled"]) < 50
                          else "Too few bets to tell yet: a gap this size can be luck.")
            st.markdown(
                f'<div style="padding:0.7rem 1rem;margin-top:0.6rem;'
                f'background:rgba(124,77,255,0.06);border-left:3px solid {verd_col};'
                f'border-radius:6px;font-size:0.84rem;color:#e8eaf0">'
                f'<b style="color:{verd_col}">{verd_msg}</b> '
                f'&nbsp;·&nbsp; <span style="color:#c9d0dc">{sample_msg}</span></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="divider" style="margin:1.4rem 0"></div>', unsafe_allow_html=True)

    with _t_set:
        # ── Settings panel (Mock Two only) ────────────────────────────────────
        # ── Status chip — current Mock Two config at a glance ────────────────
        _render_settings_chip(port2, label_prefix="p2")

        # ── Phase 4 findings expander — explain the validated config ─────────
        with st.expander("🧠  How this config was chosen", expanded=False):
            _label  = port2["settings"].get("v2_settings_label", "—")
            _source = port2["settings"].get("v2_settings_source", "—")
            st.markdown(
                '<div style="background:linear-gradient(135deg,rgba(0,230,118,0.08),rgba(124,77,255,0.04));'
                'border:1px solid rgba(0,230,118,0.25);border-left:5px solid #00e676;'
                'border-radius:14px;padding:1.1rem 1.3rem;margin-bottom:1rem;'
                'font-size:0.92rem;line-height:1.55;color:#cdd">'
                f'<b style="color:#00e676">Deployed config:</b> '
                f'<code style="background:rgba(0,0,0,0.25);padding:2px 8px;border-radius:6px;'
                f'color:#00e5ff;font-size:0.84rem">{_label}</code><br>'
                f'<b style="color:#a78bfa">52-week WF result:</b> '
                f'£10k → <b style="color:#e8eaf0">£631,537</b> '
                f'<span style="color:#c9d0dc">(+96% ROI, 33% max DD, 35 bets, 49% win)</span><br>'
                f'<b style="color:#a78bfa">vs Main baseline:</b> '
                f'£59,320 (+24% ROI, 65% max DD) → <b style="color:#00e676">10× profit, half the DD</b><br>'
                f'<b style="color:#a78bfa">vs £93k ceiling:</b> 6.8× past target<br>'
                f'<span style="color:#c9d0dc;font-size:0.84rem">'
                f'Source: <code>data/diagnostics/{_source}.json</code></span>'
                '</div>', unsafe_allow_html=True,
            )

            c1, c2 = st.columns(2)

            with c1:
                st.markdown(
                    '<p style="font-size:0.84rem;font-weight:800;color:#a78bfa;'
                    'letter-spacing:1.4px;text-transform:uppercase;margin-bottom:0.5rem">'
                    'Phase 1 — top loss leaks</p>', unsafe_allow_html=True,
                )
                _phase1_losses = [
                    ("Everton",       6, -23629, -69.8),
                    ("Nott'm Forest", 7, -15829, -74.6),
                    ("Aston Villa",   5, -15687, -72.3),
                    ("Fulham",        9,  -9684, -38.1),
                    ("Crystal Palace",1,  -9311,-100.0),
                    ("Leeds",         1,  -4260,-100.0),
                ]
                _rows = "".join([
                    f'<tr><td>{t}</td><td style="text-align:right">{n}</td>'
                    f'<td style="text-align:right;color:#ff6fa1">£{p:,.0f}</td>'
                    f'<td style="text-align:right;color:#ff6fa1">{r:+.1f}%</td></tr>'
                    for t, n, p, r in _phase1_losses
                ])
                st.markdown(
                    '<table style="width:100%;font-size:0.86rem;color:#cdd;'
                    'border-collapse:collapse;font-variant-numeric:tabular-nums">'
                    '<thead><tr style="color:#a78bfa;font-size:0.8rem;letter-spacing:1.2px">'
                    '<th style="text-align:left;padding-bottom:0.4rem">TEAM</th>'
                    '<th style="text-align:right">N</th>'
                    '<th style="text-align:right">P&amp;L</th>'
                    '<th style="text-align:right">ROI</th></tr></thead>'
                    f'<tbody>{_rows}</tbody></table>', unsafe_allow_html=True,
                )
                st.markdown(
                    '<p style="font-size:0.8rem;color:#c9d0dc;margin-top:0.6rem">'
                    'These six teams alone leaked <b style="color:#ff6fa1">−£77.4k</b> '
                    "of the 52-week sample. Worth filtering on paper — but the "
                    "rolling team-ROI filter <i>failed walk-forward</i> "
                    "(reactive, blacklists too late). Keep visible for analysis "
                    "but don't deploy as a gate.</p>",
                    unsafe_allow_html=True,
                )

            with c2:
                st.markdown(
                    '<p style="font-size:0.84rem;font-weight:800;color:#a78bfa;'
                    'letter-spacing:1.4px;text-transform:uppercase;margin-bottom:0.5rem">'
                    'Top 5 walk-forward variants</p>', unsafe_allow_html=True,
                )
                _phase4_top = [
                    ("dowMF + ev≤1.00 + octX + mp30", 680390, 41.4, 63),
                    ("dowMF + ev≤1.00 + octX + mp32", 631537, 32.8, 96, "★ deployed"),
                    ("dowMFS + ev≤1.00 + octX + mp30", 543839, 41.1, 105),
                    ("dowMF + ev free + octX + mp32", 479291, 32.8, 95),
                    ("dowMFS + ev≤1.00 + oct keep + mp30", 427047, 41.1, 103),
                ]
                _rows4 = ""
                for entry in _phase4_top:
                    tag = entry[4] if len(entry) > 4 else ""
                    tag_html = (f'<span style="color:#00e676;font-weight:700;'
                                f'font-size:0.8rem;margin-left:0.3rem">{tag}</span>'
                                if tag else "")
                    _rows4 += (
                        f'<tr><td style="font-size:0.8rem">{entry[0]}{tag_html}</td>'
                        f'<td style="text-align:right;color:#00e676">£{entry[1]:,.0f}</td>'
                        f'<td style="text-align:right">{entry[2]:.1f}%</td>'
                        f'<td style="text-align:right;color:#a78bfa">+{entry[3]}%</td></tr>'
                    )
                st.markdown(
                    '<table style="width:100%;font-size:0.86rem;color:#cdd;'
                    'border-collapse:collapse;font-variant-numeric:tabular-nums">'
                    '<thead><tr style="color:#a78bfa;font-size:0.8rem;letter-spacing:1.2px">'
                    '<th style="text-align:left;padding-bottom:0.4rem">CONFIG</th>'
                    '<th style="text-align:right">FINAL</th>'
                    '<th style="text-align:right">DD</th>'
                    '<th style="text-align:right">ROI</th></tr></thead>'
                    f'<tbody>{_rows4}</tbody></table>', unsafe_allow_html=True,
                )
                st.markdown(
                    '<p style="font-size:0.8rem;color:#c9d0dc;margin-top:0.6rem">'
                    "Filters that <b style='color:#ff6fa1'>failed</b> WF: "
                    "team-ROI blacklist, drawdown stake throttle, min-prob ≥ 0.40, "
                    "stacking everything. Why deploy a smaller-profit variant? "
                    "Lower DD = higher staying power if the winning regime breaks.</p>",
                    unsafe_allow_html=True,
                )

        if _settings_lock("mt", port2):
            with st.expander("⚙️  Mock Two Settings — research-track switches", expanded=False):

                # ── Quick presets ──────────────────────────────────────────────
                _render_preset_buttons(port2, key_prefix="p2", save_fn=pf.save_portfolio_two)

                # ── Section: Stake & Bankroll ──────────────────────────────────
                _section_header("💰  Stake & Bankroll", "How much you bet, sized by Kelly")
                sb1, sb2, sb3 = st.columns(3)
                with sb1:
                    new_init = st.number_input("Starting Bankroll (£)", 100.0, 100_000.0,
                                                float(port2["initial_bankroll"]), 100.0,
                                                key="p2_budget")
                with sb2:
                    new_kelly = st.select_slider("Base Kelly Fraction",
                        options=sorted({0.25, 0.45, 0.5, 0.75, 1.0,
                                        float(settings["kelly_fraction"])}),
                        value=float(settings["kelly_fraction"]), key="p2_kelly",
                        format_func=lambda x: f"{int(x*100)}%",
                        help="Pre-shrinkage Kelly. Baker-McHale shrinks further from this.")
                with sb3:
                    new_max_stake = st.slider("Max Stake (% of bankroll)", 5, 50,
                        int(settings.get("max_stake_pct", 0.33) * 100), key="p2_maxstake",
                        help="33% = WF saturation point.")

                # ── Section: Edge Gates ────────────────────────────────────────
                _section_header("🎯  Edge Gates",
                                "Default thresholds — per-market overrides via U2.5 toggle below")
                eg1, eg2 = st.columns(2)
                with eg1:
                    new_min_ev = st.slider("Min EV (default, %)", 1, 60,
                        int(settings["min_ev"] * 100), key="p2_minev")
                with eg2:
                    new_min_prob = st.slider("Min Prob Gate (%)", 10, 80,
                        int(settings["min_prob"] * 100), key="p2_minprob")
                    new_raw_floor2 = st.slider("Raw Draw Floor (%)", 0, 45,
                        int(round(float(settings.get("min_raw_draw_prob") or 0) * 100)),
                        key="p2_rawfloor",
                        help="Floor on the model's OWN draw probability, before the trailing "
                             "calibrator touches it. 0 = off. See scripts/validate_raw_floor.py.")

                # ── Section: Markets ───────────────────────────────────────────
                _section_header("📊  Markets",
                                "Which markets auto-bet considers + per-market gates")
                _existing_gates2 = settings.get("market_gates") or {}
                new_u25_gates2 = st.toggle(
                    "🎚️ Use separate Under 2.5 gates (mp=50%, mev=5%)",
                    value="under25" in _existing_gates2,
                    key="p2_u25_gates",
                    help="Adds U2.5 with its own thresholds; lets the V2 stack extract "
                         "value from a market the global EV gate would exclude.",
                )

                # ── Section: Filters ───────────────────────────────────────────
                _section_header("🚫  Filters",
                                "Skip systematically losing patterns")
                f1, f2, _ = st.columns([1, 1.5, 2])
                with f1:
                    new_skip_late = st.toggle("Skip Mar-May",
                        value=bool(settings.get("skip_late_season", True)), key="p2_skip_late",
                        help="0/7 wins in Mar-Apr across 2 seasons.")
                with f2:
                    new_skip_title = st.toggle("Skip home_title_race",
                        value=bool(settings.get("skip_home_title_race", False)),
                        key="p2_skip_title",
                        help="Only proven on 2025-26.")

                # ── Section: Phase 4 validated filters ─────────────────────────
                _section_header("🧠  Walk-forward filters",
                                "Walk-forward validated levers — DOW + Month + Max-EV")
                _all_dows   = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
                _all_months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                pf1, pf2 = st.columns(2)
                with pf1:
                    new_banned_dows = st.multiselect(
                        "Banned days of week",
                        options=_all_dows,
                        default=list(settings.get("v2_banned_dows", [])),
                        key="p2_banned_dows",
                        help=("Walk-forward winner: skip Mon+Fri (Phase 1 saw 0/6 across 2 "
                              "seasons). Adding Sun reduces n but raises win rate."),
                    )
                    new_banned_months = st.multiselect(
                        "Banned months",
                        options=_all_months,
                        default=list(settings.get("v2_banned_months", [])),
                        key="p2_banned_months",
                        help=("Walk-forward winner: ban Oct (Phase 1 saw 0/5 ROI -100%). "
                              "Skip Mar-May still controlled by `Skip Mar-May` toggle "
                              "above (a separate code path)."),
                    )
                with pf2:
                    _max_ev_cur = settings.get("v2_max_ev_pct")
                    new_max_ev_on = st.toggle(
                        "Cap claimed EV (overconfidence guard)",
                        value=_max_ev_cur is not None,
                        key="p2_max_ev_on",
                        help=("Phase 1 found EV bucket 0.50–0.60 had ROI −33.7% — "
                              "model gets *over-confident* at high EV. Cap stops the "
                              "biggest fake edges from getting full Kelly stake."),
                    )
                    if new_max_ev_on:
                        new_max_ev = st.slider(
                            "Max EV cap (%)",
                            min_value=40, max_value=200, step=5,
                            value=int((_max_ev_cur if _max_ev_cur is not None else 1.0) * 100),
                            key="p2_max_ev_val",
                            help="Walk-forward best at 100%. Tighter caps at 50–80% also win.",
                        )
                    else:
                        new_max_ev = None

                # ── ELO-profile filter (multi-season grid winner) ──────────────
                st.markdown(
                    '<div style="margin-top:0.9rem;padding-top:0.6rem;'
                    'border-top:1px dashed rgba(0,229,255,0.25);'
                    'font-size:0.8rem;font-weight:800;letter-spacing:1.4px;'
                    'text-transform:uppercase;color:#00e5ff">'
                    '🎯 ELO-profile filter (deployed: min team ELO 1500)'
                    '</div>', unsafe_allow_html=True,
                )
                ec1, ec2 = st.columns(2)
                with ec1:
                    _min_te_cur = settings.get("v2_min_team_elo")
                    new_min_te_on = st.toggle(
                        "Min team ELO floor",
                        value=_min_te_cur is not None,
                        key="p2_min_te_on",
                        help=("Skip matches where EITHER team's ELO is below this. "
                              "Multi-season grid winner: 1500. Survives 4/4 seasons "
                              "with no crashes (£5,647 worst case vs £1,505 baseline)."),
                    )
                    new_min_te = (st.slider("Min team ELO",
                                             min_value=1300, max_value=1700, step=10,
                                             value=int(_min_te_cur or 1500),
                                             key="p2_min_te_val")
                                  if new_min_te_on else None)

                    _gap_min_cur = settings.get("v2_elo_gap_min")
                    new_gap_min_on = st.toggle(
                        "Min ELO gap (skip too-close)",
                        value=_gap_min_cur is not None,
                        key="p2_gap_min_on",
                        help="Skip matches where |home_elo - away_elo| is below this.",
                    )
                    new_gap_min = (st.slider("Min |ΔELO|",
                                              min_value=20, max_value=200, step=10,
                                              value=int(_gap_min_cur or 80),
                                              key="p2_gap_min_val")
                                   if new_gap_min_on else None)
                with ec2:
                    _max_te_cur = settings.get("v2_max_team_elo")
                    new_max_te_on = st.toggle(
                        "Max team ELO ceiling",
                        value=_max_te_cur is not None,
                        key="p2_max_te_on",
                        help="Skip matches where EITHER team's ELO is above this "
                             "(rare use — top-vs-top games).",
                    )
                    new_max_te = (st.slider("Max team ELO",
                                             min_value=1700, max_value=2100, step=10,
                                             value=int(_max_te_cur or 1900),
                                             key="p2_max_te_val")
                                  if new_max_te_on else None)

                    _gap_max_cur = settings.get("v2_elo_gap_max")
                    new_gap_max_on = st.toggle(
                        "Max ELO gap (skip lopsided)",
                        value=_gap_max_cur is not None,
                        key="p2_gap_max_on",
                        help="Skip matches where |home_elo - away_elo| is above this.",
                    )
                    new_gap_max = (st.slider("Max |ΔELO|",
                                              min_value=100, max_value=500, step=20,
                                              value=int(_gap_max_cur or 300),
                                              key="p2_gap_max_val")
                                   if new_gap_max_on else None)

                # ── Experimental (failed WF) — gated by a checkbox to keep the panel
                # tidy; can't use st.expander here because we're already inside one.
                st.markdown(
                    '<div style="margin-top:0.8rem;padding-top:0.8rem;'
                    'border-top:1px dashed rgba(255,255,255,0.08)"></div>',
                    unsafe_allow_html=True,
                )
                _show_exp = st.checkbox(
                    "🧪 Show experimental filters (failed walk-forward)",
                    value=bool(settings.get("v2_team_roi_filter", False)
                               or settings.get("v2_drawdown_throttle", False)),
                    key="p2_show_experimental",
                    help=("These filters looked promising in Phase 1 diagnostics but did "
                          "NOT improve OOS profit in walk-forward. Hidden by default."),
                )
                if _show_exp:
                    st.markdown(
                        '<div style="font-size:0.82rem;color:#cdd;margin-bottom:0.6rem">'
                        "Toggle on if you want to experiment further; otherwise leave off "
                        "and they'll persist as <code>False</code> in your settings."
                        '</div>', unsafe_allow_html=True,
                    )
                    ef1, ef2 = st.columns(2)
                    with ef1:
                        new_team_filter = st.toggle(
                            "Team-ROI filter",
                            value=bool(settings.get("v2_team_roi_filter", False)),
                            key="p2_team_filter",
                            help="Blacklist teams with bad historical draw-bet ROI.",
                        )
                        new_team_thr = st.slider(
                            "Team-ROI threshold (%)",
                            min_value=-100, max_value=0, step=5,
                            value=int(float(settings.get("v2_team_roi_threshold", -25.0))),
                            key="p2_team_thr",
                            disabled=not new_team_filter,
                        )
                        new_team_min_n = st.slider(
                            "Min bets before filtering",
                            min_value=2, max_value=10, step=1,
                            value=int(settings.get("v2_team_roi_min_n", 3)),
                            key="p2_team_min_n",
                            disabled=not new_team_filter,
                        )
                    with ef2:
                        new_dd_throttle = st.toggle(
                            "Drawdown stake throttle",
                            value=bool(settings.get("v2_drawdown_throttle", False)),
                            key="p2_dd_throttle",
                            help="Shrink stake during drawdowns.",
                        )
                        new_dd_at = st.slider(
                            "Throttle at drawdown (%)",
                            min_value=10, max_value=50, step=5,
                            value=int(float(settings.get("v2_drawdown_at_pct", 0.20)) * 100),
                            key="p2_dd_at",
                            disabled=not new_dd_throttle,
                        )
                        new_dd_min = st.slider(
                            "Min stake factor (Kelly multiplier)",
                            min_value=0.10, max_value=1.00, step=0.05,
                            value=float(settings.get("v2_drawdown_min_factor", 0.25)),
                            key="p2_dd_min",
                            disabled=not new_dd_throttle,
                        )
                else:
                    # Preserve existing values when the section is hidden — so saving
                    # without toggling doesn't blank out user-set experimental settings.
                    new_team_filter = bool(settings.get("v2_team_roi_filter", False))
                    new_team_thr    = float(settings.get("v2_team_roi_threshold", -25.0))
                    new_team_min_n  = int(settings.get("v2_team_roi_min_n", 3))
                    new_dd_throttle = bool(settings.get("v2_drawdown_throttle", False))
                    new_dd_at       = float(settings.get("v2_drawdown_at_pct", 0.20)) * 100
                    new_dd_min      = float(settings.get("v2_drawdown_min_factor", 0.25))

                # ── Section: Auto-Bet ──────────────────────────────────────────
                _section_header("🤖  Auto-Bet",
                                "Automatic placement using the research-track stack")
                ab1, ab2 = st.columns(2)
                with ab1:
                    new_auto_en = st.toggle("Auto-Bet enabled",
                        value=settings.get("auto_bet_enabled", False), key="p2_auto",
                        help="Auto-place research-track Kelly bets when API odds available")
                with ab2:
                    new_auto_thr = st.slider("Auto-Bet EV (%)", 1, 60,
                        int(settings.get("auto_bet_threshold", 0.40) * 100), key="p2_thr")

                # ── Section: Research-Track Stack ──────────────────────────────
                _section_header("🧪  Research-Track Stack",
                                "Mock Two's distinguishing model + sizing logic")
                sw1, sw2, sw3 = st.columns(3)
                with sw1:
                    new_use_kn = st.toggle("🧬 K-N γ-inflation",
                        value=settings.get("use_kn_model", True), key="p2_kn",
                        help="Karlis-Ntzoufras diagonal inflation model")
                with sw2:
                    new_use_uncert = st.toggle("📐 Uncertainty Kelly",
                        value=settings.get("use_uncertainty_kelly", True), key="p2_uncert",
                        help="Baker-McHale shrinkage by per-bin Var(p̂)")
                with sw3:
                    new_use_sim = st.toggle("🔗 Simultaneous-bet Kelly",
                        value=settings.get("use_simultaneous_kelly", True), key="p2_sim",
                        help="Reduce stakes when multiple bets settle concurrently")

                # ── Section: API note ──────────────────────────────────────────
                _section_header("🔌  Live Odds API", "Reuses Main's API key + cache")
                st.markdown(
                    f'<div style="font-size:0.8rem;color:#c9d0dc;line-height:1.5">'
                    f'API key + monthly usage are shared with the Main portfolio — '
                    f'no separate configuration needed here.</div>',
                    unsafe_allow_html=True,
                )

                st.markdown('<div style="margin-top:1rem"></div>', unsafe_allow_html=True)
                save_c, reset_c, _ = st.columns([1, 1, 4])
                with save_c:
                    if st.button("💾 Save Mock Two Settings", key="p2_save"):
                        port2["initial_bankroll"]              = new_init
                        port2["settings"]["min_ev"]            = new_min_ev / 100
                        port2["settings"]["kelly_fraction"]    = new_kelly
                        port2["settings"]["min_prob"]          = new_min_prob / 100
                        port2["settings"]["min_raw_draw_prob"] = (new_raw_floor2 / 100) if new_raw_floor2 else None
                        port2["settings"]["use_kn_model"]      = new_use_kn
                        port2["settings"]["use_uncertainty_kelly"]  = new_use_uncert
                        port2["settings"]["use_simultaneous_kelly"] = new_use_sim
                        port2["settings"]["auto_bet_enabled"]  = new_auto_en
                        port2["settings"]["auto_bet_threshold"] = new_auto_thr / 100
                        port2["settings"]["max_stake_pct"]     = new_max_stake / 100
                        port2["settings"]["skip_late_season"]  = new_skip_late
                        port2["settings"]["skip_home_title_race"] = new_skip_title
                        # Phase 4 validated filters
                        port2["settings"]["v2_banned_dows"]   = list(new_banned_dows)
                        port2["settings"]["v2_banned_months"] = list(new_banned_months)
                        port2["settings"]["v2_max_ev_pct"]    = (
                            float(new_max_ev) / 100 if new_max_ev is not None else None
                        )
                        # Multi-season grid winner: ELO-profile filters
                        port2["settings"]["v2_min_team_elo"] = (
                            float(new_min_te) if new_min_te is not None else None
                        )
                        port2["settings"]["v2_max_team_elo"] = (
                            float(new_max_te) if new_max_te is not None else None
                        )
                        port2["settings"]["v2_elo_gap_min"]  = (
                            float(new_gap_min) if new_gap_min is not None else None
                        )
                        port2["settings"]["v2_elo_gap_max"]  = (
                            float(new_gap_max) if new_gap_max is not None else None
                        )
                        # Experimental (failed WF)
                        port2["settings"]["v2_team_roi_filter"]    = bool(new_team_filter)
                        port2["settings"]["v2_team_roi_threshold"] = float(new_team_thr)
                        port2["settings"]["v2_team_roi_min_n"]     = int(new_team_min_n)
                        port2["settings"]["v2_drawdown_throttle"]  = bool(new_dd_throttle)
                        port2["settings"]["v2_drawdown_at_pct"]    = float(new_dd_at) / 100
                        port2["settings"]["v2_drawdown_min_factor"] = float(new_dd_min)
                        # Per-market U2.5 gates: when on, register the gates AND add to auto_markets
                        if new_u25_gates2:
                            port2["settings"]["market_gates"] = {
                                "under25": {"min_prob": 0.50, "min_ev": 0.05},
                            }
                            _existing_mkts = port2["settings"].get("auto_markets", ["D"])
                            if "under25" not in _existing_mkts:
                                _existing_mkts = list(_existing_mkts) + ["under25"]
                                port2["settings"]["auto_markets"] = _existing_mkts
                        else:
                            port2["settings"].pop("market_gates", None)
                        pf.save_portfolio_two(port2)
                        st.success("✅ Mock Two settings saved.")
                        st.rerun()
                with reset_c:
                    if st.session_state.get("_p2_confirm_reset", False):
                        yc, nc = st.columns(2)
                        with yc:
                            if st.button("Reset", key="p2_reset_yes", type="primary"):
                                fresh = {
                                    "initial_bankroll": new_init,
                                    "bankroll":         new_init,
                                    "bets":             [],
                                    "settings": port2["settings"],
                                }
                                pf.save_portfolio_two(fresh)
                                st.session_state["_p2_confirm_reset"] = False
                                st.rerun()
                        with nc:
                            if st.button("Cancel", key="p2_reset_no"):
                                st.session_state["_p2_confirm_reset"] = False
                                st.rerun()
                    else:
                        if st.button("🔄 Reset Mock Two", key="p2_reset"):
                            st.session_state["_p2_confirm_reset"] = True
                            st.rerun()

    # ── Auto-bet (research-track stack) ────────────────────────────────────
    auto_enabled   = settings.get("auto_bet_enabled", False)
    auto_threshold = float(settings.get("auto_bet_threshold", 0.03))
    # Auto-bet no longer fires from inside this tab either; see the note in
    # tab_portfolio. Mock Two is placed by _session_auto_bet_run alongside Main.

    with _t_over:
        # ── Mock Two stats row ────────────────────────────────────────────────
        profit2   = mt_stats["profit"]
        bankroll2 = mt_stats["bankroll"]
        roi2      = mt_stats["roi"]
        pending2  = [b for b in port2["bets"] if b["status"] == "pending"]
        pending_stake2 = sum(b["stake"] for b in pending2)
        sign2     = "+" if profit2 >= 0 else ""

        if mt_stats["n_settled"] == 0 and not pending2:
            hero_class2 = "pnl-neutral"
        elif profit2 >= 0:
            hero_class2 = "pnl-profit"
        else:
            hero_class2 = "pnl-loss"
        arrow2 = "▲" if profit2 >= 0 else "▼"

        st.markdown(f"""
        <div class="pnl-hero {hero_class2}">
            <div class="pnl-tag">🧪 MOCK PORTFOLIO TWO · RESEARCH TRACK · NOT REAL MONEY</div>
            <div class="pnl-amount">{md.fmt_money(profit2, pence=True)}</div>
            <div class="pnl-subtitle">
                {arrow2} {sign2}{roi2:.1f}% ROI &nbsp;·&nbsp;
                £{bankroll2:,.2f} bankroll &nbsp;·&nbsp;
                {mt_stats['n_pending']} pending (£{pending_stake2:.0f} at risk)
            </div>
        </div>""", unsafe_allow_html=True)

        def _stat2(val, lbl, color="#e8eaf0"):
            return (f'<div class="pstat-card">'
                    f'<div class="pstat-val" style="color:{color}">{val}</div>'
                    f'<div class="pstat-lbl">{lbl}</div></div>')
        roi_col2 = "#00e676" if roi2 >= 0 else "#ff6fa1"
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1: st.markdown(_stat2(f"£{bankroll2:,.0f}", "BANKROLL"), unsafe_allow_html=True)
        with c2: st.markdown(_stat2(str(mt_stats["n_settled"]), "SETTLED"), unsafe_allow_html=True)
        with c3: st.markdown(_stat2(f"{mt_stats['win_rate']:.0f}%", "WIN RATE"), unsafe_allow_html=True)
        with c4: st.markdown(_stat2(f"{sign2}{roi2:.1f}%", "ROI", roi_col2), unsafe_allow_html=True)
        with c5: st.markdown(_stat2(f"+{mt_stats['avg_ev_pct']:.1f}%" if mt_stats["avg_ev_pct"] >= 0
                                    else f"{mt_stats['avg_ev_pct']:.1f}%",
                                    "MODEL EXPECTED", "#7c4dff"), unsafe_allow_html=True)

        st.markdown('<div class="divider" style="margin:1.2rem 0"></div>', unsafe_allow_html=True)

        # ── Mock Two bankroll history chart (Main parity) ─────────────────────
        history2 = pf.bankroll_history(port2)
        if len(history2) >= 2:
            st.markdown('<p class="section-label">Mock Two Bankroll Journey</p>',
                        unsafe_allow_html=True)
            init_br_p2 = float(port2["initial_bankroll"])
            x_vals_p2  = history2["idx"].tolist()
            y_vals_p2  = history2["bankroll"].tolist()
            labels_p2  = history2["label"].tolist()
            line_col_p2 = "#00e676" if y_vals_p2[-1] >= init_br_p2 else "#ff6fa1"

            fig_p2 = go.Figure()

            # Insert baseline-crossing points so green/red fills don't bleed
            x_exp_p2: list[float] = [x_vals_p2[0]]
            y_exp_p2: list[float] = [y_vals_p2[0]]
            for i in range(1, len(y_vals_p2)):
                y_prev, y_cur = y_vals_p2[i - 1], y_vals_p2[i]
                if (y_prev - init_br_p2) * (y_cur - init_br_p2) < 0:
                    t = (init_br_p2 - y_prev) / (y_cur - y_prev)
                    x_cross = x_vals_p2[i - 1] + t * (x_vals_p2[i] - x_vals_p2[i - 1])
                    x_exp_p2.append(x_cross); y_exp_p2.append(init_br_p2)
                x_exp_p2.append(x_vals_p2[i]); y_exp_p2.append(y_cur)

            y_up_p2 = [max(v, init_br_p2) for v in y_exp_p2]
            y_dn_p2 = [min(v, init_br_p2) for v in y_exp_p2]
            baseline_p2 = [init_br_p2] * len(y_exp_p2)

            # Green above
            fig_p2.add_trace(go.Scatter(x=x_exp_p2, y=baseline_p2, mode="lines",
                line=dict(width=0, color="rgba(0,0,0,0)"),
                hoverinfo="skip", showlegend=False))
            fig_p2.add_trace(go.Scatter(x=x_exp_p2, y=y_up_p2, mode="lines",
                line=dict(width=0, color="rgba(0,0,0,0)"),
                fill="tonexty", fillcolor="rgba(0,230,118,0.22)",
                hoverinfo="skip", showlegend=False))
            # Red below
            fig_p2.add_trace(go.Scatter(x=x_exp_p2, y=baseline_p2, mode="lines",
                line=dict(width=0, color="rgba(0,0,0,0)"),
                hoverinfo="skip", showlegend=False))
            fig_p2.add_trace(go.Scatter(x=x_exp_p2, y=y_dn_p2, mode="lines",
                line=dict(width=0, color="rgba(0,0,0,0)"),
                fill="tonexty", fillcolor="rgba(255,64,129,0.22)",
                hoverinfo="skip", showlegend=False))

            # Baseline line + label
            fig_p2.add_hline(
                y=init_br_p2, line_color="rgba(255,255,255,0.30)", line_dash="dot",
                annotation_text=f"Start £{init_br_p2:,.0f}",
                annotation_font=dict(color="#c9d0dc", size=14, family="Inter"),
                annotation_position="top left",
            )

            # Halo + main line with win/loss markers
            deltas_p2 = [0.0] + [y_vals_p2[i] - y_vals_p2[i - 1]
                                  for i in range(1, len(y_vals_p2))]
            marker_symbols_p2 = ["circle"] + [
                "triangle-up" if d > 0 else ("triangle-down" if d < 0 else "circle-open")
                for d in deltas_p2[1:]
            ]
            marker_colors_p2 = ["#8892a4"] + [
                "#00e676" if d > 0 else ("#ff6fa1" if d < 0 else "#c9d0dc")
                for d in deltas_p2[1:]
            ]
            marker_sizes_p2 = [0] + [13 if d != 0 else 6 for d in deltas_p2[1:]]
            hover_texts_p2 = ["Start"] + [
                ("▲ WON " + f"+£{d:,.2f}") if d > 0 else
                ("▼ LOST " + f"−£{abs(d):,.2f}") if d < 0 else
                "No change"
                for d in deltas_p2[1:]
            ]

            fig_p2.add_trace(go.Scatter(x=x_vals_p2, y=y_vals_p2, mode="lines",
                line=dict(color=f"rgba({_hex_to_rgb(line_col_p2)},0.30)", width=10),
                hoverinfo="skip", showlegend=False))
            fig_p2.add_trace(go.Scatter(
                x=x_vals_p2, y=y_vals_p2, mode="lines+markers",
                line=dict(color=line_col_p2, width=3.5, shape="linear"),
                marker=dict(symbol=marker_symbols_p2, size=marker_sizes_p2,
                            color=marker_colors_p2,
                            line=dict(color="#0a0e1a", width=1.5)),
                text=hover_texts_p2,
                hovertemplate=("<b>Bet %{x}</b><br>%{text}<br>"
                               "<b style='font-size:14px'>Bankroll £%{y:,.2f}</b>"
                               "<extra></extra>"),
                hoverlabel=dict(bgcolor="#1a1d27", bordercolor=line_col_p2,
                                font=dict(size=14, family="Inter", color="#e8eaf0")),
                showlegend=False,
            ))

            # Peak / Low / NOW badges
            peak_idx_p2   = int(np.argmax(y_vals_p2))
            trough_idx_p2 = int(np.argmin(y_vals_p2))
            _peak_near_now_p2 = ((len(y_vals_p2) - 1 - peak_idx_p2) * 850
                                 / max(len(y_vals_p2), 1) < 170)
            if (peak_idx_p2 > 0 and not _peak_near_now_p2
                    and y_vals_p2[peak_idx_p2] > init_br_p2 * 1.05):
                fig_p2.add_annotation(
                    x=x_vals_p2[peak_idx_p2], y=y_vals_p2[peak_idx_p2],
                    text=f"<b>Peak</b><br>£{y_vals_p2[peak_idx_p2]:,.0f}",
                    showarrow=True, arrowhead=2, arrowcolor="#00e676",
                    arrowsize=1.2, arrowwidth=1.5, ax=0, ay=-38,
                    font=dict(size=12, color="#00e676", family="Inter"),
                    bgcolor="rgba(0,230,118,0.10)",
                    bordercolor="rgba(0,230,118,0.4)",
                    borderpad=4, borderwidth=1,
                )
            if (trough_idx_p2 > 0 and y_vals_p2[trough_idx_p2] < init_br_p2 * 0.95
                    and trough_idx_p2 != peak_idx_p2):
                fig_p2.add_annotation(
                    x=x_vals_p2[trough_idx_p2], y=y_vals_p2[trough_idx_p2],
                    text=f"<b>Low</b><br>£{y_vals_p2[trough_idx_p2]:,.0f}",
                    showarrow=True, arrowhead=2, arrowcolor="#ff4081",
                    arrowsize=1.2, arrowwidth=1.5, ax=0, ay=38,
                    font=dict(size=12, color="#ff4081", family="Inter"),
                    bgcolor="rgba(255,64,129,0.10)",
                    bordercolor="rgba(255,64,129,0.4)",
                    borderpad=4, borderwidth=1,
                )
            # NOW badge: moves off to the left when the pending projection owns
            # the space to the right (same rule as Main's chart).
            if any(b["status"] == "pending" and b.get("type") != "acca"
                   for b in port2["bets"]):
                _ax, _ay = now_badge_offset(
                    rising=len(y_vals_p2) < 2 or y_vals_p2[-1] >= y_vals_p2[-2])
                fig_p2.add_annotation(
                    x=x_vals_p2[-1], y=y_vals_p2[-1],
                    text=f"<b>NOW · £{y_vals_p2[-1]:,.0f}</b>",
                    showarrow=True, ax=_ax, ay=_ay, arrowcolor=line_col_p2,
                    arrowwidth=1.5, arrowhead=0, xanchor="right",
                    font=dict(size=14, color="#fff", family="Inter"),
                    bgcolor=line_col_p2, bordercolor=line_col_p2,
                    borderpad=8, borderwidth=2,
                )
            else:
                fig_p2.add_annotation(
                    x=x_vals_p2[-1], y=y_vals_p2[-1],
                    text=f"<b>NOW · £{y_vals_p2[-1]:,.0f}</b>",
                    showarrow=False, xshift=15,
                    font=dict(size=14, color="#fff", family="Inter"),
                    bgcolor=line_col_p2, bordercolor=line_col_p2,
                    borderpad=8, borderwidth=2, xanchor="left",
                )

            # ── Mock Two pending bets projection ───────────────────────────
            # Same projection logic as Main: starts from LAST SETTLED bet's
            # bankroll (not current cash) so the lines visually continue from
            # the chart. Math: profit_if_won = stake*(odds-1), loss = -stake.
            # Terminal values match the gross-return formulation.
            pending2_for_proj = [b for b in port2["bets"]
                                 if b["status"] == "pending" and b.get("type") != "acca"]
            if pending2_for_proj:
                n_pend_p2 = len(pending2_for_proj)
                pending_sorted_p2 = sorted(
                    pending2_for_proj,
                    key=lambda b: (b.get("date") or "", b.get("placed_at") or ""),
                )
                last_settled_p2 = y_vals_p2[-1]  # already the last settled bankroll
                x_proj_p2 = list(range(x_vals_p2[-1], x_vals_p2[-1] + n_pend_p2 + 1))
                best_y_p2  = [last_settled_p2]
                exp_y_p2   = [last_settled_p2]
                worst_y_p2 = [last_settled_p2]
                for b in pending_sorted_p2:
                    stake = float(b["stake"])
                    odds  = float(b["odds"])
                    p_win = float(b.get("model_prob") or 0.0)
                    profit_win  = stake * (odds - 1)
                    profit_loss = -stake
                    exp_change  = p_win * profit_win + (1.0 - p_win) * profit_loss
                    best_y_p2.append(round(best_y_p2[-1]   + profit_win,  2))
                    worst_y_p2.append(round(worst_y_p2[-1] + profit_loss, 2))
                    exp_y_p2.append (round(exp_y_p2[-1]    + exp_change,  2))

                # Best (all pending win)
                fig_p2.add_trace(go.Scatter(
                    x=x_proj_p2, y=best_y_p2, mode="lines+markers",
                    line=dict(color="#00e676", width=2.2, dash="dot"),
                    marker=dict(size=[0] + [8] * n_pend_p2,
                                color="#00e676", symbol="diamond"),
                    hovertemplate=("<b>Pending #%{x}</b><br>"
                                   "If all win → £%{y:,.2f}<extra></extra>"),
                    showlegend=False,
                ))
                # Expected (model-weighted)
                fig_p2.add_trace(go.Scatter(
                    x=x_proj_p2, y=exp_y_p2, mode="lines+markers",
                    line=dict(color="#00e5ff", width=2.5, dash="dash"),
                    marker=dict(size=[0] + [8] * n_pend_p2,
                                color="#00e5ff", symbol="circle"),
                    hovertemplate=("<b>Pending #%{x}</b><br>"
                                   "Expected → £%{y:,.2f}<extra></extra>"),
                    showlegend=False,
                ))
                # Worst (all lose)
                fig_p2.add_trace(go.Scatter(
                    x=x_proj_p2, y=worst_y_p2, mode="lines+markers",
                    line=dict(color="#ff4081", width=2.2, dash="dot"),
                    marker=dict(size=[0] + [8] * n_pend_p2,
                                color="#ff4081", symbol="x"),
                    hovertemplate=("<b>Pending #%{x}</b><br>"
                                   "If all lose → £%{y:,.2f}<extra></extra>"),
                    showlegend=False,
                ))
                # Endpoint annotations
                _ends_p2 = ((best_y_p2[-1],  "#00e676", "If all win"),
                            (exp_y_p2[-1],   "#00e5ff", "Model expects"),
                            (worst_y_p2[-1], "#ff4081", "If all lose"))
                _all_y2 = list(y_vals_p2) + best_y_p2 + worst_y_p2 + exp_y_p2
                _lo2, _hi2 = min(_all_y2), max(_all_y2)
                _pad2 = (_hi2 - _lo2) * 0.06
                _shifts_p2 = spread_label_shifts([e[0] for e in _ends_p2],
                                                 _lo2 - _pad2, _hi2 + _pad2,
                                                 plot_px=340, min_gap_px=46)
                for (y_val, color, label), _sh in zip(_ends_p2, _shifts_p2):
                    fig_p2.add_annotation(
                        x=x_proj_p2[-1], y=y_val, yshift=_sh,
                        text=f"<b>{label}<br>£{y_val:,.0f}</b>",
                        showarrow=False, xshift=12,
                        font=dict(size=11, color=color, family="Inter"),
                        bgcolor=f"rgba({_hex_to_rgb(color)},0.10)",
                        bordercolor=f"rgba({_hex_to_rgb(color)},0.4)",
                        borderpad=5, borderwidth=1, xanchor="left",
                    )
                # Vertical separator settled → pending
                fig_p2.add_vline(
                    x=x_vals_p2[-1], line_color="rgba(255,255,255,0.15)",
                    line_dash="dot",
                )
                fig_p2.add_annotation(
                    x=x_vals_p2[-1], y=1.0, yref="paper",
                    text="settled  →  pending",
                    showarrow=False, yshift=-6,
                    font=dict(size=11, color="#7c4dff", family="Inter"),
                )

            fig_p2.update_layout(
                **{k: v for k, v in DARK.items() if k != "margin"},
                height=460, showlegend=False,
                margin=dict(t=40, b=40, l=20, r=140),
                xaxis=dict(
                    title=dict(text="BET NUMBER",
                               font=dict(size=12, color="#7c4dff", family="Inter"),
                               standoff=18),
                    showgrid=False, showticklabels=True,
                    tickfont=dict(size=13, color="#c9d0dc", family="Inter"),
                    zeroline=False,
                ),
                yaxis=dict(
                    title=dict(text="BANKROLL",
                               font=dict(size=12, color="#7c4dff", family="Inter"),
                               standoff=14),
                    gridcolor="rgba(255,255,255,0.05)",
                    tickprefix="£",
                    tickfont=dict(size=14, color="#cdd", family="Inter"),
                    zeroline=False, tickformat=",.0f",
                ),
            )
            st.plotly_chart(fig_p2, use_container_width=True,
                            config={"displayModeBar": False})
            st.markdown('<div class="divider" style="margin:1rem 0"></div>', unsafe_allow_html=True)

        _render_risk_edge_strip(port2)

    with _t_hist:
        _clv_section(port2, df)

    with _t_open:
        # ── Mock Two Pending Bets — pend-card-v2 style (parity with Main) ────
        pending2_singles = [b for b in pending2 if b.get("type") != "acca"]
        if pending2_singles:
            st.markdown('<p class="section-label">MOCK TWO PENDING BETS</p>',
                        unsafe_allow_html=True)
            mkt_colors_p2 = {"H": "#3d6eff", "D": "#ffd600", "A": "#ff4081",
                             "over25": "#7c4dff", "under25": "#00e5ff"}

            def _render_p2_pending_card(bet: dict) -> None:
                _pending_card(bet, port2, pf.save_portfolio_two, "mt")

            # Two cards per row, latest 8
            recent_p2 = pending2_singles[-8:]
            for i in range(0, len(recent_p2), 2):
                cols = st.columns(2)
                with cols[0]:
                    _render_p2_pending_card(recent_p2[i])
                if i + 1 < len(recent_p2):
                    with cols[1]:
                        _render_p2_pending_card(recent_p2[i + 1])
            st.markdown('<div class="divider" style="margin:1.5rem 0"></div>', unsafe_allow_html=True)

    with _t_hist:
        _mt_settled = [b for b in port2["bets"]
                       if b["status"] in ("won", "lost") and b.get("type") != "acca"]
        if _mt_settled:
            _bet_history(port2, "mt", "MOCK TWO BET HISTORY · Singles")
        elif not pending2:
            st.markdown(
                '<div style="padding:1rem 1.2rem;background:rgba(124,77,255,0.05);'
                'border-left:3px solid #7c4dff;border-radius:6px;font-size:0.84rem;color:#c9d0dc">'
                'Mock Two is fresh — no bets placed yet. Toggle <b>Auto-Bet</b> in settings '
                'and ensure the Odds API key is set in the main portfolio. The research-track '
                'stack will auto-place qualifying bets on the same fixtures the main portfolio '
                'considers, but with K-N predictions and uncertainty-shrunk Kelly sizing.'
                '</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="divider" style="margin:1.5rem 0"></div>', unsafe_allow_html=True)

    with _t_set:
        # ── Historical EV Backtest — Mock Two engine ─────────────────────────
        with st.expander("📜  Historical EV Backtest · Mock Two engine (K-N + uncertainty-Kelly)",
                         expanded=False):
            st.markdown("""
            <div style="font-size:0.82rem;color:#b8c0d0;margin-bottom:1rem;line-height:1.6">
                Replays the same B365 historical odds as the Main backtest but routes them through
                the <b style="color:#a78bfa">research-track stack</b>: Karlis-Ntzoufras γ-inflated
                Dixon-Coles for probabilities, Baker-McHale uncertainty-shrunk Kelly for sizing,
                and Busseti-Ryu-Boyd simultaneous-bet correction across same-day cards.
                Side-by-side with the Main result, this answers: <i>does the research stack
                actually beat the production stack on identical matches?</i>
                Per-bin variance is fitted in-sample on the same window — directionally honest,
                but not a true held-out estimator.
            </div>""", unsafe_allow_html=True)

            # ── Quick presets ─────────────────────────────────────────────
            _render_backtest_presets("hbt2")

            # 2025-26 representativeness note — current squads & ELO ratings
            st.markdown(
                '<div style="background:linear-gradient(135deg,rgba(0,229,255,0.07),rgba(124,77,255,0.04));'
                'border-left:3px solid #00e5ff;border-radius:8px;padding:0.7rem 1rem;'
                'margin-bottom:0.9rem;font-size:0.82rem;color:#cdd;line-height:1.5">'
                '💡 <b style="color:#00e5ff">Multi-season backtests:</b> '
                "test_weeks ≥ 80 spans more than one season. Recent seasons are "
                "the most representative — older data includes teams that have "
                "since been relegated/promoted, and ELO ratings stabilise as more "
                "matches accumulate. <b>2025-26 is the most predictive of next "
                "season's behaviour.</b>"
                '</div>', unsafe_allow_html=True,
            )

            h2c1, h2c2, h2c3, h2c4, h2c5, h2c6 = st.columns(6)
            with h2c1:
                hbt2_weeks = st.slider("Test Window (weeks)", 8, 200, 52,
                                        key="hbt2_weeks",
                                        help="52 = one season. 80–104 covers 1–2 seasons. "
                                             "150+ covers 3+ seasons but training window "
                                             "shrinks (we only have ~5 seasons total).")
            with h2c2:
                hbt2_min_ev = st.slider("Min EV (%)", 1, 60,
                                         int(float(settings.get("min_ev", 0.40)) * 100),
                                         key="hbt2_minev")
            with h2c3:
                hbt2_min_prob = st.slider(
                    "Min Prob Gate (%)", 0, 80,
                    int(settings.get("min_prob", 0.30) * 100),
                    key="hbt2_minprob",
                )
            with h2c4:
                _kf = float(settings.get("kelly_fraction", 1.0))
                _kf_options = [0.25, 0.5, 0.75, 1.0]
                _kf_default = min(_kf_options, key=lambda x: abs(x - _kf))
                hbt2_kelly = st.select_slider(
                    "Base Kelly (pre-shrinkage)", _kf_options, _kf_default,
                    key="hbt2_kelly", format_func=lambda x: f"{int(x*100)}%",
                )
            with h2c5:
                hbt2_max_stake = st.slider(
                    "Max Stake (% of bankroll)", 5, 50,
                    int(settings.get("max_stake_pct", 0.33) * 100),
                    key="hbt2_maxstake",
                )
            with h2c6:
                hbt2_bankroll = st.number_input(
                    "Bankroll (£)", 100.0, 100000.0, 10000.0, 1000.0,
                    key="hbt2_bankroll", format="%.0f",
                )

            sc1, sc2, sc3, sc4 = st.columns([1.2, 1, 1.3, 1])
            with sc1:
                hbt2_sim = st.checkbox("Simultaneous-bet correction",
                                       value=bool(settings.get("use_simultaneous_kelly", True)),
                                       key="hbt2_sim")
            with sc2:
                hbt2_skip_late = st.checkbox(
                    "Skip Mar-Apr",
                    value=bool(settings.get("skip_late_season", True)),
                    key="hbt2_skip_late",
                    help="0/7 wins in March-April across 2024-25 + 2025-26. "
                         "(May was previously bundled in but is now allowed.)",
                )
            with sc3:
                hbt2_skip_title = st.checkbox(
                    "Skip home_title_race",
                    value=bool(settings.get("skip_home_title_race", False)),
                    key="hbt2_skip_title",
                    help="0/6 wins when home team chasing title (2025-26).",
                )
            with sc4:
                # Default place-source to Max (multi-season grid winner used Max + PS)
                _odds_options = ["B365", "Max", "Avg", "PS"]
                hbt2_odds_src = st.selectbox(
                    "Place at",
                    options=_odds_options,
                    index=_odds_options.index("Max"),
                    key="hbt2_odds_src",
                    help="The price you actually win at if your bet hits. "
                         "Multi-season grid winner places at Max.",
                )

            # Default detect-source to PS (multi-season grid winner detects at PS)
            _detect_options = ["(same as place)", "B365", "Max", "Avg", "PS"]
            hbt2_detect_src = st.selectbox(
                "Detect EV against (optional — leave 'same as place' for single-source)",
                options=_detect_options,
                index=_detect_options.index("PS"),
                key="hbt2_detect_src",
                help="Set to PS for sharp-edge detection (best CLV in WF: +2.68%). "
                     "Multi-season grid winner detects at PS, places at Max.",
            )

            # Markets row — U2.5 toggle (same as Main expander)
            m2c1, m2c2 = st.columns([1.5, 3])
            with m2c1:
                hbt2_u25_gates = st.checkbox(
                    "Include Under 2.5 (separate gates)",
                    value="under25" in (settings.get("market_gates") or {}),
                    key="hbt2_u25_gates",
                    help="Adds U2.5 to the simulated market set with mp=50%, mev=5%.",
                )
            with m2c2:
                if hbt2_u25_gates:
                    st.markdown(
                        '<div style="font-size:0.86rem;color:#a78bfa;padding-top:0.55rem">'
                        'Backtest will include <b>Draw + Under 2.5</b> with separate per-market gates '
                        '(U2.5: mp ≥ 50%, ev ≥ 5%).</div>',
                        unsafe_allow_html=True,
                    )

            # ── Phase 4 validated filters — defaulted from saved settings ──────
            st.markdown(
                '<div style="margin:0.9rem 0 0.4rem;padding-top:0.6rem;'
                'border-top:1px dashed rgba(124,77,255,0.25);'
                'font-size:0.8rem;font-weight:800;letter-spacing:1.4px;'
                'text-transform:uppercase;color:#a78bfa">'
                '🧠 Walk-forward filters · replay the live config or experiment'
                '</div>', unsafe_allow_html=True,
            )
            _all_dows_bt = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            _all_months_bt = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            pfb1, pfb2, pfb3 = st.columns([1.2, 1.2, 1.6])
            with pfb1:
                hbt2_banned_dows = st.multiselect(
                    "Banned days (DOW)",
                    options=_all_dows_bt,
                    default=list(settings.get("v2_banned_dows", [])),
                    key="hbt2_banned_dows",
                    help="Walk-forward winner: Mon+Fri.",
                )
            with pfb2:
                hbt2_banned_months = st.multiselect(
                    "Banned months",
                    options=_all_months_bt,
                    default=list(settings.get("v2_banned_months", [])),
                    key="hbt2_banned_months",
                    help="Walk-forward winner: Oct.",
                )
            with pfb3:
                _max_ev_default = settings.get("v2_max_ev_pct")
                hbt2_max_ev_on = st.checkbox(
                    "Cap claimed EV (overconfidence guard)",
                    value=_max_ev_default is not None,
                    key="hbt2_max_ev_on",
                    help="Phase 1 found high-EV bucket calibrates badly.",
                )
                if hbt2_max_ev_on:
                    hbt2_max_ev = st.slider(
                        "Max EV cap (%)",
                        min_value=40, max_value=200, step=5,
                        value=int((_max_ev_default if _max_ev_default is not None else 1.0) * 100),
                        key="hbt2_max_ev_val",
                    )
                else:
                    hbt2_max_ev = None

            # ── ELO-profile filter controls — defaulted from saved settings ──
            st.markdown(
                '<div style="margin:0.7rem 0 0.4rem;padding-top:0.6rem;'
                'border-top:1px dashed rgba(0,229,255,0.25);'
                'font-size:0.8rem;font-weight:800;letter-spacing:1.4px;'
                'text-transform:uppercase;color:#00e5ff">'
                '🎯 ELO-profile filter — multi-season grid winner: min team ELO 1500'
                '</div>', unsafe_allow_html=True,
            )
            be1, be2, be3, be4 = st.columns(4)
            with be1:
                _min_te = settings.get("v2_min_team_elo")
                hbt2_min_te_on = st.checkbox(
                    "Min team ELO floor",
                    value=_min_te is not None, key="hbt2_min_te_on",
                    help="Skip if either team's ELO is below this. Grid winner = 1500.",
                )
                hbt2_min_te = (st.slider("Min ELO", 1300, 1700, int(_min_te or 1500),
                                          step=10, key="hbt2_min_te_val")
                               if hbt2_min_te_on else None)
            with be2:
                _max_te = settings.get("v2_max_team_elo")
                hbt2_max_te_on = st.checkbox(
                    "Max team ELO ceiling",
                    value=_max_te is not None, key="hbt2_max_te_on",
                    help="Skip if either team's ELO is above this (rare).",
                )
                hbt2_max_te = (st.slider("Max ELO", 1700, 2100, int(_max_te or 1900),
                                          step=10, key="hbt2_max_te_val")
                               if hbt2_max_te_on else None)
            with be3:
                _gap_min = settings.get("v2_elo_gap_min")
                hbt2_gap_min_on = st.checkbox(
                    "Min |ΔELO|", value=_gap_min is not None,
                    key="hbt2_gap_min_on",
                    help="Skip too-close matches (small ELO gap).",
                )
                hbt2_gap_min = (st.slider("Min gap", 20, 200, int(_gap_min or 80),
                                           step=10, key="hbt2_gap_min_val")
                                if hbt2_gap_min_on else None)
            with be4:
                _gap_max = settings.get("v2_elo_gap_max")
                hbt2_gap_max_on = st.checkbox(
                    "Max |ΔELO|", value=_gap_max is not None,
                    key="hbt2_gap_max_on",
                    help="Skip lopsided matches (large ELO gap).",
                )
                hbt2_gap_max = (st.slider("Max gap", 100, 500, int(_gap_max or 300),
                                           step=20, key="hbt2_gap_max_val")
                                if hbt2_gap_max_on else None)

            if st.button("🔄  Run Mock Two Simulation", key="run_hbt2", type="primary"):
                with st.spinner("Running K-N + uncertainty-Kelly backtest…"):
                    bt_v2 = backtest_models_v2(df, df_features, test_weeks=hbt2_weeks)
                    _bt_markets = set(settings.get("auto_markets", list(pf.PROFITABLE_MARKETS)))
                    _detect = None if hbt2_detect_src == "(same as place)" else str(hbt2_detect_src)
                    # U2.5 toggle — force-add to allowed markets and apply its gates
                    if hbt2_u25_gates:
                        _bt_markets = _bt_markets | {"under25"}
                        _market_gates_v2 = {"under25": {"min_prob": 0.50, "min_ev": 0.05}}
                    else:
                        _market_gates_v2 = settings.get("market_gates")
                    log2_df, summary2 = pf.ev_backtest_simulate_v2(
                        bt_v2, df,
                        min_ev_pct=float(hbt2_min_ev),
                        base_kelly_frac=float(hbt2_kelly),
                        max_stake_pct=float(hbt2_max_stake) / 100.0,
                        initial_bankroll=float(hbt2_bankroll),
                        allowed_markets=_bt_markets,
                        min_prob=float(hbt2_min_prob) / 100.0,
                        enable_simultaneous_correction=bool(hbt2_sim),
                        skip_late_season=bool(hbt2_skip_late),
                        skip_home_title_race=bool(hbt2_skip_title),
                        odds_source=str(hbt2_odds_src),
                        detect_source=_detect,
                        market_gates=_market_gates_v2,
                        # Honest calibration + bin variances: fitted strictly BEFORE
                        # the eval window so the backtest never sees its own outcomes
                        calibrators=cached_honest_calibrators(len(df), int(hbt2_weeks)),
                        bin_variances=cached_honest_bin_variances(len(df), int(hbt2_weeks)),
                        # Phase 4 validated filters
                        banned_dows=set(hbt2_banned_dows) if hbt2_banned_dows else None,
                        banned_months=set(hbt2_banned_months) if hbt2_banned_months else None,
                        max_ev_pct=(hbt2_max_ev / 100.0 if hbt2_max_ev is not None else None),
                        # ELO-profile filters (multi-season grid winner)
                        min_team_elo=float(hbt2_min_te) if hbt2_min_te is not None else None,
                        max_team_elo=float(hbt2_max_te) if hbt2_max_te is not None else None,
                        elo_gap_min=float(hbt2_gap_min) if hbt2_gap_min is not None else None,
                        elo_gap_max=float(hbt2_gap_max) if hbt2_gap_max is not None else None,
                        # No-history gate, mirroring live (see the Main backtest)
                        min_team_matches=settings.get("min_team_matches"),
                        df_features=df_features,
                    )
                    st.session_state["_hbt2_log"]     = log2_df
                    st.session_state["_hbt2_summary"] = summary2

            if "_hbt2_summary" in st.session_state:
                summary2 = st.session_state["_hbt2_summary"]
                log2_df  = st.session_state["_hbt2_log"]

                if "error" in summary2:
                    st.error(summary2["error"])
                else:
                    sim_profit2 = summary2["profit"]
                    sim_roi2    = summary2["roi"]
                    sim_col2    = "#00e676" if sim_profit2 >= 0 else "#ff6fa1"

                    m2c1, m2c2, m2c3, m2c4, m2c5 = st.columns(5)
                    with m2c1: st.metric("Final Bankroll", f"£{summary2['final']:,.0f}",
                                         f"{md.fmt_money(sim_profit2)}")
                    with m2c2: st.metric("ROI", f"{'+' if sim_roi2 >= 0 else ''}{sim_roi2:.1f}%")
                    with m2c3:
                        _sk = summary2.get("skipped_min_prob", 0)
                        st.metric("Total Bets", str(summary2["n_bets"]),
                                  f"−{_sk} below min-prob" if _sk else None,
                                  delta_color="off")
                    with m2c4: st.metric("Win Rate", f"{summary2['win_rate']:.0f}%")
                    with m2c5: st.metric("Avg Odds", f"{summary2['avg_odds']:.2f}")

                    # Research-stack diagnostics — what the v2 sizers actually did
                    st.markdown(
                        f'<div style="font-size:0.8rem;color:#c9d0dc;margin-top:0.6rem">'
                        f'Mean Baker-McHale shrinkage: <b style="color:#e8eaf0">'
                        f'{summary2.get("mean_shrinkage", 0):.2f}</b> '
                        f'(1.0 = no shrinkage, 0.0 = total) &nbsp;·&nbsp; '
                        f'Mean simultaneous-bet factor: <b style="color:#e8eaf0">'
                        f'{summary2.get("mean_sim_factor", 1):.2f}</b> '
                        f'(1.0 = solo bet, &lt;1 = multi-bet day)</div>',
                        unsafe_allow_html=True,
                    )

                    # Main-style bankroll chart (parity with the Main backtest):
                    # green-above / red-below baseline crossings, halo line, win/loss
                    # markers, peak/low/now badges, bigger axis fonts.
                    if not log2_df.empty:
                        _init_br2 = summary2["initial"]
                        x_h2 = list(range(len(log2_df) + 1))
                        y_h2 = [float(_init_br2)] + [float(v) for v in log2_df["Bankroll"].tolist()]
                        line_col2 = "#00e676" if y_h2[-1] >= _init_br2 else "#ff6fa1"

                        fig2 = go.Figure()

                        # Insert crossing points so fills don't bleed past the line
                        x_exp2: list[float] = [x_h2[0]]
                        y_exp2: list[float] = [y_h2[0]]
                        for i in range(1, len(y_h2)):
                            y_prev, y_cur = y_h2[i - 1], y_h2[i]
                            if (y_prev - _init_br2) * (y_cur - _init_br2) < 0:
                                t = (_init_br2 - y_prev) / (y_cur - y_prev)
                                x_cross = x_h2[i - 1] + t * (x_h2[i] - x_h2[i - 1])
                                x_exp2.append(x_cross); y_exp2.append(_init_br2)
                            x_exp2.append(x_h2[i]); y_exp2.append(y_cur)

                        y_up2 = [max(v, _init_br2) for v in y_exp2]
                        y_dn2 = [min(v, _init_br2) for v in y_exp2]
                        baseline2 = [_init_br2] * len(y_exp2)

                        # Green fill above baseline
                        fig2.add_trace(go.Scatter(x=x_exp2, y=baseline2, mode="lines",
                            line=dict(width=0, color="rgba(0,0,0,0)"),
                            hoverinfo="skip", showlegend=False))
                        fig2.add_trace(go.Scatter(x=x_exp2, y=y_up2, mode="lines",
                            line=dict(width=0, color="rgba(0,0,0,0)"),
                            fill="tonexty", fillcolor="rgba(0,230,118,0.22)",
                            hoverinfo="skip", showlegend=False))
                        # Red fill below baseline
                        fig2.add_trace(go.Scatter(x=x_exp2, y=baseline2, mode="lines",
                            line=dict(width=0, color="rgba(0,0,0,0)"),
                            hoverinfo="skip", showlegend=False))
                        fig2.add_trace(go.Scatter(x=x_exp2, y=y_dn2, mode="lines",
                            line=dict(width=0, color="rgba(0,0,0,0)"),
                            fill="tonexty", fillcolor="rgba(255,64,129,0.22)",
                            hoverinfo="skip", showlegend=False))

                        # Baseline line + label
                        fig2.add_hline(
                            y=_init_br2, line_color="rgba(255,255,255,0.30)", line_dash="dot",
                            annotation_text=f"Start £{_init_br2:,.0f}",
                            annotation_font=dict(color="#c9d0dc", size=14, family="Inter"),
                            annotation_position="top left",
                        )

                        # Halo + main line with win/loss markers
                        deltas2 = [0.0] + [y_h2[i] - y_h2[i - 1] for i in range(1, len(y_h2))]
                        marker_symbols2 = ["circle"] + [
                            "triangle-up" if d > 0 else ("triangle-down" if d < 0 else "circle-open")
                            for d in deltas2[1:]
                        ]
                        marker_colors2 = ["#8892a4"] + [
                            "#00e676" if d > 0 else ("#ff6fa1" if d < 0 else "#c9d0dc")
                            for d in deltas2[1:]
                        ]
                        marker_sizes2 = [0] + [11 if d != 0 else 5 for d in deltas2[1:]]
                        hover_texts2 = ["Start"] + [
                            ("▲ WON " + f"+£{d:,.2f}") if d > 0 else
                            ("▼ LOST " + f"−£{abs(d):,.2f}") if d < 0 else
                            "No change"
                            for d in deltas2[1:]
                        ]

                        fig2.add_trace(go.Scatter(x=x_h2, y=y_h2, mode="lines",
                            line=dict(color=f"rgba({_hex_to_rgb(line_col2)},0.30)", width=10),
                            hoverinfo="skip", showlegend=False))
                        fig2.add_trace(go.Scatter(
                            x=x_h2, y=y_h2, mode="lines+markers",
                            line=dict(color=line_col2, width=3.2, shape="linear"),
                            marker=dict(symbol=marker_symbols2, size=marker_sizes2,
                                        color=marker_colors2,
                                        line=dict(color="#0a0e1a", width=1.2)),
                            text=hover_texts2,
                            hovertemplate=("<b>Bet %{x}</b><br>%{text}<br>"
                                           "<b style='font-size:14px'>Bankroll £%{y:,.2f}</b>"
                                           "<extra></extra>"),
                            hoverlabel=dict(bgcolor="#1a1d27", bordercolor=line_col2,
                                            font=dict(size=14, family="Inter", color="#e8eaf0")),
                            showlegend=False,
                        ))

                        # Optional Main overlay for direct comparison
                        main_summary = st.session_state.get("_hbt_summary")
                        main_log     = st.session_state.get("_hbt_log")
                        if (main_summary and "error" not in main_summary
                                and main_log is not None and not main_log.empty):
                            fig2.add_trace(go.Scatter(
                                x=list(range(len(main_log) + 1)),
                                y=[main_summary["initial"]] + main_log["Bankroll"].tolist(),
                                mode="lines",
                                line=dict(color="#3d6eff", width=2.2, dash="dash"),
                                name="Main (DC)",
                                hovertemplate=("<b>Main bet %{x}</b><br>£%{y:,.2f}"
                                               "<extra></extra>"),
                                hoverlabel=dict(bgcolor="#1a1d27", bordercolor="#3d6eff",
                                                font=dict(size=13, family="Inter", color="#e8eaf0")),
                                showlegend=True,
                            ))

                        # Peak / Low / NOW badges
                        peak_idx2   = int(np.argmax(y_h2))
                        trough_idx2 = int(np.argmin(y_h2))
                        if peak_idx2 > 0 and y_h2[peak_idx2] > _init_br2 * 1.05:
                            fig2.add_annotation(
                                x=x_h2[peak_idx2], y=y_h2[peak_idx2],
                                text=f"<b>Peak</b><br>£{y_h2[peak_idx2]:,.0f}",
                                showarrow=True, arrowhead=2, arrowcolor="#00e676",
                                arrowsize=1.2, arrowwidth=1.5, ax=0, ay=-38,
                                font=dict(size=12, color="#00e676", family="Inter"),
                                bgcolor="rgba(0,230,118,0.10)",
                                bordercolor="rgba(0,230,118,0.4)",
                                borderpad=4, borderwidth=1,
                            )
                        if (trough_idx2 > 0 and y_h2[trough_idx2] < _init_br2 * 0.95
                                and trough_idx2 != peak_idx2):
                            fig2.add_annotation(
                                x=x_h2[trough_idx2], y=y_h2[trough_idx2],
                                text=f"<b>Low</b><br>£{y_h2[trough_idx2]:,.0f}",
                                showarrow=True, arrowhead=2, arrowcolor="#ff4081",
                                arrowsize=1.2, arrowwidth=1.5, ax=0, ay=38,
                                font=dict(size=12, color="#ff4081", family="Inter"),
                                bgcolor="rgba(255,64,129,0.10)",
                                bordercolor="rgba(255,64,129,0.4)",
                                borderpad=4, borderwidth=1,
                            )
                        fig2.add_annotation(
                            x=x_h2[-1], y=y_h2[-1],
                            text=f"<b>NOW · £{y_h2[-1]:,.0f}</b>",
                            showarrow=False, xshift=15,
                            font=dict(size=14, color="#fff", family="Inter"),
                            bgcolor=line_col2, bordercolor=line_col2,
                            borderpad=8, borderwidth=2, xanchor="left",
                        )

                        fig2.update_layout(
                            **{k: v for k, v in DARK.items() if k != "margin"},
                            height=460,
                            margin=dict(t=40, b=40, l=20, r=140),
                            xaxis=dict(
                                title=dict(text="BET NUMBER",
                                           font=dict(size=12, color="#7c4dff", family="Inter"),
                                           standoff=18),
                                showgrid=False, showticklabels=True,
                                tickfont=dict(size=13, color="#c9d0dc", family="Inter"),
                                zeroline=False,
                            ),
                            yaxis=dict(
                                title=dict(text="BANKROLL",
                                           font=dict(size=12, color="#7c4dff", family="Inter"),
                                           standoff=14),
                                gridcolor="rgba(255,255,255,0.05)",
                                tickprefix="£",
                                tickfont=dict(size=14, color="#cdd", family="Inter"),
                                zeroline=False, tickformat=",.0f",
                            ),
                            legend=dict(orientation="h", yanchor="bottom", y=1.02,
                                        xanchor="right", x=1,
                                        font=dict(size=12, family="Inter", color="#cdd"),
                                        bgcolor="rgba(0,0,0,0)"),
                        )
                        st.plotly_chart(fig2, use_container_width=True,
                                        config={"displayModeBar": False})

                    if not log2_df.empty:
                        _render_backtest_clv_trend(log2_df, df, key_prefix="hbt2")

                        # Checkbox-gated (can't nest expanders in Streamlit)
                        if st.checkbox("📋  Show Mock Two bet log",
                                       value=False, key="hbt2_show_log"):
                            st.dataframe(log2_df, use_container_width=True, hide_index=True,
                                         height=min(420, 60 + len(log2_df) * 35),
                                         column_config={
                                             "Stake":    st.column_config.NumberColumn("Stake", format="£%.2f"),
                                             "Profit":   st.column_config.NumberColumn("Profit", format="£%.2f"),
                                             "Bankroll": st.column_config.NumberColumn("Bankroll", format="£%.2f"),
                                             "Shrink":   st.column_config.NumberColumn("Shrink", format="%.2f"),
                                             "SimFactor": st.column_config.NumberColumn("Sim×",  format="%.2f"),
                                         })


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Season Review (off-season wrap-up)
# ─────────────────────────────────────────────────────────────────────────────

_MKT_CHIP = {
    "D":       ("DRAW",  "#ffd600"),
    "H":       ("HOME",  "#3d6eff"),
    "A":       ("AWAY",  "#ff4081"),
    "under25": ("U2.5",  "#00e5ff"),
    "over25":  ("O2.5",  "#7c4dff"),
}

_MKT_LABEL_TO_CODE = {"Home Win": "H", "Draw": "D", "Away Win": "A",
                      "Over 2.5": "over25", "Under 2.5": "under25"}

def _render_backtest_clv_trend(log_df, df, key_prefix: str) -> None:
    """Rolling CLV against the closing price (Pinnacle, else Betfair, else average close) for a simulated bet log.

    Answers the question the bankroll chart can't: was the edge consistent
    through the window, or one lucky cluster? Closing odds come from the
    football-data CSVs via the same fallback chain as the live CLV backfill.
    """
    if log_df.empty or "Match" not in log_df.columns:
        return
    clvs: list[float] = []
    for _, r in log_df.iterrows():
        parts = str(r["Match"]).split(" vs ")
        mkt = _MKT_LABEL_TO_CODE.get(str(r.get("Market", "")))
        if len(parts) != 2 or not mkt:
            continue
        try:
            close = pf.extract_closing_odds(parts[0].strip(), parts[1].strip(),
                                            str(r["Date"]), mkt, df)
            clv = pf.compute_clv(float(r["Odds"]), close) if close else None
        except Exception:
            clv = None
        if clv is not None:
            clvs.append(clv * 100)
    if len(clvs) < 3:
        return

    s = pd.Series(clvs)
    roll = s.rolling(5, min_periods=1).median()
    med  = float(s.median())
    beat = float((s > 0).mean() * 100)

    st.markdown('<p class="section-label" style="margin-top:1.2rem">CLV vs the closing price</p>',
                unsafe_allow_html=True)
    cv1, cv2, cv3 = st.columns(3)
    with cv1: st.metric("Median CLV", f"{med:+.2f}%")
    with cv2: st.metric("Beat the close", f"{beat:.0f}% of bets")
    with cv3: st.metric("Bets with closing line", f"{len(clvs)}/{len(log_df)}")

    xs = list(range(1, len(clvs) + 1))
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=xs, y=clvs,
        marker_color=["#00e676" if v >= 0 else "#ff6fa1" for v in clvs],
        opacity=0.45, name="per-bet CLV",
        hovertemplate="Bet %{x}: %{y:+.2f}%<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=xs, y=roll, mode="lines",
        line=dict(color="#00e5ff", width=3), name="rolling-5 median",
        hovertemplate="Rolling median: %{y:+.2f}%<extra></extra>"))
    fig.add_hline(y=0, line_color="rgba(255,255,255,0.3)", line_dash="dot")
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", height=260,
        margin=dict(l=10, r=10, t=10, b=10),
        font=dict(family="Inter", size=12, color="#c9d0dc"),
        legend=dict(orientation="h", y=1.15, x=0),
        yaxis=dict(gridcolor="#1c2440", ticksuffix="%"),
        xaxis=dict(gridcolor="#1c2440", title="bet #"),
    )
    st.plotly_chart(fig, use_container_width=True,
                    config={"displayModeBar": False}, key=f"{key_prefix}_clv_fig")
    st.caption("CLV = taken odds ÷ closing odds − 1 (Pinnacle close where published, else Betfair Exchange, else panel average). A consistently "
               "positive rolling median is stronger evidence of real edge than "
               "any single-window profit figure.")


def _offseason_info(df) -> dict:
    """Season state from the loaded data: whether we're between seasons and
    how long until the next one kicks off (PL openers are mid-August)."""
    last = df["Date"].max().date()
    today = date.today()
    # Mid-August is the usual opener, but the real date moves year to year
    # (2026-27 starts on the 21st). Prefer the published calendar when it's out.
    kickoff = (date(last.year, 8, 15) if last.month <= 7
               else date(last.year + 1, 8, 15))
    try:
        scheduled = [f["date"] for f in cached_fixtures() if f["date"] > last]
        if scheduled:
            kickoff = min(scheduled)
    except Exception:
        pass
    return {
        "last_match":      last,
        "is_offseason":    (today - last).days >= 14 and today < kickoff,
        "kickoff":         kickoff,
        "days_to_kickoff": max(0, (kickoff - today).days),
        "season_label":    str(df["Season"].max()),
    }


def _render_offseason_card(df, blurb: str, key_prefix: str) -> bool:
    """Replace a dead empty-state with the off-season story: season-complete
    banner, kickoff countdown, and a jump to the Season Review tab.
    Returns True when rendered (caller should skip its normal empty-state)."""
    info = _offseason_info(df)
    if not info["is_offseason"]:
        return False
    logo = (f'<img src="{PL_SYMBOL_URI}" width="56" style="opacity:0.9" />'
            if PL_SYMBOL_URI else "")
    st.markdown(f"""
    <div style="animation:fadeInUp 0.5s cubic-bezier(.22,.61,.36,1) both;
         text-align:center;padding:2.2rem 1.5rem;margin:1rem 0 1.2rem;
         background:linear-gradient(160deg,#11162a 0%,#0d1322 100%);
         border:1px solid #1c2440;border-radius:18px">
        {logo}
        <div style="font-size:1.25rem;font-weight:900;color:#e8eaf0;margin-top:0.7rem">
            The {info['season_label']} season is complete</div>
        <div style="font-size:0.85rem;color:#c9d0dc;margin-top:0.35rem">
            Final matchday was {info['last_match'].strftime('%-d %B %Y')}. {blurb}</div>
        <div style="margin-top:1.3rem;font-size:0.8rem;letter-spacing:2.5px;
             color:#c9d0dc;font-weight:800">NEXT SEASON KICKS OFF IN</div>
        <div style="font-size:2.6rem;font-weight:900;
             background:linear-gradient(90deg,#3d6eff,#7c4dff);
             -webkit-background-clip:text;-webkit-text-fill-color:transparent">
            {info['days_to_kickoff']} days</div>
        <div style="font-size:0.8rem;color:#b8c0d0">~{info['kickoff'].strftime('%-d %B %Y')}</div>
    </div>
    """, unsafe_allow_html=True)
    c1, c2, c3 = st.columns([2, 3, 2])
    with c2:
        if st.button("🏅  View the Season Review", key=f"{key_prefix}_to_review",
                     use_container_width=True, type="primary"):
            st.session_state["_active_view"] = "review"
            st.rerun()
    return True


def tab_season_review(df):
    info = _offseason_info(df)

    # ── Season picker ─────────────────────────────────────────────────────
    # The live portfolios only ever hold the current season. Past seasons come
    # from data/seasons/<season>/, written by season_archive.archive_season().
    live = sa.live_season(default=info["season_label"])
    options = sa.season_options(live)
    season = options[0]
    if len(options) > 1:
        pick_c, _ = st.columns([1, 3])
        with pick_c:
            season = st.selectbox(
                "Season", options, index=0, key="review_season",
                format_func=lambda s: f"{s} · live" if s == live else s,
            )

    try:
        view = sa.load_season_view(season, live_season=live)
    except sa.ArchiveError as e:
        st.error(f"Could not load {season}: {e}")
        return

    main_p = view["main"]
    main_s = pf.portfolio_stats(main_p)
    main_clv = pf.clv_summary(main_p)

    season_df = df[df["Season"] == season]
    tbl = get_current_table(season_df) if len(season_df) else season_df.iloc[0:0]
    champion = tbl.iloc[0]["Team"] if len(tbl) else "—"
    in_progress = view["is_live"] and len(season_df) < 380

    # ── Hero ──────────────────────────────────────────────────────────────
    if len(season_df):
        last_played = season_df["Date"].max().date()
        matchday_lbl = ("latest matchday" if in_progress else "final matchday")
        sub = (f"{len(season_df)} matches modelled · {matchday_lbl} "
               f"{last_played.strftime('%-d %B %Y')}")
    else:
        sub = f"No matches played yet · kicks off in {info['days_to_kickoff']} days"

    if in_progress:
        crest = ('<div style="font-size:1.05rem;font-weight:800;color:#00e5ff;'
                 'margin-top:0.45rem">Season in progress</div>')
    else:
        crest = (f'<div style="margin-top:1.1rem">{badge(champion, 64)}</div>'
                 f'<div style="font-size:1.05rem;font-weight:800;color:#ffd600;'
                 f'margin-top:0.45rem">🏆 {champion} — Premier League Champions</div>')

    st.markdown(f"""
    <div style="animation:fadeInUp 0.5s cubic-bezier(.22,.61,.36,1) both;
         text-align:center;padding:2.2rem 1rem 1.9rem;margin-bottom:1.4rem;
         background:linear-gradient(160deg,#11162a 0%,#0d1322 100%);
         border:1px solid #1c2440;border-radius:18px">
        <div style="font-size:0.8rem;letter-spacing:3px;color:#c9d0dc;font-weight:800">SEASON REVIEW</div>
        <div style="font-size:2.4rem;font-weight:900;margin:0.15rem 0;
             background:linear-gradient(90deg,#3d6eff,#7c4dff,#ff4081);
             -webkit-background-clip:text;-webkit-text-fill-color:transparent">{season}</div>
        <div style="font-size:0.85rem;color:#c9d0dc">{sub}</div>
        {crest}
    </div>
    """, unsafe_allow_html=True)

    # ── Portfolio scorecards ──────────────────────────────────────────────
    st.markdown(
        '<p class="section-label">'
        f'{"How we are doing" if in_progress else "How we finished"}'
        '</p>', unsafe_allow_html=True)

    def _scorecard(title, accent, stats, clv, start, port=None):
        profit = stats["profit"]
        # Wealth, not cash: pending stakes have left the cash balance but are
        # still the portfolio's money until they settle.
        pend = sum(b["stake"] for b in (port or {}).get("bets", []) if b["status"] == "pending")
        wealth = stats["bankroll"] + pend
        pend_txt = (f'<div style="font-size:0.84rem;color:#c9d0dc">{md.fmt_money(stats["bankroll"], signed=False)} cash + '
                    f'{md.fmt_money(pend, signed=False)} pending</div>') if pend else ""
        pcol = "#00e676" if profit >= 0 else "#ff6fa1"
        clv_v = (clv.get("median_clv") or 0) * 100
        clv_col = "#00e676" if clv_v >= 1.0 else ("#ffd600" if clv_v >= 0 else "#ff6fa1")
        chip = ('display:inline-block;padding:0.22rem 0.7rem;border-radius:999px;'
                'background:#0d1322;border:1px solid #1c2440;font-size:0.8rem;'
                'color:#c9d0dc;margin:0.15rem 0.2rem;font-weight:700')
        return f"""
        <div style="animation:fadeInUp 0.5s cubic-bezier(.22,.61,.36,1) both;
             padding:1.4rem 1.5rem;background:#11162a;border:1px solid #1c2440;
             border-left:4px solid {accent};border-radius:16px;height:100%">
            <div style="font-size:0.8rem;letter-spacing:2px;font-weight:800;color:{accent}">{title}</div>
            <div style="font-size:2rem;font-weight:900;color:#e8eaf0;margin:0.25rem 0 0">{md.fmt_money(wealth, signed=False)}</div>
            {pend_txt}
            <div style="font-size:0.95rem;font-weight:800;color:{pcol}">
                {md.fmt_money(profit)} from £{start:,.0f}</div>
            <div style="margin-top:0.8rem">
                <span style="{chip}">ROI <b style="color:#e8eaf0">{stats['roi']:+.1f}%</b></span>
                <span style="{chip}">Bets <b style="color:#e8eaf0">{stats['n_settled']}</b></span>
                <span style="{chip}">Win rate <b style="color:#e8eaf0">{stats['win_rate']:.0f}%</b></span>
                <span style="{chip}">Median CLV <b style="color:{clv_col}">{clv_v:+.2f}%</b></span>
            </div>
        </div>"""

    st.markdown(_scorecard("YOUR PORTFOLIO", "#7ea2ff", main_s, main_clv,
                           main_p["initial_bankroll"], main_p), unsafe_allow_html=True)

    # ── Bankroll journey ──────────────────────────────────────────────────
    st.markdown('<p class="section-label" style="margin-top:1.6rem">Bankroll journey</p>',
                unsafe_allow_html=True)

    def _bk_series(p):
        settled = sorted(
            [b for b in p["bets"] if b["status"] in ("won", "lost") and b.get("settled_at")],
            key=lambda b: b["settled_at"])
        if not settled:
            return [], []
        xs = [pd.to_datetime(settled[0].get("placed_at") or settled[0]["settled_at"])]
        ys = [p["initial_bankroll"]]
        running = p["initial_bankroll"]
        for b in settled:
            running += b.get("profit", 0.0)
            xs.append(pd.to_datetime(b["settled_at"]))
            ys.append(running)
        return xs, ys

    mx, my = _bk_series(main_p)
    if mx:
        fig = go.Figure()
        if mx:
            fig.add_trace(go.Scatter(x=mx, y=my, mode="lines+markers", name="Main",
                                     line=dict(color="#3d6eff", width=3, shape="hv"),
                                     marker=dict(size=5),
                                     hovertemplate="%{x|%d %b}: £%{y:,.0f}<extra>Main</extra>"))
        fig.add_hline(y=main_p["initial_bankroll"], line_dash="dot",
                      line_color="#556", annotation_text="start",
                      annotation_font_color="#556")
        fig.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", height=340,
            margin=dict(l=10, r=10, t=10, b=10),
            font=dict(family="Inter", size=12, color="#c9d0dc"),
            legend=dict(orientation="h", y=1.08, x=0),
            yaxis=dict(gridcolor="#1c2440", tickprefix="£", tickformat=",.0f"),
            xaxis=dict(gridcolor="#1c2440"),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # ── Bets of the season ────────────────────────────────────────────────
    st.markdown('<p class="section-label" style="margin-top:1.2rem">Bets of the season</p>',
                unsafe_allow_html=True)
    all_settled = (
        [{**b, "_port": "Main", "_pcol": "#3d6eff"} for b in main_p["bets"]
         if b["status"] in ("won", "lost")]
    )
    if all_settled:
        top5 = sorted(all_settled, key=lambda b: b.get("profit", 0), reverse=True)[:5]
        worst = min(all_settled, key=lambda b: b.get("profit", 0))

        def _bet_row(b, rank=None):
            mkt_lbl, mkt_col = _MKT_CHIP.get(b["market"], (b["market"], "#8892a4"))
            profit = b.get("profit", 0.0)
            pcol = "#00e676" if profit >= 0 else "#ff6fa1"
            rank_html = (f'<span style="color:#b8c0d0;font-weight:900;width:1.4rem;'
                         f'display:inline-block">{rank}</span>' if rank else
                         '<span style="color:#ff6fa1;font-weight:900">✗</span> ')
            return f"""
            <div style="display:flex;align-items:center;gap:0.7rem;padding:0.55rem 0.9rem;
                 background:#11162a;border:1px solid #1c2440;border-radius:12px;
                 margin-bottom:0.4rem;flex-wrap:wrap;
                 animation:fadeInUp 0.5s cubic-bezier(.22,.61,.36,1) both">
                {rank_html}
                <span style="font-size:0.84rem;color:#e8eaf0;font-weight:700;flex:1;min-width:220px">
                    {tb(b['home'], 24)} <span style="color:#b8c0d0">vs</span> {tb(b['away'], 24)}</span>
                <span style="font-size:0.8rem;font-weight:800;color:{mkt_col};
                     border:1px solid {mkt_col};border-radius:999px;padding:0.1rem 0.55rem">{mkt_lbl}</span>
                <span style="font-size:0.8rem;color:#c9d0dc">@{b['odds']:.2f} · £{b['stake']:,.0f}</span>
                <span style="font-size:0.8rem;color:{b['_pcol']};font-weight:700">{b['_port']}</span>
                <span style="font-size:0.9rem;font-weight:900;color:{pcol};min-width:80px;
                     text-align:right">{md.fmt_money(profit)}</span>
            </div>"""

        st.markdown("".join(_bet_row(b, i + 1) for i, b in enumerate(top5)),
                    unsafe_allow_html=True)
        st.markdown(
            '<p style="font-size:0.8rem;color:#b8c0d0;margin:0.7rem 0 0.3rem;'
            'letter-spacing:1px;font-weight:800">AND THE ONE THAT HURT</p>',
            unsafe_allow_html=True)
        st.markdown(_bet_row(worst), unsafe_allow_html=True)
    else:
        st.info("No settled bets this season.")

    # ── Final table ───────────────────────────────────────────────────────
    _tbl_title = ("Final league table" if len(tbl) and int(tbl["Played"].min()) >= 38
                  else f"League table after {int(tbl['Played'].max()) if len(tbl) else 0} matches")
    st.markdown(f'<p class="section-label" style="margin-top:1.6rem">{_tbl_title}</p>',
                unsafe_allow_html=True)
    if len(tbl):
        rows_html = []
        for i, r in tbl.iterrows():
            pos = i + 1
            accent = ("#ffd600" if pos == 1 else
                      "#00e676" if pos <= 4 else
                      "#00e5ff" if pos <= 6 else
                      "#ff6fa1" if pos >= len(tbl) - 2 else "transparent")
            rows_html.append(f"""
            <tr style="border-left:3px solid {accent}">
                <td style="color:#b8c0d0;font-weight:800;padding:0.35rem 0.6rem">{pos}</td>
                <td style="padding:0.35rem 0.6rem;color:#e8eaf0;font-weight:700;text-align:left">{tb(r['Team'], 22)}</td>
                <td>{r['Played']}</td><td>{r['W']}</td><td>{r['D']}</td><td>{r['L']}</td>
                <td>{r['GF']}</td><td>{r['GA']}</td>
                <td style="color:{'#00e676' if r['GD'] >= 0 else '#ff4081'}">{r['GD']:+d}</td>
                <td style="color:#e8eaf0;font-weight:900">{r['Pts']}</td>
            </tr>""")
        st.markdown(f"""
        <div style="background:#11162a;border:1px solid #1c2440;border-radius:14px;
             padding:0.7rem 0.6rem;overflow-x:auto;
             animation:fadeInUp 0.5s cubic-bezier(.22,.61,.36,1) both">
        <table style="width:100%;border-collapse:collapse;font-size:0.82rem;
               color:#c9d0dc;text-align:center">
            <thead><tr style="color:#a78bfa;font-size:0.8rem;letter-spacing:1.2px">
                <th style="padding:0.3rem 0.6rem">#</th>
                <th style="text-align:left;padding:0.3rem 0.6rem">TEAM</th>
                <th>P</th><th>W</th><th>D</th><th>L</th>
                <th>GF</th><th>GA</th><th>GD</th><th>PTS</th>
            </tr></thead>
            <tbody>{''.join(rows_html)}</tbody>
        </table></div>
        <p style="font-size:0.8rem;color:#b8c0d0;margin-top:0.4rem">
            <span style="color:#ffd600">▌</span> Champions &nbsp;
            <span style="color:#00e676">▌</span> Champions League &nbsp;
            <span style="color:#00e5ff">▌</span> Europe &nbsp;
            <span style="color:#ff6fa1">▌</span> Relegated</p>
        """, unsafe_allow_html=True)

    # ── What the season taught the model ──────────────────────────────────
    # These lessons were written at the close of 2025-26. They used to show
    # under every season, including the live one they contradict.
    if season != "2025-26":
        st.markdown(
            '<div class="scan-explainer" style="margin-top:1.6rem">Lessons are written when a '
            'season closes. Switch the season selector to 2025-26 for the last set.</div>',
            unsafe_allow_html=True)
    else:
        st.markdown('<p class="section-label" style="margin-top:1.6rem">What 2025-26 taught the model</p>',
                    unsafe_allow_html=True)
        lessons = [
            ("🎯", "The edge is EPL-specific", "#3d6eff",
             "The same gates lose money on La Liga, Bundesliga and Serie A — "
             "bookmakers there price draws more accurately. Validated on 9,871 "
             "matches across 5 leagues. No expansion."),
            ("🧪", "Honest calibration is non-negotiable", "#ff4081",
             "A calibration-leakage bug inflated one backtest from a £3.5k loss "
             "to +£97k. Every result now uses calibrators fitted strictly before "
             "the evaluation window."),
            ("✂️", "Simple gates beat complex ones", "#00e676",
             "ELO floors, EV caps and day-of-week bans looked great in leaky "
             "backtests and mostly vanished under honest evaluation. The deployed "
             "config is a probability gate, an EV gate and Kelly."),
            ("📉", "Volume and ROI trade off structurally", "#ffd600",
             "Under honest calibration this model finds 3–15 genuinely mispriced "
             "draws per season — not 30+. Forcing more volume destroys the ROI."),
            ("📅", "Per-season variance is huge", "#7c4dff",
             "2023-24 was a bad year for nearly every config; 2025-26 suited the "
             "model unusually well. One season proves little — the multi-season "
             "grid is the referee."),
        ]
        lc1, lc2 = st.columns(2, gap="medium")
        for i, (icon, title, accent, body) in enumerate(lessons):
            with (lc1 if i % 2 == 0 else lc2):
                st.markdown(f"""
                <div style="padding:1rem 1.2rem;background:#11162a;border:1px solid #1c2440;
                     border-left:4px solid {accent};border-radius:14px;margin-bottom:0.8rem;
                     animation:fadeInUp 0.5s cubic-bezier(.22,.61,.36,1) both">
                    <div style="font-size:0.9rem;font-weight:800;color:#e8eaf0">{icon} {title}</div>
                    <div style="font-size:0.82rem;color:#c9d0dc;margin-top:0.3rem;line-height:1.5">{body}</div>
                </div>""", unsafe_allow_html=True)

    # ── Next season ───────────────────────────────────────────────────────
    # Only meaningful while the live season is still to start. Once it is under
    # way this block would count down to a season already in progress.
    if len(df[df["Season"] == live]) > 0:
        return
    st.markdown(f"""
    <div style="text-align:center;padding:1.6rem 1rem;margin-top:1rem;
         background:linear-gradient(160deg,#11162a 0%,#0d1322 100%);
         border:1px solid #1c2440;border-radius:16px;
         animation:fadeInUp 0.5s cubic-bezier(.22,.61,.36,1) both">
        <div style="font-size:0.8rem;letter-spacing:2.5px;color:#c9d0dc;font-weight:800">
            {live} KICKS OFF IN</div>
        <div style="font-size:2.4rem;font-weight:900;
             background:linear-gradient(90deg,#3d6eff,#7c4dff);
             -webkit-background-clip:text;-webkit-text-fill-color:transparent">
            {info['days_to_kickoff']} days</div>
        <div style="font-size:0.82rem;color:#c9d0dc;margin-top:0.5rem">
            Pre-season checklist: re-run the honest random search on updated data ·
            re-validate the edge cross-league · review the simplified config ·
            let the odds-snapshot pipeline warm up</div>
    </div>
    """, unsafe_allow_html=True)


# Eight pages in three groups (agreed 25 Sep 2026). Merged pages switch
# between their old halves: Portfolio (Main / Mock Two), Teams (Ratings /
# Team dossier), Model Check (Calibration / Season review).
NAV_GROUPS = [
    ("Betting", [
        ("portfolio",  ":material/confirmation_number:", "Portfolio",      "Your bets, your stickers, your season"),
        ("preflight",  ":material/traffic:", "Control Room",   "Gates, verdicts and the runner"),
    ]),
    ("Matches", [
        ("weekend",    ":material/calendar_month:", "Next Matchday",  "Model against the market"),
        ("results",    ":material/scoreboard:", "Last Matchday",  "How the bets and the model did"),
        ("predict",    ":material/casino:", "Predict",        "Any two teams"),
    ]),
    ("League and model", [
        ("season",     ":material/trophy:", "Season Outlook", "10,000 simulated seasons"),
        ("teams",      ":material/shield:", "Teams",          "Ratings and team dossiers"),
        ("modelcheck", ":material/straighten:", "Model Check",    "Calibration and past seasons"),
    ]),
]
# Optional local-only page; the tile appears only when the module is present.
try:
    import model_guide as _model_guide
    NAV_GROUPS[2][1].append(("modelguide", ":material/school:", "How It Works", "The model, step by step"))
except ImportError:
    _model_guide = None
TAB_REGISTRY = [t for _, group in NAV_GROUPS for t in group]
_TILE_ORDER = ["portfolio", "weekend", "results", "predict", "season", "teams", "modelcheck", "preflight"]


def _read_activity_log(max_events: int = 80) -> list[dict]:
    """Read the last N events from data/activity.log. Returns newest first.
    Empty list if the log doesn't exist or all lines are malformed.
    """
    log_path = preview.DATA_DIR / "activity.log"
    if not log_path.exists():
        return []
    try:
        # Read last few KB only — enough for hundreds of events without
        # loading hours of history each render.
        with log_path.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 65536))
            tail = f.read().decode("utf-8", errors="ignore")
        lines = [ln for ln in tail.split("\n") if ln.strip()]
        events = []
        for ln in lines:
            try:
                events.append(json.loads(ln))
            except Exception:
                continue
        return list(reversed(events))[:max_events]
    except Exception:
        return []


def _humanize_age(ts_str: str) -> str:
    """ISO timestamp → '2h ago' / '4d ago' / etc."""
    try:
        # Strip timezone for naive comparison
        ts = ts_str.rstrip("Z").split("+")[0]
        t = datetime.fromisoformat(ts)
        now = datetime.utcnow()
        delta = now - t
        secs = int(delta.total_seconds())
        if secs < 60:        return "just now"
        if secs < 3600:      return f"{secs // 60}m ago"
        if secs < 86400:     return f"{secs // 3600}h ago"
        if secs < 86400 * 7: return f"{secs // 86400}d ago"
        return t.strftime("%d %b")
    except Exception:
        return ""


def _render_home_activity(show_tiles: bool = True) -> None:
    """4-tile snapshot row + recent-events feed above the home tile grid.
    Reads from both portfolios + data/activity.log."""
    # Pull state from both portfolios + activity log
    try:
        main_p = pf.load_portfolio()
        mt_p   = pf.load_portfolio_two()
    except Exception:
        return

    main_stats = pf.portfolio_stats(main_p)
    mt_stats   = pf.portfolio_stats(mt_p)
    main_pending = [b for b in main_p["bets"] if b["status"] == "pending"]
    mt_pending   = [b for b in mt_p["bets"]   if b["status"] == "pending"]
    main_clv = pf.clv_summary(main_p)
    mt_clv   = pf.clv_summary(mt_p)
    events   = _read_activity_log(60)

    # Last auto-bet run timestamp (most recent run_completed or run_started)
    last_run = next((e for e in events if e["type"] in ("run_completed","run_started")), None)
    last_run_age = _humanize_age(last_run["ts"]) if last_run else "never"

    # Auto-bet count in the last 24h
    cutoff = (datetime.utcnow() - timedelta(hours=24))
    auto_24h = sum(
        1 for e in events
        if e.get("type") == "auto_bet_placed"
        and datetime.fromisoformat(e["ts"].rstrip("Z").split("+")[0]) > cutoff
    )
    settled_24h = sum(
        1 for e in events
        if e.get("type") == "settled"
        and datetime.fromisoformat(e["ts"].rstrip("Z").split("+")[0]) > cutoff
    )

    # Next matchday: the same fixture list every page uses (30-day window,
    # clustered to one gameweek). The old 7-day lookup said "No upcoming
    # fixtures" while This Weekend listed ten, 15 days out.
    try:
        nm = md.next_matchday(cached_fixtures())
    except Exception:
        nm = None

    # ── 4 quick-snapshot tiles ────────────────────────────────────────
    main_pl   = main_stats["profit"]
    mt_pl     = mt_stats["profit"]
    main_pl_col = "#00e676" if main_pl >= 0 else "#ff6fa1"
    mt_pl_col   = "#00e676" if mt_pl   >= 0 else "#ff6fa1"

    main_clv_v = (main_clv.get("median_clv") or 0) * 100
    mt_clv_v   = (mt_clv.get("median_clv")   or 0) * 100
    main_clv_col = "#00e676" if main_clv_v >= 1.0 else ("#ffd600" if main_clv_v >= 0 else "#ff6fa1")
    mt_clv_col   = "#00e676" if mt_clv_v   >= 1.0 else ("#ffd600" if mt_clv_v   >= 0 else "#ff6fa1")

    if nm:
        d = nm["days_away"]
        when = "TODAY" if d == 0 else ("TOMORROW" if d == 1 else f"in {d} days")
        span = nm["start"].strftime("%a %-d %b")
        if nm["end"] != nm["start"]:
            span += " to " + nm["end"].strftime("%a %-d %b")
        next_fix_html = (f'<div class="hf-next-when">{when}</div>'
                         f'<div class="hf-next-match">{span} · {nm["n"]} fixtures</div>')
    else:
        next_fix_html = ('<div class="hf-next-when">None scheduled</div>'
                         '<div class="hf-next-match">No fixtures in the next 30 days</div>')

    main_pl_sign = "+" if main_pl >= 0 else "−"
    mt_pl_sign   = "+" if mt_pl   >= 0 else "−"

    if show_tiles:
        st.markdown(
                '<div class="home-feed-grid">'

            # ── Tile 1: Auto-bet status ──
            '<div class="hf-tile hf-auto">'
            f'<div class="hf-tile-icon">🤖</div>'
            f'<div class="hf-tile-lbl">AUTO-BET</div>'
            f'<div class="hf-tile-val">{auto_24h}</div>'
            f'<div class="hf-tile-sub">placed in last 24h<br>'
            f'<span style="color:#a78bfa">last run {last_run_age}</span></div>'
            '</div>'

            # ── Tile 2: Portfolios at a glance ──
            '<div class="hf-tile hf-portfolios">'
            f'<div class="hf-tile-icon">💰</div>'
            f'<div class="hf-tile-lbl">PORTFOLIOS</div>'
            f'<div class="hf-portfolios-row">'
                f'<span class="hf-port-line"><b>Main</b> '
                f'<span style="color:{main_pl_col}">{md.fmt_money(main_pl)}</span></span>'
                f'<span class="hf-port-line"><b>Mock 2</b> '
                f'<span style="color:{mt_pl_col}">{md.fmt_money(mt_pl)}</span></span>'
            f'</div>'
            f'<div class="hf-tile-sub">'
            f'{len(main_pending)} + {len(mt_pending)} pending · {settled_24h} settled 24h</div>'
            '</div>'

            # ── Tile 3: CLV health ──
            '<div class="hf-tile hf-clv">'
            f'<div class="hf-tile-icon">📐</div>'
            f'<div class="hf-tile-lbl">EDGE HEALTH (CLV)</div>'
            f'<div class="hf-portfolios-row">'
                f'<span class="hf-port-line"><b>Main</b> '
                f'<span style="color:{main_clv_col}">{main_clv_v:+.2f}%</span></span>'
                f'<span class="hf-port-line"><b>Mock 2</b> '
                f'<span style="color:{mt_clv_col}">{mt_clv_v:+.2f}%</span></span>'
            f'</div>'
            f'<div class="hf-tile-sub">'
            f'{main_clv.get("n", 0)} + {mt_clv.get("n", 0)} tagged bets · '
            f'{"sharp" if max(main_clv_v, mt_clv_v) >= 1 else "monitor"}</div>'
            '</div>'

            # ── Tile 4: Next fixture ──
            '<div class="hf-tile hf-next">'
            f'<div class="hf-tile-icon">📅</div>'
            f'<div class="hf-tile-lbl">NEXT MATCHDAY</div>'
            f'{next_fix_html}'
            '</div>'

            '</div>',
            unsafe_allow_html=True,
        )

    # ── Recent events feed ─────────────────────────────────────────────
    # Collapse repeats: the hourly runner logs the same "no fixtures" warning
    # and an unchanged CLV snapshot every run, which filled all ten rows.
    feed_events, seen = [], {}
    for e in events:
        if e.get("type") not in ("auto_bet_placed", "settled", "clv_snapshot",
                                 "warning", "error", "fatal"):
            continue
        if e.get("portfolio", "main") != "main":
            continue        # Mock Two's events live with its tests, not on Home
        if e["type"] == "clv_snapshot":
            sig = ("clv", e.get("portfolio"), round((e.get("median_clv") or 0), 4), e.get("n"))
        elif e["type"] in ("warning", "error", "fatal"):
            msg = str(e.get("message", e.get("error", "")))
            sig = ("warn", msg.replace(" (app load)", "").replace(" found", ""))
        else:
            sig = None
        if sig is not None and sig in seen:
            seen[sig]["_repeat"] = seen[sig].get("_repeat", 1) + 1
            continue
        e = dict(e)
        if sig is not None:
            seen[sig] = e
        feed_events.append(e)
        if len(feed_events) >= 5:
            break
    if not feed_events:
        return  # nothing to show yet

    item_html = []
    for e in feed_events:
        et = e.get("type")
        age = _humanize_age(e.get("ts", ""))
        port = e.get("portfolio", "").upper()
        port_chip = f'<span class="hf-evt-port">{port}</span>' if port else ''
        if et == "auto_bet_placed":
            txt = (f'<b>🤖 Auto-bet</b> {e.get("selection","?")} @ '
                   f'<b style="color:#00e5ff">{e.get("odds","?"):.2f}</b> · '
                   f'£{e.get("stake",0):,.0f} stake · '
                   f'<span style="color:#00e676">{e.get("ev",0)*100:+.1f}% EV</span> '
                   f'<span class="hf-evt-match">{e.get("match","")}</span>')
            row_cls = "hf-evt-place"
        elif et == "settled":
            res = e.get("result", "?")
            profit = e.get("profit") or 0
            sign = "+" if profit >= 0 else "−"
            colr = "#00e676" if res == "won" else "#ff6fa1"
            ico  = "✅" if res == "won" else "❌"
            txt = (f'<b>{ico} Settled</b> · '
                   f'<span class="hf-evt-match">{e.get("match","")}</span> '
                   f'· <span style="color:{colr};font-weight:800">'
                   f'{md.fmt_money(profit, pence=True)}</span>')
            row_cls = f"hf-evt-{'won' if res=='won' else 'lost'}"
        elif et == "clv_snapshot":
            v = (e.get("median_clv") or 0) * 100
            colr = "#00e676" if v >= 0 else "#ff6fa1"
            txt = (f'<b>📐 CLV check</b> · median '
                   f'<span style="color:{colr};font-weight:800">{v:+.2f}%</span> '
                   f'over {e.get("n",0)} tagged')
            row_cls = "hf-evt-clv"
        elif et in ("warning", "error", "fatal"):
            txt = f'<b>⚠️ {et.title()}</b> · {e.get("message", e.get("error",""))}'
            row_cls = "hf-evt-warn"
        else:
            continue
        item_html.append(
            f'<div class="hf-evt {row_cls}">'
              f'<div class="hf-evt-time">{age}</div>'
              f'<div class="hf-evt-body">{txt}'
              + (f' <span class="hf-evt-rep">· {e["_repeat"]} times</span>' if e.get("_repeat") else '')
              + f'</div>'
              f'<div class="hf-evt-port-cell">{port_chip}</div>'
            f'</div>'
        )
    st.markdown(
        '<div class="hf-feed-title">📡 RECENT ACTIVITY</div>'
        '<div class="hf-feed-list">' + "".join(item_html) + '</div>',
        unsafe_allow_html=True,
    )


def _series_from_bets(p: dict) -> list[float]:
    """Bankroll after each settled bet, from the opening figure."""
    chrono = sorted((b for b in p["bets"] if b["status"] in ("won", "lost")),
                    key=lambda b: (b.get("settled_at") or b.get("date") or ""))
    vals, run = [float(p["initial_bankroll"])], float(p["initial_bankroll"])
    for b in chrono:
        run += float(b.get("profit") or 0)
        vals.append(run)
    return vals


def _home_health() -> tuple[str, str]:
    """(tone, text) for the header pill: is the auto-bet machinery alive?"""
    events = _read_activity_log(200)
    last = next((e for e in events if e.get("type") == "run_completed"), None)
    errs = [e for e in events[:60] if e.get("type") in ("error", "fatal")]
    age_txt = _humanize_age(last["ts"]) if last else "never"
    age_h = 99.0
    if last:
        try:
            t = datetime.fromisoformat(last["ts"].rstrip("Z").split("+")[0])
            age_h = (datetime.utcnow() - t).total_seconds() / 3600
        except Exception:
            pass
    if errs:
        return "stop", f"Auto-bet error logged · last run {age_txt}"
    if age_h > 2:
        return "hold", f"No auto-bet run for {age_txt.replace(' ago', '')}"
    return "go", f"Auto-bet healthy · last run {age_txt}"


def _render_home_screen(df, dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m, draw_fc,
                        teams, elo_dict) -> None:
    """Matchday control room: status, both lines, the next matchday, then pages.

    Rebuilt 25 Sep 2026. The old home spent 500px on a logo and title, then an
    activity log, and only then the navigation (1,300px down on desktop,
    2,200px on a phone). Everything needed at a glance now sits on one screen.
    """
    main_p = pf.load_portfolio()      # Mock Two is a test bench: Portfolio > Testing
    tone, health = _home_health()
    logo = f'<img src="{PL_SYMBOL_URI}" alt="" />' if PL_SYMBOL_URI else ""
    st.markdown(
        f'<div class="ch-head"><div class="ch-brand">{logo}<div><div class="ch-title">F Pred</div>'
        f'<div class="ch-sub">Premier League draw model · paper trading</div></div></div>'
        f'{_preflight_chip(health, tone)}</div>', unsafe_allow_html=True)

    # ── The matches, one poster at a time ───────────────────────────────
    state = matchday_state(df, dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m,
                           draw_fc, teams, elo_dict)
    floodlights.render(state, [("Our bet", main_p)], _BADGE_URL)

    # ── The money ────────────────────────────────────────────────────────
    clv_v = (pf.clv_summary(main_p).get("median_clv") or 0) * 100
    profit = pf.portfolio_stats(main_p)["profit"]
    pend_all = [b for b in main_p["bets"] if b["status"] == "pending"]
    risk = sum(b["stake"] for b in pend_all)
    nxt = min((b["date"] for b in pend_all if b.get("date")), default=None)
    first = f" First one settles {pd.Timestamp(nxt):%a %-d %b}." if nxt else ""
    _scene(scenes.board([
        ("Bankroll", md.fmt_money(main_p["bankroll"] + risk, signed=False), "Including open bets"),
        ("This season", md.fmt_money(profit),
         f"Typical price {abs(clv_v):.1f}% {'better' if clv_v >= 0 else 'worse'} than the close"),
        ("Open bets", str(len(pend_all)), f"{md.fmt_money(risk, signed=False)} riding.{first}")]))

    # ── Next matchday board ─────────────────────────────────────────────
    nm = state["next"]
    if nm and state["preds"]:
        span = nm["start"].strftime("%a %-d %b")
        if nm["end"] != nm["start"]:
            span += " to " + nm["end"].strftime("%a %-d %b")
        days = nm["days_away"]
        opens = nm["start"] - timedelta(days=md.BETTING_WINDOW_DAYS)
        when = "today" if days == 0 else ("tomorrow" if days == 1 else f"in {days} days")
        window = ("betting window open" if days <= md.BETTING_WINDOW_DAYS
                  else f"betting opens {opens.strftime('%a %-d %b')}")
        rows = []
        for q in state["preds"]:
            k = (q["home"], q["away"])
            mk = md.market_probs(state["odds"].get(k))
            ko = md.kickoff_local(q.get("time_utc"))
            t = ko.strftime("%a %H:%M") if ko else q["fix_date"].strftime("%a %-d")
            dm = q["main"]["draw"] * 100
            edge = (q["main"]["draw"] - mk["D"]) * 100 if mk else None
            ecol = "#00e676" if (edge or 0) >= 3 else ("#ffd600" if (edge or 0) >= 0 else "#ff6fa1")
            vm = state["verdicts"]["main"].get(k)
            def chip(v):
                if not v:
                    return ""
                tn, lb = _VERDICT_CHIP.get(v["status"], ("pass", "PASS"))
                return _preflight_chip(lb, tn)
            rows.append(
                f'<div class="ch-row"><span class="ch-t">{t}</span>'
                f'<span class="ch-fx">{tb(q["home"], 20)} <span class="ch-v">v</span> {tb(q["away"], 20)}</span>'
                f'<span class="ch-num" style="color:#ffd600">{dm:.0f}%</span>'
                f'<span class="ch-num">{(mk["D"]*100 if mk else 0):.0f}%</span>'
                f'<span class="ch-num" style="color:{ecol}">{"–" if edge is None else f"{edge:+.1f}"}</span>'
                f'<span>{chip(vm)}</span></div>')
        board = (
            f'<div class="ch-board"><div class="ch-board-head"><div><span class="ch-lbl">Next matchday</span>'
            f'<div class="ch-board-title">{span} · {when}</div></div>'
            f'<span class="ch-board-note">{nm["n"]} fixtures · {window}</span></div>'
            f'<div class="ch-row ch-row-h"><span>Kick-off</span><span>Fixture</span><span>Model draw</span>'
            f'<span>Market</span><span>Edge pp</span><span>Our call</span></div>'
            + "".join(rows) + '</div>')
        with st.expander("All fixtures and what we'd bet", expanded=False):
            st.markdown(board, unsafe_allow_html=True)

    # ── Pages ────────────────────────────────────────────────────────────
    tiles = sorted(TAB_REGISTRY, key=lambda t: _TILE_ORDER.index(t[0]) if t[0] in _TILE_ORDER else 99)
    with st.container(key="home_nav"):
        for i in range(0, len(tiles), 4):
            for col, (key, icon, name, blurb) in zip(st.columns(4, gap="small"), tiles[i:i + 4]):
                if col.button(name, key=f"navtile_{key}", icon=icon, use_container_width=True):
                    st.session_state["_active_view"] = key
                    st.rerun()

    with st.expander("Recent activity", expanded=False):
        _render_home_activity(show_tiles=False)

    if st.session_state.get("_xg_note"):
        st.markdown(f'<p class="ch-foot">{st.session_state["_xg_note"]}</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="ch-foot">DATA: FOOTBALL-DATA.CO.UK · UNDERSTAT · ESPN · THE ODDS API · '
        'BETFAIR EXCHANGE CLOSE · PAPER TRADING ONLY</p>', unsafe_allow_html=True)


# ── Pre-Flight: is the season actually ready to trade? ─────────────────────────

def _season_of(day) -> str:
    """The season a date belongs to. August onward starts a new one.

    Needed because the loaded CSVs still end in 2025-26 — football-data does not
    publish a season's file until it starts — so the data's own max season is a
    year behind the one being counted down to.
    """
    return (f"{day.year}-{str(day.year + 1)[-2:]}" if day.month >= 8
            else f"{day.year - 1}-{str(day.year)[-2:]}")


@st.cache_data(ttl=60, show_spinner=False)
def _launchd_job_loaded() -> bool:
    """Is the runner scheduled? Asked of launchctl at most once a minute."""
    out = subprocess.run(["launchctl", "list"], capture_output=True,
                         text=True, timeout=5, check=True).stdout
    return "com.eoinhoustoun.fpred" in out


def _preflight_runner_state() -> dict:
    """Last headless-runner activity, and whether the launchd job is loaded.

    The runner places bets when nobody has the app open, so "did it run" is a
    question the app should answer rather than one you check by tailing a log.
    """
    events = _read_activity_log(max_events=200)
    last_run = next((e for e in events if e.get("type") == "run_completed"), None)
    skips = [e for e in events if e.get("type") == "fixture_skipped"]
    try:
        loaded = _launchd_job_loaded()
    except Exception:
        loaded = False          # raised, so not cached: the next render retries
    return {"last_run": last_run, "skips": skips[:6], "job_loaded": loaded}


def _preflight_chip(text: str, tone: str) -> str:
    """A status pill. Tones map to the palette: go / hold / stop."""
    colours = {
        "go":   ("#00e676", "rgba(0,230,118,0.14)"),
        "hold": ("#ffd600", "rgba(255,214,0,0.14)"),
        "stop": ("#ff4081", "rgba(255,64,129,0.14)"),
        "info": ("#00e5ff", "rgba(0,229,255,0.14)"),
        "pass": ("#c9d0dc", "rgba(201,208,220,0.10)"),
    }
    fg, bg = colours.get(tone, colours["info"])
    return (f'<span style="display:inline-block;padding:0.2rem 0.65rem;'
            f'border-radius:999px;background:{bg};color:{fg};'
            f'font-size:0.8rem;font-weight:800;letter-spacing:0.6px;'
            f'white-space:nowrap">{text}</span>')


def _preflight_portfolio_card(port: dict, title: str, accent: str) -> str:
    """One portfolio's trading posture, as a single-line HTML card.

    Built as one line on purpose: st.markdown stops passing raw HTML through
    once any line is whitespace-only, which happens as soon as an interpolated
    value comes back empty.
    """
    s = port["settings"]
    live = bool(s.get("auto_bet_enabled", False))
    posture = (_preflight_chip("AUTO-BET LIVE", "go") if live
               else _preflight_chip("AUTO-BET OFF", "hold"))
    gates = [
        ("EV gate",     f"{int(float(s.get('min_ev', 0.40)) * 100)}%"),
        ("Min prob",    f"{int(float(s.get('min_prob', 0.21)) * 100)}%"),
        ("Raw draw floor", f"{int(round(float(s['min_raw_draw_prob']) * 100))}%"
                           if s.get("min_raw_draw_prob") else "off"),
        ("Kelly",       f"{float(s.get('kelly_fraction', 1.0)):g}x"),
        ("Max stake",   f"{int(float(s.get('max_stake_pct', 0.25)) * 100)}%"),
        ("Elo floor",   str(s.get("main_min_team_elo") or s.get("v2_min_team_elo") or "off")),
        ("History gate", f"{s['min_team_matches']} matches"
                         if s.get("min_team_matches") else "off"),
        ("Club cap",    f"{s['max_bets_per_club']} bets"
                        if s.get("max_bets_per_club") else "off"),
        ("Markets",     " + ".join(md.MARKET_LABELS.get(m, m) for m in s.get("auto_markets", [])) or "none"),
    ]
    rows = "".join(
        f'<div style="display:flex;justify-content:space-between;gap:0.6rem;'
        f'padding:0.28rem 0;border-bottom:1px solid rgba(255,255,255,0.05)">'
        f'<span style="font-size:0.82rem;color:#b8c0d0">{k}</span>'
        f'<span style="font-size:0.82rem;color:#e8eaf0;font-weight:700;'
        f'font-variant-numeric:tabular-nums">{v}</span></div>'
        for k, v in gates)
    # Built from the live settings: the stored label is free text and went
    # stale (Mock Two's still read "full Kelly" at 0.45x).
    mk = " + ".join(md.MARKET_LABELS.get(m, m) for m in s.get("auto_markets", []))
    label = (f"{mk or 'No markets'} · EV at least {float(s.get('auto_bet_threshold', s.get('min_ev', 0.4))):.1%}"
             f" · {float(s.get('kelly_fraction', 1.0)):g}x Kelly"
             + (f" · raw draw floor {float(s['min_raw_draw_prob']):.0%}" if s.get("min_raw_draw_prob") else "")
             + (" · Mondays skipped" if "Mon" in (s.get("main_banned_dows") or s.get("v2_banned_dows") or []) else "")
             + (" · needs a Pinnacle price" if s.get("detect_source") == "PS" else ""))
    pending = sum(b["stake"] for b in port["bets"] if b["status"] == "pending")
    season = port.get("season") or ""
    n_season = sum(1 for b in port["bets"] if b.get("type") != "acca")
    html = f"""
    <div class="metric-card" style="text-align:left;border-color:{accent}55">
      <div style="display:flex;justify-content:space-between;align-items:center;
                  gap:0.5rem;margin-bottom:0.6rem">
        <span style="font-size:0.95rem;font-weight:900;color:{accent};
                     letter-spacing:0.5px">{title}</span>{posture}
      </div>
      <div style="font-size:1.5rem;font-weight:900;color:#e8eaf0;
                  font-variant-numeric:tabular-nums">{md.fmt_money(port['bankroll'] + pending, signed=False)}</div>
      <div style="font-size:0.82rem;color:#c9d0dc;margin-bottom:0.7rem">
        {md.fmt_money(port['bankroll'], signed=False)} cash + {md.fmt_money(pending, signed=False)} pending · {n_season} bets {season} · opened {md.fmt_money(port['initial_bankroll'], signed=False)}</div>
      {rows}
      <div style="font-size:0.8rem;color:#b8c0d0;margin-top:0.7rem;
                  line-height:1.45">{label}</div>
    </div>
    """
    return "".join(seg.strip() for seg in html.splitlines())


def tab_preflight(df, dc_r, dc_draw_r, xgb_m, feat_cols,
                  draw_xgb_m, draw_fc, teams, elo_dict):
    """Season readiness in one screen: countdown, posture, and what is gated.

    Everything here was previously only visible by reading data/activity.log or
    the portfolio JSON. A gate that silently drops two of ten opening fixtures
    is indistinguishable from a gate that found nothing, which is exactly how
    the promoted-team problem stayed invisible.
    """
    info = _offseason_info(df)
    main_port = pf.load_portfolio()
    mt_port   = pf.load_portfolio_two()
    match_counts = team_match_counts(df)

    state = matchday_state(df, dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m,
                           draw_fc, teams, elo_dict)
    tone, health = _home_health()
    items = [(tone, "Automatic runs", {"go": "Running", "hold": "Quiet", "stop": "Check it"}[tone], health)]
    on = bool(main_port["settings"].get("auto_bet_enabled", False))
    items.append(("go" if on else "hold", "Betting", "On" if on else "Off",
                  f"{sum(1 for b in main_port['bets'] if b['status'] == 'pending')} bets open"))
    if not main_port["settings"].get("use_calibrated_probs", True):
        items.append(("go", "Draw correction", "Off on purpose",
                      "Past seasons were more accurate without it. Bets use the model's own chance."))
    else:
        try:
            n_cal, has_cal = len(cached_backtest(len(df), test_weeks=40)[0]), "D" in cached_calibrators(len(df))
            items.append(("go" if has_cal else "hold", "Draw correction", "On" if has_cal else "Off",
                          f"{n_cal} recent matches" + ("" if has_cal else f", needs {pf.MIN_CALIBRATION_SAMPLES}. Bets use the raw chance.")))
        except Exception:
            items.append(("stop", "Draw correction", "Unknown", "Could not be checked"))
    _scene(scenes.lights(items, "Is everything working?"))
    if not _detail("preflight", "Show the rules and every verdict"):
        return

    # ── Portfolio posture ────────────────────────────────────────────────
    _section_header("Trading posture",
                    "What we would do if a qualifying fixture appeared "
                    "right now.")
    st.markdown(_preflight_portfolio_card(main_port, "MAIN", "#7ea2ff"), unsafe_allow_html=True)

    # ── Fixture board ────────────────────────────────────────────────────
    _section_header("Next matchday · would we bet?",
                    "Each verdict comes from a dry run of the real auto-bet "
                    "on a copy of the portfolio, so it always matches what the "
                    "run will do. The reason names the first gate that stops it.")
    fixtures = state["fixtures"][:12]
    seeded_dc = dc_r
    if not fixtures:
        st.info("No upcoming fixtures published yet.")
    else:
        preds = {(q["home"], q["away"]): q for q in state["preds"]}
        v_main = state["verdicts"]["main"]

        def _verdict_cell(v: dict | None) -> str:
            if not v:
                return _preflight_chip("NOT PRICED", "pass")
            tone, label = {
                "bet": ("go", "WOULD BET"), "placed": ("info", "BACKED"),
                "held": ("hold", "HELD"), "blocked": ("pass", "PASS"),
                "window": ("pass", "NOT YET"), "no_odds": ("pass", "NO PRICE"),
            }.get(v["status"], ("pass", v["status"].upper()))
            return (f'<span style="display:flex;flex-direction:column;gap:0.2rem;'
                    f'align-items:flex-start">{_preflight_chip(label, tone)}'
                    f'<span style="font-size:0.8rem;color:#c9d0dc;line-height:1.3">'
                    f'{v["text"]}</span></span>')

        rows_html = []
        for f in fixtures:
            h, a = f["home"], f["away"]
            q = preds.get((h, a))
            dm = v_main.get((h, a), {}).get("draw")
            if dm:
                draw_txt = (f'{dm["raw"]*100:.1f}%<br><span style="font-size:0.8rem;'
                            f'color:#c9d0dc;font-weight:600">cal {dm["cal"]*100:.0f}% · '
                            f'@{dm["odds"]:.2f}</span>')
            elif q:
                draw_txt = f'{q["main"]["draw"]*100:.1f}%'
            else:
                draw_txt = "–"
            rows_html.append(
                f'<div class="pf-board-row">'
                f'<span style="font-size:0.82rem;color:#c9d0dc">'
                f'{f["date"].strftime("%a %-d %b")}</span>'
                f'<span><span style="font-size:0.9rem;color:#eef1f5;font-weight:700">'
                f'{tb(h, 20)} v {tb(a, 20)}</span><br>'
                f'<span style="font-size:0.8rem;color:#c9d0dc">'
                f'Elo {elo_dict.get(h, 0):.0f} v {elo_dict.get(a, 0):.0f}</span></span>'
                f'<span style="font-size:0.95rem;font-weight:900;color:#ffd600;'
                f'font-variant-numeric:tabular-nums;line-height:1.3">{draw_txt}</span>'
                f'{_verdict_cell(v_main.get((h, a)))}</div>')
        st.markdown(
            '<div class="metric-card pf-board" style="text-align:left">'
            '<div class="pf-board-row pf-board-head">'
            '<span>Date</span><span>Fixture</span><span>Raw draw</span>'
            '<span>Our call</span>'
            '</div>' + "".join(rows_html) + '</div>',
            unsafe_allow_html=True)

        seeded = seeded_dc.get("seeded_teams", [])
        if seeded:
            priors = promoted_prior_for(seeded)
            rows = "".join(
                f'<div style="display:grid;'
                f'grid-template-columns:9rem 5.5rem 1fr 1fr 5rem;gap:0.6rem;'
                f'align-items:center;padding:0.35rem 0;'
                f'border-bottom:1px solid rgba(255,214,0,0.15)">'
                f'<span style="font-size:0.88rem;color:#e8eaf0;font-weight:800">'
                f'{team}</span>'
                f'<span style="font-size:0.86rem;color:#ffd600;font-weight:800;'
                f'font-variant-numeric:tabular-nums">'
                f'{priors[team].get("market_relegation_prob", 0):.0%}</span>'
                f'<span style="font-size:0.86rem;color:#e8eaf0;'
                f'font-variant-numeric:tabular-nums">'
                f'{priors[team]["attack"]:+.3f}</span>'
                f'<span style="font-size:0.86rem;color:#e8eaf0;'
                f'font-variant-numeric:tabular-nums">'
                f'{priors[team]["defense"]:+.3f}</span>'
                f'<span style="font-size:0.95rem;color:#00e5ff;font-weight:900;'
                f'font-variant-numeric:tabular-nums">{elo_dict.get(team, 0):.0f}'
                f'</span></div>'
                for team in sorted(seeded,
                                   key=lambda t: elo_dict.get(t, 0), reverse=True))
            # Nothing refreshes the relegation table, and when it ages out it
            # fails silently: next season's promoted clubs are absent from it,
            # all of them revert to the flat prior, and nothing errors.
            stale_note = ""
            if market_odds_are_stale():
                stale_note = (
                    f'<div style="margin-top:0.6rem;padding:0.5rem 0.7rem;'
                    f'border-radius:8px;background:rgba(255,64,129,0.12);'
                    f'border:1px solid rgba(255,64,129,0.45);font-size:0.82rem;'
                    f'color:#ff8fb1;font-weight:700">Relegation odds are '
                    f'{market_odds_age_days()} days old (captured '
                    f'{MARKET_ODDS_CAPTURED}). Refresh MARKET_RELEGATION_ODDS in '
                    f'models.py — until then promoted sides fall back to the flat '
                    f'prior and cannot be told apart.</div>')
            rated = sorted(((t, v) for t, v in elo_dict.items()
                            if t not in seeded and t in teams),
                           key=lambda kv: kv[1])[:2]
            scale = " · ".join(f"{t} {v:.0f}" for t, v in rated)
            st.markdown(
                f'<div style="margin-top:0.9rem;padding:0.9rem 1rem;'
                f'border-radius:12px;background:rgba(255,214,0,0.08);'
                f'border:1px solid rgba(255,214,0,0.28)">'
                f'<div style="font-size:0.86rem;color:#ffd600;font-weight:800;'
                f'margin-bottom:0.5rem">No Premier League history — rated by the '
                f'relegation market</div>'
                f'<div style="display:grid;'
                f'grid-template-columns:9rem 5.5rem 1fr 1fr 5rem;gap:0.6rem;'
                f'font-size:0.8rem;color:#b8c0d0;font-weight:800;'
                f'letter-spacing:1px;text-transform:uppercase;'
                f'padding-bottom:0.3rem">'
                f'<span>Team</span><span>Relegation</span><span>Attack</span>'
                f'<span>Defence</span><span>Elo</span></div>'
                f'{rows}'
                f'<div style="display:grid;'
                f'grid-template-columns:9rem 5.5rem 1fr 1fr 5rem;gap:0.6rem;'
                f'padding-top:0.35rem">'
                f'<span style="font-size:0.82rem;color:#b8c0d0">pooled prior</span>'
                f'<span style="font-size:0.82rem;color:#b8c0d0;'
                f'font-variant-numeric:tabular-nums">60%</span>'
                f'<span style="font-size:0.82rem;color:#b8c0d0;'
                f'font-variant-numeric:tabular-nums">'
                f'{PROMOTED_PRIOR["attack"]:+.3f}</span>'
                f'<span style="font-size:0.82rem;color:#b8c0d0;'
                f'font-variant-numeric:tabular-nums">'
                f'{PROMOTED_PRIOR["defense"]:+.3f}</span>'
                f'<span style="font-size:0.82rem;color:#b8c0d0;'
                f'font-variant-numeric:tabular-nums">1394</span></div>'
                f'<div style="font-size:0.82rem;color:#e8eaf0;line-height:1.5;'
                f'margin-top:0.6rem">The fitted prior is flat: no Championship '
                f'signal beat the pooled mean out of sample, so it cannot tell '
                f'these two apart. The relegation book can — 9 of the last 15 '
                f'promoted sides went straight back down, so 60% is average, and '
                f'each team is moved off the pooled value by half the observed '
                f'spread. Elo is anchored on where promoted teams actually finish '
                f'their first season, not the 1500 default — measured live from the '
                f'weakest clubs currently in the league, so it cannot go stale. '
                f'Lowest rated sides with real history: {scale}.</div>'
                f'{stale_note}</div>',
                unsafe_allow_html=True)

    # ── Runner ───────────────────────────────────────────────────────────
    _section_header("Headless runner",
                    "scripts/run_auto_bet.py places bets when the app is "
                    "closed. Same gates as the app.")
    state = _preflight_runner_state()
    job = (_preflight_chip("SCHEDULED", "go") if state["job_loaded"]
           else _preflight_chip("NOT SCHEDULED", "hold"))
    last = state["last_run"]
    when = _humanize_age(last["ts"]) if last else "never"
    st.markdown(
        f'<div class="metric-card" style="text-align:left">'
        f'<div style="display:flex;justify-content:space-between;align-items:center">'
        f'<span style="font-size:0.88rem;color:#e8eaf0;font-weight:700">'
        f'launchd job</span>{job}</div>'
        f'<div style="font-size:0.82rem;color:#b8c0d0;margin-top:0.4rem">'
        f'Last completed run: {when}</div></div>',
        unsafe_allow_html=True)

    if state["skips"]:
        with st.expander(f"Fixtures the runner passed over ({len(state['skips'])})"):
            for e in state["skips"]:
                st.markdown(
                    f'<div style="font-size:0.82rem;color:#e8eaf0;padding:0.2rem 0">'
                    f'<b>{e.get("match", "?")}</b> — {e.get("reason", "?")}: '
                    f'{e.get("detail", "")}</div>', unsafe_allow_html=True)

def _render_top_bar(active_key: str) -> None:
    """Compact header for non-home views: small logo + tab title + Home button."""
    meta = next(((e, n, b) for k, e, n, b in TAB_REGISTRY if k == active_key), ("⚽", "—", ""))
    _, name, blurb = meta

    _tb = st.container(key="topbar")
    logo_col, title_col, btn_col = _tb.columns([1, 8, 2])
    with logo_col:
        if PL_SYMBOL_URI:
            st.markdown(
                f'<div class="top-bar"><img src="{PL_SYMBOL_URI}" alt="PL" /></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(f'<div class="top-bar"></div>',
                        unsafe_allow_html=True)
    with title_col:
        st.markdown(f"""
        <div class="top-bar">
            <div>
                <div class="top-bar-title">{name}</div>
                <div class="top-bar-sub">{blurb}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    with btn_col:
        st.markdown('<div style="padding-top:0.45rem">', unsafe_allow_html=True)
        if st.button("Home", icon=":material/arrow_back:", key="home_back", use_container_width=True):
            st.session_state["_active_view"] = None
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="divider" style="margin:0.5rem 0 1rem"></div>',
                unsafe_allow_html=True)


def _log_activity_event(event_type: str, **kwargs) -> None:
    """Append a JSON-Lines event to data/activity.log (same format as
    scripts/run_auto_bet.py so the home-screen activity feed reads them
    interchangeably)."""
    if preview.ACTIVE:
        return
    log_path = preview.DATA_DIR / "activity.log"
    log_path.parent.mkdir(exist_ok=True)
    entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "type": event_type, **kwargs}
    try:
        with log_path.open("a") as f:
            f.write(json.dumps(entry, default=str) + "\n")
    except OSError:
        pass  # Activity log is best-effort; never crash the app
    notify.notify_event(entry)   # phone push for bets, settlements, errors; never raises


def _session_auto_bet(df, df_features, dc_r, dc_draw_r, xgb_m, feat_cols,
                      draw_xgb_m, draw_fc, teams, elo_dict) -> None:
    """Run the auto-bet pipeline once per Streamlit session.

    Mirrors `scripts/run_auto_bet.py` but runs in-process so opening the app
    or refreshing the page triggers settlements + auto-places. Uses session
    state to ensure it only fires once per browser session (not on every
    rerun from button clicks).

    Skips silently when the API key is missing or both portfolios have
    auto-bet disabled. Toasts the user when bets are actually placed.
    """
    if preview.ACTIVE:
        return
    # Re-fire only if last run was > 5 minutes ago in this session.
    # Streamlit reruns on every button/widget change; we don't want to
    # refetch live odds on each click.
    last_ts = st.session_state.get("_session_auto_bet_ts")
    now = datetime.now(timezone.utc)
    if last_ts and (now - last_ts).total_seconds() < 300:
        return
    st.session_state["_session_auto_bet_ts"] = now

    # One run at a time across every session and the launchd runner: each run
    # saves both portfolios whole, so a concurrent run would overwrite the
    # other's bets. A skipped session retries after its five-minute throttle.
    with pf.autobet_lock() as got_lock:
        if not got_lock:
            _log_activity_event("info", source="app_load",
                                message="auto-bet already running elsewhere; skipped")
            return
        _session_auto_bet_run(df, df_features, dc_r, dc_draw_r, xgb_m, feat_cols,
                              draw_xgb_m, draw_fc, teams, elo_dict)


def _file_stamp(path) -> str:
    try:
        return str(int(Path(path).stat().st_mtime))
    except Exception:
        return "0"


def matchday_state(df, dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m, draw_fc,
                   teams, elo_dict) -> dict:
    """The next matchday as every page shows it: fixtures, predictions, verdicts.

    Held in session_state against a stamp of everything it depends on (match
    data, fixtures, the odds cache and both portfolio files), so it recomputes
    only when one of them changes. Verdicts come from `matchday.fixture_verdicts`,
    which dry-runs the real placers: the page can never say "would bet" about a
    fixture the auto-bet would refuse.
    """
    fixtures = cached_fixtures()
    fx_key = "|".join(f"{f['home']}~{f['away']}~{f['date']}" for f in fixtures)
    stamp = "|".join([str(len(df)), str(df["Date"].max().date()), fx_key,
                      _file_stamp(pf._LIVE_ODDS_CACHE), _file_stamp(pf.PORTFOLIO_FILE),
                      _file_stamp(pf.MOCK2_PORTFOLIO_FILE), str(date.today())])
    held = st.session_state.get("_matchday_state")
    if held and held.get("stamp") == stamp:
        return held

    nm = md.next_matchday(fixtures)
    state = {"stamp": stamp, "next": nm, "fixtures": fixtures, "preds": [],
             "verdicts": {"main": {}, "mt": {}}, "odds": {}}
    if fixtures:
        main_port = pf.load_portfolio()
        mt_port = pf.load_portfolio_two()
        df_hash = len(df)
        try:
            calibrators = cached_calibrators(df_hash)
            dc_kn_r = cached_dc_kn(f"{df_hash}_{df['Date'].max().date()}")
            bin_vars = cached_bin_variances(df_hash)
        except Exception:
            calibrators, dc_kn_r, bin_vars = None, dc_r, None
        rateable = set(teams) | set(dc_r.get("attacks", {}))
        preds = _predict_fixtures(fixtures, df, dc_r, dc_draw_r, dc_kn_r, xgb_m,
                                  feat_cols, draw_xgb_m, draw_fc, elo_dict, rateable)
        api_key = pf.resolve_odds_api_key(main_port.get("settings", {}).get("odds_api_key", ""))
        odds_map = pf.fetch_live_odds(api_key) if api_key else {}
        main_c, mt_c = md.build_candidates(preds, odds_map, elo_dict)
        counts = team_match_counts(df)
        state["preds"] = preds
        state["odds"] = odds_map
        try:
            md.record_prematch(preds)   # what the model said BEFORE kickoff
        except Exception:
            pass
        state["verdicts"]["main"] = md.fixture_verdicts(
            main_port, fixtures, main_c,
            float(main_port["settings"].get("auto_bet_threshold", 0.40)),
            pf.auto_place_value_bets, calibrators=calibrators,
            match_counts=counts, line="main")
        state["verdicts"]["mt"] = md.fixture_verdicts(
            mt_port, fixtures, mt_c,
            float(mt_port["settings"].get("auto_bet_threshold", 0.40)),
            pf.auto_place_value_bets_v2, calibrators=calibrators,
            match_counts=counts, line="mt", bin_variances=bin_vars)
    st.session_state["_matchday_state"] = state
    return state


def _predict_fixtures(fixtures, df, dc_r, dc_draw_r, dc_kn_r, xgb_m, feat_cols,
                      draw_xgb_m, draw_fc, elo_dict, rateable,
                      log: bool = False) -> list[dict]:
    """Main + Mock Two predictions for each fixture, in matchday.build_candidates shape.

    Shared by the auto-bet run and every page that shows a verdict, so the
    numbers on screen are the numbers the run bets on. `log` records skipped
    and failed fixtures in the activity log (the run only).
    """
    preds: list[dict] = []
    for fix in fixtures:
        h, a = fix["home"], fix["away"]
        if h not in rateable or a not in rateable:
            # Was a bare continue, which made promoted sides invisible: in
            # 2026-27 that silently hid 2 of the 10 opening fixtures.
            if log:
                unknown = [t for t in (h, a) if t not in rateable]
                _log_activity_event("fixture_skipped", reason="unknown_team",
                                    match=f"{h} vs {a}",
                                    detail=f"{', '.join(unknown)} not in the model's team list")
            continue
        try:
            hs  = get_current_stats(df, h, elo_dict=elo_dict)
            as_ = get_current_stats(df, a, elo_dict=elo_dict)
            dc_p, _dc_blend, main_res = full_predict(
                h, a, dc_r, dc_draw_r, xgb_m, feat_cols,
                draw_xgb_m, draw_fc, hs, as_,
            )
            _kn_p, _kn_blend, mt_res = full_predict_v2(
                h, a, dc_kn_r, dc_draw_r, xgb_m, feat_cols,
                draw_xgb_m, draw_fc, hs, as_,
            )
        except Exception as e:
            if log:
                _log_activity_event("error", stage="predict",
                                    match=f"{h} vs {a}", error=str(e))
            continue
        ds = fix["date"].isoformat() if hasattr(fix["date"], "isoformat") else str(fix["date"])
        preds.append({"home": h, "away": a, "date": ds, "fix_date": fix["date"],
                      "time_utc": fix.get("time_utc"),
                      "main": main_res, "mt": mt_res, "dc": dc_p,
                      "p_o25": dc_p.get("over_25", 0.5)})
    return preds


def _session_auto_bet_run(df, df_features, dc_r, dc_draw_r, xgb_m, feat_cols,
                          draw_xgb_m, draw_fc, teams, elo_dict) -> None:
    """The body of `_session_auto_bet`, run while holding `pf.autobet_lock`."""
    if preview.ACTIVE:
        return
    # Load both portfolios fresh — these reads are cheap (small JSONs)
    main_port = pf.load_portfolio()
    mt_port   = pf.load_portfolio_two()

    # Auto-settle both BEFORE we look at auto-betting (so closed bets don't
    # block fresh ones via exposure caps)
    _pend_before = {("main", b["id"]) for b in main_port["bets"] if b["status"] == "pending"} | \
                   {("mt", b["id"]) for b in mt_port["bets"] if b["status"] == "pending"}
    # ESPN scores settle a bet provisionally when football-data is late;
    # football-data confirms or corrects it on a later run.
    _backup = None
    _backup_days = pf.backup_result_days([main_port, mt_port], df)
    if _backup_days:
        try:
            _backup = fetch_espn_results(_backup_days)
        except Exception as e:
            _log_activity_event("error", stage="backup_results", error=str(e))

    def _corrected(line):
        def _log(b):
            _log_activity_event("resettled", portfolio=line,
                                match=f"{b.get('home', '?')} vs {b.get('away', '?')}",
                                market=b.get("market"), result=b["status"],
                                was=b.get("resettled_from"),
                                profit=b.get("profit") or 0)
        return _log

    n_settled_main = pf.auto_settle(main_port, df, _backup, _corrected("main"))
    n_settled_mt   = pf.auto_settle(mt_port, df, _backup, _corrected("mt"))
    # The runner logged settlements; the app-load path settled silently, so a
    # bet settled here never reached the feed (or, now, the phone).
    for _line, _p in (("main", main_port), ("mt", mt_port)):
        for b in _p["bets"]:
            if (_line, b.get("id")) in _pend_before and b["status"] in ("won", "lost"):
                _log_activity_event("settled", portfolio=_line,
                                    match=f"{b.get('home', '?')} vs {b.get('away', '?')}",
                                    market=b.get("market"), result=b["status"],
                                    profit=b.get("profit") or 0,
                                    source=b.get("settle_source", "football-data"))
    pf.backfill_clv_for_settled_bets(main_port, df)
    pf.backfill_clv_for_settled_bets(mt_port, df)

    api_key      = pf.resolve_odds_api_key(main_port.get("settings", {}).get("odds_api_key", ""))
    main_enabled = bool(main_port["settings"].get("auto_bet_enabled", False))
    mt_enabled   = bool(mt_port["settings"].get("auto_bet_enabled", False))

    if not api_key:
        _log_activity_event("warning",
                            message="No Odds API key — auto-bet skipped (app load)")
        # Still save settlements
        pf.save_portfolio(main_port)
        pf.save_portfolio_two(mt_port)
        return
    if not (main_enabled or mt_enabled):
        pf.save_portfolio(main_port)
        pf.save_portfolio_two(mt_port)
        return
    if not xg_ok(df):
        _log_activity_event("warning",
                            message="Real xG coverage too low: auto-bet blocked (app load)")
        pf.save_portfolio(main_port)
        pf.save_portfolio_two(mt_port)
        return

    _log_activity_event("run_started", source="app_load")

    # Fit calibrators + K-N model once per session (cached)
    try:
        df_hash = len(df)
        calibrators = cached_calibrators(df_hash)
        dc_kn_r     = cached_dc_kn(f"{df_hash}_{df['Date'].max().date()}")
        bin_vars    = cached_bin_variances(df_hash)
    except Exception as e:
        _log_activity_event("error", stage="calibrate_load", error=str(e))
        pf.save_portfolio(main_port)
        pf.save_portfolio_two(mt_port)
        return

    # Live odds + fixtures
    try:
        fixtures = fetch_upcoming_fixtures(lookahead_days=14)
    except Exception as e:
        fixtures = []
        _log_activity_event("error", stage="fixtures", error=str(e))
    try:
        live_odds_map = pf.fetch_live_odds(api_key)
    except Exception as e:
        live_odds_map = {}
        _log_activity_event("error", stage="live_odds", error=str(e))

    if not fixtures or not live_odds_map:
        if not fixtures:
            _log_activity_event("warning", message="No upcoming fixtures (app load)")
        if not live_odds_map:
            _log_activity_event("warning", message="No live odds (app load)")
        pf.save_portfolio(main_port)
        pf.save_portfolio_two(mt_port)
        _log_activity_event("run_completed", source="app_load")
        return

    # The runner treats any club the model can rate as playable; the app used
    # `teams` = the most recent season's 20 sides, so it silently dropped
    # Coventry, Hull AND Ipswich — three of the ten openers, including the
    # largest edge on the board. Same rule in both now: rated means playable.
    rateable = set(teams) | set(dc_r.get("attacks", {}))
    preds = _predict_fixtures(fixtures, df, dc_r, dc_draw_r, dc_kn_r, xgb_m,
                              feat_cols, draw_xgb_m, draw_fc, elo_dict,
                              rateable, log=True)
    main_cands, mt_cands = md.build_candidates(preds, live_odds_map, elo_dict)

    placed_total = 0
    # No-history gate: promoted sides with too little top-flight history to be
    # rated. Counted once and shared by both lines.
    match_counts = team_match_counts(df)
    skip_log: list[dict] = []
    if main_enabled:
        thr = float(main_port["settings"].get("auto_bet_threshold", 0.40))
        placed = pf.auto_place_value_bets(main_port, main_cands, thr,
                                          calibrators=calibrators,
                                          match_counts=match_counts,
                                          skip_log=skip_log)
        for b in placed:
            _log_activity_event("auto_bet_placed", portfolio="main",
                                match=f"{b['home']} vs {b['away']}",
                                market=b["market"], selection=b["selection"],
                                stake=b["stake"], odds=b["odds"], ev=b["ev"])
        if placed:
            placed_total += len(placed)
            st.toast(f"🤖 Main: placed {len(placed)} bet"
                     f"{'s' if len(placed) > 1 else ''}")

    if mt_enabled:
        thr = float(mt_port["settings"].get("auto_bet_threshold", 0.40))
        placed = pf.auto_place_value_bets_v2(mt_port, mt_cands, thr,
                                             calibrators=calibrators,
                                             bin_variances=bin_vars,
                                             match_counts=match_counts,
                                             skip_log=skip_log)
        for b in placed:
            _log_activity_event("auto_bet_placed", portfolio="mt",
                                match=f"{b['home']} vs {b['away']}",
                                market=b["market"], selection=b["selection"],
                                stake=b["stake"], odds=b["odds"], ev=b["ev"])
        if placed:
            placed_total += len(placed)
            st.toast(f"🧪 Mock Two: placed {len(placed)} bet"
                     f"{'s' if len(placed) > 1 else ''}")

    # Flush gate skips, deduped: both lines scan the same fixtures, so an
    # unrated side would otherwise be logged once per market per portfolio.
    for key in dict.fromkeys(
            (e["reason"], e["home"], e["away"], e["detail"]) for e in skip_log):
        reason, home, away, detail = key
        _log_activity_event("fixture_skipped", reason=reason,
                            match=f"{home} vs {away}", detail=detail)

    pf.save_portfolio(main_port)
    pf.save_portfolio_two(mt_port)
    _log_activity_event("run_completed", source="app_load",
                        placed=placed_total)


_BOOT_STEPS = ["Match data and xG", "Model training", "Settling bets and pricing the next matchday"]


def _view_switch(key: str, options: list[str]) -> str:
    """Segmented switch between the sub-views of a merged page."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]
    choice = st.segmented_control("View", options, key=key, label_visibility="collapsed")
    return choice or options[0]


def _after_render_auto_bet(*args) -> None:
    """The five-minute auto-bet refresh, run AFTER the page has drawn.

    It used to run before anything rendered, so a slow run meant a blank page.
    If it settles or places anything the page reruns to show it.
    """
    before = (_file_stamp(pf.PORTFOLIO_FILE), _file_stamp(pf.MOCK2_PORTFOLIO_FILE))
    b_main = json.dumps(pf.load_portfolio().get("bets", []), sort_keys=True, default=str)
    b_mt = json.dumps(pf.load_portfolio_two().get("bets", []), sort_keys=True, default=str)
    try:
        _session_auto_bet(*args)
    except Exception as e:
        _log_activity_event("error", stage="after_render_auto_bet", error=str(e))
        return
    if (_file_stamp(pf.PORTFOLIO_FILE), _file_stamp(pf.MOCK2_PORTFOLIO_FILE)) != before:
        changed = (json.dumps(pf.load_portfolio().get("bets", []), sort_keys=True, default=str) != b_main
                   or json.dumps(pf.load_portfolio_two().get("bets", []), sort_keys=True, default=str) != b_mt)
        if changed:
            st.session_state.pop("_matchday_state", None)
            st.rerun()


def _boot_html(done: int) -> str:
    """The first-load card. A cold start takes about two minutes and used to be
    a blank page: this says what is happening and how far along it is."""
    rows = []
    for i, name in enumerate(_BOOT_STEPS):
        mark, cls = ("✓", "boot-done") if i < done else (("●", "boot-now") if i == done else ("○", "boot-todo"))
        rows.append(f'<div class="boot-step {cls}"><span>{mark}</span>{name}</div>')
    logo = f'<img src="{PL_SYMBOL_URI}" alt="" />' if PL_SYMBOL_URI else ""
    return (f'<div class="boot-card">{logo}<div class="boot-title">F Pred</div>'
            f'<div class="boot-tag">Premier League draw model</div>'
            f'<div class="boot-sub">Warming up the models for this week\'s fixtures. The first '
            f'load after a restart takes a minute or two; after that pages open in seconds.</div>{"".join(rows)}</div>')


def main():
    if preview.ACTIVE:
        st.markdown(preview.CHIP_HTML, unsafe_allow_html=True)
    first_load = not st.session_state.get("_booted")
    boot = st.empty()
    if first_load:
        boot.markdown(_boot_html(0), unsafe_allow_html=True)
    try:
        df, df_features = cached_data()
    except Exception as e:
        boot.empty()
        st.error(f"Failed to load data: {e}")
        st.stop()
    if first_load:
        boot.markdown(_boot_html(1), unsafe_allow_html=True)

    # Surface degraded xG state — Understat down means the model is silently
    # running on the shots-conversion proxy instead of real xG.
    try:
        from data import XG_COVERAGE
        if XG_COVERAGE:
            _cur_season = max(XG_COVERAGE)
            _cov = XG_COVERAGE[_cur_season]
            st.session_state.pop("_xg_note", None)
            if _cov["total"] > 50 and _cov["matched"] / max(_cov["total"], 1) < 0.7:
                st.warning(
                    f"⚠️ Real xG coverage for {_cur_season} is only "
                    f"{_cov['matched']}/{_cov['total']} matches — Understat may be "
                    f"unreachable. Predictions are falling back to the "
                    f"shots-conversion proxy, which is weaker for draw detection."
                )
            elif _cov.get("footballdata") or _cov.get("fotmob"):
                # Nothing is wrong here, so it sits in Home's small print.
                st.session_state["_xg_note"] = (
                    f"xG source for {_cur_season}: {_cov.get('footballdata', 0)} from "
                    f"football-data and {_cov.get('fotmob', 0)} from saved FotMob files, "
                    f"out of {_cov['total']} matches (Understat unavailable)."
                )
    except Exception:
        pass

    if True:  # was st.spinner; the boot card now shows progress
        cache_key = f"{len(df)}_{df['Date'].max().date()}"
        poisson_r, dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m, draw_fc, elo_dict = cached_models(cache_key)

        # Promoted sides carry no rating, and an unrated team reads as league
        # average rather than as unknown. Seed them before anything predicts.
        try:
            _fx = cached_fixtures()
            _fx_key = "|".join(f"{f['home']}~{f['away']}" for f in _fx)
            dc_r, dc_draw_r = cached_promoted_seeding(
                cache_key, _fx_key, dc_r, dc_draw_r)
            # Elo too. Seeding on top of the finished dict only lasts until
            # the team plays: the series is recomputed from scratch each time
            # and would restart them at 1500, so a promoted side could LOSE its
            # opener and come out rated higher. Feed the market rating in as the
            # ENTRY rating instead, so it survives contact with results.
            _names = [t for f in _fx for t in (f["home"], f["away"])]
            elo_dict = get_current_elo(
                df, entry_offsets=promoted_elo_offsets(_names))
            # Before a promoted side has played it is absent from the series
            # entirely, so fill it in for display and for candidate metadata.
            elo_dict = seed_promoted_elo(
                elo_dict, _names, active=get_current_teams(df))
        except Exception:
            pass

    teams = get_current_teams(df)

    if first_load:
        boot.markdown(_boot_html(2), unsafe_allow_html=True)
        # Settle before the first paint so opening balances are current.
        _session_auto_bet(df, df_features, dc_r, dc_draw_r, xgb_m, feat_cols,
                          draw_xgb_m, draw_fc, teams, elo_dict)
        matchday_state(df, dc_r, dc_draw_r, xgb_m, feat_cols, draw_xgb_m,
                       draw_fc, teams, elo_dict)
        boot.empty()
        st.session_state["_booted"] = True

    active_view = st.session_state.get("_active_view")
    # Old view keys from before the eight-tile grouping still route.
    _alias = {"portfolio2": ("portfolio", "_pf_line", "Testing"),
              "elo": ("teams", "_teams_view", "Ratings"),
              "teamdeep": ("teams", "_teams_view", "Team dossier"),
              "backtest": ("modelcheck", "_mc_view", "Calibration"),
              "review": ("modelcheck", "_mc_view", "Season review")}
    if active_view in _alias:
        target, k, v = _alias[active_view]
        st.session_state[k] = v
        st.session_state["_active_view"] = active_view = target

    _open_at_top(data={"view": active_view or "home"}, key="open_at_top")

    # ── Home screen ──────────────────────────────────────────────────────
    if active_view is None:
        _render_home_screen(df, dc_r, dc_draw_r, xgb_m, feat_cols,
                            draw_xgb_m, draw_fc, teams, elo_dict)
        _after_render_auto_bet(df, df_features, dc_r, dc_draw_r, xgb_m, feat_cols,
                               draw_xgb_m, draw_fc, teams, elo_dict)
        return

    # ── In-tab view: compact top bar + routed content ────────────────────
    _render_top_bar(active_view)

    if active_view == "predict":
        # Preseason, the promoted sides have no played PL match, so the
        # played-data team list omits them · yet they are already RATED (the
        # fixtures block above seeded Dixon-Coles and Elo from the relegation
        # market). Offer them in Predict-a-Match. The union is UI-only and
        # gated on holding a rating, so a stray fixture name cannot enter;
        # the auto-bet call above keeps the played-data list untouched.
        try:
            _fx_names = {t for f in cached_fixtures()
                         for t in (f["home"], f["away"])}
            ui_teams = sorted(set(teams) | (_fx_names & set(elo_dict)))
        except Exception:
            ui_teams = teams
        tab_predict(df, df_features, poisson_r, dc_r, dc_draw_r,
                    xgb_m, feat_cols, draw_xgb_m, draw_fc, ui_teams, elo_dict)
    elif active_view == "weekend":
        tab_weekend(df, dc_r, dc_draw_r, xgb_m, feat_cols,
                    draw_xgb_m, draw_fc, teams, elo_dict)
    elif active_view == "results":
        tab_results(df, dc_r, dc_draw_r, xgb_m, feat_cols,
                    draw_xgb_m, draw_fc, teams, elo_dict)
    elif active_view == "season":
        tab_season(df, dc_r)
    elif active_view == "teams":
        if _view_switch("_teams_view", ["Ratings", "Team dossier"]) == "Ratings":
            tab_elo(df, teams)
        else:
            tab_team_deepdive(df, df_features, dc_r, dc_draw_r, xgb_m, feat_cols,
                              draw_xgb_m, draw_fc, teams, elo_dict)
    elif active_view == "modelcheck":
        if _view_switch("_mc_view", ["Calibration", "Season review"]) == "Calibration":
            tab_model_check_calibration(df)
        else:
            tab_season_review(df)
    elif active_view == "modelguide" and _model_guide is not None:
        _model_guide.render(dict(
            df=df, dc_r=dc_r, dc_draw_r=dc_draw_r, xgb_m=xgb_m, feat_cols=feat_cols,
            draw_xgb_m=draw_xgb_m, draw_fc=draw_fc, teams=teams, elo_dict=elo_dict,
            badge=badge, get_current_stats=get_current_stats,
            calibrators=lambda: cached_calibrators(len(df))))
    elif active_view == "portfolio":
        pf_view = _view_switch("_pf_line", ["Tickets", "Stickers", "Numbers", "Testing"])
        if pf_view in ("Tickets", "Stickers"):
            # Settled the same way the numbers views do it: only under the lock.
            mine = [("Main", pf.settle_and_save(df, "main")[0])]
            if pf_view == "Tickets":
                tickets.render(mine, _BADGE_URL, tickets.scores_from_results(df))
            else:
                stickers.render(mine, _BADGE_URL, floodlights.load_faces(),
                                tickets.scores_from_results(df))
        elif pf_view == "Numbers":
            tab_portfolio(df, df_features, dc_r, dc_draw_r, xgb_m, feat_cols,
                          draw_xgb_m, draw_fc, teams, elo_dict)
        else:
            tab_portfolio_two(df, df_features, dc_r, dc_draw_r, xgb_m, feat_cols,
                              draw_xgb_m, draw_fc, teams, elo_dict)
    elif active_view == "preflight":
        tab_preflight(df, dc_r, dc_draw_r, xgb_m, feat_cols,
                      draw_xgb_m, draw_fc, teams, elo_dict)
    else:
        st.session_state["_active_view"] = None
        st.rerun()

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        '<p style="text-align:center;font-size:0.8rem;color:#9aa6ba;letter-spacing:2px">'
        'DATA: FOOTBALL-DATA.CO.UK · UNDERSTAT · ESPN · THE ODDS API · BETFAIR EXCHANGE CLOSE · '
        'MODEL: DIXON-COLES + XGBOOST + DRAW SPECIALIST, CALIBRATED · PAPER TRADING ONLY</p>',
        unsafe_allow_html=True,
    )
    _after_render_auto_bet(df, df_features, dc_r, dc_draw_r, xgb_m, feat_cols,
                           draw_xgb_m, draw_fc, teams, elo_dict)


if __name__ == "__main__":
    main()
