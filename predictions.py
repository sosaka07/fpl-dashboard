"""Main Streamlit dashboard for player predictions.

This page is presentation/filtering only. It reads generated prediction files and
must not independently recalculate the football model. Shared presentation helpers
live in utils/ui.py; page-specific prediction logic should stay upstream."""

import os
import json
from datetime import datetime, timezone
import pandas as pd
import re
import html
import streamlit as st
from utils.ui import load_css, render_mobile_bottom_dock, render_page_logo
from utils.theme import visual_theme_page_stylesheet

# --- 1. MUST BE FIRST STREAMLIT COMMAND ---
st.set_page_config(
    page_title="FPL xP Predictive Dashboard",
    page_icon="⚽",
    layout="wide"
)

render_page_logo()

# --- 2. Helper Functions ---
def format_fdr_badge(opponent: str, fdr: float, *, decimals: int = 2) -> str:
    """Generates a color-coded FDR badge span."""
    color_band = max(1, min(5, int(fdr + .5)))
    return f'<span class="fdr-badge fdr-{color_band}">{html.escape(opponent)} ({fdr:.{decimals}f})</span>'

def safe_num(value, default=0.0):
    """Safely coerces values to float without throwing exceptions."""
    try:
        if value is None or pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default

def format_player_name_with_availability(row):
    """
    Adds a compact injury/availability badge directly beside the player name.

    Colour logic:
      - confirmed OUT / 0% -> red
      - doubtful / 25-75% -> yellow
      - fully available -> normal player name

    The tooltip contains official FPL news when available.
    """
    name = str(row.get('web_name', 'Player'))
    label = str(row.get('availability_label', 'AVAILABLE') or 'AVAILABLE').strip().upper()
    chance = safe_num(row.get('availability_chance', 100.0), 100.0)
    news = str(row.get('news', '') or '').strip()

    tooltip = (
        news.replace('&', '&amp;')
            .replace('"', '&quot;')
            .replace('<', '&lt;')
            .replace('>', '&gt;')
    )

    if label == 'OUT' or chance <= 0:
        badge = '<span class="availability-badge availability-out">OUT · 0%</span>'
    elif chance < 100 or label in {'DOUBT', '25%', '50%', '75%'}:
        chance_text = f"{int(round(chance))}%"
        badge = f'<span class="availability-badge availability-doubt">{chance_text}</span>'
    else:
        return name

    title_attr = f' title="{tooltip}"' if tooltip else ''
    return (
        f'<span class="player-name-wrap"{title_attr}>'
        f'<span>{name}</span>{badge}</span>'
    )



def availability_group(row):
    """
    UI-only availability grouping.

    Uses the already-computed prediction availability fields so the app and
    xP model always agree about whether a player is flagged.
    """
    label = str(
        row.get("availability_label", "AVAILABLE") or "AVAILABLE"
    ).strip().upper()
    chance = safe_num(
        row.get("availability_chance", 100.0),
        100.0,
    )

    if label == "OUT" or chance <= 0:
        return "OUT"

    if chance < 100 or label not in {"AVAILABLE", "A"}:
        return "FLAGGED"

    return "AVAILABLE"


def get_player_key(df):
    """
    Returns a Series containing the safest available unique player identifier.

    Priority:
    1. FPL player ID
    2. element
    3. player_id
    4. web_name + team fallback

    Player names are NOT assumed to be unique.
    Always returns a pandas Series.
    """
    id_candidates = ['id', 'element', 'player_id']

    for col in id_candidates:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors='coerce')
            if values.notna().any():
                key = values.astype("Int64").astype(str)

                missing = values.isna()
                if missing.any() and 'web_name' in df.columns:
                    name = df['web_name'].astype(str).str.strip().str.lower()

                    if 'team_name' in df.columns:
                        team = df['team_name'].astype(str).str.strip().str.lower()
                        fallback = name + '|' + team
                    elif 'team' in df.columns:
                        team = df['team'].astype(str).str.strip().str.lower()
                        fallback = name + '|' + team
                    else:
                        fallback = name

                    key = key.where(~missing, fallback)

                return key

    if 'web_name' in df.columns:
        name = df['web_name'].astype(str).str.strip().str.lower()

        if 'team_name' in df.columns:
            team = df['team_name'].astype(str).str.strip().str.lower()
            return name + '|' + team

        if 'team' in df.columns:
            team = df['team'].astype(str).str.strip().str.lower()
            return name + '|' + team

        return name

    return pd.Series(range(len(df)), index=df.index).astype(str)


def prob_to_odds(prob_pct: float) -> str:
    """Converts a probability into no-margin / fair decimal odds."""
    p = safe_num(prob_pct) / 100.0
    if p <= 0:
        return "N/A"
    return f"{1.0 / p:.2f}"

# --- 3. Dynamic External CSS Loader ---
load_css(
    "style.css",
    missing_warning="⚠️ External stylesheet '{file_name}' not found. Defaulting to standard styles.",
)

render_mobile_bottom_dock("predictions")

# Optional aesthetic-only refinement for this page under the active visual theme.
_predictions_page_theme_file = visual_theme_page_stylesheet("predictions")
try:
    with open(_predictions_page_theme_file, "r", encoding="utf-8") as f:
        _predictions_page_theme_css = f.read()
except FileNotFoundError:
    _predictions_page_theme_css = ""

if _predictions_page_theme_css.strip():
    st.markdown(
        f'<style data-fpl-page-theme="predictions">{_predictions_page_theme_css}</style>',
        unsafe_allow_html=True,
    )

# The player table lives inside its own iframe. Keep its scrolling/sticky
# mechanics independent from the visual theme, but mirror the active theme's
# appearance with visual-only overrides.
_predictions_theme_key = str(_predictions_page_theme_file or "").replace("\\", "/").lower()
if "neumorph" in _predictions_theme_key:
    _predictions_iframe_visual_css = """
/* Neumorphism — visual properties only. Do not set position/overflow/layout. */
table.neo-table {
    border: 0 !important;
    border-radius: 12px !important;
    box-shadow:
        0 4px 10px color-mix(in srgb, var(--fpl-text) 9%, transparent) !important;
    background: var(--fpl-card) !important;
}

table.neo-table thead th {
    background:
        color-mix(in srgb, var(--fpl-card) 91%, var(--fpl-accent) 9%) !important;
    color: var(--fpl-text) !important;
    -webkit-text-fill-color: var(--fpl-text) !important;
    border-top-width: 0 !important;
    border-left-width: 0 !important;
    border-right-width: 1px !important;
    border-bottom-width: 1px !important;
    border-style: solid !important;
    border-color:
        color-mix(in srgb, var(--fpl-border) 18%, transparent) !important;
}

table.neo-table tbody td,
table.neo-table tbody tr:nth-child(odd) td,
table.neo-table tbody tr:nth-child(even) td {
    background: var(--fpl-card) !important;
    color: var(--fpl-text) !important;
    -webkit-text-fill-color: var(--fpl-text) !important;
    border-top-width: 0 !important;
    border-left-width: 0 !important;
    border-right-width: 1px !important;
    border-bottom-width: 1px !important;
    border-style: solid !important;
    border-color:
        color-mix(in srgb, var(--fpl-border) 12%, transparent) !important;
}

table.neo-table thead th:first-child {
    background:
        color-mix(in srgb, var(--fpl-card) 91%, var(--fpl-accent) 9%) !important;
}

table.neo-table tbody td:first-child,
table.neo-table tbody tr:nth-child(odd) td:first-child,
table.neo-table tbody tr:nth-child(even) td:first-child {
    background: var(--fpl-card) !important;
    border-right-color:
        color-mix(in srgb, var(--fpl-border) 18%, transparent) !important;
}

table.neo-table th:last-child,
table.neo-table td:last-child {
    border-right-width: 0 !important;
}

table.neo-table tbody tr:last-child td {
    border-bottom-width: 0 !important;
}

table.neo-table tbody tr:hover td,
table.neo-table tbody tr:hover td:first-child {
    background:
        color-mix(in srgb, var(--fpl-card) 95%, var(--fpl-accent) 5%) !important;
}

.fdr-badge {
    border-width: 1px !important;
    border-style: solid !important;
    border-color:
        color-mix(in srgb, #111111 38%, transparent) !important;
    border-radius: 6px !important;
    box-shadow: none !important;
}

/* Neumorphism only: soften both TEAM and OPPONENT badges.
   No table layout, sticky behavior, or badge colors are changed. */
table.predictions-default-table td:nth-child(4) .fdr-badge,
table.predictions-default-table td:nth-child(5) .fdr-badge,
table.predictions-advanced-table td:nth-child(4) .fdr-badge,
table.predictions-advanced-table td:nth-child(5) .fdr-badge {
    border: 0 !important;
    border-radius: 999px !important;
    box-shadow: none !important;
}

.availability-badge {
    border-width: 1px !important;
    box-shadow: none !important;
}
"""
else:
    _predictions_iframe_visual_css = ""

# [KEYWORD: SHARED_IFRAME_TABLE_STYLES] Keep iframe search/sort mechanics intact.
from utils.components import component_styles
_predictions_iframe_visual_css += "\n" + component_styles()

st.title("✨ FPL Prediction Dashboard")
st.markdown("Advanced analysis combining Feature Engineering, Player xP Scoring, Match Outcome Probability, and Historical H2H Blending.")

# --- Data Loading Functions ---

@st.cache_data(show_spinner=False)
def _load_player_features_versioned(_mtime_ns):
    """Loads Phase 1 dataset: fpl_features.json."""
    try:
        df = pd.read_json("fpl_features.json")
        if 'now_cost_m' not in df.columns and 'now_cost' in df.columns:
            df['now_cost_m'] = df['now_cost'] / 10.0

        player_key = get_player_key(df)
        df['_player_key'] = player_key.astype(str)

        df = df.drop_duplicates(
            subset=['_player_key'],
            keep='first'
    )
        return df
    except Exception as e:
        st.error(f"⚙️ Error loading player features (fpl_features.json): {e}")
        return pd.DataFrame()

@st.cache_data(show_spinner=False)
def _load_fixture_predictions_versioned(_mtime_ns):
    """Loads Phase 3 dataset: fpl_fixture_predictions.json filtered for next single GW."""
    try:
        df = pd.read_json("fpl_fixture_predictions.json")
        
        gw_col = 'event' if 'event' in df.columns else ('gameweek' if 'gameweek' in df.columns else None)
        if gw_col and not df.empty:
            upcoming_gw = df[gw_col].min()
            df = df[df[gw_col] == upcoming_gw]
            
        return df
    except Exception as e:
        st.error(f"⚙️ Error loading fixture predictions (fpl_fixture_predictions.json): {e}")
        return pd.DataFrame()

@st.cache_data(show_spinner=False)
def _load_player_scores_versioned(_mtime_ns):
    """Loads Phase 2 dataset: fpl_predictions_latest.json."""
    try:
        df = pd.read_json("fpl_predictions_latest.json")
        if 'now_cost_m' not in df.columns and 'now_cost' in df.columns:
            df['now_cost_m'] = df['now_cost'] / 10.0

        player_key = get_player_key(df)
        df['_player_key'] = player_key.astype(str)

        df = df.drop_duplicates(
            subset=['_player_key'],
            keep='first'
        )
        return df
    except Exception as e:
        st.warning(f"⚠️ Player scores missing (fpl_predictions_latest.json): {e}")
        return pd.DataFrame()

@st.cache_data(show_spinner=False)
def _load_historical_matches_versioned(_mtime_ns):
    """Loads historical H2H match data if available."""
    try:
        return pd.read_json("fpl_historical_matches.json")
    except Exception:
        return pd.DataFrame()

def _file_version(path):
    try:
        return int(os.stat(path).st_mtime_ns)
    except OSError:
        return 0

# Dashboard freshness timestamps. Display date only so the public dashboard
# does not imply a server/Oman timezone for visitors in other regions.


def _parse_refresh_datetime(value):
    """Parse an ISO/API timestamp into an aware datetime, or return None."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (TypeError, ValueError):
        return None


def _format_refresh_date(dt):
    """Return a timezone-neutral user-facing refresh date.

    Streamlit executes on the server and this project intentionally avoids
    browser-JavaScript/components for compatibility. Showing only the date
    therefore avoids presenting a server timezone as if it were the visitor's.
    """
    if dt is None:
        return "date unavailable"
    return dt.astimezone(timezone.utc).strftime("%d %b %Y")


def _file_refresh_datetime(path):
    """Use a generated data file's timestamp as a safe freshness fallback."""
    try:
        return datetime.fromtimestamp(os.stat(path).st_mtime, tz=timezone.utc)
    except OSError:
        return None


def _market_odds_refresh_datetime(path="market_odds.json"):
    """
    Read the newest bookmaker/API timestamp embedded in market_odds.json.

    This is preferred over filesystem mtime because it survives Git/deployment
    copies and continues to show the age of cached odds when --skip-odds is used.
    """
    candidates = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        records = payload if isinstance(payload, list) else []
        for record in records:
            if not isinstance(record, dict):
                continue
            dt = _parse_refresh_datetime(record.get("last_update"))
            if dt is not None:
                candidates.append(dt)

            breakdown = record.get("bookmaker_breakdown", [])
            if isinstance(breakdown, list):
                for book in breakdown:
                    if not isinstance(book, dict):
                        continue
                    dt = _parse_refresh_datetime(book.get("last_update"))
                    if dt is not None:
                        candidates.append(dt)
    except (OSError, json.JSONDecodeError, TypeError):
        pass

    if candidates:
        return max(candidates)

    return _file_refresh_datetime(path)


def load_player_features():
    return _load_player_features_versioned(_file_version("fpl_features.json"))

def load_fixture_predictions():
    return _load_fixture_predictions_versioned(_file_version("fpl_fixture_predictions.json"))

def load_player_scores():
    return _load_player_scores_versioned(_file_version("fpl_predictions_latest.json"))

def load_historical_matches():
    return _load_historical_matches_versioned(_file_version("fpl_historical_matches.json"))

# Load Datasets
player_df = load_player_features()
fixture_df = load_fixture_predictions()
score_df = load_player_scores()
historical_df = load_historical_matches()

# Data-freshness indicators shown to dashboard users.
# FPL data is refreshed by fetch_fpl_data.py; market timestamps come directly
# from the bookmaker/API payload and therefore remain stale when cached odds are reused.
fpl_data_refresh_text = _format_refresh_date(
    _file_refresh_datetime("fpl_features.json")
)
market_odds_refresh_text = _format_refresh_date(
    _market_odds_refresh_datetime("market_odds.json")
)

# --- Safe & Clean Data Merge ---
if not player_df.empty and not score_df.empty:

    # Ensure both datasets have a stable player key.
    if '_player_key' not in player_df.columns:
        player_df['_player_key'] = get_player_key(player_df).astype(str)

    if '_player_key' not in score_df.columns:
        score_df['_player_key'] = get_player_key(score_df).astype(str)

    # Remove duplicate player records using the stable key.
    player_df = player_df.drop_duplicates(
        subset=['_player_key'],
        keep='first'
    )

    score_df = score_df.drop_duplicates(
        subset=['_player_key'],
        keep='first'
    )

    # Columns already present in both files must have an explicit source of
    # truth.  fpl_predictions_latest.json is authoritative for generated model
    # outputs; otherwise a stale prediction column in fpl_features.json can be
    # combined with a newer component map and create impossible xP arithmetic.
    prediction_authoritative_cols = {
        'predicted_xP', 'predicted_points', 'predicted_xp_by_gw',
        'optimizer_xP', 'optimizer_xp_by_gw',
        'predicted_xg', 'predicted_xa', 'predicted_xDC',
        'predicted_dc_xP', 'predicted_saves_per_90',
        'expected_minutes',
        'fixture_cs_prob', 'fixture_cs_prob_by_gw',
        'projected_opponent_xg_by_gw',
        'xp_components_by_gw',
        'availability_multiplier', 'availability_label',
        'availability_chance',
    }

    overlap_cols = [
        c for c in score_df.columns
        if c in player_df.columns
        and c not in ['_player_key']
    ]

    authoritative_overlap = [
        c for c in overlap_cols
        if c in prediction_authoritative_cols
    ]
    feature_overlap = [
        c for c in overlap_cols
        if c not in prediction_authoritative_cols
    ]

    if authoritative_overlap:
        player_df = player_df.drop(columns=authoritative_overlap)

    if feature_overlap:
        score_df = score_df.drop(columns=feature_overlap)

    player_df = player_df.merge(
        score_df,
        on='_player_key',
        how='left',
        suffixes=('', '_score')
    )

    player_df = player_df.drop_duplicates(
        subset=['_player_key'],
        keep='first'
    )
        

# --- Clean Average Minutes Calculation ---
if not player_df.empty and 'minutes' in player_df.columns:
    def calc_avg_mins(row):
        mins = safe_num(row.get('minutes', 0.0))
        starts = safe_num(row.get('starts', 0.0))
        
        if mins <= 0:
            return 0.0
            
        total_matches = 0
        for col in ['matches_played', 'games_played', 'appearances', 'match_count']:
            if col in row and pd.notna(row[col]) and row[col] > 0:
                total_matches = safe_num(row[col])
                break
        
        if total_matches > 0:
            return round(mins / total_matches, 1)

        if starts > 0:
            raw_avg = mins / starts
            
            if raw_avg >= 88.0:
                season_games = 38.0
                if starts >= season_games or mins >= (season_games * 90.0):
                    return 90.0
                else:
                    return round(mins / season_games, 1)

            if raw_avg > 90.0:
                start_mins = starts * 75.0
                extra_mins = max(0.0, mins - start_mins)
                estimated_subs = round(extra_mins / 20.0)
                total_estimated_apps = starts + estimated_subs
                return round(mins / max(1.0, total_estimated_apps), 1)
            
            return round(raw_avg, 1)
            
        estimated_apps = max(1.0, round(mins / 20.0))
        return round(mins / estimated_apps, 1)

    player_df['avg_mins'] = player_df.apply(calc_avg_mins, axis=1)

if not player_df.empty:
    if 'points_per_match' not in player_df.columns:
        if 'points_per_game' in player_df.columns:
            player_df['points_per_match'] = player_df['points_per_game']
        else:
            player_df['points_per_match'] = 0.0

desired_cols = [
    'web_name', 'position', 'now_cost_m', 'team_venue', 'opponent_team',

    # NEXT-FIXTURE MODEL OUTPUTS FIRST
    'predicted_xP', 'expected_minutes',
    'predicted_xg', 'predicted_xa', 'predicted_xDC',

    # ACTUAL CURRENT-SEASON TOTAL RETURNS
    'goals_scored', 'assists', 'defcon',

    # OBSERVED CURRENT-SEASON (26/27) RATES / ROLE
    'expected_goals_per_90', 'expected_assists_per_90', 'current_dc_per_90',
    'minutes', 'starts',

    # GOALKEEPER-SPECIFIC CURRENT-SEASON OUTPUT.
    # These are only DISPLAYED when the Position filter is GKP.
    'saves', 'clean_sheets',

    # CURRENT / SEASON FPL OUTPUT
    'event_points', 'total_points', 'form', 'points_per_match',

    # Supporting current/live context
    'clearances_blocks_interceptions', 'tackles',
    'selected_by_percent', 'expected_goal_involvements', 'ict_index',
    'availability_label', 'availability_chance', 'news', 'status'
]

if not player_df.empty:
    for col in desired_cols:
        if col not in player_df.columns:
            if col in ['web_name', 'position', 'team_venue', 'opponent_team', 'availability_label', 'news', 'status']:
                player_df[col] = "N/A"
            else:
                player_df[col] = 0.0
        else:
            if col not in ['web_name', 'position', 'team_venue', 'opponent_team', 'availability_label', 'news', 'status']:
                player_df[col] = pd.to_numeric(player_df[col], errors='coerce').fillna(0.0)

# --- Home/Away & Opponent Mapping ---
if not player_df.empty and not fixture_df.empty:
    home_map = dict(zip(fixture_df['home_team'], fixture_df['away_team'].apply(lambda x: f"{x} (H)")))
    away_map = dict(zip(fixture_df['away_team'], fixture_df['home_team'].apply(lambda x: f"{x} (A)")))
    
    def parse_team_venue(team_name):
        if pd.isna(team_name):
            return "N/A"
        team_str = str(team_name)
        for h_team in home_map.keys():
            h_str = str(h_team)
            if team_str in h_str or h_str in team_str:
                return f"{team_str} (H)"
        for a_team in away_map.keys():
            a_str = str(a_team)
            if team_str in a_str or a_str in team_str:
                return f"{team_str} (A)"
        return team_str

    def parse_opponent(team_name):
        if pd.isna(team_name):
            return "N/A"
        team_str = str(team_name)
        for h_team, opp in home_map.items():
            h_str = str(h_team)
            if team_str in h_str or h_str in team_str:
                return opp
        for a_team, opp in away_map.items():
            a_str = str(a_team)
            if team_str in a_str or a_str in team_str:
                return opp
        return "N/A"

    if 'team_name' in player_df.columns:
        player_df['team_venue'] = player_df['team_name'].apply(parse_team_venue)
        player_df['opponent_team'] = player_df['team_name'].apply(parse_opponent)
else:
    if not player_df.empty:
        player_df['team_venue'] = player_df.get('team_name', 'N/A')
        player_df['opponent_team'] = "N/A"

st.divider()

if player_df.empty and fixture_df.empty and score_df.empty:
    st.error("🚫 Pipeline Error: All data files are missing or invalid.")
    st.stop()

# --- Prediction sub-view navigation ---
# Keep the bottom dock unchanged. These are internal Predictions views only.
st.sidebar.header("📊 Prediction Views")
prediction_view = st.sidebar.radio(
    "Prediction view",
    ["Player Predictions", "Fixture Predictions", "Floor / Ceiling", "Captaincy Rankings"],
    key="predictions_subview",
    label_visibility="collapsed",
)

from prediction_views.player_rankings import render_player_rankings
from prediction_views.fixture_predictions import render_fixture_predictions
from prediction_views.floor_ceiling import render_floor_ceiling

# One replaceable host for the view-specific sidebar controls and one for the
# view body. On a radio change Streamlit clears these hosts first, so the old
# page cannot remain visible underneath the newly selected page while rerunning.
sidebar_view_host = st.sidebar.empty()
main_view_host = st.empty()

# Explicitly clear the previous view before drawing the selected one. This gives
# a clean blank transition rather than Streamlit's default stale/disabled DOM.
sidebar_view_host.empty()
main_view_host.empty()

with main_view_host.container():
    if prediction_view == "Fixture Predictions":
        render_fixture_predictions(
            fixture_df=fixture_df,
            historical_df=historical_df,
            market_odds_refresh_text=market_odds_refresh_text,
            safe_num=safe_num,
        )
    elif prediction_view == "Captaincy Rankings":
        from utils.captaincy_views import show_captaincy
        from utils.captaincy_decisions import weekly_xp
        _captain_candidates = player_df.to_dict('records')
        _weeks = sorted({int(str(k)[2:]) for p in _captain_candidates
                         for k in (p.get('predicted_xp_by_gw') or {}).keys()
                         if str(k).startswith('GW') and str(k)[2:].isdigit()})
        _week = st.selectbox('Gameweek',_weeks,key='global_captaincy_gw') if _weeks else 8
        show_captaincy(_captain_candidates,_week,limit=10,key='global_captain')
    elif prediction_view == "Floor / Ceiling":
        render_floor_ceiling(
            player_df=player_df,
            fixture_df=fixture_df,
            desired_cols=desired_cols,
            fpl_data_refresh_text=fpl_data_refresh_text,
            predictions_iframe_visual_css=_predictions_iframe_visual_css,
            safe_num=safe_num,
            availability_group=availability_group,
            format_fdr_badge=format_fdr_badge,
            format_player_name_with_availability=format_player_name_with_availability,
            sidebar_host=sidebar_view_host,
        )
    else:
        render_player_rankings(
            player_df=player_df,
            fixture_df=fixture_df,
            desired_cols=desired_cols,
            fpl_data_refresh_text=fpl_data_refresh_text,
            predictions_iframe_visual_css=_predictions_iframe_visual_css,
            safe_num=safe_num,
            availability_group=availability_group,
            format_fdr_badge=format_fdr_badge,
            format_player_name_with_availability=format_player_name_with_availability,
            sidebar_host=sidebar_view_host,
        )
