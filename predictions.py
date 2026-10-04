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

# --- 2. Navigation Link & Helper Functions ---
nav_team, nav_transfers, nav_history = st.columns(3)

with nav_team:
    try:
        st.page_link(
            "pages/1_Team.py",
            label="View Optimal Gameweek Team",
            icon="⚽",
        )
    except Exception:
        pass

with nav_transfers:
    try:
        st.page_link(
            "pages/2_Transfers.py",
            label="Open Transfer Planner",
            icon="🔁",
        )
    except Exception:
        pass

with nav_history:
    try:
        st.page_link(
            "pages/3_History.py",
            label="Model History",
            icon="📚",
        )
    except Exception:
        pass

def format_fdr_badge(opponent: str, fdr: int) -> str:
    """Generates a color-coded FDR badge span."""
    return f'<span class="fdr-badge fdr-{fdr}">{opponent} ({fdr})</span>'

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

# --- Sidebar Filters ---
st.sidebar.header("🔍 Filter Players")

if not player_df.empty and 'position' in player_df.columns:
    available_positions = list(dict.fromkeys(
        str(p) for p in player_df['position'] if pd.notna(p)
    ))
    preferred_position_order = ["GKP", "DEF", "MID", "FWD"]
    ordered_positions = [
        pos for pos in preferred_position_order
        if pos in available_positions
    ]
    ordered_positions += [
        pos for pos in available_positions
        if pos not in preferred_position_order
    ]
    selected_pos = st.sidebar.selectbox("Position", ["ALL"] + ordered_positions)
else:
    selected_pos = "ALL"

if not player_df.empty and 'team_name' in player_df.columns:
    available_teams = sorted(list(set([str(t) for t in player_df['team_name'] if pd.notna(t)])))
    selected_team = st.sidebar.selectbox("Team", ["ALL"] + available_teams)
else:
    selected_team = "ALL"

# Availability filter restored: ALL / AVAILABLE / FLAGGED / OUT.
selected_availability = st.sidebar.selectbox(
    "Availability",
    ["ALL", "AVAILABLE", "FLAGGED", "OUT"],
)

if not player_df.empty and 'now_cost_m' in player_df.columns:
    min_cost = max(0.0, float(safe_num(player_df['now_cost_m'].min())))
    max_cost_val = max(min_cost + 0.5, float(safe_num(player_df['now_cost_m'].max())))
    selected_cost = st.sidebar.slider("Max Price (£M)", min_value=min_cost, max_value=max_cost_val, value=max_cost_val, step=0.5)
else:
    selected_cost = 15.0

# --- Player xP Rankings Table ---
st.markdown(
    """
<style>
.player-freshness-inline {
    margin: -0.20rem 0 0.45rem 0;
    font-size: 0.76rem;
    line-height: 1.15;
    color: var(--fpl-muted);
}
.player-freshness-inline strong {
    color: var(--fpl-text);
    font-weight: 800;
}
@media (max-width: 640px) {
    .player-freshness-inline {
        margin: -0.10rem 0 0.32rem 0;
        font-size: 0.62rem;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

player_card = st.container(border=True)
player_card.markdown(
    '<span class="predictions-rankings-marker" aria-hidden="true"></span>',
    unsafe_allow_html=True,
)
player_card.subheader("📊 Player Expected Points Rankings")
player_card.markdown(
    f'<div class="player-freshness-inline">FPL data last updated: &nbsp; '
    f'<strong>{html.escape(fpl_data_refresh_text)}</strong></div>',
    unsafe_allow_html=True,
)

# Player search is intentionally NOT a Streamlit widget.
# In Advanced Stats mode the table is very wide, so a Streamlit text_input would
# rerun Python and rebuild/serialize the full advanced table on every keystroke.
# A browser-native input is rendered inside the table iframe below instead.
player_filtered_df = player_df.copy()

if selected_pos != "ALL" and not player_filtered_df.empty:
    player_filtered_df = player_filtered_df[player_filtered_df['position'].astype(str) == selected_pos]

if selected_team != "ALL" and not player_filtered_df.empty and 'team_name' in player_filtered_df.columns:
    player_filtered_df = player_filtered_df[player_filtered_df['team_name'].astype(str) == selected_team]

if selected_availability != "ALL" and not player_filtered_df.empty:
    player_filtered_df = player_filtered_df[
        player_filtered_df.apply(
            availability_group,
            axis=1,
        ) == selected_availability
    ]

if 'now_cost_m' in player_filtered_df.columns:
    player_filtered_df = player_filtered_df[player_filtered_df['now_cost_m'] <= selected_cost]

if 'predicted_xP' in player_filtered_df.columns:
    sort_cols = [c for c in ['predicted_xP', 'starts', 'avg_mins'] if c in player_filtered_df.columns]
    player_filtered_df = player_filtered_df.sort_values(by=sort_cols, ascending=[False] * len(sort_cols))

if not player_filtered_df.empty:
    display_df = player_filtered_df[desired_cols].copy()

    display_df['team_venue'] = player_filtered_df.apply(
        lambda row: format_fdr_badge(
            str(row.get('team_display', row.get('team_venue', 'N/A'))).replace(" (H)", "").replace(" (A)", "").strip(),
            int(safe_num(row.get('fdr', row.get('opponent_fdr', 3)), 3))
        ),
        axis=1
    )

    def format_opponent_badge(row):
        opp_name = str(row.get('opponent_team', 'N/A'))

        if '(H)' in opp_name or ' (H)' in opp_name:
            venue_tag = "(H)"
        elif '(A)' in opp_name or ' (A)' in opp_name:
            venue_tag = "(A)"
        else:
            raw_team = str(row.get('team_display', row.get('team_venue', '')))
            if "(H)" in raw_team:
                venue_tag = "(H)"
            elif "(A)" in raw_team:
                venue_tag = "(A)"
            else:
                venue_tag = ""

        clean_opp = opp_name.replace(" (H)", "").replace(" (A)", "").strip()
        label = f"{clean_opp} {venue_tag}".strip()

        fdr_val = int(safe_num(row.get('team_fdr', row.get('fdr', 3)), 3))
        return format_fdr_badge(label, fdr_val)

    display_df['opponent_team'] = player_filtered_df.apply(format_opponent_badge, axis=1)

    # Surface injury/doubt information directly in Player. Fully available players stay plain.
    display_df['web_name'] = player_filtered_df.apply(
        format_player_name_with_availability,
        axis=1,
    )

    display_df.columns = [
        'Player', 'Pos', 'Price (£M)', 'Team', 'Opponent',
        'Pred xP', 'Expected Mins',
        'Pred xG', 'Pred xA', 'Pred xDC',
        'Goals', 'Assists', 'DefCon',
        '26/27 xG/90', '26/27 xA/90', '26/27 DC/90',
        'Mins', 'Starts',
        'Saves', 'Clean Sheets',
        'GW Pts', 'Total Pts', 'Form', 'PPM',
        'CBI', 'Tackles', 'Selected %', 'xGI', 'ICT Index',
        'Status', 'Chance %', 'News', 'Raw Status'
    ]

    # GKP-only model output for the table.
    # Use the same effective saves expectation that feeds xP:
    #     Pred xSaves = saves xP component × 3.
    # This keeps the table and player overlay mathematically identical.
    def _current_gw_predicted_xsaves(row):
        component_map = row.get("xp_components_by_gw", {})
        if not isinstance(component_map, dict) or not component_map:
            return 0.0

        gw_items = []
        for key, value in component_map.items():
            if not isinstance(value, dict):
                continue
            match = re.match(r"^GW(\d+)$", str(key).strip().upper())
            gw_num = int(match.group(1)) if match else 999
            gw_items.append((gw_num, value))

        if not gw_items:
            return 0.0

        gw_items.sort(key=lambda item: item[0])
        current_components = gw_items[0][1]
        return round(
            max(0.0, safe_num(current_components.get("saves")) * 3.0),
            3,
        )

    if str(selected_pos).upper() == "GKP":
        display_df["Pred xSaves"] = player_filtered_df.apply(
            _current_gw_predicted_xsaves,
            axis=1,
        )

    # News/status are used to build the player badge/tooltips but do not need
    # their own wide table columns.
    display_df = display_df.drop(
        columns=['News', 'Raw Status'],
        errors='ignore',
    )

    # Default table: decision-useful information only.
    default_columns = [
        'Player', 'Pos', 'Price (£M)', 'Team', 'Opponent',
        'Pred xP', 'Expected Mins', 'Form', 'Selected %'
    ]

    # Position-specific columns that are genuinely useful in the default view.
    pos_filter = str(selected_pos).upper()
    if pos_filter == "GKP":
        form_idx = default_columns.index('Form') + 1
        default_columns.insert(form_idx, 'Pred xSaves')
        default_columns += ['Saves', 'Clean Sheets']
    elif pos_filter == "DEF":
        default_columns += ['Pred xDC', 'DefCon']
    elif pos_filter == "MID":
        default_columns += ['Pred xG', 'Pred xA', 'Pred xDC']
    elif pos_filter == "FWD":
        default_columns += ['Pred xG', 'Pred xA']

    default_columns = [c for c in default_columns if c in display_df.columns]
    compact_display_df = display_df[default_columns].copy()

    show_advanced_stats = st.toggle(
        "Advanced stats",
        value=False,
        help=(
            "Show deeper model/season diagnostics such as xG/xA, defensive contribution, "
            "current-season rates, PPM, xGI and ICT."
        ),
        key="predictions_advanced_stats_toggle",
    )

    if show_advanced_stats:
        # Put the most decision-useful live FPL outputs near the front, then
        # deeper model / underlying diagnostics afterwards.
        advanced_columns = [
            'Player', 'Pos', 'Price (£M)', 'Team', 'Opponent',
            'Pred xP', 'Form',
            'Pred xG', 'Pred xA', 'Pred xDC',
            'Total Pts',
            'Goals', 'Assists', 'DefCon',
            'GW Pts',
            'Expected Mins',
            '26/27 xG/90', '26/27 xA/90', '26/27 DC/90',
            'Mins', 'Starts',
            'Saves', 'Clean Sheets',
            'PPM', 'CBI', 'Tackles',
            'Selected %', 'xGI', 'ICT Index',
            'Status', 'Chance %'
        ]

        # Avoid obviously irrelevant keeper-only / outfield-only columns.
        if pos_filter == "GKP":
            advanced_columns = [
                c for c in advanced_columns
                if c not in {
                    'Pred xG', 'Pred xA', 'Pred xDC',
                    'Goals', 'Assists', 'DefCon',
                    '26/27 xG/90', '26/27 xA/90', '26/27 DC/90',
                    'CBI', 'Tackles', 'xGI', 'ICT Index'
                }
            ]
            form_idx = advanced_columns.index('Form') + 1
            advanced_columns.insert(form_idx, 'Pred xSaves')
        elif pos_filter == "DEF":
            advanced_columns = [c for c in advanced_columns if c != 'Saves']
        elif pos_filter == "MID":
            advanced_columns = [c for c in advanced_columns if c != 'Saves']
        elif pos_filter == "FWD":
            advanced_columns = [c for c in advanced_columns if c not in {'Saves', 'Clean Sheets'}]
        else:
            advanced_columns = [c for c in advanced_columns if c not in {'Saves', 'Clean Sheets'}]

        advanced_columns = [c for c in advanced_columns if c in display_df.columns]
        display_df = display_df[advanced_columns].copy()
    else:
        display_df = compact_display_df
    # Clickable player-detail payload. The overlay is rendered inside the existing
    # table iframe so opening it does not rerun Streamlit or disturb table scroll.
    overlay_gw = None
    if not fixture_df.empty:
        _gw_col = "event" if "event" in fixture_df.columns else (
            "gameweek" if "gameweek" in fixture_df.columns else None
        )
        if _gw_col:
            try:
                overlay_gw = int(pd.to_numeric(fixture_df[_gw_col], errors="coerce").dropna().min())
            except Exception:
                overlay_gw = None

    player_overlay_payload = []
    for _, _row in player_filtered_df.iterrows():
        _pos = str(_row.get("position", "") or "").upper()
        _components_all = _row.get("xp_components_by_gw", {})
        if not isinstance(_components_all, dict):
            _components_all = {}

        _gw_key = f"GW{overlay_gw}" if overlay_gw is not None else None
        _components = (
            _components_all.get(_gw_key, {})
            if _gw_key and isinstance(_components_all.get(_gw_key, {}), dict)
            else {}
        )
        if not _components and _components_all:
            _first_key = next(iter(_components_all), None)
            if _first_key and isinstance(_components_all.get(_first_key), dict):
                _gw_key = _first_key
                _components = _components_all[_first_key]

        _goal_points_per_goal = {"GKP": 6.0, "DEF": 6.0, "MID": 5.0, "FWD": 4.0}.get(_pos, 0.0)
        _cs_points = {"GKP": 4.0, "DEF": 4.0, "MID": 1.0, "FWD": 0.0}.get(_pos, 0.0)
        _dc_threshold = 10 if _pos == "DEF" else (12 if _pos in {"MID", "FWD"} else None)

        _goal_x = safe_num(
            _components.get(
                "attack_goal_expectation_final",
                _components.get("attack_goal_expectation_pre_reconcile", _row.get("predicted_xg", 0.0)),
            )
        )
        _assist_x = safe_num(
            _components.get(
                "attack_assist_expectation_final",
                _components.get("attack_assist_expectation_pre_reconcile", _row.get("predicted_xa", 0.0)),
            )
        )
        _component_total = (
            safe_num(_components.get("appearance"))
            + safe_num(_components.get("clean_sheet"))
            + safe_num(_components.get("goal"))
            + safe_num(_components.get("assist"))
            + safe_num(_components.get("defcon"))
            + safe_num(_components.get("saves"))
            - safe_num(_components.get("goals_conceded_penalty"))
            - safe_num(_components.get("discipline_penalty"))
        )

        _opp = str(_row.get("opponent_team", "N/A") or "N/A")
        _team = str(_row.get("team_name", _row.get("team_venue", "N/A")) or "N/A")
        player_overlay_payload.append({
            "name": str(_row.get("web_name", "Player") or "Player"),
            "position": _pos,
            "team": _team,
            "opponent": _opp,
            "price": round(safe_num(_row.get("now_cost_m", safe_num(_row.get("now_cost")) / 10.0)), 1),
            "predicted_xp": round(
                _component_total
                if _components
                else safe_num(_row.get("predicted_xP")),
                2,
            ),
            "expected_minutes": round(safe_num(_row.get("expected_minutes")), 1),
            "predicted_xg": round(_goal_x, 3),
            "predicted_xa": round(_assist_x, 3),
            "predicted_xdc": round(safe_num(_row.get("predicted_xDC")), 2),
            # Final xSaves is derived from the exact saves-points component so
            # the overlay arithmetic remains auditable: xSaves ÷ 3 = save xP.
            "predicted_xsaves": round(
                max(0.0, safe_num(_components.get("saves")) * 3.0),
                3,
            ),
            "cs_probability": round(safe_num(_components.get("cs_probability", _row.get("fixture_cs_prob", 0.0))), 2),
            "goal_points_per_goal": _goal_points_per_goal,
            "clean_sheet_points": _cs_points,
            "dc_threshold": _dc_threshold,
            "components": {
                "appearance": round(safe_num(_components.get("appearance")), 4),
                "goal": round(safe_num(_components.get("goal")), 4),
                "assist": round(safe_num(_components.get("assist")), 4),
                "clean_sheet": round(safe_num(_components.get("clean_sheet")), 4),
                "defcon": round(safe_num(_components.get("defcon")), 4),
                "saves": round(safe_num(_components.get("saves")), 4),
                "goals_conceded_penalty": round(safe_num(_components.get("goals_conceded_penalty")), 4),
                "discipline_penalty": round(safe_num(_components.get("discipline_penalty")), 4),
                "calculated_total": round(_component_total, 4),
            },
        })

    overlay_payload_json = json.dumps(player_overlay_payload, ensure_ascii=False)

    table_classes = (
        "neo-table predictions-advanced-table"
        if show_advanced_stats
        else "neo-table predictions-default-table"
    )
    html_table = display_df.to_html(
        escape=False,
        index=False,
        classes=table_classes,
    )

    try:
        with open("style.css", "r", encoding="utf-8") as f:
            css_styles = f.read()
    except FileNotFoundError:
        css_styles = ""

    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700;800;900&display=swap" rel="stylesheet">
        <style>
            :root {{
                --fpl-bg: #e8e8e3;
                --fpl-card: #f7f7f2;
                --fpl-text: #111111;
                --fpl-muted: #555555;
                --fpl-border: #111111;
                --fpl-border-soft: #dfdfd7;
                --fpl-table-head: #e0e0d8;
                --fpl-accent: #ff6b00;
                --fpl-fdr3-bg: #e7e7e7;

                --bg-color: var(--fpl-bg);
                --card-bg: var(--fpl-card);
                --text-main: var(--fpl-text);
                --border-main: var(--fpl-border);
                --accent-orange: var(--fpl-accent);
            }}

            {css_styles}
            {_predictions_iframe_visual_css}
            /* Keep the table iframe mechanics theme-independent.
               The parent page theme is applied through synced CSS variables below;
               injecting page-theme CSS here can override sticky/overflow behavior. */
            table.neo-table th {{
                cursor: pointer;
                user-select: none;
                position: sticky;
                top: 0;
                z-index: 10;
            }}
            table.neo-table th:hover {{
                background:
                    color-mix(in srgb, var(--fpl-card) 84%, var(--fpl-accent) 16%) !important;
            }}
            .sort-icon {{
                display: inline-block;
                margin-left: 6px;
                font-size: 0.85em;
            }}

            .predictions-player-search {{
                width: 100%;
                box-sizing: border-box;
                border: 0;
                border-radius: 12px;
                background: var(--fpl-card);
                color: var(--fpl-text);
                font: inherit;
                font-size: 0.86rem;
                font-weight: 600;
                padding: 9px 11px;
                margin: 0 0 10px 0;
                outline: none;
                box-shadow:
                    inset 2px 2px 6px color-mix(in srgb, var(--fpl-text) 10%, transparent),
                    inset -2px -2px 6px color-mix(in srgb, var(--fpl-card) 82%, white 18%);
            }}
            .predictions-player-search::placeholder {{
                color: var(--fpl-muted);
                opacity: 0.82;
            }}
            .predictions-player-search:focus {{
                box-shadow:
                    inset 2px 2px 6px color-mix(in srgb, var(--fpl-text) 10%, transparent),
                    0 0 0 1px color-mix(in srgb, var(--fpl-accent) 55%, transparent);
            }}


            /* v14b: keep original FDR backgrounds; use black label text on badges. */
            .fdr-badge,
            .fdr-1,
            .fdr-2,
            .fdr-3,
            .fdr-4,
            .fdr-5 {{
                color: #111111 !important;
                -webkit-text-fill-color: #111111 !important;
            }}


            /* v14c: FDR 3 must stay grey even inside the isolated Predictions iframe. */
            .fdr-3 {{
                background: #d9d9d9 !important;
                background-color: #d9d9d9 !important;
                color: #111111 !important;
                -webkit-text-fill-color: #111111 !important;
                border-color: #555555 !important;
            }}

            /* Injury / availability badges shown directly beside player names. */
            .player-name-wrap {{
                display: inline-flex;
                align-items: center;
                gap: 6px;
                white-space: nowrap;
            }}

            .availability-badge {{
                display: inline-block;
                padding: 2px 6px;
                border: 1.5px solid var(--fpl-border);
                border-radius: 999px;
                font-size: 0.70em;
                font-weight: 900;
                line-height: 1.2;
                box-shadow: 1px 1px 0 var(--fpl-border);
            }}

            .availability-out {{
                background: #ff4b4b;
                color: #ffffff;
            }}

            .availability-doubt {{
                background: #ffd84d;
                color: var(--fpl-text);
            }}


            /* --------------------------------------------------------------
               Compact default Predictions table
               --------------------------------------------------------------
               The shared stylesheet gives the first table column generous room,
               which is useful for some desktop tables but made Player consume
               most of a phone viewport. Keep the advanced table untouched and
               explicitly size only the compact/default table.
            */
            table.predictions-default-table {{
                width: 100% !important;
                min-width: 0 !important;
                table-layout: auto !important;
            }}

            table.predictions-default-table th,
            table.predictions-default-table td {{
                white-space: nowrap !important;
                overflow: visible !important;
                text-overflow: clip !important;
            }}

            /* Desktop gets the space it has available instead of inheriting the
               narrow mobile caps. This removes the dead gap to the right and
               keeps Team/Opponent labels readable. */
            table.predictions-default-table th:nth-child(1),
            table.predictions-default-table td:nth-child(1) {{
                min-width: 120px !important;
            }}
            table.predictions-default-table th:nth-child(4),
            table.predictions-default-table td:nth-child(4) {{
                min-width: 130px !important;
            }}
            table.predictions-default-table th:nth-child(5),
            table.predictions-default-table td:nth-child(5) {{
                min-width: 155px !important;
            }}

            /* Clickable player xP breakdown overlay. */
            table.neo-table tbody tr {{ cursor: pointer; }}
            .prediction-player-overlay {{
                position: fixed; inset: 0; z-index: 9999;
                display: none; align-items: center; justify-content: center;
                padding: 14px; box-sizing: border-box;
                background: color-mix(in srgb, var(--fpl-text) 28%, transparent);
                backdrop-filter: blur(2px);
            }}
            .prediction-player-overlay.open {{ display: flex; }}
            .prediction-player-overlay-card {{
                width: min(620px, calc(100vw - 28px));
                max-height: calc(100vh - 28px); overflow: auto;
                box-sizing: border-box;
                border: 1px solid color-mix(in srgb, var(--fpl-border) 18%, transparent);
                border-radius: 18px;
                background: var(--fpl-card); color: var(--fpl-text);
                padding: 16px;
                box-shadow: 0 10px 28px color-mix(in srgb, var(--fpl-text) 18%, transparent);
            }}
            .prediction-player-overlay-head {{
                display:flex; justify-content:space-between; align-items:flex-start;
                gap:12px; margin-bottom:12px;
            }}
            .prediction-player-overlay-name {{ font-size:1.18rem; font-weight:900; line-height:1.1; }}
            .prediction-player-overlay-meta {{ color:var(--fpl-muted); font-size:.80rem; font-weight:700; margin-top:4px; }}
            .prediction-player-overlay-xp {{
                font-size:1.10rem; font-weight:900; white-space:nowrap;
                padding:8px 11px; border-radius:12px;
                background: color-mix(in srgb, var(--fpl-card) 88%, var(--fpl-accent) 12%);
            }}
            .prediction-player-overlay-close {{
                border:0; border-radius:999px; width:30px; height:30px; cursor:pointer;
                font-weight:900; background:color-mix(in srgb, var(--fpl-card) 88%, var(--fpl-text) 12%);
                color:var(--fpl-text);
            }}
            .prediction-player-summary-grid {{
                display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:8px; margin:10px 0 14px;
            }}
            .prediction-player-summary-item {{
                border-radius:12px; padding:8px 9px;
                background:color-mix(in srgb, var(--fpl-card) 94%, var(--fpl-text) 6%);
            }}
            .prediction-player-summary-label {{ color:var(--fpl-muted); font-size:.66rem; font-weight:800; text-transform:uppercase; }}
            .prediction-player-summary-value {{ font-size:.90rem; font-weight:900; margin-top:2px; }}
            .prediction-xp-title {{ font-size:.92rem; font-weight:900; margin:4px 0 7px; }}
            .prediction-xp-row {{
                display:grid; grid-template-columns:minmax(120px,1fr) minmax(150px,1.35fr) 74px;
                gap:8px; align-items:center; padding:7px 4px;
                border-bottom:1px solid color-mix(in srgb, var(--fpl-border) 10%, transparent);
                font-size:.79rem;
            }}
            .prediction-xp-row:last-child {{ border-bottom:0; }}
            .prediction-xp-label {{ font-weight:800; }}
            .prediction-xp-formula {{ color:var(--fpl-muted); }}
            .prediction-xp-value {{ text-align:right; font-weight:900; }}
            .prediction-xp-total {{
                margin-top:8px; padding:10px; border-radius:12px;
                display:flex; justify-content:space-between; align-items:center;
                background:color-mix(in srgb, var(--fpl-card) 88%, var(--fpl-accent) 12%);
                font-weight:900;
            }}
            .prediction-xp-note {{ color:var(--fpl-muted); font-size:.70rem; line-height:1.35; margin-top:9px; }}
            @media (max-width: 640px) {{
                /* Mobile overlay must fit entirely inside the iframe viewport.
                   Avoid fixed minimum grid columns that can force horizontal overflow. */
                .prediction-player-overlay {{
                    padding: 7px !important;
                }}

                .prediction-player-overlay-card {{
                    width: calc(100% - 2px) !important;
                    max-width: calc(100% - 2px) !important;
                    min-width: 0 !important;
                    padding: 11px !important;
                    overflow-x: hidden !important;
                }}

                .prediction-player-overlay-head {{
                    gap: 7px !important;
                }}

                .prediction-player-overlay-head > div:first-child {{
                    min-width: 0 !important;
                    flex: 1 1 auto !important;
                }}

                .prediction-player-overlay-name {{
                    font-size: 1.02rem !important;
                    overflow-wrap: anywhere !important;
                }}

                .prediction-player-overlay-meta {{
                    font-size: .72rem !important;
                    line-height: 1.25 !important;
                    overflow-wrap: anywhere !important;
                }}

                .prediction-player-overlay-xp {{
                    flex: 0 0 auto !important;
                    font-size: .98rem !important;
                    padding: 7px 9px !important;
                }}

                .prediction-player-overlay-close {{
                    flex: 0 0 30px !important;
                }}

                .prediction-player-summary-grid {{
                    grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                    gap: 7px !important;
                }}

                .prediction-player-summary-item {{
                    min-width: 0 !important;
                    padding: 7px 8px !important;
                }}

                .prediction-xp-row {{
                    grid-template-columns: minmax(0, .85fr) minmax(0, 1.30fr) auto !important;
                    gap: 5px !important;
                    padding: 7px 2px !important;
                    font-size: .68rem !important;
                }}

                .prediction-xp-label,
                .prediction-xp-formula {{
                    min-width: 0 !important;
                    overflow-wrap: anywhere !important;
                }}

                .prediction-xp-value {{
                    min-width: 0 !important;
                    white-space: nowrap !important;
                    padding-left: 2px !important;
                }}

                .prediction-xp-total {{
                    gap: 8px !important;
                    padding: 9px !important;
                }}

                .prediction-xp-note {{
                    font-size: .65rem !important;
                    line-height: 1.28 !important;
                }}
            }}

            @media (max-width: 640px) {{
                table.predictions-default-table {{
                    min-width: 920px !important;
                    font-size: 0.72rem !important;
                }}

                table.predictions-default-table th,
                table.predictions-default-table td {{
                    padding: 5px 5px !important;
                    overflow: hidden !important;
                    text-overflow: ellipsis !important;
                }}

                table.predictions-default-table th:nth-child(1),
                table.predictions-default-table td:nth-child(1) {{
                    width: 92px !important;
                    min-width: 92px !important;
                    max-width: 92px !important;
                }}
                table.predictions-default-table th:nth-child(2),
                table.predictions-default-table td:nth-child(2) {{
                    width: 40px !important;
                    min-width: 40px !important;
                    max-width: 40px !important;
                }}
                table.predictions-default-table th:nth-child(3),
                table.predictions-default-table td:nth-child(3) {{
                    width: 58px !important;
                    min-width: 58px !important;
                    max-width: 58px !important;
                }}
                table.predictions-default-table th:nth-child(4),
                table.predictions-default-table td:nth-child(4) {{
                    width: 132px !important;
                    min-width: 132px !important;
                    max-width: 132px !important;
                }}
                table.predictions-default-table th:nth-child(5),
                table.predictions-default-table td:nth-child(5) {{
                    width: 158px !important;
                    min-width: 158px !important;
                    max-width: 158px !important;
                }}


                table.predictions-default-table td:nth-child(4) .fdr-badge,
                table.predictions-default-table td:nth-child(5) .fdr-badge {{
                    display: inline-block !important;
                    max-width: 100% !important;
                    overflow: hidden !important;
                    text-overflow: ellipsis !important;
                    white-space: nowrap !important;
                    vertical-align: middle !important;
                    box-sizing: border-box !important;
                }}

                .player-name-wrap {{
                    max-width: 88px !important;
                    gap: 3px !important;
                    overflow: hidden !important;
                }}

                .availability-badge {{
                    padding: 1px 4px !important;
                    font-size: 0.62em !important;
                    flex: 0 0 auto;
                }}
            }}
        </style>
    </head>
    <body style="margin: 0; padding: 0; background-color: transparent;">
        <input
            id="predictions-player-search-native"
            class="predictions-player-search"
            type="search"
            placeholder="Search player name..."
            autocomplete="off"
            spellcheck="false"
            aria-label="Search player name"
        >
        <div style="overflow-x: auto; max-height: 478px; overflow-y: auto;">
            {html_table}
        </div>
        <div id="prediction-player-overlay" class="prediction-player-overlay" aria-hidden="true">
            <div class="prediction-player-overlay-card" role="dialog" aria-modal="true" aria-label="Player prediction breakdown">
                <div class="prediction-player-overlay-head">
                    <div>
                        <div id="ppo-name" class="prediction-player-overlay-name"></div>
                        <div id="ppo-meta" class="prediction-player-overlay-meta"></div>
                    </div>
                    <div style="display:flex;align-items:flex-start;gap:8px;">
                        <div id="ppo-xp" class="prediction-player-overlay-xp"></div>
                        <button id="ppo-close" class="prediction-player-overlay-close" type="button" aria-label="Close">×</button>
                    </div>
                </div>
                <div id="ppo-summary" class="prediction-player-summary-grid"></div>
                <div class="prediction-xp-title">Predicted xP breakdown</div>
                <div id="ppo-breakdown"></div>
                <div class="prediction-xp-total"><span>Total Predicted xP</span><span id="ppo-total"></span></div>
                <div class="prediction-xp-note">Bonus is not forecast or added to predicted xP. Goal/assist points use the displayed event expectation and official positional FPL scoring. Clean-sheet and DefCon values are probability-weighted expected points.</div>
            </div>
        </div>
        <script>
            document.addEventListener("DOMContentLoaded", () => {{
                const table = document.querySelector('table.neo-table');
                if (!table) return;
                
                const tbody = table.querySelector('tbody') || table;
                const rows = Array.from(tbody.querySelectorAll('tr')).filter(r => !r.querySelector('th'));
                
                const playerOverlayData = {overlay_payload_json};
                const overlay = document.getElementById('prediction-player-overlay');
                const closeBtn = document.getElementById('ppo-close');

                function escapeHtml(value) {{
                    return String(value ?? '').replace(/[&<>"']/g, ch => ({{
                        '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'
                    }})[ch]);
                }}
                function signed(value) {{
                    const n = Number(value || 0);
                    return `${{n >= 0 ? '+' : '−'}}${{Math.abs(n).toFixed(2)}}`;
                }}
                function summaryItem(label, value) {{
                    return `<div class="prediction-player-summary-item"><div class="prediction-player-summary-label">${{escapeHtml(label)}}</div><div class="prediction-player-summary-value">${{escapeHtml(value)}}</div></div>`;
                }}
                function breakdownRow(label, formula, value) {{
                    return `<div class="prediction-xp-row"><div class="prediction-xp-label">${{escapeHtml(label)}}</div><div class="prediction-xp-formula">${{escapeHtml(formula)}}</div><div class="prediction-xp-value">${{signed(value)}}</div></div>`;
                }}
                function openPlayerOverlay(index) {{
                    const p = playerOverlayData[index];
                    if (!p || !overlay) return;
                    document.getElementById('ppo-name').textContent = p.name;
                    document.getElementById('ppo-meta').textContent = `${{p.position}} · ${{p.team}} · £${{Number(p.price).toFixed(1)}}m · vs ${{p.opponent}}`;
                    document.getElementById('ppo-xp').textContent = `${{Number(p.predicted_xp).toFixed(2)}} xP`;
                    document.getElementById('ppo-summary').innerHTML = [
                        summaryItem('Expected mins', Number(p.expected_minutes).toFixed(1)),
                        summaryItem('Pred xG', Number(p.predicted_xg).toFixed(3)),
                        summaryItem('Pred xA', Number(p.predicted_xa).toFixed(3)),
                        summaryItem('Pred xDC', Number(p.predicted_xdc).toFixed(2))
                    ].join('');

                    const c = p.components || {{}};
                    const rowsHtml = [];
                    rowsHtml.push(breakdownRow('Appearance', `${{Number(p.expected_minutes).toFixed(1)}} expected mins`, c.appearance));
                    if (Number(p.goal_points_per_goal) > 0) rowsHtml.push(breakdownRow('Goals', `${{Number(p.predicted_xg).toFixed(3)}} xG × ${{Number(p.goal_points_per_goal).toFixed(0)}} pts`, c.goal));
                    if (p.position !== 'GKP') rowsHtml.push(breakdownRow('Assists', `${{Number(p.predicted_xa).toFixed(3)}} xA × 3 pts`, c.assist));
                    if (Number(p.clean_sheet_points) > 0) rowsHtml.push(breakdownRow('Clean sheet', `${{Number(p.cs_probability).toFixed(1)}}% CS × ${{Number(p.clean_sheet_points).toFixed(0)}} pts`, c.clean_sheet));
                    if (p.dc_threshold) rowsHtml.push(breakdownRow('DefCon', `${{Number(p.predicted_xdc).toFixed(2)}} xDC · ${{p.dc_threshold}} threshold`, c.defcon));
                    if (p.position === 'GKP') rowsHtml.push(breakdownRow('Saves', `${{Number(p.predicted_xsaves).toFixed(3)}} xSaves ÷ 3`, c.saves));
                    if (Number(c.goals_conceded_penalty || 0) > 0) rowsHtml.push(breakdownRow('Goals conceded', 'Expected FPL deduction', -Number(c.goals_conceded_penalty)));
                    if (Number(c.discipline_penalty || 0) > 0) rowsHtml.push(breakdownRow('Discipline', 'Expected card deduction', -Number(c.discipline_penalty)));
                    document.getElementById('ppo-breakdown').innerHTML = rowsHtml.join('');
                    document.getElementById('ppo-total').textContent = `${{Number(p.predicted_xp).toFixed(2)}} xP`;
                    overlay.classList.add('open');
                    overlay.setAttribute('aria-hidden','false');
                }}
                function closePlayerOverlay() {{
                    if (!overlay) return;
                    overlay.classList.remove('open');
                    overlay.setAttribute('aria-hidden','true');
                }}

                rows.forEach((row, idx) => {{
                    row.setAttribute('data-orig-index', idx);
                    row.setAttribute('data-player-index', idx);
                    row.addEventListener('click', () => openPlayerOverlay(Number(row.getAttribute('data-player-index'))));
                }});
                if (closeBtn) closeBtn.addEventListener('click', closePlayerOverlay);
                if (overlay) overlay.addEventListener('click', ev => {{ if (ev.target === overlay) closePlayerOverlay(); }});
                document.addEventListener('keydown', ev => {{ if (ev.key === 'Escape') closePlayerOverlay(); }});

                // Close the player overlay when the user taps/clicks anywhere
                // outside the table iframe as well. Keep the parent click intact
                // so navigation, sidebar controls and scrolling still work.
                let parentOutsidePointerHandler = null;
                try {{
                    if (window.parent && window.parent !== window && window.parent.document) {{
                        parentOutsidePointerHandler = () => {{
                            if (overlay && overlay.classList.contains('open')) {{
                                closePlayerOverlay();
                            }}
                        }};
                        window.parent.document.addEventListener(
                            'pointerdown',
                            parentOutsidePointerHandler,
                            true
                        );
                    }}
                }} catch (_) {{
                    // Existing iframe backdrop / close button / Escape behavior
                    // remains available if Streamlit ever blocks parent access.
                }}

                window.addEventListener('beforeunload', () => {{
                    try {{
                        if (parentOutsidePointerHandler && window.parent && window.parent.document) {{
                            window.parent.document.removeEventListener(
                                'pointerdown',
                                parentOutsidePointerHandler,
                                true
                            );
                        }}
                    }} catch (_) {{}}
                }});
                
                const headers = table.querySelectorAll('th');
                
                headers.forEach((headerCell, columnIndex) => {{
                    headerCell.setAttribute('data-label', headerCell.innerText.trim());
                    headerCell.setAttribute('data-sort-state', '0');
                    
                    headerCell.addEventListener('click', () => {{
                        const currentState = parseInt(headerCell.getAttribute('data-sort-state') || '0', 10);
                        const nextState = (currentState + 1) % 3;
                        
                        headers.forEach(h => {{
                            h.setAttribute('data-sort-state', '0');
                            h.innerText = h.getAttribute('data-label');
                        }});
                        
                        headerCell.setAttribute('data-sort-state', nextState.toString());
                        const baseLabel = headerCell.getAttribute('data-label');
                        
                        if (nextState === 1) {{
                            headerCell.innerHTML = `${{baseLabel}} <span class="sort-icon">▼</span>`;
                        }} else if (nextState === 2) {{
                            headerCell.innerHTML = `${{baseLabel}} <span class="sort-icon">▲</span>`;
                        }} else {{
                            headerCell.innerText = baseLabel;
                        }}
                        
                        const currentRows = Array.from(tbody.querySelectorAll('tr')).filter(r => !r.querySelector('th'));
                        
                        currentRows.sort((rowA, rowB) => {{
                            if (nextState === 0) {{
                                return parseInt(rowA.getAttribute('data-orig-index')) - parseInt(rowB.getAttribute('data-orig-index'));
                            }}
                            
                            const cellA = rowA.children[columnIndex].innerText.trim();
                            const cellB = rowB.children[columnIndex].innerText.trim();
                            
                            const numA = parseFloat(cellA.replace(/[^0-9.-]+/g, ""));
                            const numB = parseFloat(cellB.replace(/[^0-9.-]+/g, ""));
                            
                            let comparison = 0;
                            if (!isNaN(numA) && !isNaN(numB)) {{
                                comparison = numA - numB;
                            }} else {{
                                comparison = cellA.localeCompare(cellB);
                            }}
                            
                            return nextState === 1 ? -comparison : comparison;
                        }});
                        
                        currentRows.forEach(row => tbody.appendChild(row));
                    }});
                }});

                const searchInput = document.getElementById('predictions-player-search-native');
                if (searchInput) {{
                    const allRows = Array.from(
                        tbody.querySelectorAll('tr')
                    ).filter(r => !r.querySelector('th'));

                    // Cache searchable text once. Do not read innerText repeatedly
                    // while the user types, especially in the 30+ column advanced table.
                    allRows.forEach(row => {{
                        const playerCell = row.children[0];
                        row.dataset.playerSearchName = (
                            playerCell ? (playerCell.textContent || '') : ''
                        ).trim().toLowerCase();
                    }});

                    let lastQuery = null;
                    let searchTimer = null;

                    function renderSearchResults() {{
                        const raw = (searchInput.value || '').trim().toLowerCase();
                        const query = raw.length >= 2 ? raw : '';
                        if (query === lastQuery) return;
                        lastQuery = query;

                        const matches = query
                            ? allRows.filter(row =>
                                (row.dataset.playerSearchName || '').includes(query)
                              )
                            : allRows;

                        // One DOM replacement instead of hundreds of per-row
                        // display mutations. This is the key Advanced Stats fix.
                        const fragment = document.createDocumentFragment();
                        matches.forEach(row => fragment.appendChild(row));
                        tbody.replaceChildren(fragment);
                    }}

                    searchInput.addEventListener('input', () => {{
                        clearTimeout(searchTimer);
                        searchTimer = setTimeout(() => {{
                            window.requestAnimationFrame(renderSearchResults);
                        }}, 60);
                    }});
                }}
            }});
        </script>
    
        <script>
        (() => {{
            const root = document.documentElement;
            const names = [
                "--fpl-bg",
                "--fpl-card",
                "--fpl-text",
                "--fpl-muted",
                "--fpl-border",
                "--fpl-border-soft",
                "--fpl-table-head",
                "--fpl-accent",
                "--fpl-fdr3-bg"
            ];

            function syncTheme() {{
                try {{
                    const parentRoot = window.parent.document.documentElement;
                    const cs = getComputedStyle(parentRoot);
                    for (const name of names) {{
                        const value = cs.getPropertyValue(name).trim();
                        if (value) root.style.setProperty(name, value);
                    }}
                }} catch (_) {{}}
            }}

            syncTheme();
            window.setInterval(syncTheme, 100);
        }})();
        </script>

    </body>
    </html>
    """

    with st.container(key="predictions_rankings_iframe_shell"):
        st.iframe(full_html, height=540)

else:
    player_card.warning("No players match the selected filters or dataset is missing required columns.")

st.divider()

# --- Weekly Fixture Predictions with Robust Fuzzy H2H Integration ---
st.markdown(
    """
<style>
.fixture-key-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin: 8px 0 12px;
}
.fixture-key-card {
    border: 2px solid var(--fpl-border);
    box-shadow: 2px 2px 0 var(--fpl-border);
    background: var(--fpl-card);
    padding: 10px 11px;
    min-width: 0;
}
.fixture-key-label {
    color: #66665f;
    font-size: 0.72rem;
    font-weight: 800;
    line-height: 1.1;
    margin-bottom: 5px;
}
.fixture-key-value {
    color: var(--fpl-text);
    font-size: 1.02rem;
    font-weight: 900;
    line-height: 1.18;
    overflow-wrap: anywhere;
}
.fixture-prob-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    border: 2px solid var(--fpl-border);
    background: var(--fpl-card);
    margin: 6px 0 10px;
}
.fixture-prob-item {
    padding: 8px 9px;
    text-align: center;
    min-width: 0;
}
.fixture-prob-item + .fixture-prob-item {
    border-left: 1px solid #bdbdb5;
}
.fixture-prob-label {
    color: #66665f;
    font-size: 0.68rem;
    font-weight: 800;
    line-height: 1.1;
}
.fixture-prob-value {
    color: var(--fpl-text);
    font-size: 0.94rem;
    font-weight: 900;
    margin-top: 3px;
}
.fixture-secondary-line {
    font-size: 0.86rem;
    line-height: 1.35;
    margin: 4px 0 8px;
}
.market-freshness-inline {
    color: #55554f;
    font-size: 0.86rem;
    font-weight: 700;
    line-height: 1.25;
    margin: 1px 0 8px;
}
.market-freshness-inline strong {
    color: var(--fpl-text);
    font-weight: 900;
}
@media (max-width: 640px) {
    .fixture-key-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 7px;
        margin-top: 5px;
    }
    .fixture-key-card {
        padding: 8px 9px;
    }
    .fixture-key-label {
        font-size: 0.62rem;
    }
    .fixture-key-value {
        font-size: 0.88rem;
    }
    .fixture-prob-strip {
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }
    .fixture-prob-item {
        padding: 7px 4px;
    }
    .fixture-prob-label {
        font-size: 0.56rem;
    }
    .fixture-prob-value {
        font-size: 0.78rem;
    }
    .fixture-secondary-line {
        font-size: 0.76rem;
    }
    .market-freshness-inline {
        font-size: 0.78rem;
        margin-bottom: 7px;
    }
}
    /* Mobile-only scanability improvements. */
    @media (max-width: 640px) {
        /* Leave reliable touch gutters around the iframe. This gives the user
           somewhere to swipe vertically without the nested table capturing it. */
        .st-key-predictions_rankings_iframe_shell {
            width: 90% !important;
            max-width: 90% !important;
            margin-left: auto !important;
            margin-right: auto !important;
        }

        .st-key-predictions_rankings_iframe_shell iframe {
            border-radius: 0.72rem !important;
        }

        /* Pull the fixture section slightly in from the phone edges. */
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.predictions-fixtures-marker) {
            width: 94% !important;
            max-width: 94% !important;
            margin-left: auto !important;
            margin-right: auto !important;
        }

        /* Compact the collapsed fixture rows. Detailed diagnostics still open
           exactly as before when the row is tapped. */
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.predictions-fixtures-marker)
        div[data-testid="stExpander"] > details > summary {
            padding-top: 0.48rem !important;
            padding-bottom: 0.48rem !important;
            min-height: 3.15rem !important;
        }

        div[data-testid="stVerticalBlockBorderWrapper"]:has(.predictions-fixtures-marker)
        div[data-testid="stExpander"] > details > summary p {
            font-size: 0.68rem !important;
            line-height: 1.18 !important;
            margin: 0 !important;
            letter-spacing: -0.01em !important;
        }

        div[data-testid="stVerticalBlockBorderWrapper"]:has(.predictions-fixtures-marker)
        div[data-testid="stExpander"] > details > summary {
            padding-left: 0.38rem !important;
            padding-right: 0.38rem !important;
        }

        /* Reduce wasted spacing between fixture rows without changing details. */
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.predictions-fixtures-marker)
        div[data-testid="stExpander"] {
            margin-bottom: 0.34rem !important;
        }
    }


</style>
""",
    unsafe_allow_html=True,
)

fixture_card = st.container(border=True)
fixture_card.markdown(
    '<span class="predictions-fixtures-marker" aria-hidden="true"></span>',
    unsafe_allow_html=True,
)
fixture_card.subheader("🗓️ Gameweek Match Outcome Predictions")
fixture_card.markdown(
    f'<div class="market-freshness-inline">Market odds last updated: &nbsp; <strong>{html.escape(market_odds_refresh_text)}</strong></div>',
    unsafe_allow_html=True,
)
fixture_card.caption(
    "Score Distribution v3.2: the final H/D/A distribution selects the result type first; "
    "the displayed score is then chosen from the strongest scorelines within that result. "
    "Monte Carlo and analytical outputs are shown as supporting diagnostics."
)

def normalize_team_name(name: str) -> str:
    """Normalizes team strings and handles common EPL team name aliases."""
    if not name or pd.isna(name):
        return ""
    clean = str(name).strip().lower()
    clean = re.sub(r'\b(fc|afc|club)\b', '', clean).strip()

    aliases = {
        "spurs": "tottenham",
        "tottenham hotspur": "tottenham",
        "man utd": "manchester united",
        "man city": "manchester city",
        "wolves": "wolverhampton",
        "wolverhampton wanderers": "wolverhampton",
        "west ham united": "west ham",
        "brighton & hove albion": "brighton",
        "brighton and hove albion": "brighton",
        "nottingham forest": "nott'm forest"
    }
    return aliases.get(clean, clean)

def get_h2h_match_data(home_team, away_team, hist_df):
    """Searches historical matches with alias resolution and bidirectional substring checks."""
    if hist_df.empty or 'home_team' not in hist_df.columns or 'away_team' not in hist_df.columns:
        return None

    h_norm = normalize_team_name(home_team)
    a_norm = normalize_team_name(away_team)

    def is_match(row_h, row_a, target_h, target_a):
        rh = normalize_team_name(row_h)
        ra = normalize_team_name(row_a)
        match_h = (target_h in rh) or (rh in target_h)
        match_a = (target_a in ra) or (ra in target_a)
        return match_h and match_a

    mask = hist_df.apply(
        lambda r: is_match(r['home_team'], r['away_team'], h_norm, a_norm) or
                  is_match(r['home_team'], r['away_team'], a_norm, h_norm),
        axis=1
    )

    matches = hist_df[mask]
    return matches if not matches.empty else None

if not fixture_df.empty:
    for _, row in fixture_df.iterrows():
        home = str(row.get("home_team", "Home"))
        away = str(row.get("away_team", "Away"))

        h2h_matches = get_h2h_match_data(home, away, historical_df)
        has_h2h = h2h_matches is not None and not h2h_matches.empty

        # Final calibrated values from predict_fixtures.py.
        # These are the authoritative probabilities used downstream.
        final_hw = safe_num(row.get("home_win_prob"))
        final_dr = safe_num(row.get("draw_prob"))
        final_aw = safe_num(row.get("away_win_prob"))
        final_h_cs = safe_num(row.get("home_cs_prob"))
        final_a_cs = safe_num(row.get("away_cs_prob"))

        # Score Distribution v3 / evidence-aware diagnostics.
        market_hw = safe_num(row.get("market_home_win_prob"))
        market_dr = safe_num(row.get("market_draw_prob"))
        market_aw = safe_num(row.get("market_away_win_prob"))

        adaptive_market_weight = safe_num(
            row.get("outcome_market_weight", row.get("adaptive_market_weight", 0.0))
        )
        adaptive_model_weight = safe_num(
            row.get("outcome_model_weight", row.get("adaptive_model_weight", 0.0))
        )
        market_model_disagreement = bool(
            row.get("market_model_disagreement", False)
        )
        internal_signal_consistency = safe_num(
            row.get("internal_signal_consistency", 0.0)
        )
        adaptive_weight_reason = str(
            row.get("adaptive_weight_reason", "base_55_45") or "base_55_45"
        )

        home_cs_raw = safe_num(row.get("home_cs_raw_grid", final_h_cs))
        away_cs_raw = safe_num(row.get("away_cs_raw_grid", final_a_cs))
        home_cs_target = safe_num(row.get("home_cs_target", final_h_cs))
        away_cs_target = safe_num(row.get("away_cs_target", final_a_cs))
        home_cs_live_authority = safe_num(
            row.get("home_cs_live_authority", 0.0)
        )
        away_cs_live_authority = safe_num(
            row.get("away_cs_live_authority", 0.0)
        )
        distribution_family = str(
            row.get("score_distribution_family", "unknown") or "unknown"
        )

        display_score = str(
            row.get("final_predicted_score")
            or row.get("most_likely_score")
            or "1-1"
        )
        exact_score_prob = safe_num(
            row.get("final_confidence", row.get("most_likely_prob", 0.0))
        )

        # Context-aware result lean:
        # If the representative exact score is a draw but one team narrowly has
        # the highest aggregate W/D/L probability, present the more intuitive
        # double-chance interpretation (team or draw) rather than a seemingly
        # contradictory single-team win label.
        try:
            score_home, score_away = [
                int(part.strip()) for part in display_score.split("-", 1)
            ]
            score_is_draw = (score_home == score_away)
        except Exception:
            score_is_draw = False

        raw_outcomes = [
            (f"{home} Win", final_hw, "home"),
            ("Draw", final_dr, "draw"),
            (f"{away} Win", final_aw, "away"),
        ]
        raw_outcome_label, raw_outcome_confidence, raw_outcome_side = max(
            raw_outcomes,
            key=lambda x: x[1],
        )

        if score_is_draw and raw_outcome_side == "home":
            predicted_outcome_label = f"{home} or Draw"
            outcome_confidence = min(100.0, final_hw + final_dr)
            outcome_type_label = "Double-Chance Probability"
        elif score_is_draw and raw_outcome_side == "away":
            predicted_outcome_label = f"{away} or Draw"
            outcome_confidence = min(100.0, final_aw + final_dr)
            outcome_type_label = "Double-Chance Probability"
        else:
            predicted_outcome_label = raw_outcome_label
            outcome_confidence = raw_outcome_confidence
            outcome_type_label = "Outcome Confidence"

        # Monte Carlo diagnostic only.
        sim_hw = safe_num(row.get("sim_home_win_prob"))
        sim_dr = safe_num(row.get("sim_draw_prob"))
        sim_aw = safe_num(row.get("sim_away_win_prob"))
        sim_h_cs = safe_num(row.get("sim_home_cs_prob"))
        sim_a_cs = safe_num(row.get("sim_away_cs_prob"))

        conditional_sim_scores = [
            (row.get("conditional_sim_top1_score"), safe_num(row.get("conditional_sim_top1_prob"))),
            (row.get("conditional_sim_top2_score"), safe_num(row.get("conditional_sim_top2_prob"))),
            (row.get("conditional_sim_top3_score"), safe_num(row.get("conditional_sim_top3_prob"))),
        ]
        conditional_analytic_scores = [
            (row.get("conditional_analytic_top1_score"), safe_num(row.get("conditional_analytic_top1_prob"))),
            (row.get("conditional_analytic_top2_score"), safe_num(row.get("conditional_analytic_top2_prob"))),
            (row.get("conditional_analytic_top3_score"), safe_num(row.get("conditional_analytic_top3_prob"))),
        ]

        # Raw overall analytic distribution retained for technical audit.
        analytic_score = str(
            row.get("analytic_most_likely_score")
            or row.get("most_likely_score")
            or display_score
        )
        analytic_score_prob = safe_num(
            row.get("analytic_most_likely_prob", row.get("most_likely_prob", 0.0))
        )
        analytic_hw = safe_num(row.get("analytic_home_win_prob", final_hw))
        analytic_dr = safe_num(row.get("analytic_draw_prob", final_dr))
        analytic_aw = safe_num(row.get("analytic_away_win_prob", final_aw))
        analytic_h_cs = safe_num(row.get("analytic_home_cs_prob", final_h_cs))
        analytic_a_cs = safe_num(row.get("analytic_away_cs_prob", final_a_cs))

        parsed_h2h_list = []
        h2h_home_wins = 0
        h2h_draws = 0
        h2h_away_wins = 0

        if has_h2h:
            h_norm = normalize_team_name(home)
            for _, h_row in h2h_matches.iterrows():
                row_h_raw = str(h_row.get('home_team', ''))
                row_a_raw = str(h_row.get('away_team', ''))
                r_h_norm = normalize_team_name(row_h_raw)
                h_team_is_home = (h_norm in r_h_norm) or (r_h_norm in h_norm)

                h_goals = int(safe_num(h_row.get('home_score', h_row.get('team_h_score', 0))))
                a_goals = int(safe_num(h_row.get('away_score', h_row.get('team_a_score', 0))))
                date_str = str(
                    h_row.get('date', h_row.get('match_date', h_row.get('season', 'Past Match')))
                )

                parsed_h2h_list.append({
                    'home_team': row_h_raw,
                    'away_team': row_a_raw,
                    'home_score': h_goals,
                    'away_score': a_goals,
                    'date': date_str
                })

                if h_team_is_home:
                    if h_goals > a_goals:
                        h2h_home_wins += 1
                    elif h_goals == a_goals:
                        h2h_draws += 1
                    else:
                        h2h_away_wins += 1
                else:
                    if a_goals > h_goals:
                        h2h_home_wins += 1
                    elif a_goals == h_goals:
                        h2h_draws += 1
                    else:
                        h2h_away_wins += 1

        summary_confidence_label = (
            "Double-Chance Probability"
            if outcome_type_label == "Double-Chance Probability"
            else "Outcome Confidence"
        )
        summary = (
            f"⚽ **{home}** vs **{away}** — Score: **{display_score}**  \n"
            f"(Exact Score Probability: **{exact_score_prob:.1f}%** · "
            f"{summary_confidence_label}: **{outcome_confidence:.1f}%**)"
        )

        with fixture_card.expander(summary):
            # Keep the open state focused on the actual prediction. Deeper
            # diagnostics remain available below in collapsed disclosures.
            st.markdown("### 🎯 Final Calibrated Prediction")

            confidence_label = (
                "Double-Chance"
                if outcome_type_label == "Double-Chance Probability"
                else "Outcome Confidence"
            )

            summary_cards = [
                ("Predicted Score", display_score),
                ("Exact Score Probability", f"{exact_score_prob:.1f}%"),
                ("Result Lean", predicted_outcome_label),
                (confidence_label, f"{outcome_confidence:.1f}%"),
            ]
            summary_html = "".join(
                '<div class="fixture-key-card">'
                f'<div class="fixture-key-label">{html.escape(str(label))}</div>'
                f'<div class="fixture-key-value">{html.escape(str(value))}</div>'
                '</div>'
                for label, value in summary_cards
            )
            st.markdown(
                f'<div class="fixture-key-grid">{summary_html}</div>',
                unsafe_allow_html=True,
            )

            outcome_items = [
                (f"{home} Win", final_hw),
                ("Draw", final_dr),
                (f"{away} Win", final_aw),
            ]
            outcome_html = "".join(
                '<div class="fixture-prob-item">'
                f'<div class="fixture-prob-label">{html.escape(str(label))}</div>'
                f'<div class="fixture-prob-value">{prob:.1f}%</div>'
                '</div>'
                for label, prob in outcome_items
            )
            st.markdown(
                f'<div class="fixture-prob-strip">{outcome_html}</div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                '<div class="fixture-secondary-line">'
                f'<strong>Clean sheets:</strong> {html.escape(home)} {final_h_cs:.1f}%'
                f' &nbsp;·&nbsp; {html.escape(away)} {final_a_cs:.1f}%'
                f'<br><strong>Expected goals:</strong> '
                f'{safe_num(row.get("predicted_home_xg")):.2f} – '
                f'{safe_num(row.get("predicted_away_xg")):.2f}'
                '</div>',
                unsafe_allow_html=True,
            )

            # Market detail is useful, but not part of the first-glance mobile view.
            if (
                market_hw > 0 or market_dr > 0 or market_aw > 0
                or adaptive_market_weight > 0 or adaptive_model_weight > 0
            ):
                with st.expander("📊 Market & model detail", expanded=False):
                    if market_hw > 0 or market_dr > 0 or market_aw > 0:
                        st.write(
                            f"**Market:** {home} {market_hw:.1f}% · "
                            f"Draw {market_dr:.1f}% · "
                            f"{away} {market_aw:.1f}%"
                        )
                        st.write(
                            f"**Model edge:** {home} {final_hw - market_hw:+.1f} pp · "
                            f"Draw {final_dr - market_dr:+.1f} pp · "
                            f"{away} {final_aw - market_aw:+.1f} pp"
                        )

                    if adaptive_market_weight > 0 or adaptive_model_weight > 0:
                        market_pct = (
                            adaptive_market_weight * 100.0
                            if adaptive_market_weight <= 1.0
                            else adaptive_market_weight
                        )
                        model_pct = (
                            adaptive_model_weight * 100.0
                            if adaptive_model_weight <= 1.0
                            else adaptive_model_weight
                        )
                        reason_label = adaptive_weight_reason.replace("_", " ").strip().title()
                        disagreement_label = "Yes" if market_model_disagreement else "No"

                        st.caption(
                            f"Evidence-aware blend: Market {market_pct:.1f}% · "
                            f"Football model {model_pct:.1f}% · "
                            f"Model/market disagreement: {disagreement_label} · "
                            f"Internal signal consistency: "
                            f"{internal_signal_consistency * 100.0:.0f}% · "
                            f"Reason: {reason_label}"
                        )

            with st.expander("🛡️ Clean-sheet calibration", expanded=False):
                cs_col1, cs_col2 = st.columns(2)
                with cs_col1:
                    st.markdown(f"**{home}**")
                    st.write(
                        f"Raw **{home_cs_raw:.1f}%** → "
                        f"Target **{home_cs_target:.1f}%** → "
                        f"Final **{final_h_cs:.1f}%**"
                    )
                    st.caption(
                        f"Live-evidence authority: "
                        f"{home_cs_live_authority * 100.0:.1f}%"
                    )

                with cs_col2:
                    st.markdown(f"**{away}**")
                    st.write(
                        f"Raw **{away_cs_raw:.1f}%** → "
                        f"Target **{away_cs_target:.1f}%** → "
                        f"Final **{final_a_cs:.1f}%**"
                    )
                    st.caption(
                        f"Live-evidence authority: "
                        f"{away_cs_live_authority * 100.0:.1f}%"
                    )

                st.caption(f"Distribution engine: `{distribution_family}`")

            # Everything below is diagnostic/audit material. It stays available,
            # but no longer dominates the expanded fixture on a phone.
            with st.expander(
                "🧪 Diagnostics: score checks, Monte Carlo & H2H",
                expanded=False,
            ):
                sim_n_val = int(safe_num(row.get('sim_n'), 10000))

                st.markdown(
                    """
                    **How the headline score is selected**

                    **1. Result first** — the final H/D/A distribution chooses the result type.

                    **2. Score check** — Monte Carlo and the analytical model are compared only within that selected result.

                    **3. Headline score** — the strongest-supported scoreline inside that result becomes the displayed prediction.

                    *The raw overall mode below is only the most likely single score cell before result conditioning, so it may differ from the final headline.*
                    """
                )

                st.markdown(f"**Monte Carlo check** · {sim_n_val:,} runs")
                st.markdown(
                    f"Top scorelines **within the selected result: {predicted_outcome_label}**"
                )
                for idx, (score, prob) in enumerate(
                    conditional_sim_scores,
                    start=1,
                ):
                    if score:
                        marker = " ← selected headline" if str(score) == display_score else ""
                        st.write(
                            f"{idx}. **{score}** — {prob:.1f}%{marker}"
                        )

                st.write(
                    f"Simulated result distribution: {home} {sim_hw:.1f}% · "
                    f"Draw {sim_dr:.1f}% · {away} {sim_aw:.1f}%"
                )
                st.caption(
                    f"Simulated clean sheets: {home} {sim_h_cs:.1f}% · "
                    f"{away} {sim_a_cs:.1f}%"
                )

                st.markdown("---")
                st.markdown("**Analytical check**")
                st.markdown(
                    f"Top scorelines **within the selected result: {predicted_outcome_label}**"
                )
                for idx, (score, prob) in enumerate(
                    conditional_analytic_scores,
                    start=1,
                ):
                    if score:
                        marker = " ← selected headline" if str(score) == display_score else ""
                        st.write(
                            f"{idx}. **{score}** — {prob:.1f}%{marker}"
                        )

                with st.expander(
                    "Technical: overall score distribution before result conditioning",
                    expanded=False,
                ):
                    st.write(
                        f"Most likely single score cell overall: **{analytic_score}** — "
                        f"{analytic_score_prob:.1f}%"
                    )
                    st.write(
                        f"Overall analytical result distribution: "
                        f"{home} {analytic_hw:.1f}% · "
                        f"Draw {analytic_dr:.1f}% · "
                        f"{away} {analytic_aw:.1f}%"
                    )
                    st.caption(
                        "This is not a separate final prediction. A score such as 1-1 "
                        "can be the most likely individual cell even when all home-win "
                        "scorelines combined have the highest total probability."
                    )
                    st.caption(
                        f"Raw clean sheets: {home} {analytic_h_cs:.1f}% · "
                        f"{away} {analytic_a_cs:.1f}%"
                    )

                st.markdown("---")
                st.markdown(
                    f"**Historical head-to-head** · N={len(parsed_h2h_list)}"
                )
                if parsed_h2h_list:
                    st.write(
                        f"{home} wins {h2h_home_wins} · "
                        f"Draws {h2h_draws} · "
                        f"{away} wins {h2h_away_wins}"
                    )
                    for item in parsed_h2h_list:
                        st.caption(
                            f"• `{item['date']}` — {item['home_team']} "
                            f"{item['home_score']}-{item['away_score']} "
                            f"{item['away_team']}"
                        )
                else:
                    st.caption("No historical H2H records available.")

                st.markdown("---")
                st.markdown("**How to read the two confidence numbers**")
                if outcome_type_label == "Double-Chance Probability":
                    st.write(
                        f"**{outcome_confidence:.1f}%** is the combined probability "
                        f"of **{predicted_outcome_label}**."
                    )
                    st.caption(
                        f"Highest individual 1X2 outcome: "
                        f"{raw_outcome_label} {raw_outcome_confidence:.1f}%."
                    )
                else:
                    st.write(
                        f"**Outcome confidence {outcome_confidence:.1f}%** = "
                        f"probability of {predicted_outcome_label}."
                    )

                st.write(
                    f"**Exact score probability {exact_score_prob:.1f}%** = "
                    f"probability of the displayed **{display_score}** scoreline."
                )
else:
    fixture_card.info("No fixture predictions available yet.")
