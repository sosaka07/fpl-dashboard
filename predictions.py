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
from utils.ui import load_css
from utils.theme import visual_theme_page_stylesheet

# --- 1. MUST BE FIRST STREAMLIT COMMAND ---
st.set_page_config(
    page_title="FPL xP Predictive Dashboard",
    page_icon="⚽",
    layout="wide"
)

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

    # Columns already present in player_df should not be duplicated
    # unnecessarily by the merge.
    overlap_cols = [
        c for c in score_df.columns
        if c in player_df.columns
        and c not in ['_player_key']
    ]

    if overlap_cols:
        score_df = score_df.drop(columns=overlap_cols)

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

# --- Compact Performance Snapshot ---
st.subheader("🏆 Performance Snapshot")

best_pick_name = "N/A"
best_pick_xp = None

if not player_df.empty and 'predicted_xP' in player_df.columns:
    sort_cols = [c for c in ['predicted_xP', 'starts', 'avg_mins'] if c in player_df.columns]
    top_player = player_df.sort_values(
        by=sort_cols,
        ascending=[False] * len(sort_cols),
    ).head(1)
    if not top_player.empty:
        p0 = top_player.iloc[0]
        best_pick_name = str(p0.get('web_name', 'N/A'))
        best_pick_xp = safe_num(p0.get('predicted_xP', 0.0))

featured_match = "Pending Data"
featured_detail = "Awaiting fixture prediction"

if not fixture_df.empty:
    next_fix = fixture_df.iloc[0]
    score_pred = (
        next_fix.get('final_predicted_score')
        or next_fix.get('most_likely_score')
        or '1-1'
    )
    score_prob = safe_num(
        next_fix.get(
            'final_confidence',
            next_fix.get('most_likely_prob', 0.0),
        )
    )

    home_prob = safe_num(next_fix.get('home_win_prob'))
    draw_prob = safe_num(next_fix.get('draw_prob'))
    away_prob = safe_num(next_fix.get('away_win_prob'))

    raw_featured = [
        (str(next_fix.get('home_team', 'Home')), home_prob, "home"),
        ("Draw", draw_prob, "draw"),
        (str(next_fix.get('away_team', 'Away')), away_prob, "away"),
    ]
    outcome_label, outcome_prob, outcome_side = max(
        raw_featured,
        key=lambda x: x[1],
    )

    try:
        featured_h, featured_a = [
            int(part.strip())
            for part in str(score_pred).split("-", 1)
        ]
        featured_score_is_draw = featured_h == featured_a
    except Exception:
        featured_score_is_draw = False

    if featured_score_is_draw and outcome_side == "home":
        outcome_label = f"{next_fix.get('home_team', 'Home')} or Draw"
        outcome_prob = min(100.0, home_prob + draw_prob)
    elif featured_score_is_draw and outcome_side == "away":
        outcome_label = f"{next_fix.get('away_team', 'Away')} or Draw"
        outcome_prob = min(100.0, away_prob + draw_prob)

    featured_match = (
        f"{next_fix.get('home_team', 'Home')} vs "
        f"{next_fix.get('away_team', 'Away')}"
    )
    featured_detail = (
        f"{score_pred} · {score_prob:.1f}% exact · "
        f"{outcome_label} {outcome_prob:.1f}%"
    )

best_pick_detail = (
    f"{best_pick_xp:.2f} xP"
    if best_pick_xp is not None
    else "No prediction"
)

st.markdown(
    """
<style>
.performance-snapshot-grid {
    display: grid;
    grid-template-columns: 1fr 1.7fr 0.85fr;
    gap: 10px;
    margin: 4px 0 2px;
}
.performance-snapshot-card {
    border: 2px solid var(--fpl-border);
    box-shadow: 2px 2px 0 var(--fpl-border);
    background: var(--fpl-card);
    padding: 10px 12px;
    min-width: 0;
}
.performance-snapshot-label {
    color: #676761;
    font-size: 0.72rem;
    font-weight: 800;
    line-height: 1.05;
    margin-bottom: 5px;
    text-transform: uppercase;
}
.performance-snapshot-value {
    color: var(--fpl-text);
    font-size: 1.02rem;
    font-weight: 900;
    line-height: 1.15;
    overflow-wrap: anywhere;
}
.performance-snapshot-detail {
    color: #55554f;
    font-size: 0.78rem;
    font-weight: 700;
    line-height: 1.25;
    margin-top: 4px;
}
.performance-snapshot-card.freshness-card .performance-snapshot-value {
    font-size: 1.12rem;
    letter-spacing: 0.01em;
}
.performance-snapshot-card.freshness-card .performance-snapshot-detail {
    font-size: 0.82rem;
    font-weight: 800;
}
@media (max-width: 640px) {
    .performance-snapshot-grid {
        grid-template-columns: 1fr 1fr;
        gap: 7px;
    }
    .performance-snapshot-card {
        padding: 8px 9px;
    }
    .performance-snapshot-card.featured {
        grid-column: 1 / -1;
        grid-row: 2;
    }
    .performance-snapshot-label {
        font-size: 0.58rem;
        margin-bottom: 3px;
    }
    .performance-snapshot-value {
        font-size: 0.86rem;
    }
    .performance-snapshot-detail {
        font-size: 0.67rem;
        margin-top: 2px;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

snapshot_html = (
    '<div class="performance-snapshot-grid">'
    '<div class="performance-snapshot-card">'
    '<div class="performance-snapshot-label">Best Pick</div>'
    f'<div class="performance-snapshot-value">{html.escape(best_pick_name)}</div>'
    f'<div class="performance-snapshot-detail">{html.escape(best_pick_detail)}</div>'
    '</div>'
    '<div class="performance-snapshot-card featured">'
    '<div class="performance-snapshot-label">Featured Match</div>'
    f'<div class="performance-snapshot-value">{html.escape(featured_match)}</div>'
    f'<div class="performance-snapshot-detail">{html.escape(featured_detail)}</div>'
    '</div>'
    '<div class="performance-snapshot-card freshness-card">'
    '<div class="performance-snapshot-label">FPL Data</div>'
    f'<div class="performance-snapshot-value">{html.escape(fpl_data_refresh_text)}</div>'
    '<div class="performance-snapshot-detail">Last updated</div>'
    '</div>'
    '</div>'
)

st.markdown(snapshot_html, unsafe_allow_html=True)

st.divider()

# --- Sidebar Filters ---
st.sidebar.header("🔍 Filter Players")

if not player_df.empty and 'position' in player_df.columns:
    available_positions = sorted(list(set([str(p) for p in player_df['position'] if pd.notna(p)])))
    selected_pos = st.sidebar.selectbox("Position", ["ALL"] + available_positions)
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
player_card = st.container(border=True)
player_card.markdown(
    '<span class="predictions-rankings-marker" aria-hidden="true"></span>',
    unsafe_allow_html=True,
)
player_card.subheader("📊 Player Expected Points Rankings")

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
        <script>
            document.addEventListener("DOMContentLoaded", () => {{
                const table = document.querySelector('table.neo-table');
                if (!table) return;
                
                const tbody = table.querySelector('tbody') || table;
                const rows = Array.from(tbody.querySelectorAll('tr')).filter(r => !r.querySelector('th'));
                
                rows.forEach((row, idx) => row.setAttribute('data-orig-index', idx));
                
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

        summary = (
            f"⚽ **{home}** vs **{away}** — Score: **{display_score}** "
            f"(Exact Score Probability: {exact_score_prob:.1f}% · "
            f"{outcome_type_label}: {outcome_confidence:.1f}%)"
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