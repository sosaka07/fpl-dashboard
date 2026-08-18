import json
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import Bounds, LinearConstraint, milp

# Configurable maximum available Gameweeks in the dataset
TOTAL_GAMEWEEKS = 5

# Page Setup
st.set_page_config(
    page_title="Optimal Team | FIFA World Cup Fantasy Predictor",
    page_icon="⚽",
    layout="wide"
)

# --- Dynamic External CSS Loader & Pitch Styles ---
def load_css(file_name="style.css"):
    try:
        with open(file_name, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass

load_css("style.css")

# Responsive & Scaled CSS for Pitch & Bench Visualizer
st.markdown("""
<style>
/* Pitch Container - Balanced Outer Container Width */
.fpl-pitch-container {
    background: linear-gradient(180deg, #1b5e20 0%, #2e7d32 50%, #1b5e20 100%);
    border: 3px solid #111111;
    border-radius: 12px;
    padding: 30px 16px;
    box-shadow: 6px 6px 0px #111111;
    margin: 0 auto 25px auto;
    width: 100%;
    max-width: 950px;
    display: flex;
    flex-direction: column;
    gap: 20px;
    align-items: center;
    position: relative;
    box-sizing: border-box;
}

/* Pitch Field Middle Line */
.fpl-pitch-container::before {
    content: "";
    position: absolute;
    top: 50%;
    left: 0;
    right: 0;
    height: 2px;
    background: rgba(255, 255, 255, 0.25);
    pointer-events: none;
}

/* Rows for Position Lines - Prevents Card Wrapping for 5-Midfielder/Defender Lines */
.pitch-row {
    display: flex;
    justify-content: center;
    align-items: center;
    flex-wrap: nowrap;
    gap: 8px;
    width: 100%;
    z-index: 1;
}

/* Scaled Player Cards */
.player-card, .player-card-bench {
    background-color: #ffffff;
    border: 2.5px solid #111111;
    border-radius: 8px;
    box-shadow: 3px 3px 0px #111111;
    padding: 6px 8px;
    text-align: center;
    width: 155px;
    box-sizing: border-box;
    flex-shrink: 1;
}

.player-card-bench {
    background-color: #f0f0ec;
}

.player-name {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 800;
    font-size: 0.88rem;
    color: #111111;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    line-height: 1.2;
}

.player-pos-team {
    font-size: 0.70rem;
    font-weight: 700;
    color: #444444;
    text-transform: uppercase;
    margin-bottom: 3px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Multi-GW Breakdown Box */
.gw-breakdown-box {
    background-color: #f4f4f0;
    border: 1px solid #d0d0c8;
    border-radius: 4px;
    padding: 3px 4px;
    font-size: 0.65rem;
    font-weight: 700;
    color: #222222;
    margin-bottom: 4px;
    line-height: 1.3;
}

/* Player Stat Badge */
.player-badge {
    background-color: #111111 !important;
    border-radius: 5px;
    padding: 3px 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.75rem;
    font-weight: 800;
}

.badge-cost {
    color: #ffffff !important;
}

.badge-xp {
    color: #00ff87 !important;
}

/* Bench Dugout Box */
.fpl-bench-container {
    background-color: #e2e2dc;
    border: 3px solid #111111;
    border-radius: 12px;
    padding: 16px 12px;
    box-shadow: 6px 6px 0px #111111;
    margin: 0 auto 25px auto;
    width: 100%;
    max-width: 950px;
    display: flex;
    justify-content: center;
    flex-wrap: wrap;
    gap: 12px;
    box-sizing: border-box;
}

/* Tablet / Mobile Adjustments */
@media (max-width: 900px) {
    .fpl-pitch-container,
    .fpl-bench-container {
        max-width: 100%;
        padding: 16px 8px;
        gap: 12px;
        box-shadow: 4px 4px 0px #111111;
    }

    /* Never wrap formation lines. A 3-5-2 must visually remain 3 / 5 / 2. */
    .pitch-row {
        flex-wrap: nowrap;
        gap: 5px;
        justify-content: center;
    }

    .player-card {
        width: auto;
        min-width: 0;
        max-width: 145px;
        flex: 1 1 0;
    }

    /* Bench is always a single horizontal row of four cards. */
    .fpl-bench-container {
        flex-wrap: nowrap;
        gap: 7px;
    }

    .player-card-bench {
        width: calc(25% - 6px);
        min-width: 0;
        max-width: none;
        flex: 1 1 0;
    }
}

@media (max-width: 640px) {
    .fpl-pitch-container {
        padding: 12px 5px;
        gap: 14px;
        border-width: 2px;
        box-shadow: 3px 3px 0px #111111;
    }

    .fpl-bench-container {
        padding: 10px 5px;
        gap: 4px;
        border-width: 2px;
        box-shadow: 3px 3px 0px #111111;
        display: flex;
        flex-direction: row;
        flex-wrap: nowrap;
        align-items: stretch;
        justify-content: center;
    }

    /* Keep every positional line on one row and space it like the official
       FPL pitch: 1 GK centred, 2/3/4/5 outfield players evenly distributed. */
    .pitch-row {
        flex-wrap: nowrap;
        gap: 0;
        justify-content: space-evenly;
        width: 100%;
    }

    /* IMPORTANT: every starting-XI card has the SAME width/height footprint.
       Five midfielders still fit across the phone, while rows with fewer players
       naturally spread out instead of stretching into oversized cards. */
    .player-card {
        width: 18.2%;
        min-width: 0;
        max-width: none;
        flex: 0 0 18.2%;
        padding: 4px 3px;
        border-width: 2px;
        box-shadow: 2px 2px 0px #111111;
        min-height: 92px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }

    /* Four bench players, one line. */
    .player-card-bench,
    .fpl-bench-container .player-card-bench {
        width: calc(25% - 3px);
        min-width: 0;
        max-width: none;
        flex: 1 1 0;
        padding: 4px 3px;
        border-width: 2px;
        box-shadow: 2px 2px 0px #111111;
    }

    .player-name {
        font-size: 0.62rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        line-height: 1.1;
    }

    .player-pos-team {
        font-size: 0.48rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-bottom: 2px;
    }

    .gw-breakdown-box {
        font-size: 0.45rem;
        padding: 2px 1px;
        line-height: 1.15;
        white-space: normal;
        overflow-wrap: normal;
        word-break: normal;
        margin-bottom: 3px;
    }

    .player-badge {
        padding: 2px 2px;
        font-size: 0.49rem;
        gap: 2px;
    }

    /* Bench text needs to be even tighter because four cards share one row. */
    .player-card-bench .player-name {
        font-size: 0.58rem;
    }

    .player-card-bench .player-pos-team {
        font-size: 0.43rem;
    }

    .player-card-bench .gw-breakdown-box {
        font-size: 0.40rem;
    }

    .player-card-bench .player-badge {
        font-size: 0.44rem;
    }
}

@media (max-width: 380px) {
    .fpl-pitch-container,
    .fpl-bench-container {
        padding-left: 3px;
        padding-right: 3px;
    }

    .pitch-row,
    .fpl-bench-container {
        gap: 2px;
    }

    .player-card {
        width: 18.0%;
        flex: 0 0 18.0%;
        min-width: 0;
        min-height: 88px;
        padding: 3px 2px;
    }

    .player-card-bench,
    .fpl-bench-container .player-card-bench {
        min-width: 0;
        padding: 3px 2px;
    }

    .player-name {
        font-size: 0.57rem;
    }

    .player-pos-team {
        font-size: 0.43rem;
    }

    .gw-breakdown-box {
        font-size: 0.40rem;
    }

    .player-badge {
        font-size: 0.43rem;
    }
}

</style>
""", unsafe_allow_html=True)

POS_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

# Navigation link matching app structure
st.page_link("app.py", label="Back to Main Dashboard", icon="🏠")

st.title("⚽ Interactive Squad Builder & Optimizer")
st.markdown("Automated squad optimization using Mixed-Integer Linear Programming (MILP) balanced against budget, position, and multi-gameweek horizons.")

# --- HELPER FUNCTIONS FOR MILP OPTIMIZATION ---

def normalize_position(p):
    pos = p.get('element_type') or p.get('position') or p.get('pos') or p.get('element_type_name')
    try:
        val = int(pos)
        if val in [1, 2, 3, 4]:
            return val
    except (ValueError, TypeError):
        pass
    
    pos_str = str(pos).upper().strip()
    mapping = {
        'GKP': 1, 'GK': 1, 'GOALKEEPER': 1,
        'DEF': 2, 'DEFENDER': 2,
        'MID': 3, 'MIDFIELDER': 3,
        'FWD': 4, 'FORWARD': 4, 'ATTACKER': 4
    }
    return mapping.get(pos_str, None)

def extract_gw_xp_map(p, target_gws):
    """
    Extracts individual predicted xP for every GW in target_gws.
    """
    by_gw_dict = p.get('predicted_xp_by_gw', {}) or {}
    gw_xp_map = {}
    
    for gw in target_gws:
        gw_key = f"GW{gw}"
        val = None
        if isinstance(by_gw_dict, dict) and gw_key in by_gw_dict:
            val = by_gw_dict[gw_key]
        else:
            possible_keys = [f'gw{gw}_xp', f'gw_{gw}_xp', f'gameweek_{gw}_xp', f'gw{gw}_points']
            for k in possible_keys:
                if k in p and p[k] is not None:
                    val = p[k]
                    break

        if val is None:
            val = p.get('predicted_xP') or p.get('predicted_points') or p.get('xP') or 0.0

        try:
            gw_xp_map[gw_key] = max(0.0, float(val))
        except (ValueError, TypeError):
            gw_xp_map[gw_key] = 0.0

    return gw_xp_map

def extract_cost(p):
    cost = p.get('now_cost') or p.get('cost') or p.get('price') or 0
    try:
        val = float(cost)
        if val > 20:
            return int(round(val))
        return int(round(val * 10))
    except (ValueError, TypeError):
        return 50

def extract_team_info(p, dynamic_team_map):
    team_name = p.get('team_name') or p.get('club') or p.get('team_short_name')
    if team_name and not str(team_name).isdigit():
        return str(team_name), str(team_name)

    team_id = p.get('team') or p.get('team_id') or p.get('team_code') or '1'
    str_team_id = str(team_id).strip()

    if str_team_id in dynamic_team_map:
        return str_team_id, dynamic_team_map[str_team_id]

    return str_team_id, "N/A"

@st.cache_data
def load_raw_data():
    """Loads raw json dataset."""
    try:
        with open('fpl_predictions_latest.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return []

def load_all_players(raw_data, target_gws):
    """Normalizes player pool from raw json for selected range of gameweeks."""
    if not raw_data:
        return []

    dynamic_team_map = {}
    if isinstance(raw_data, dict) and 'teams' in raw_data:
        for t in raw_data['teams']:
            tid = t.get('id') or t.get('code')
            tname = t.get('name') or t.get('short_name')
            if tid is not None and tname:
                dynamic_team_map[str(tid)] = str(tname)

    player_iterable = raw_data
    if isinstance(raw_data, dict):
        player_iterable = raw_data.get('elements') or raw_data.get('players') or raw_data.get('predictions') or list(raw_data.values())

    players = []
    seen_ids = set()

    for p in player_iterable:
        if not isinstance(p, dict):
            continue

        pos_id = normalize_position(p)
        if pos_id is None:
            continue
            
        p_id = p.get('id') or p.get('web_name') or p.get('name')
        if p_id in seen_ids:
            continue
        seen_ids.add(p_id)

        team_id, team_name = extract_team_info(p, dynamic_team_map)
        gw_xp_map = extract_gw_xp_map(p, target_gws)
        total_horizon_xp = sum(gw_xp_map.values())
        
        p_copy = dict(p)
        p_copy['id'] = p_id
        p_copy['web_name'] = p.get('web_name') or p.get('name') or 'Player'
        p_copy['element_type'] = pos_id
        p_copy['team_id'] = team_id
        p_copy['team_name'] = team_name
        p_copy['gw_xp_map'] = gw_xp_map
        p_copy['predicted_points'] = round(total_horizon_xp, 2)
        p_copy['now_cost'] = extract_cost(p)
        players.append(p_copy)

    return players

def solve_optimal_squad(players, locked_player_ids=None):
    if locked_player_ids is None:
        locked_player_ids = []

    n = len(players)
    if n == 0:
        return None, "No players available for the selected Gameweek horizon."

    xp = np.array([p['predicted_points'] for p in players])
    cost = np.array([p['now_cost'] for p in players])

    # Tie-breaking cost penalty
    adjusted_objective = xp - (cost * 0.001)

    is_gkp = np.array([1 if p['element_type'] == 1 else 0 for p in players])
    is_def = np.array([1 if p['element_type'] == 2 else 0 for p in players])
    is_mid = np.array([1 if p['element_type'] == 3 else 0 for p in players])
    is_fwd = np.array([1 if p['element_type'] == 4 else 0 for p in players])

    teams = sorted(list(set(p['team_id'] for p in players)))
    team_constraints = [np.array([1 if p['team_id'] == t else 0 for p in players]) for t in teams]

    A = np.vstack([
        np.ones(n),
        is_gkp,
        is_def,
        is_mid,
        is_fwd,
        cost,
        *team_constraints
    ])

    lb = np.array([15, 2, 5, 5, 3, 0] + [0] * len(teams))
    ub = np.array([15, 2, 5, 5, 3, 1000] + [3] * len(teams))

    constraints = LinearConstraint(A, lb, ub)
    integrality = np.ones(n)
    
    lower_bounds = np.zeros(n)
    upper_bounds = np.ones(n)
    locked_set = set(locked_player_ids)
    
    for i, p in enumerate(players):
        if p.get('id') in locked_set or p.get('web_name') in locked_set:
            lower_bounds[i] = 1.0

    bounds = Bounds(lower_bounds, upper_bounds)
    res = milp(c=-adjusted_objective, integrality=integrality, bounds=bounds, constraints=constraints)

    if not res.success or res.x is None:
        return None, "Selected combination exceeds budget (£100M) or team/position limits."

    squad_indices = np.where(res.x > 0.5)[0]
    squad = [players[i] for i in squad_indices]

    # Valid FPL formations including 5-2-3
    valid_formations = [(3, 5, 2), (3, 4, 3), (4, 4, 2), (4, 5, 1), (4, 3, 3), (5, 4, 1), (5, 3, 2), (5, 2, 3)]
    s_gkps = [p for p in squad if p['element_type'] == 1]
    s_defs = [p for p in squad if p['element_type'] == 2]
    s_mids = [p for p in squad if p['element_type'] == 3]
    s_fwds = [p for p in squad if p['element_type'] == 4]

    starting_gkp = max(s_gkps, key=lambda x: x['predicted_points'])
    bench_gkp = [g for g in s_gkps if g != starting_gkp][0]

    max_xi_xp = -1
    best_xi, best_bench, best_formation_str = [], [], ""

    for d_count, m_count, f_count in valid_formations:
        top_defs = sorted(s_defs, key=lambda x: x['predicted_points'], reverse=True)[:d_count]
        top_mids = sorted(s_mids, key=lambda x: x['predicted_points'], reverse=True)[:m_count]
        top_fwds = sorted(s_fwds, key=lambda x: x['predicted_points'], reverse=True)[:f_count]

        current_xi = [starting_gkp] + top_defs + top_mids + top_fwds
        current_xp = sum(p['predicted_points'] for p in current_xi)

        if current_xp > max_xi_xp:
            max_xi_xp = current_xp
            best_xi = current_xi
            best_formation_str = f"{d_count}-{m_count}-{f_count}"
            
            rem_squad = [p for p in squad if p not in current_xi and p != bench_gkp]
            rem_squad = sorted(rem_squad, key=lambda x: x['predicted_points'], reverse=True)
            best_bench = [bench_gkp] + rem_squad[:3]

    return {
        "formation": best_formation_str,
        "total_xp": round(max_xi_xp, 2),
        "squad_cost": round(sum(p['now_cost'] for p in squad) / 10.0, 1),
        "starting_xi": best_xi,
        "bench": best_bench
    }, None

# Card HTML Generator
def generate_card_html(p, target_gws, is_bench=False):
    pos_str = POS_MAP.get(p.get('element_type'), 'MID')
    cost_val = p['now_cost'] / 10.0 if p['now_cost'] > 20 else p['now_cost']
    card_class = "player-card-bench" if is_bench else "player-card"
    
    gw_map = p.get('gw_xp_map', {})
    gw_items = [f"GW{gw}: {gw_map.get(f'GW{gw}', 0.0):.1f}" for gw in target_gws]
    gw_breakdown_str = " | ".join(gw_items)
    
    return f"""
    <div class="{card_class}">
        <div class="player-name">{p['web_name']}</div>
        <div class="player-pos-team">{pos_str} • {p.get('team_name', 'N/A')}</div>
        <div class="gw-breakdown-box">{gw_breakdown_str}</div>
        <div class="player-badge">
            <span class="badge-cost">£{cost_val:.1f}M</span>
            <span class="badge-xp">{p['predicted_points']:.1f} xP</span>
        </div>
    </div>
    """

# Render Pitch Visualizer
def render_pitch_visualizer(starting_xi, bench, target_gws):
    if not starting_xi:
        return

    gkp = [p for p in starting_xi if p['element_type'] == 1]
    defs = [p for p in starting_xi if p['element_type'] == 2]
    mids = [p for p in starting_xi if p['element_type'] == 3]
    fwds = [p for p in starting_xi if p['element_type'] == 4]

    st.subheader("FC Pitch Visualizer")
    
    gkp_html = "".join([generate_card_html(p, target_gws) for p in gkp])
    defs_html = "".join([generate_card_html(p, target_gws) for p in defs])
    mids_html = "".join([generate_card_html(p, target_gws) for p in mids])
    fwds_html = "".join([generate_card_html(p, target_gws) for p in fwds])

    pitch_html = f"""
    <div class="fpl-pitch-container">
        <div class="pitch-row">{gkp_html}</div>
        <div class="pitch-row">{defs_html}</div>
        <div class="pitch-row">{mids_html}</div>
        <div class="pitch-row">{fwds_html}</div>
    </div>
    """
    st.markdown(pitch_html, unsafe_allow_html=True)

    st.subheader("🪑 Bench")
    bench_html_cards = "".join([generate_card_html(p, target_gws, is_bench=True) for p in bench])
    bench_wrapper = f"""
    <div class="fpl-bench-container">
        {bench_html_cards}
    </div>
    """
    st.markdown(bench_wrapper, unsafe_allow_html=True)

# Data Processing & Sidebar Filter
raw_data = load_raw_data()

if not raw_data:
    st.error("🚫 Pipeline Error: Player predictions file `fpl_predictions_latest.json` is missing or invalid.")
    st.stop()

# Gameweek Selection Dropdowns
st.sidebar.header("🗓️ Gameweek Horizon Range")

start_gw = st.sidebar.selectbox(
    "Start Gameweek:",
    options=list(range(1, TOTAL_GAMEWEEKS + 1)),
    format_func=lambda x: f"Gameweek {x}",
    index=0
)

max_allowed_horizon = TOTAL_GAMEWEEKS - start_gw + 1
horizon_length = st.sidebar.selectbox(
    "Optimization Horizon (Weeks):",
    options=list(range(1, max_allowed_horizon + 1)),
    format_func=lambda x: f"{x} Gameweek{'s' if x > 1 else ''}",
    index=min(2, max_allowed_horizon - 1)
)

target_gws = list(range(start_gw, start_gw + horizon_length))
gw_range_label = f"GW{target_gws[0]}" if len(target_gws) == 1 else f"GW{target_gws[0]} - GW{target_gws[-1]}"

st.sidebar.info(f"Active Optimization Horizon: **{gw_range_label}**")

# Load players corresponding to the active gameweek selection
all_players = load_all_players(raw_data, target_gws)

if not all_players:
    st.error("🚫 No player data found for the selected Gameweek horizon.")
    st.stop()

# Re-optimize squad when switching gameweeks or initialize session state
active_state_key = f"{start_gw}_{horizon_length}"
if "squad_data" not in st.session_state or st.session_state.get("active_gw_key") != active_state_key:
    st.session_state.active_gw_key = active_state_key
    st.session_state.squad_data, _ = solve_optimal_squad(all_players, [])

st.divider()

# --- MAIN AREA: PLAYER SELECTION SECTION ---
selection_card = st.container(border=True)
selection_card.subheader("📌 Lock In Key Players")
selection_card.write(f"Search and lock mandatory players for **{gw_range_label}**. Auto-Fill will complete the rest within budget constraints.")

# Explicit, unique string mappings for selections
gkps_opts = {f"{p['web_name']} ({p['team_name']} - £{p['now_cost']/10}M)": p['id'] for p in all_players if p['element_type'] == 1}
defs_opts = {f"{p['web_name']} ({p['team_name']} - £{p['now_cost']/10}M)": p['id'] for p in all_players if p['element_type'] == 2}
mids_opts = {f"{p['web_name']} ({p['team_name']} - £{p['now_cost']/10}M)": p['id'] for p in all_players if p['element_type'] == 3}
fwds_opts = {f"{p['web_name']} ({p['team_name']} - £{p['now_cost']/10}M)": p['id'] for p in all_players if p['element_type'] == 4}

search_options = list(gkps_opts.keys()) + list(defs_opts.keys()) + list(mids_opts.keys()) + list(fwds_opts.keys())

selected_search_labels = selection_card.multiselect(
    "🔍 Quick Search Player Pool (Type name, team, or position):",
    options=search_options,
    placeholder="Search and pick any player..."
)

default_gkps = [lbl for lbl in selected_search_labels if lbl in gkps_opts]
default_defs = [lbl for lbl in selected_search_labels if lbl in defs_opts]
default_mids = [lbl for lbl in selected_search_labels if lbl in mids_opts]
default_fwds = [lbl for lbl in selected_search_labels if lbl in fwds_opts]

col1, col2, col3, col4 = selection_card.columns(4)

with col1:
    selected_gkps = st.multiselect("Goalkeepers", list(gkps_opts.keys()), default=default_gkps)
with col2:
    selected_defs = st.multiselect("Defenders", list(defs_opts.keys()), default=default_defs)
with col3:
    selected_mids = st.multiselect("Midfielders", list(mids_opts.keys()), default=default_mids)
with col4:
    selected_fwds = st.multiselect("Forwards", list(fwds_opts.keys()), default=default_fwds)

# Safely extract IDs for locked constraints
chosen_ids = []
for label in selected_gkps:
    if label in gkps_opts:
        chosen_ids.append(gkps_opts[label])
for label in selected_defs:
    if label in defs_opts:
        chosen_ids.append(defs_opts[label])
for label in selected_mids:
    if label in mids_opts:
        chosen_ids.append(mids_opts[label])
for label in selected_fwds:
    if label in fwds_opts:
        chosen_ids.append(fwds_opts[label])

chosen_ids = list(set(chosen_ids))

if selection_card.button("🚀 Auto-Generate Team", type="primary"):
    with st.spinner("Optimizing squad with locked selections..."):
        result, err = solve_optimal_squad(all_players, chosen_ids)
        if err:
            st.error(err)
        else:
            st.session_state.squad_data = result
            st.success(f"Squad optimized successfully for {gw_range_label}!")

st.divider()

# --- DISPLAY METRICS & VISUALIZER ---
squad_data = st.session_state.get("squad_data")

if squad_data:
    st.subheader(f"🏆 Optimal Squad Summary ({gw_range_label})")
    
    mcol1, mcol2, mcol3 = st.columns(3)
    mcol1.metric("Selected Formation", squad_data.get("formation", "N/A"))
    mcol2.metric(f"Total xP ({gw_range_label})", f"{squad_data.get('total_xp', 0)} xP")
    mcol3.metric("Total Team Cost", f"£{squad_data.get('squad_cost', 0)}M")

    st.divider()

    render_pitch_visualizer(squad_data.get("starting_xi", []), squad_data.get("bench", []), target_gws)