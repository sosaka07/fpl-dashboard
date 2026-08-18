import json
import re
import itertools
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import Bounds, LinearConstraint, milp

# Premier League season boundary. The actual selectable range is detected
# dynamically from predicted_xp_by_gw in fpl_predictions_latest.json.
TOTAL_GAMEWEEKS = 38

# Page Setup
st.set_page_config(
    page_title="Optimal Team | Fantasy Premier League Predictor",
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

# -----------------------------------------------------------------------------
# GAMEWEEK / CHIP-PLANNER HELPERS
# -----------------------------------------------------------------------------
def detect_available_gameweeks(raw_data):
    """Return sorted GW numbers actually present in predicted_xp_by_gw."""
    if not raw_data:
        return []

    player_iterable = raw_data
    if isinstance(raw_data, dict):
        player_iterable = (
            raw_data.get('elements')
            or raw_data.get('players')
            or raw_data.get('predictions')
            or list(raw_data.values())
        )

    found = set()
    for p in player_iterable:
        if not isinstance(p, dict):
            continue
        gw_map = p.get('predicted_xp_by_gw', {}) or {}
        if not isinstance(gw_map, dict):
            continue
        for key in gw_map.keys():
            match = re.fullmatch(r'GW(\d+)', str(key).strip().upper())
            if match:
                gw = int(match.group(1))
                if 1 <= gw <= TOTAL_GAMEWEEKS:
                    found.add(gw)

    return sorted(found)


def player_gw_xp(player, gw):
    """Read one player's xP for one GW without depending on the active UI range."""
    gw_key = f'GW{gw}'

    local_map = player.get('gw_xp_map', {}) or {}
    if isinstance(local_map, dict) and gw_key in local_map:
        try:
            return max(0.0, float(local_map[gw_key]))
        except (TypeError, ValueError):
            pass

    raw_map = player.get('predicted_xp_by_gw', {}) or {}
    if isinstance(raw_map, dict) and gw_key in raw_map:
        try:
            return max(0.0, float(raw_map[gw_key]))
        except (TypeError, ValueError):
            pass

    return 0.0


def choose_best_weekly_xi(squad, gw):
    """
    Pick the highest-xP legal XI from an existing 15-player squad for one GW.
    This is used by Bench Boost, Triple Captain, Free Hit and Wildcard analysis.
    """
    if not squad:
        return [], [], '', 0.0

    gkps = [p for p in squad if p.get('element_type') == 1]
    defs = [p for p in squad if p.get('element_type') == 2]
    mids = [p for p in squad if p.get('element_type') == 3]
    fwds = [p for p in squad if p.get('element_type') == 4]

    if len(gkps) < 2 or len(defs) < 5 or len(mids) < 5 or len(fwds) < 3:
        return [], [], '', 0.0

    starting_gkp = max(gkps, key=lambda p: player_gw_xp(p, gw))
    bench_gkp = [p for p in gkps if p is not starting_gkp][0]

    valid_formations = [
        (3, 5, 2), (3, 4, 3), (4, 4, 2), (4, 5, 1),
        (4, 3, 3), (5, 4, 1), (5, 3, 2), (5, 2, 3),
    ]

    best_xi = []
    best_bench = []
    best_formation = ''
    best_xp = -1.0

    for d_count, m_count, f_count in valid_formations:
        top_defs = sorted(defs, key=lambda p: player_gw_xp(p, gw), reverse=True)[:d_count]
        top_mids = sorted(mids, key=lambda p: player_gw_xp(p, gw), reverse=True)[:m_count]
        top_fwds = sorted(fwds, key=lambda p: player_gw_xp(p, gw), reverse=True)[:f_count]

        xi = [starting_gkp] + top_defs + top_mids + top_fwds
        xi_xp = sum(player_gw_xp(p, gw) for p in xi)

        if xi_xp > best_xp:
            best_xp = xi_xp
            best_xi = xi
            best_formation = f'{d_count}-{m_count}-{f_count}'
            remaining = [p for p in squad if p not in xi and p is not bench_gkp]
            remaining = sorted(remaining, key=lambda p: player_gw_xp(p, gw), reverse=True)
            best_bench = [bench_gkp] + remaining[:3]

    return best_xi, best_bench, best_formation, max(0.0, best_xp)


def players_for_horizon(player_pool, gws):
    """Clone the pool with predicted_points replaced by xP over exactly `gws`."""
    out = []
    for p in player_pool:
        cp = dict(p)
        cp['predicted_points'] = sum(player_gw_xp(p, gw) for gw in gws)
        out.append(cp)
    return out


def evaluate_squad_xi_over_window(squad, gws):
    """Total best-XI xP for a fixed squad across a sequence of GWs."""
    total = 0.0
    for gw in gws:
        _, _, _, xi_xp = choose_best_weekly_xi(squad, gw)
        total += xi_xp
    return total


def chip_strength_score(chip, gain):
    """
    Convert expected chip gain into a readable 0-10 strength score.

    These are generic value scales, NOT hardcoded Gameweeks. They simply put the
    four chips onto a comparable display scale.
    """
    gain = max(0.0, float(gain or 0.0))
    denominators = {
        'Bench Boost': 2.0,       # 20 expected bench points ~= 10/10
        'Triple Captain': 0.8,    # 8 extra captain xP ~= 10/10
        'Free Hit': 1.5,          # +15 one-week xP ~= 10/10
        'Wildcard': 2.0,          # +20 five-week xP ~= 10/10
    }
    return round(min(10.0, gain / denominators.get(chip, 1.0)), 1)


def compute_chip_opportunities(current_squad, full_player_pool, candidate_gws, all_available_gws=None):
    """
    Evaluate every chip in every selected Gameweek using the GENERATED squad.

    Bench Boost:
        Expected gain = xP of the four players who would otherwise be benched.

    Triple Captain:
        Expected gain = one additional copy of the best captain's xP because
        ordinary captaincy already doubles the player's points.

    Free Hit:
        Expected gain = best legal one-week XI from a fresh £100m squad minus
        the best legal XI from the current squad.

    Wildcard:
        Expected gain = best-XI xP from an optimized permanent squad over a
        rolling five-GW window minus the current squad over the same window.

    No chip week is hardcoded. FPL rule restrictions are applied separately.
    """
    opportunities = []
    candidate_gws = sorted(set(int(gw) for gw in candidate_gws if 1 <= int(gw) <= 38))
    if all_available_gws is None:
        all_available_gws = candidate_gws
    all_available_gws = sorted(
        set(int(gw) for gw in all_available_gws if 1 <= int(gw) <= 38)
    )

    for gw in candidate_gws:
        current_xi, current_bench, formation, current_xi_xp = choose_best_weekly_xi(
            current_squad, gw
        )
        if not current_xi:
            continue

        # ------------------------- Bench Boost -------------------------
        bb_gain = sum(player_gw_xp(p, gw) for p in current_bench)
        opportunities.append({
            'gw': gw,
            'chip': 'Bench Boost',
            'gain': round(bb_gain, 2),
            'score': chip_strength_score('Bench Boost', bb_gain),
            'detail': f'Bench projects {bb_gain:.1f} xP',
        })

        # ----------------------- Triple Captain ------------------------
        captain = max(current_xi, key=lambda p: player_gw_xp(p, gw))
        captain_xp = player_gw_xp(captain, gw)
        opportunities.append({
            'gw': gw,
            'chip': 'Triple Captain',
            'gain': round(captain_xp, 2),
            'score': chip_strength_score('Triple Captain', captain_xp),
            'detail': f"{captain.get('web_name', 'Captain')} projects {captain_xp:.1f} xP",
        })

        # --------------------------- Free Hit --------------------------
        if gw != 1:
            one_week_pool = players_for_horizon(full_player_pool, [gw])
            fh_result, _ = solve_optimal_squad(one_week_pool, [])
            if fh_result:
                fh_squad = fh_result.get('starting_xi', []) + fh_result.get('bench', [])
                _, _, _, fh_xi_xp = choose_best_weekly_xi(fh_squad, gw)
                fh_gain = max(0.0, fh_xi_xp - current_xi_xp)
                # Store the actual one-week squad and best XI so the dashboard
                # can explain exactly what the Free Hit recommendation means.
                fh_best_xi, fh_bench, fh_formation, _ = choose_best_weekly_xi(
                    fh_squad,
                    gw,
                )

                opportunities.append({
                    'gw': gw,
                    'chip': 'Free Hit',
                    'gain': round(fh_gain, 2),
                    'score': chip_strength_score('Free Hit', fh_gain),
                    'detail': f'Optimized one-week XI gains {fh_gain:.1f} xP',
                    'recommended_squad': fh_squad,
                    'recommended_xi': fh_best_xi,
                    'recommended_bench': fh_bench,
                    'recommended_formation': fh_formation,
                    'comparison_window': [gw],
                })

        # --------------------------- Wildcard --------------------------
        half_end = 19 if gw <= 19 else 38
        wc_window = [g for g in all_available_gws if gw <= g <= min(half_end, gw + 4)]
        if not wc_window:
            wc_window = [gw]

        wc_pool = players_for_horizon(full_player_pool, wc_window)
        wc_result, _ = solve_optimal_squad(wc_pool, [])
        if wc_result:
            wc_squad = wc_result.get('starting_xi', []) + wc_result.get('bench', [])
            current_window_xp = evaluate_squad_xi_over_window(current_squad, wc_window)
            wc_window_xp = evaluate_squad_xi_over_window(wc_squad, wc_window)
            wc_gain = max(0.0, wc_window_xp - current_window_xp)
            # Store the actual optimized five-GW Wildcard squad. The squad is
            # optimized for the full rolling window, not merely the activation GW.
            opportunities.append({
                'gw': gw,
                'chip': 'Wildcard',
                'gain': round(wc_gain, 2),
                'score': chip_strength_score('Wildcard', wc_gain),
                'detail': (
                    f'+{wc_gain:.1f} xP across '
                    f"GW{wc_window[0]}-GW{wc_window[-1]}"
                ),
                'recommended_squad': wc_squad,
                'recommended_xi': wc_result.get('starting_xi', []),
                'recommended_bench': wc_result.get('bench', []),
                'recommended_formation': wc_result.get('formation', ''),
                'comparison_window': wc_window,
            })

    return opportunities


def build_chip_plan(opportunities, candidate_gws, used_first_half=None, used_second_half=None):
    """
    Build a non-conflicting chip plan for the selected horizon.

    Rules respected:
      - one chip per Gameweek;
      - one of each chip in GW1-19 and one of each in GW20-38;
      - Free Hit cannot be used in GW1;
      - if FH1 is allocated to GW19, FH2 is not allocated to GW20;
      - if the selected horizon reaches a chip-reset boundary (GW19 or GW38),
        every still-unused chip in that half is treated as expiring and the
        planner tries to schedule it before expiry instead of recommending HOLD.

    Planning behaviour:
      - Before the expiry boundary is included, weak chip opportunities may be
        held using generic expected-value safeguards.
      - Once the selected horizon includes GW19/GW38, unused chips should be
        spent before they disappear. The optimizer therefore maximizes:
            1) number of remaining chips successfully scheduled,
            2) total expected chip gain,
        while still respecting one-chip-per-GW and Free Hit restrictions.

    No Gameweek is hardcoded as a preferred chip week.
    """
    used_first_half = set(used_first_half or [])
    used_second_half = set(used_second_half or [])

    # Generic minimum expected-gain safeguards.
    # These only control whether HOLD is acceptable before the chip-expiry
    # boundary is included in the selected planning horizon.
    floors = {
        'Bench Boost': 10.0,
        'Triple Captain': 5.5,
        'Free Hit': 6.0,
        'Wildcard': 8.0,
    }

    by_key = {(o['chip'], o['gw']): o for o in opportunities}
    plan = []

    for half_name, half_start, half_end, used in [
        ('First Half', 1, 19, used_first_half),
        ('Second Half', 20, 38, used_second_half),
    ]:
        weeks = sorted(gw for gw in candidate_gws if half_start <= gw <= half_end)
        if not weeks:
            continue

        chips = [
            c for c in ['Bench Boost', 'Triple Captain', 'Free Hit', 'Wildcard']
            if c not in used
        ]

        # If the user selected through the reset/expiry Gameweek, every unused
        # chip in this half should be spent if a legal slot exists.
        force_expiring_chips = half_end in weeks

        best_assignment = {}
        best_assigned_count = -1
        best_value = -1.0

        def search_assign(i, occupied, assignment, assigned_count, value):
            nonlocal best_assignment, best_assigned_count, best_value

            if i >= len(chips):
                # Once chips are expiring, prioritize using as many as possible.
                # Otherwise expected value alone remains the objective.
                objective_count = assigned_count if force_expiring_chips else 0

                if (
                    objective_count > best_assigned_count
                    or (
                        objective_count == best_assigned_count
                        and value > best_value
                    )
                ):
                    best_assigned_count = objective_count
                    best_value = value
                    best_assignment = dict(assignment)
                return

            chip = chips[i]

            valid_candidates = []

            for gw in weeks:
                if gw in occupied:
                    continue

                # Free Hit is unavailable in GW1.
                if chip == 'Free Hit' and gw == 1:
                    continue

                # If FH1 was planned in GW19, FH2 cannot immediately be GW20.
                if chip == 'Free Hit' and half_name == 'Second Half' and gw == 20:
                    first_half_fh = next(
                        (
                            p for p in plan
                            if p.get('chip') == 'Free Hit'
                            and p.get('half') == 'First Half'
                            and p.get('action') == 'PLAY'
                        ),
                        None,
                    )
                    if first_half_fh and first_half_fh.get('gw') == 19:
                        continue

                opp = by_key.get((chip, gw))
                if not opp:
                    continue

                # Before expiry, only opportunities clearing the generic floor
                # are candidates for PLAY. At expiry, every legal opportunity
                # is considered because an unused chip would otherwise vanish.
                if not force_expiring_chips and opp['gain'] < floors[chip]:
                    continue

                valid_candidates.append((gw, opp))

            # HOLD remains available when:
            #   - chips are not yet expiring; or
            #   - there are too few legal weeks left to place every chip.
            # The assigned-count objective means HOLD will only be chosen at
            # expiry when a legal full assignment is impossible.
            assignment[chip] = None
            search_assign(
                i + 1,
                occupied,
                assignment,
                assigned_count,
                value,
            )
            assignment.pop(chip, None)

            for gw, opp in valid_candidates:
                assignment[chip] = gw
                occupied.add(gw)

                # When chips are expiring, maximize actual expected gain.
                # Before expiry, maximize value above the safeguard floor.
                contribution = (
                    opp['gain']
                    if force_expiring_chips
                    else max(0.0, opp['gain'] - floors[chip])
                )

                search_assign(
                    i + 1,
                    occupied,
                    assignment,
                    assigned_count + 1,
                    value + contribution,
                )

                occupied.remove(gw)
                assignment.pop(chip, None)

        search_assign(
            0,
            set(),
            {},
            0,
            0.0,
        )

        for chip in chips:
            gw = best_assignment.get(chip)

            if gw is None:
                candidates = [
                    o for o in opportunities
                    if o['chip'] == chip
                    and half_start <= o['gw'] <= half_end
                    and o['gw'] in weeks
                    and not (chip == 'Free Hit' and o['gw'] == 1)
                ]
                best_candidate = max(
                    candidates,
                    key=lambda o: o['gain'],
                    default=None,
                )

                if force_expiring_chips:
                    hold_reason = (
                        "Chip expires at the end of this selected half, but there "
                        "are not enough legal non-conflicting Gameweeks remaining "
                        "to schedule every unused chip."
                    )
                else:
                    hold_reason = (
                        f"Best selected-window option: GW{best_candidate['gw']} — "
                        f"{best_candidate['detail']}"
                        if best_candidate
                        else "No valid opportunity in selected horizon"
                    )

                plan.append({
                    'half': half_name,
                    'gw': None,
                    'chip': chip,
                    'action': 'HOLD',
                    'gain': best_candidate['gain'] if best_candidate else 0.0,
                    'score': best_candidate['score'] if best_candidate else 0.0,
                    'detail': hold_reason,
                })

            else:
                opp = by_key[(chip, gw)]
                detail = opp['detail']

                if force_expiring_chips and opp['gain'] < floors[chip]:
                    detail += (
                        " | Scheduled because this chip expires at the end of "
                        f"GW{half_end}."
                    )

                plan.append({
                    'half': half_name,
                    'gw': gw,
                    'chip': chip,
                    'action': 'PLAY',
                    'gain': opp['gain'],
                    'score': opp['score'],
                    'detail': detail,
                    # Free Hit / Wildcard explanation payload. Other chips simply
                    # leave these empty.
                    'recommended_squad': opp.get('recommended_squad', []),
                    'recommended_xi': opp.get('recommended_xi', []),
                    'recommended_bench': opp.get('recommended_bench', []),
                    'recommended_formation': opp.get('recommended_formation', ''),
                    'comparison_window': opp.get('comparison_window', []),
                })

    # Final safety check for the cross-half consecutive-Free-Hit restriction.
    fh1 = next(
        (
            p for p in plan
            if p['chip'] == 'Free Hit'
            and p['half'] == 'First Half'
            and p.get('action') == 'PLAY'
        ),
        None,
    )
    fh2 = next(
        (
            p for p in plan
            if p['chip'] == 'Free Hit'
            and p['half'] == 'Second Half'
            and p.get('action') == 'PLAY'
        ),
        None,
    )

    if fh1 and fh2 and fh1.get('gw') == 19 and fh2.get('gw') == 20:
        fh2['action'] = 'HOLD'
        fh2['gw'] = None
        fh2['detail'] = (
            'Cannot use the second Free Hit in GW20 immediately after '
            'using the first-half Free Hit in GW19.'
        )

    # Keep the plan chronologically ordered everywhere it is displayed.
    half_order = {'First Half': 0, 'Second Half': 1}
    plan.sort(
        key=lambda p: (
            half_order.get(p.get('half'), 99),
            p.get('gw') is None,
            p.get('gw') if p.get('gw') is not None else 99,
            p.get('chip', ''),
        )
    )

    return plan



def _player_identity(player):
    """Stable comparison key for chip squad IN/OUT analysis."""
    return (
        str(player.get('id', '')),
        str(player.get('web_name', player.get('name', ''))).strip().lower(),
        str(player.get('team_name', '')).strip().lower(),
    )


def _player_display_name(player):
    return str(player.get('web_name', player.get('name', 'Player')))


def _chip_squad_table(players, gw, label):
    """Create a compact DataFrame for a recommended FH/WC squad section."""
    rows = []
    for p in players:
        rows.append({
            'Role': label,
            'Player': _player_display_name(p),
            'Pos': POS_MAP.get(p.get('element_type'), 'MID'),
            'Team': p.get('team_name', 'N/A'),
            'Price £M': round(
                (
                    float(p.get('now_cost', 0)) / 10.0
                    if float(p.get('now_cost', 0) or 0) > 20
                    else float(p.get('now_cost', 0) or 0)
                ),
                1,
            ),
            f'GW{gw} xP': round(player_gw_xp(p, gw), 2),
        })
    return pd.DataFrame(rows)


def render_chip_squad_details(item, current_squad):
    """
    Explain a Free Hit or Wildcard recommendation in practical FPL terms:
      - transfers OUT from the current generated squad;
      - transfers IN to the recommended chip squad;
      - recommended formation;
      - recommended XI and bench;
      - activation-GW xP comparison.

    Free Hit changes are temporary for that Gameweek.
    Wildcard changes are permanent and optimized over the displayed rolling window.
    """
    chip = item.get('chip')
    if chip not in {'Free Hit', 'Wildcard'}:
        return

    gw = item.get('gw')
    recommended_squad = item.get('recommended_squad', []) or []
    recommended_xi = item.get('recommended_xi', []) or []
    recommended_bench = item.get('recommended_bench', []) or []

    if not gw or not recommended_squad:
        return

    current_map = {_player_identity(p): p for p in current_squad}
    recommended_map = {_player_identity(p): p for p in recommended_squad}

    players_out = [
        p for key, p in current_map.items()
        if key not in recommended_map
    ]
    players_in = [
        p for key, p in recommended_map.items()
        if key not in current_map
    ]

    current_xi, current_bench, current_formation, current_xi_xp = (
        choose_best_weekly_xi(current_squad, gw)
    )
    rec_xi, rec_bench, rec_formation, rec_xi_xp = (
        choose_best_weekly_xi(recommended_squad, gw)
    )

    title = (
        f"🔎 GW{gw} {chip} — view recommended squad & changes"
    )

    with st.expander(title, expanded=False):
        if chip == 'Free Hit':
            st.caption(
                "Temporary one-Gameweek squad. Your original squad returns after "
                f"GW{gw}."
            )
        else:
            window = item.get('comparison_window', []) or []
            if window:
                st.caption(
                    "Permanent Wildcard squad optimized for "
                    f"GW{window[0]}-GW{window[-1]}."
                )
            else:
                st.caption("Permanent Wildcard squad.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Current XI xP",
            f"{current_xi_xp:.1f}",
        )
        c2.metric(
            f"{chip} XI xP",
            f"{rec_xi_xp:.1f}",
            delta=f"+{max(0.0, rec_xi_xp - current_xi_xp):.1f}",
        )
        c3.metric(
            "Suggested changes",
            len(players_in),
        )
        c4.metric(
            "Formation",
            rec_formation or item.get('recommended_formation', 'N/A'),
        )

        if players_in or players_out:
            st.markdown("##### Suggested transfers")
            left, right = st.columns(2)

            with left:
                st.markdown("**OUT**")
                if players_out:
                    out_rows = []
                    for p in sorted(
                        players_out,
                        key=lambda x: (
                            POS_MAP.get(x.get('element_type'), ''),
                            _player_display_name(x),
                        ),
                    ):
                        out_rows.append({
                            'Player': _player_display_name(p),
                            'Pos': POS_MAP.get(p.get('element_type'), 'MID'),
                            'Team': p.get('team_name', 'N/A'),
                            f'GW{gw} xP': round(player_gw_xp(p, gw), 2),
                        })
                    st.dataframe(
                        pd.DataFrame(out_rows),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.success("No players need to leave.")

            with right:
                st.markdown("**IN**")
                if players_in:
                    in_rows = []
                    for p in sorted(
                        players_in,
                        key=lambda x: (
                            POS_MAP.get(x.get('element_type'), ''),
                            _player_display_name(x),
                        ),
                    ):
                        in_rows.append({
                            'Player': _player_display_name(p),
                            'Pos': POS_MAP.get(p.get('element_type'), 'MID'),
                            'Team': p.get('team_name', 'N/A'),
                            f'GW{gw} xP': round(player_gw_xp(p, gw), 2),
                        })
                    st.dataframe(
                        pd.DataFrame(in_rows),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.success("Current squad already matches the optimized squad.")

        st.markdown("##### Recommended starting XI")
        xi_df = _chip_squad_table(
            rec_xi,
            gw,
            "XI",
        )
        if not xi_df.empty:
            st.dataframe(
                xi_df,
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("##### Recommended bench")
        bench_df = _chip_squad_table(
            rec_bench,
            gw,
            "Bench",
        )
        if not bench_df.empty:
            st.dataframe(
                bench_df,
                use_container_width=True,
                hide_index=True,
            )


def render_chip_planner(current_squad, full_player_pool, target_gws, all_available_gws):
    """Streamlit UI for dynamic chip planning based on the generated squad."""
    st.divider()
    st.subheader('🎴 Chip Strategy Planner')
    st.caption(
        'Uses your generated 15-player squad and predicted xP. No Gameweek is '
        'hardcoded: the selected planning horizon determines the opportunities.'
    )

    with st.expander('Chip availability / already-used chips', expanded=False):
        chip_options = ['Bench Boost', 'Triple Captain', 'Free Hit', 'Wildcard']
        used_first = st.multiselect(
            'Already used in GW1-19',
            chip_options,
            key='chips_used_first_half',
        )
        used_second = st.multiselect(
            'Already used in GW20-38',
            chip_options,
            key='chips_used_second_half',
        )

    if not target_gws:
        st.info('Select at least one Gameweek to analyse chips.')
        return

    if st.button('🧠 Analyse Chip Plan', type='primary', key='analyse_chip_plan'):
        with st.spinner('Evaluating Bench Boost, Triple Captain, Free Hit and Wildcard opportunities...'):
            opportunities = compute_chip_opportunities(
                current_squad,
                full_player_pool,
                target_gws,
                all_available_gws=all_available_gws,
            )
            plan = build_chip_plan(
                opportunities,
                target_gws,
                used_first_half=used_first,
                used_second_half=used_second,
            )
            st.session_state['chip_opportunities'] = opportunities
            st.session_state['chip_plan'] = plan
            st.session_state['chip_plan_range'] = (
                target_gws[0], target_gws[-1],
                tuple(sorted(used_first)), tuple(sorted(used_second))
            )

    plan = st.session_state.get('chip_plan', [])
    opportunities = st.session_state.get('chip_opportunities', [])
    saved_range = st.session_state.get('chip_plan_range')
    current_plan_signature = (
        target_gws[0], target_gws[-1],
        tuple(sorted(used_first)), tuple(sorted(used_second))
    )

    if saved_range != current_plan_signature:
        st.info('Gameweek horizon changed. Click **Analyse Chip Plan** to refresh the recommendations.')
        return

    if not plan:
        st.info('Click **Analyse Chip Plan** to generate a squad-specific strategy.')
        return

    playable = [p for p in plan if p.get('action') == 'PLAY']
    playable = sorted(playable, key=lambda p: p.get('gw') or 99)

    if playable:
        st.markdown('#### Recommended plan')
        for item in playable:
            st.success(
                f"**GW{item['gw']} — {item['chip']}**  |  "
                f"Chip score: **{item['score']}/10**  |  "
                f"Expected gain: **+{item['gain']:.1f} xP**  |  {item['detail']}"
            )

        # For squad-changing chips, show exactly what the optimizer recommends.
        squad_change_items = [
            item for item in playable
            if item.get('chip') in {'Free Hit', 'Wildcard'}
        ]
        if squad_change_items:
            st.markdown('#### Suggested chip squads')
            st.caption(
                'Open a recommendation to see the optimized squad, formation, '
                'players IN/OUT and the expected XI improvement.'
            )
            for item in squad_change_items:
                render_chip_squad_details(
                    item,
                    current_squad,
                )
    else:
        st.info('No chip clears the value safeguards inside the selected horizon. Recommendation: **HOLD**.')

    st.markdown('#### Chip-by-chip view')

    # Chronological display: chip usage is shown in ascending Gameweek order.
    # HOLD rows are placed after scheduled chips inside each half.
    half_order = {'First Half': 0, 'Second Half': 1}
    display_plan = sorted(
        plan,
        key=lambda p: (
            half_order.get(p.get('half'), 99),
            p.get('gw') is None,
            p.get('gw') if p.get('gw') is not None else 99,
            p.get('chip', ''),
        ),
    )

    plan_rows = []
    for item in display_plan:
        plan_rows.append({
            'Half': item['half'],
            'Chip': item['chip'],
            'Recommendation': (
                f"GW{item['gw']}" if item.get('action') == 'PLAY' and item.get('gw') else 'HOLD'
            ),
            'Chip Score / 10': item['score'],
            'Expected Gain xP': round(float(item['gain']), 2),
            'Reason': item['detail'],
        })
    st.dataframe(pd.DataFrame(plan_rows), hide_index=True, use_container_width=True)

    if opportunities:
        st.markdown('#### Gameweek opportunity map')
        opp_df = pd.DataFrame(opportunities)
        pivot = opp_df.pivot_table(
            index='gw',
            columns='chip',
            values='score',
            aggfunc='max',
        )
        # Always show the opportunity map in true chronological order.
        pivot = pivot.sort_index()
        pivot.index = [f'GW{int(gw)}' for gw in pivot.index]
        st.dataframe(pivot.round(1), use_container_width=True)

    st.caption(
        'Long-range xP is naturally less certain than near-term xP. Re-run the '
        'planner after every Gameweek so live 26/27 minutes, starts, form and '
        'underlying data can update the strategy.'
    )


# Card HTML Generator
def generate_card_html(p, target_gws, is_bench=False):
    pos_str = POS_MAP.get(p.get('element_type'), 'MID')
    cost_val = p['now_cost'] / 10.0 if p['now_cost'] > 20 else p['now_cost']
    card_class = "player-card-bench" if is_bench else "player-card"
    
    gw_map = p.get('gw_xp_map', {})
    visible_gws = list(target_gws[:5])
    gw_items = [f"GW{gw}: {gw_map.get(f'GW{gw}', player_gw_xp(p, gw)):.1f}" for gw in visible_gws]
    gw_breakdown_str = " | ".join(gw_items)
    if len(target_gws) > len(visible_gws):
        gw_breakdown_str += f" | +{len(target_gws) - len(visible_gws)} GWs"
    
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

# -----------------------------------------------------------------------------
# DYNAMIC GAMEWEEK RANGE
# The prediction generator now writes from the live current/next GW through GW38.
# Therefore the Team page never needs a hardcoded five-week limit.
# -----------------------------------------------------------------------------
available_gws = detect_available_gameweeks(raw_data)

if not available_gws:
    st.error("🚫 No `predicted_xp_by_gw` Gameweeks were found in the predictions file. Re-run generate_predictions.py.")
    st.stop()

current_prediction_gw = min(available_gws)
last_prediction_gw = max(available_gws)

st.sidebar.header("🗓️ Gameweek Horizon Range")

start_gw = st.sidebar.selectbox(
    "Start Gameweek:",
    options=available_gws,
    format_func=lambda x: f"Gameweek {x}",
    index=0,
)

end_options = [gw for gw in available_gws if gw >= start_gw]
default_end = min(start_gw + 4, end_options[-1])
default_end_index = end_options.index(default_end) if default_end in end_options else 0

end_gw = st.sidebar.selectbox(
    "End Gameweek:",
    options=end_options,
    format_func=lambda x: f"Gameweek {x}",
    index=default_end_index,
)

target_gws = [gw for gw in available_gws if start_gw <= gw <= end_gw]
gw_range_label = (
    f"GW{target_gws[0]}"
    if len(target_gws) == 1
    else f"GW{target_gws[0]} - GW{target_gws[-1]}"
)

st.sidebar.info(
    f"Live prediction range available: **GW{current_prediction_gw} - GW{last_prediction_gw}**\n\n"
    f"Active optimization horizon: **{gw_range_label}**"
)

# Selected-range pool powers the existing optimizer.
all_players = load_all_players(raw_data, target_gws)

# Full remaining-season pool powers chip comparisons without restricting the
# analysis to whatever range was used to optimize the displayed squad.
all_players_full = load_all_players(raw_data, available_gws)

if not all_players:
    st.error("🚫 No player data found for the selected Gameweek horizon.")
    st.stop()

# Re-optimize squad when switching gameweeks or initialize session state.
active_state_key = f"{start_gw}_{end_gw}"
if "squad_data" not in st.session_state or st.session_state.get("active_gw_key") != active_state_key:
    st.session_state.active_gw_key = active_state_key
    st.session_state.squad_data, _ = solve_optimal_squad(all_players, [])
    # A horizon change invalidates the previously calculated chip plan.
    st.session_state.pop('chip_plan', None)
    st.session_state.pop('chip_opportunities', None)
    st.session_state.pop('chip_plan_range', None)

st.divider()

# --- MAIN AREA: PLAYER SELECTION SECTION ---
selection_card = st.container(border=True)
selection_card.subheader("📌 Lock In Key Players")
selection_card.write(
    f"Search and lock mandatory players for **{gw_range_label}**. "
    "Auto-Fill will complete the rest within budget constraints."
)

# Explicit, unique string mappings for selections
gkps_opts = {f"{p['web_name']} ({p['team_name']} - £{p['now_cost']/10}M)": p['id'] for p in all_players if p['element_type'] == 1}
defs_opts = {f"{p['web_name']} ({p['team_name']} - £{p['now_cost']/10}M)": p['id'] for p in all_players if p['element_type'] == 2}
mids_opts = {f"{p['web_name']} ({p['team_name']} - £{p['now_cost']/10}M)": p['id'] for p in all_players if p['element_type'] == 3}
fwds_opts = {f"{p['web_name']} ({p['team_name']} - £{p['now_cost']/10}M)": p['id'] for p in all_players if p['element_type'] == 4}

search_options = list(gkps_opts.keys()) + list(defs_opts.keys()) + list(mids_opts.keys()) + list(fwds_opts.keys())

selected_search_labels = selection_card.multiselect(
    "🔍 Quick Search Player Pool (Type name, team, or position):",
    options=search_options,
    placeholder="Search and pick any player...",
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
            st.session_state.pop('chip_plan', None)
            st.session_state.pop('chip_opportunities', None)
            st.session_state.pop('chip_plan_range', None)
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

    render_pitch_visualizer(
        squad_data.get("starting_xi", []),
        squad_data.get("bench", []),
        target_gws,
    )

    current_squad = squad_data.get("starting_xi", []) + squad_data.get("bench", [])
    render_chip_planner(
        current_squad=current_squad,
        full_player_pool=all_players_full,
        target_gws=target_gws,
        all_available_gws=available_gws,
    )
