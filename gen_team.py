import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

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

def extract_xp(p):
    for key in ['predicted_xP', 'predicted_points', 'xP', 'predicted_xp', 'xp', 'expected_points', 'pred_xp']:
        if key in p and p[key] is not None:
            try:
                val = float(p[key])
                if val >= 0:
                    return val
            except (ValueError, TypeError):
                pass
    return 0.0

def extract_cost(p):
    cost = p.get('now_cost') or p.get('cost') or p.get('price') or 0
    try:
        val = float(cost)
        if val > 20:
            return int(round(val))
        return int(round(val * 10))
    except (ValueError, TypeError):
        return 50

def build_dynamic_team_map(raw_data):
    """Dynamically construct ID-to-Name mapping from raw data if present."""
    team_map = {}
    if isinstance(raw_data, dict) and 'teams' in raw_data:
        for t in raw_data['teams']:
            tid = t.get('id') or t.get('code')
            tname = t.get('name') or t.get('short_name')
            if tid is not None and tname:
                team_map[str(tid)] = str(tname)
    return team_map

def extract_team_info(p, dynamic_team_map):
    """Extract direct team name string or map integer IDs."""
    team_name = p.get('team_name') or p.get('club') or p.get('team_short_name')
    if team_name and not str(team_name).isdigit():
        return str(team_name), str(team_name)

    team_id = p.get('team') or p.get('team_id') or p.get('team_code') or '1'
    str_team_id = str(team_id).strip()

    if str_team_id in dynamic_team_map:
        return str_team_id, dynamic_team_map[str_team_id]

    return str_team_id, "N/A"

def player_identity(p, idx=None):
    """Stable identity: prefer ID, otherwise name + team."""
    for key in ['id', 'element', 'player_id', 'code']:
        value = p.get(key)
        if value is not None and str(value).strip() != "":
            return f"id:{value}"

    name = str(p.get('web_name') or p.get('name') or 'Player').strip().lower()
    team = str(p.get('team_name') or p.get('club') or p.get('team') or '').strip().lower()
    return f"name_team:{name}|{team}" if (name or team) else f"idx:{idx}"


def is_confirmed_unavailable(p):
    """Hard safety check for current-GW squad generation."""
    try:
        if float(p.get('availability_multiplier', 1.0) or 0.0) <= 0.0:
            return True
    except (TypeError, ValueError):
        pass

    try:
        chance = p.get('availability_chance')
        if chance is not None and float(chance) <= 0.0:
            return True
    except (TypeError, ValueError):
        pass

    if str(p.get('availability_label', '') or '').strip().upper() == 'OUT':
        return True

    status = str(p.get('status', '') or '').strip().lower()
    raw_chance = p.get('chance_of_playing_next_round')
    if raw_chance is None:
        raw_chance = p.get('chance_of_playing_this_round')

    try:
        if raw_chance is not None and float(raw_chance) <= 0.0:
            return True
    except (TypeError, ValueError):
        pass

    if status in {'i', 's', 'u', 'n'} and raw_chance is None:
        return True

    return False


def fallback_budget_squad(players, max_budget=1000):
    available_players = [p for p in players if not is_confirmed_unavailable(p)]

    gkps = sorted([p for p in available_players if p['element_type'] == 1], key=lambda x: x['predicted_points'], reverse=True)
    defs = sorted([p for p in available_players if p['element_type'] == 2], key=lambda x: x['predicted_points'], reverse=True)
    mids = sorted([p for p in available_players if p['element_type'] == 3], key=lambda x: x['predicted_points'], reverse=True)
    fwds = sorted([p for p in available_players if p['element_type'] == 4], key=lambda x: x['predicted_points'], reverse=True)

    squad = gkps[:2] + defs[:5] + mids[:5] + fwds[:3]
    
    while sum(p['now_cost'] for p in squad) > max_budget:
        squad.sort(key=lambda x: (x['now_cost'], x['predicted_points']), reverse=True)
        swapped = False
        for i, p in enumerate(squad):
            pos_pool = sorted([x for x in available_players if x['element_type'] == p['element_type'] and x not in squad], key=lambda x: x['now_cost'])
            if pos_pool and pos_pool[0]['now_cost'] < p['now_cost']:
                squad[i] = pos_pool[0]
                swapped = True
                break
        if not swapped:
            break

    return squad

def build_optimal_squad():
    try:
        with open('fpl_predictions_latest.json', 'r') as f:
            raw_data = json.load(f)
    except FileNotFoundError:
        print("Error: fpl_predictions_latest.json not found!")
        return

    dynamic_team_map = build_dynamic_team_map(raw_data)

    player_iterable = raw_data
    if isinstance(raw_data, dict):
        player_iterable = raw_data.get('elements') or raw_data.get('players') or list(raw_data.values())

    players = []
    seen_ids = set()

    for idx, p in enumerate(player_iterable):
        if not isinstance(p, dict):
            continue
            
        pos_id = normalize_position(p)
        if pos_id is None:
            continue
            
        # Stable deduplication. Never rely on web_name alone.
        p_id = player_identity(p, idx)
        if p_id in seen_ids:
            continue
        seen_ids.add(p_id)

        team_id, team_name = extract_team_info(p, dynamic_team_map)
        
        p_copy = dict(p)
        p_copy['web_name'] = p.get('web_name') or p.get('name') or 'Player'
        p_copy['element_type'] = pos_id
        p_copy['team_id'] = team_id
        p_copy['team_name'] = team_name
        p_copy['predicted_points'] = extract_xp(p)
        p_copy['now_cost'] = extract_cost(p)

        # Preserve availability metadata from generate_predictions.py.
        p_copy['status'] = p.get('status', 'a')
        p_copy['availability_multiplier'] = p.get('availability_multiplier', 1.0)
        p_copy['availability_label'] = p.get('availability_label', 'AVAILABLE')
        p_copy['availability_chance'] = p.get('availability_chance', 100.0)
        p_copy['news'] = p.get('news', '')

        players.append(p_copy)

    gkps = [p for p in players if p['element_type'] == 1]
    defs = [p for p in players if p['element_type'] == 2]
    mids = [p for p in players if p['element_type'] == 3]
    fwds = [p for p in players if p['element_type'] == 4]

    print(f"Parsed Players: Total={len(players)} | GKP={len(gkps)}, DEF={len(defs)}, MID={len(mids)}, FWD={len(fwds)}")

    if not players or len(gkps) < 2 or len(defs) < 5 or len(mids) < 5 or len(fwds) < 3:
        print("⚠️ Insufficient players found for full squad selection.")
        return

    n = len(players)
    xp = np.array([p['predicted_points'] for p in players])
    cost = np.array([p['now_cost'] for p in players])

    # Slight cost penalty to discourage overspending on bench fodder during squad optimization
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

    lb = np.array([15, 2, 5, 5, 3, 0] + [0]*len(teams))
    ub = np.array([15, 2, 5, 5, 3, 1000] + [3]*len(teams))

    constraints = LinearConstraint(A, lb, ub)
    integrality = np.ones(n)

    # Current-GW safety: confirmed-out players cannot be selected.
    lower_bounds = np.zeros(n)
    upper_bounds = np.ones(n)
    for i, p in enumerate(players):
        if is_confirmed_unavailable(p):
            upper_bounds[i] = 0.0

    bounds = Bounds(lower_bounds, upper_bounds)

    res = milp(
        c=-adjusted_objective,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints
    )

    if res.success:
        squad_indices = np.where(res.x > 0.5)[0]
        squad = [players[i] for i in squad_indices]
        print("✅ MILP Optimization successful!")
    else:
        print("⚠️ MILP solver could not converge, using budget-constrained squad builder...")
        squad = fallback_budget_squad(players, max_budget=1000)

    valid_formations = [
        (3, 5, 2), (3, 4, 3), (4, 4, 2), (4, 5, 1), 
        (4, 3, 3), (5, 4, 1), (5, 3, 2)
    ]

    s_gkps = [p for p in squad if p['element_type'] == 1]
    s_defs = [p for p in squad if p['element_type'] == 2]
    s_mids = [p for p in squad if p['element_type'] == 3]
    s_fwds = [p for p in squad if p['element_type'] == 4]

    starting_gkp = max(s_gkps, key=lambda x: x['predicted_points'])
    bench_gkp = next((g for g in s_gkps if g != starting_gkp), s_gkps[0] if s_gkps else None)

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
            
            # Select exactly 3 outfield bench players ordered by expected points
            rem_squad = [p for p in squad if p not in current_xi and p != bench_gkp]
            rem_squad = sorted(rem_squad, key=lambda x: x['predicted_points'], reverse=True)
            best_bench = ([bench_gkp] if bench_gkp else []) + rem_squad[:3]

    output_data = {
        "formation": best_formation_str,
        "total_xp": round(max_xi_xp, 2),
        "squad_cost": round(sum(p['now_cost'] for p in squad) / 10.0, 1),
        "starting_xi": best_xi,
        "bench": best_bench
    }

    with open('fpl_optimal_team.json', 'w') as f:
        json.dump(output_data, f, indent=4)

    print(f"✅ Success! Formation: {best_formation_str}, Starting XI xP: {round(max_xi_xp, 2)}, Budget: £{round(sum(p['now_cost'] for p in squad) / 10.0, 1)}M")

if __name__ == "__main__":
    build_optimal_squad()