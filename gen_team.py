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


def extract_optimizer_xp(p):
    """Decision-only xP with backwards-compatible fallback to raw xP."""
    for key in ['optimizer_xP', 'optimizer_points']:
        if key in p and p[key] is not None:
            try:
                val = float(p[key])
                if val >= 0:
                    return val
            except (ValueError, TypeError):
                pass
    return extract_xp(p)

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

    gkps = sorted([p for p in available_players if p['element_type'] == 1], key=lambda x: x.get('optimizer_points', x['predicted_points']), reverse=True)
    defs = sorted([p for p in available_players if p['element_type'] == 2], key=lambda x: x.get('optimizer_points', x['predicted_points']), reverse=True)
    mids = sorted([p for p in available_players if p['element_type'] == 3], key=lambda x: x.get('optimizer_points', x['predicted_points']), reverse=True)
    fwds = sorted([p for p in available_players if p['element_type'] == 4], key=lambda x: x.get('optimizer_points', x['predicted_points']), reverse=True)

    squad = gkps[:2] + defs[:5] + mids[:5] + fwds[:3]
    
    while sum(p['now_cost'] for p in squad) > max_budget:
        squad.sort(key=lambda x: (x['now_cost'], x.get('optimizer_points', x['predicted_points'])), reverse=True)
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


def solve_current_gw_joint(players, budget=1000):
    """
    Joint current-GW squad + XI MILP.

    - Selects a legal 15-player squad.
    - Selects the legal starting XI at the same time.
    - Starting XI receives full xP value.
    - Bench players receive only a small insurance value.
    - Confirmed unavailable players are excluded.
    """
    if not players:
        return None

    n = len(players)
    total_vars = 2 * n  # squad_i + starter_i

    xp = np.array(
        [float(p.get('optimizer_points', p.get('predicted_points', 0.0)) or 0.0) for p in players],
        dtype=float,
    )
    cost = np.array(
        [float(p.get('now_cost', 0.0) or 0.0) for p in players],
        dtype=float,
    )

    pos_masks = {
        1: np.array([1.0 if p.get('element_type') == 1 else 0.0 for p in players]),
        2: np.array([1.0 if p.get('element_type') == 2 else 0.0 for p in players]),
        3: np.array([1.0 if p.get('element_type') == 3 else 0.0 for p in players]),
        4: np.array([1.0 if p.get('element_type') == 4 else 0.0 for p in players]),
    }

    objective = np.zeros(total_vars, dtype=float)

    for i, p in enumerate(players):
        try:
            availability = float(p.get('availability_multiplier', 1.0) or 0.0)
        except (TypeError, ValueError):
            availability = 1.0

        availability = max(0.0, min(1.0, availability))
        bench_weight = (0.04 if p.get('element_type') == 1 else 0.10) * availability

        # Benched player: small insurance value.
        objective[i] += xp[i] * bench_weight

        # Starter: total value becomes full xP.
        objective[n + i] += xp[i] * (1.0 - bench_weight)

        # Tiny efficiency tie-break only.
        objective[i] -= cost[i] * 0.00015

    rows = []
    lbs = []
    ubs = []

    def add_row(coeff, lb, ub):
        rows.append(coeff)
        lbs.append(lb)
        ubs.append(ub)

    # ---------- 15-man squad ----------
    coeff = np.zeros(total_vars)
    coeff[:n] = 1.0
    add_row(coeff, 15, 15)

    for pos, required in [(1, 2), (2, 5), (3, 5), (4, 3)]:
        coeff = np.zeros(total_vars)
        coeff[:n] = pos_masks[pos]
        add_row(coeff, required, required)

    coeff = np.zeros(total_vars)
    coeff[:n] = cost
    add_row(coeff, 0, budget)

    teams = sorted(set(str(p.get('team_id')) for p in players))
    for team in teams:
        mask = np.array(
            [1.0 if str(p.get('team_id')) == team else 0.0 for p in players]
        )
        coeff = np.zeros(total_vars)
        coeff[:n] = mask
        add_row(coeff, 0, 3)

    # ---------- starting XI ----------
    coeff = np.zeros(total_vars)
    coeff[n:] = 1.0
    add_row(coeff, 11, 11)

    coeff = np.zeros(total_vars)
    coeff[n:] = pos_masks[1]
    add_row(coeff, 1, 1)

    coeff = np.zeros(total_vars)
    coeff[n:] = pos_masks[2]
    add_row(coeff, 3, 5)

    coeff = np.zeros(total_vars)
    coeff[n:] = pos_masks[3]
    add_row(coeff, 2, 5)

    coeff = np.zeros(total_vars)
    coeff[n:] = pos_masks[4]
    add_row(coeff, 1, 3)

    # Starter must belong to squad.
    for i in range(n):
        coeff = np.zeros(total_vars)
        coeff[n + i] = 1.0
        coeff[i] = -1.0
        add_row(coeff, -np.inf, 0.0)

    lower = np.zeros(total_vars)
    upper = np.ones(total_vars)

    for i, p in enumerate(players):
        if is_confirmed_unavailable(p):
            upper[i] = 0.0
            upper[n + i] = 0.0

    res = milp(
        c=-objective,
        integrality=np.ones(total_vars),
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(
            np.vstack(rows),
            np.array(lbs, dtype=float),
            np.array(ubs, dtype=float),
        ),
    )

    if not res.success or res.x is None:
        return None

    squad_idx = np.where(res.x[:n] > 0.5)[0]
    xi_idx = np.where(res.x[n:] > 0.5)[0]

    squad = [players[i] for i in squad_idx]
    starting_xi = [players[i] for i in xi_idx]
    bench = [p for p in squad if p not in starting_xi]

    backup_gk = [p for p in bench if p.get('element_type') == 1]
    outfield_bench = sorted(
        [p for p in bench if p.get('element_type') != 1],
        key=lambda p: float(p.get('predicted_points', 0.0) or 0.0),
        reverse=True,
    )
    bench = backup_gk[:1] + outfield_bench[:3]

    d_count = sum(1 for p in starting_xi if p.get('element_type') == 2)
    m_count = sum(1 for p in starting_xi if p.get('element_type') == 3)
    f_count = sum(1 for p in starting_xi if p.get('element_type') == 4)

    return {
        "formation": f"{d_count}-{m_count}-{f_count}",
        "total_xp": round(
            sum(float(p.get('predicted_points', 0.0) or 0.0) for p in starting_xi),
            2,
        ),
        "squad_cost": round(
            sum(float(p.get('now_cost', 0.0) or 0.0) for p in squad) / 10.0,
            1,
        ),
        "starting_xi": starting_xi,
        "bench": bench,
        "optimization_method": "joint_squad_xi_risk_adjusted_v3",
    }


def build_optimal_squad():
    try:
        with open('fpl_predictions_latest.json', 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
    except FileNotFoundError:
        print("Error: fpl_predictions_latest.json not found!")
        return

    dynamic_team_map = build_dynamic_team_map(raw_data)

    player_iterable = raw_data
    if isinstance(raw_data, dict):
        player_iterable = (
            raw_data.get('elements')
            or raw_data.get('players')
            or raw_data.get('predictions')
            or list(raw_data.values())
        )

    players = []
    seen_ids = set()

    for idx, p in enumerate(player_iterable):
        if not isinstance(p, dict):
            continue

        pos_id = normalize_position(p)
        if pos_id is None:
            continue

        p_id = player_identity(p, idx)
        if p_id in seen_ids:
            continue
        seen_ids.add(p_id)

        team_id, team_name = extract_team_info(p, dynamic_team_map)

        p_copy = dict(p)
        p_copy['id'] = p.get('id', p_id)
        p_copy['web_name'] = p.get('web_name') or p.get('name') or 'Player'
        p_copy['element_type'] = pos_id
        p_copy['team_id'] = team_id
        p_copy['team_name'] = team_name
        p_copy['predicted_points'] = extract_xp(p)
        p_copy['optimizer_points'] = extract_optimizer_xp(p)
        p_copy['team_defensive_reliability'] = float(
            p.get('team_defensive_reliability', 1.0) or 1.0
        )
        p_copy['now_cost'] = extract_cost(p)

        p_copy['status'] = p.get('status', 'a')
        p_copy['availability_multiplier'] = p.get(
            'availability_multiplier', 1.0
        )
        p_copy['availability_label'] = p.get(
            'availability_label', 'AVAILABLE'
        )
        p_copy['availability_chance'] = p.get(
            'availability_chance', 100.0
        )
        p_copy['chance_of_playing_this_round'] = p.get(
            'chance_of_playing_this_round'
        )
        p_copy['chance_of_playing_next_round'] = p.get(
            'chance_of_playing_next_round'
        )
        p_copy['news'] = p.get('news', '')

        players.append(p_copy)

    gkps = [p for p in players if p['element_type'] == 1]
    defs = [p for p in players if p['element_type'] == 2]
    mids = [p for p in players if p['element_type'] == 3]
    fwds = [p for p in players if p['element_type'] == 4]

    print(
        f"Parsed Players: Total={len(players)} | "
        f"GKP={len(gkps)}, DEF={len(defs)}, MID={len(mids)}, FWD={len(fwds)}"
    )

    if (
        not players
        or len(gkps) < 2
        or len(defs) < 5
        or len(mids) < 5
        or len(fwds) < 3
    ):
        print("⚠️ Insufficient players found for full squad selection.")
        return

    result = solve_current_gw_joint(players, budget=1000)

    if result is None:
        print("⚠️ Joint MILP failed, using budget-constrained fallback...")
        squad = fallback_budget_squad(players, max_budget=1000)

        valid_formations = [
            (3, 5, 2),
            (3, 4, 3),
            (4, 4, 2),
            (4, 5, 1),
            (4, 3, 3),
            (5, 4, 1),
            (5, 3, 2),
            (5, 2, 3),
        ]

        s_gkps = [p for p in squad if p['element_type'] == 1]
        s_defs = [p for p in squad if p['element_type'] == 2]
        s_mids = [p for p in squad if p['element_type'] == 3]
        s_fwds = [p for p in squad if p['element_type'] == 4]

        starting_gkp = max(
            s_gkps,
            key=lambda x: x['predicted_points'],
        )
        bench_gkp = next(
            (g for g in s_gkps if g != starting_gkp),
            s_gkps[0] if s_gkps else None,
        )

        max_xi_xp = -1
        best_xi = []
        best_bench = []
        best_formation_str = ""

        for d_count, m_count, f_count in valid_formations:
            top_defs = sorted(
                s_defs,
                key=lambda x: x['predicted_points'],
                reverse=True,
            )[:d_count]
            top_mids = sorted(
                s_mids,
                key=lambda x: x['predicted_points'],
                reverse=True,
            )[:m_count]
            top_fwds = sorted(
                s_fwds,
                key=lambda x: x['predicted_points'],
                reverse=True,
            )[:f_count]

            current_xi = [starting_gkp] + top_defs + top_mids + top_fwds
            current_xp = sum(
                p.get('optimizer_points', p['predicted_points']) for p in current_xi
            )

            if current_xp > max_xi_xp:
                max_xi_xp = current_xp
                best_xi = current_xi
                best_formation_str = f"{d_count}-{m_count}-{f_count}"

                rem = [
                    p for p in squad
                    if p not in current_xi and p != bench_gkp
                ]
                rem = sorted(
                    rem,
                    key=lambda x: x['predicted_points'],
                    reverse=True,
                )
                best_bench = (
                    ([bench_gkp] if bench_gkp else [])
                    + rem[:3]
                )

        result = {
            "formation": best_formation_str,
            "total_xp": round(max_xi_xp, 2),
            "squad_cost": round(
                sum(p['now_cost'] for p in squad) / 10.0,
                1,
            ),
            "starting_xi": best_xi,
            "bench": best_bench,
            "optimization_method": "fallback",
        }
    else:
        print("✅ Joint squad + XI MILP optimization successful!")

    output_data = {
        "formation": result.get("formation", ""),
        "total_xp": round(
            float(result.get("total_xp", 0.0) or 0.0),
            2,
        ),
        "squad_cost": round(
            float(result.get("squad_cost", 0.0) or 0.0),
            1,
        ),
        "starting_xi": result.get("starting_xi", []),
        "bench": result.get("bench", []),
        "optimization_method": result.get(
            "optimization_method",
            "joint_squad_xi_v2",
        ),
    }

    with open('fpl_optimal_team.json', 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=4)

    print(
        f"✅ Success! Formation: {output_data['formation']}, "
        f"Starting XI xP: {output_data['total_xp']}, "
        f"Budget: £{output_data['squad_cost']}M"
    )


if __name__ == "__main__":
    build_optimal_squad()