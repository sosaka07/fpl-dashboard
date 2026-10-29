"""Build the model's default legal 15-player FPL squad and best starting XI.

Uses generated player prediction outputs while respecting FPL budget, position,
club-limit and formation constraints. Player prediction calculations themselves
remain upstream in generate_predictions.py."""

import json
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from utils.common import normalize_position, extract_cost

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



def _safe_float(value, default=0.0):
    try:
        value = float(value)
        if np.isnan(value) or np.isinf(value):
            return float(default)
        return value
    except (TypeError, ValueError):
        return float(default)




# ==============================================================================
# CLOSE-CALL SECONDARY EVIDENCE — DECISION LAYER ONLY
# ==============================================================================
# Mean xP remains the primary signal. This bounded bonus can only influence close
# calls (maximum +0.45 decision xP per GW) using evidence the model already owns:
# live form and repeated attacking returns across separate matches. It never alters
# displayed/predicted xP, history, or calibration.
CLOSE_CALL_SECONDARY_MAX_BONUS = 0.45

def close_call_secondary_bonus(player, base_xp):
    """Bounded decision-only bonus for strong repeated live evidence.

    A one-off goal/assist does not receive persistence credit. Repeated returns in
    separate Gameweeks do. Authority grows with live minutes, so early-season
    noise cannot dominate the football prediction. The cap means this layer can
    break near-ties but cannot overturn a clearly superior xP projection.
    """
    try:
        base_xp = max(0.0, float(base_xp or 0.0))
    except (TypeError, ValueError):
        base_xp = 0.0

    try:
        minutes = max(0.0, float(player.get("minutes", 0.0) or 0.0))
    except (TypeError, ValueError):
        minutes = 0.0
    authority = min(1.0, minutes / 450.0)

    try:
        form = max(0.0, float(player.get("form", 0.0) or 0.0))
    except (TypeError, ValueError):
        form = 0.0

    # Reward only positive live evidence; poor form is already handled by the
    # existing downside/risk layers.
    form_signal = min(1.0, max(0.0, form - base_xp) / 3.0)
    form_bonus = 0.15 * authority * form_signal

    history = player.get("current_season_history")
    return_games = 0
    observed_games = 0
    if isinstance(history, list):
        for row in history:
            if not isinstance(row, dict):
                continue
            try:
                row_minutes = float(row.get("minutes", 0.0) or 0.0)
            except (TypeError, ValueError):
                row_minutes = 0.0
            if row_minutes <= 0.0:
                continue
            observed_games += 1
            try:
                goals = float(row.get("goals_scored", 0.0) or 0.0)
                assists = float(row.get("assists", 0.0) or 0.0)
            except (TypeError, ValueError):
                goals = assists = 0.0
            if goals > 0.0 or assists > 0.0:
                return_games += 1

    # The first attacking-return game can be a one-off event. Persistence starts
    # only with a second separate return and reaches full strength at 3+ games.
    repeated_return_signal = min(1.0, max(0, return_games - 1) / 2.0)
    sample_signal = min(1.0, observed_games / 5.0)
    return_bonus = 0.30 * authority * sample_signal * repeated_return_signal

    return min(CLOSE_CALL_SECONDARY_MAX_BONUS, form_bonus + return_bonus)

def selection_risk_adjusted_xp(p, base_xp):
    """
    Decision-only downside adjustment for the Team optimizer.

    The public/displayed prediction remains ``predicted_points``. This function
    only decides between close alternatives. It is deliberately asymmetric:
    strong recent scoring never boosts a player above the football model, while
    persistent under-performance can apply a small, evidence-weighted haircut.

    The penalty is capped at 8% and needs current-season minutes before it gains
    authority, so a single blank does not cause the optimizer to chase points.
    """
    base_xp = max(0.0, _safe_float(base_xp, 0.0))
    if base_xp <= 0.0:
        return 0.0

    expected_minutes = max(0.0, min(90.0, _safe_float(p.get('expected_minutes'), 90.0)))
    minutes = max(0.0, _safe_float(p.get('minutes'), 0.0))
    starts = max(0.0, _safe_float(p.get('starts'), 0.0))
    form = max(0.0, _safe_float(p.get('form'), 0.0))

    history = p.get('current_season_history')
    if isinstance(history, list) and history:
        observed_games = len(history)
    else:
        # Conservative fallback when the per-GW history is not exported.
        observed_games = max(int(round(minutes / 90.0)), int(starts))

    # Current-season evidence grows gradually. Five full matches gives full
    # authority; GW1-GW3 therefore cannot dominate the underlying model.
    evidence_authority = min(1.0, minutes / 450.0)

    # Only downside is penalised. If form is above xP, leave the model untouched.
    shortfall_ratio = max(0.0, min(1.0, (base_xp - form) / max(base_xp, 1.0)))
    performance_penalty = 0.08 * evidence_authority * shortfall_ratio

    # A small role-confidence haircut only for genuinely uncertain starters.
    # This is intentionally mild because expected minutes are already embedded
    # upstream in xP. Nailed 80-90 minute players are effectively untouched.
    role_penalty = 0.0
    if observed_games >= 2 and expected_minutes < 75.0:
        role_penalty = min(0.03, (75.0 - expected_minutes) / 75.0 * 0.03)

    total_penalty = min(0.10, performance_penalty + role_penalty)
    return base_xp * (1.0 - total_penalty)

def bench_squad_utility(p):
    """Small decision-only bonus for useful cheap bench GKP/DEF assets.

    Price never changes displayed xP. The bonus applies only when the player is
    actually benched (it is cancelled if selected in the XI), so it can prefer a
    cheap, reliable, high-form defensive reserve without distorting starter choice.
    """
    pos = int(p.get('element_type', 0) or 0)
    if pos not in {1, 2}:
        return 0.0

    cost_m = max(3.5, _safe_float(p.get('now_cost'), 45.0) / 10.0)
    expected_minutes = max(0.0, min(90.0, _safe_float(p.get('expected_minutes'), 0.0)))
    form = max(0.0, _safe_float(p.get('form'), 0.0))
    dc90 = max(0.0, _safe_float(p.get('current_dc_per_90'), 0.0))
    reliability = max(0.0, min(1.0, _safe_float(p.get('team_defensive_reliability'), 0.65)))

    horizon_map = p.get('optimizer_xp_by_gw')
    if not isinstance(horizon_map, dict) or not horizon_map:
        horizon_map = p.get('predicted_xp_by_gw')
    horizon_vals = []
    if isinstance(horizon_map, dict):
        def _gw_num(item):
            try:
                return int(str(item[0]).upper().replace('GW', ''))
            except Exception:
                return 999
        for _gw, val in sorted(horizon_map.items(), key=_gw_num)[:5]:
            v = _safe_float(val, -1.0)
            if v >= 0:
                horizon_vals.append(v)

    future_avg = float(np.mean(horizon_vals)) if horizon_vals else _safe_float(p.get('optimizer_points'), 0.0)

    # Each component is 0..1. Cheap price and future usability matter most; form
    # and DC provide supporting live evidence. Expected minutes prevents bench
    # utility from rewarding a cheap player who is unlikely to appear.
    cheap_score = max(0.0, min(1.0, (5.0 - cost_m) / 1.0))
    future_score = max(0.0, min(1.0, future_avg / 4.5))
    form_score = max(0.0, min(1.0, form / 6.0))
    dc_score = max(0.0, min(1.0, dc90 / 10.0)) if pos == 2 else reliability
    minutes_score = max(0.0, min(1.0, expected_minutes / 75.0))

    quality = (
        0.30 * cheap_score
        + 0.30 * future_score
        + 0.15 * form_score
        + 0.15 * dc_score
        + 0.10 * reliability
    ) * minutes_score

    # Max half an objective point: enough to break meaningful bench decisions,
    # nowhere near enough to overpower a clearly superior starting asset.
    return min(0.50, 0.50 * quality)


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
    # Three-stage objective: raw displayed XI first; then bounded performance
    # evidence for close calls; then bench/budget economics as the final tie-break.
    primary_objective = np.zeros(total_vars, dtype=float)
    performance_objective = np.zeros(total_vars, dtype=float)

    for i, p in enumerate(players):
        try:
            availability = float(p.get('availability_multiplier', 1.0) or 0.0)
        except (TypeError, ValueError):
            availability = 1.0

        availability = max(0.0, min(1.0, availability))
        bench_weight = (0.025 if p.get('element_type') == 1 else 0.06) * availability

        # Benched player: small insurance value.
        objective[i] += xp[i] * bench_weight

        # Starter: total value becomes full xP.
        objective[n + i] += xp[i] * (1.0 - bench_weight)
        primary_objective[n + i] += float(p.get('predicted_points', 0.0) or 0.0)
        performance_objective[n + i] += xp[i]

        # Useful cheap defensive reserves receive a small squad-value bonus.
        # It is cancelled on the starter variable, so it only matters if the
        # player is actually selected for the bench.
        bench_bonus = bench_squad_utility(p)
        objective[i] += bench_bonus
        objective[n + i] -= bench_bonus

        # Penalize money parked on a one-GW bench, but cancel that penalty if
        # the player is selected in the XI. Price never changes displayed xP.
        pos = int(p.get('element_type', 0) or 0)
        cheap_baseline_m = {1: 4.0, 2: 4.0, 3: 4.5, 4: 4.5}
        cost_m = cost[i] / 10.0
        excess_cost_m = max(0.0, cost_m - cheap_baseline_m.get(pos, 4.5))
        bench_budget_penalty = 0.22 * excess_cost_m
        objective[i] -= bench_budget_penalty
        objective[n + i] += bench_budget_penalty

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

        # FPL's actual club constraint is max three players in the 15-man squad.
        # Do NOT add a separate max-two-starters rule here: it is not an FPL rule
        # and it can make the pipeline artifact disagree with the Team-page MILP.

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

    base_A = np.vstack(rows)
    base_lb = np.array(lbs, dtype=float)
    base_ub = np.array(ubs, dtype=float)
    bounds = Bounds(lower, upper)
    integrality = np.ones(total_vars)

    # Stage 1: maximize the displayed/raw starting XI.
    primary_res = milp(
        c=-primary_objective,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(base_A, base_lb, base_ub),
    )
    if not primary_res.success or primary_res.x is None:
        return None

    # Stage 2: inside a 0.25 xP one-GW close-call band, use the existing
    # decision-only form/return/role evidence.
    primary_optimum = float(np.dot(primary_objective, primary_res.x))
    stage2_A = np.vstack([base_A, primary_objective])
    stage2_lb = np.append(base_lb, primary_optimum - 0.25)
    stage2_ub = np.append(base_ub, np.inf)

    performance_res = milp(
        c=-performance_objective,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(stage2_A, stage2_lb, stage2_ub),
    )
    if not performance_res.success or performance_res.x is None:
        performance_res = primary_res

    # Stage 3: bench/budget economics are true tie-breakers only and may not
    # materially undo the Stage-2 football decision.
    performance_optimum = float(np.dot(performance_objective, performance_res.x))
    performance_raw_score = float(np.dot(primary_objective, performance_res.x))
    stage3_A = np.vstack([base_A, performance_objective, primary_objective])
    stage3_lb = np.append(
        base_lb,
        [performance_optimum - 0.03, performance_raw_score - 0.03],
    )
    stage3_ub = np.append(base_ub, [np.inf, np.inf])

    res = milp(
        c=-objective,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(stage3_A, stage3_lb, stage3_ub),
    )
    if not res.success or res.x is None:
        res = performance_res if performance_res.x is not None else primary_res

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
        "optimization_method": "joint_squad_xi_budget_efficiency_v5",
    }


def _best_fallback_starters(pool, count, existing=None, max_per_team=2):
    """Greedy fallback selector using optimizer score and starter diversification."""
    chosen = list(existing or [])
    result = []
    ranked = sorted(
        pool,
        key=lambda p: (
            float(p.get('optimizer_points', p.get('predicted_points', 0.0)) or 0.0),
            float(p.get('expected_minutes', 0.0) or 0.0),
            float(p.get('predicted_points', 0.0) or 0.0),
        ),
        reverse=True,
    )

    for p in ranked:
        team = str(p.get('team_id'))
        current_team_count = sum(1 for x in chosen + result if str(x.get('team_id')) == team)
        if current_team_count >= max_per_team:
            continue
        result.append(p)
        if len(result) >= count:
            break

    return result



def choose_fixed_squad_xi(squad):
    """Choose the legal one-GW XI from an already-selected squad by xP only."""
    if not squad:
        return [], [], "", 0.0, None, None

    by_pos = {1: [], 2: [], 3: [], 4: []}
    for p in squad:
        pos = int(p.get("element_type", 0) or 0)
        if pos in by_pos:
            by_pos[pos].append(p)

    def decision_xp(p):
        return max(
            0.0,
            float(p.get("optimizer_points", p.get("predicted_points", 0.0)) or 0.0),
        )

    for group in by_pos.values():
        group.sort(key=decision_xp, reverse=True)

    best = None
    for d in range(3, 6):
        for m in range(2, 6):
            f = 10 - d - m
            if not (1 <= f <= 3):
                continue
            if (
                len(by_pos[1]) < 1
                or len(by_pos[2]) < d
                or len(by_pos[3]) < m
                or len(by_pos[4]) < f
            ):
                continue
            xi = by_pos[1][:1] + by_pos[2][:d] + by_pos[3][:m] + by_pos[4][:f]
            cap = max(xi, key=decision_xp, default=None)
            objective = sum(decision_xp(p) for p in xi)
            if cap is not None:
                objective += decision_xp(cap)
            if best is None or objective > best[0]:
                best = (objective, xi, f"{d}-{m}-{f}", cap)

    if best is None:
        xi = sorted(squad, key=decision_xp, reverse=True)[:11]
        formation = ""
        captain = max(xi, key=decision_xp, default=None)
    else:
        _, xi, formation, captain = best

    xi_ids = {str(p.get("id")) for p in xi}
    bench = [p for p in squad if str(p.get("id")) not in xi_ids]
    backup_gks = [p for p in bench if int(p.get("element_type", 0) or 0) == 1]
    outfield = [p for p in bench if int(p.get("element_type", 0) or 0) != 1]
    outfield.sort(key=decision_xp, reverse=True)
    bench = backup_gks[:1] + outfield[:3]

    ordered_xi = sorted(xi, key=decision_xp, reverse=True)
    vice = next(
        (p for p in ordered_xi if captain is None or str(p.get("id")) != str(captain.get("id"))),
        None,
    )
    display_xp = sum(
        float(p.get("predicted_points", 0.0) or 0.0) for p in xi
    )
    return xi, bench, formation, display_xp, captain, vice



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
        upstream_optimizer_xp = extract_optimizer_xp(p)
        p_copy['upstream_optimizer_points'] = upstream_optimizer_xp
        _risk_adjusted = selection_risk_adjusted_xp(
            p_copy,
            upstream_optimizer_xp,
        )
        p_copy['optimizer_points'] = _risk_adjusted + close_call_secondary_bonus(
            p_copy,
            upstream_optimizer_xp,
        )
        p_copy['team_defensive_reliability'] = float(
            p.get('team_defensive_reliability', 1.0) or 1.0
        )
        p_copy['now_cost'] = extract_cost(p)
        p_copy['expected_minutes'] = p.get('expected_minutes', 0.0)
        p_copy['form'] = p.get('form', 0.0)
        p_copy['current_dc_per_90'] = p.get('current_dc_per_90', 0.0)
        p_copy['predicted_xp_by_gw'] = p.get('predicted_xp_by_gw', {})
        p_copy['optimizer_xp_by_gw'] = p.get('optimizer_xp_by_gw', {})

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
            key=lambda x: x.get('optimizer_points', x['predicted_points']),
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
            current_xi = [starting_gkp]
            top_defs = _best_fallback_starters(
                s_defs, d_count, existing=current_xi, max_per_team=2
            )
            current_xi += top_defs
            top_mids = _best_fallback_starters(
                s_mids, m_count, existing=current_xi, max_per_team=2
            )
            current_xi += top_mids
            top_fwds = _best_fallback_starters(
                s_fwds, f_count, existing=current_xi, max_per_team=2
            )
            current_xi += top_fwds

            # Skip a formation if diversification left it incomplete.
            if len(current_xi) != 11:
                continue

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
            "total_xp": round(
                sum(float(p.get('predicted_points', 0.0) or 0.0) for p in best_xi),
                2,
            ),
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

    # Squad construction may use budget efficiency; weekly XI may not.
    final_squad = list(result.get("squad", []) or [])
    if len(final_squad) != 15:
        final_squad = list(result.get("starting_xi", []) or []) + list(
            result.get("bench", []) or []
        )

    final_xi, final_bench, final_formation, final_xp, final_captain, final_vice = (
        choose_fixed_squad_xi(final_squad)
    )

    if len(final_xi) == 11 and len(final_bench) == 4:
        result["starting_xi"] = final_xi
        result["bench"] = final_bench
        result["formation"] = final_formation
        result["total_xp"] = final_xp
        result["captain_id"] = final_captain.get("id") if final_captain else None
        result["vice_captain_id"] = final_vice.get("id") if final_vice else None
        result["captain_name"] = final_captain.get("web_name") if final_captain else None
        result["vice_captain_name"] = final_vice.get("web_name") if final_vice else None
        result["optimization_method"] = (
            str(result.get("optimization_method", "joint_squad_xi"))
            + "_fixed_xi_v2"
        )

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
        "squad": final_squad,
        "captain_id": result.get("captain_id"),
        "captain_name": result.get("captain_name"),
        "vice_captain_id": result.get("vice_captain_id"),
        "vice_captain_name": result.get("vice_captain_name"),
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
    # Single source of truth: Team page, pipeline JSON, and History use this solver.
    from utils.pipeline_team_authority import build_shared_optimal_squad
    build_shared_optimal_squad()
