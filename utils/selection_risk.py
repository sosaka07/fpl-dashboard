"""Deterministic score distribution shared with the Predictions floor/ceiling view."""
import math
import re

def _first_prediction_component_map(row):
    """Return the earliest available GW component map for presentation diagnostics."""
    component_map = row.get("xp_components_by_gw", {})
    if not isinstance(component_map, dict) or not component_map:
        return {}

    ordered = []
    for key, value in component_map.items():
        if not isinstance(value, dict):
            continue
        match = re.match(r"^GW(\d+)$", str(key).strip().upper())
        gw_num = int(match.group(1)) if match else 999
        ordered.append((gw_num, value))

    if not ordered:
        return {}
    ordered.sort(key=lambda item: item[0])
    return ordered[0][1]

def _poisson_states(lam, safe_num, max_k=6):
    """Compact deterministic Poisson support with the residual tail preserved."""
    lam = max(0.0, safe_num(lam))
    probs = []
    running = 0.0
    for k in range(max_k + 1):
        prob = math.exp(-lam) * (lam ** k) / math.factorial(k)
        probs.append((k, prob))
        running += prob
    tail = max(0.0, 1.0 - running)
    if tail > 1e-10:
        probs.append((max_k + 1, tail))
    return probs

def _weighted_percentile(states, percentile):
    if not states:
        return 0.0
    target = max(0.0, min(1.0, float(percentile)))
    running = 0.0
    for score, prob in sorted(states, key=lambda item: item[0]):
        running += prob
        if running + 1e-12 >= target:
            return float(score)
    return float(max(score for score, _ in states))

def _floor_ceiling_diagnostics(row, safe_num):
    """
    Derive a stable current-GW score distribution from the model's own xP components.

    Goals and assists use Poisson event counts. Clean sheets use the model's existing
    probability. Remaining expected components form the non-event baseline. The
    distribution is aligned back to the displayed xP, so this view explains risk/
    upside without changing the underlying prediction.
    """
    comp = _first_prediction_component_map(row)
    predicted_xp = max(
        0.0,
        safe_num(row.get("predicted_xP", row.get("predicted_points", 0.0))),
    )
    pos = str(row.get("position", "")).upper()

    goal_points = {"GKP": 6.0, "DEF": 6.0, "MID": 5.0, "FWD": 4.0}.get(pos, 0.0)
    cs_points = {"GKP": 4.0, "DEF": 4.0, "MID": 1.0, "FWD": 0.0}.get(pos, 0.0)

    goal_lambda = (
        safe_num(comp.get("goal")) / goal_points
        if goal_points > 0
        else 0.0
    )
    assist_lambda = (
        safe_num(comp.get("assist")) / 3.0
        if pos != "GKP"
        else 0.0
    )

    cs_probability = safe_num(comp.get("cs_probability"), -1.0) / 100.0
    if cs_probability < 0.0 and cs_points > 0.0:
        cs_probability = safe_num(comp.get("clean_sheet")) / cs_points
    cs_probability = (
        max(0.0, min(1.0, cs_probability))
        if cs_points > 0
        else 0.0
    )

    static_score = (
        safe_num(comp.get("appearance"))
        + safe_num(comp.get("defcon"))
        + safe_num(comp.get("saves"))
        - safe_num(comp.get("goals_conceded_penalty"))
        - safe_num(comp.get("discipline_penalty"))
    )

    minutes_model = comp.get('minutes_probabilities_if_available')
    if isinstance(minutes_model, dict):
        availability = max(0.,min(1.,safe_num(comp.get('availability_multiplier'),1.)))
        play = availability*max(0.,min(1.,safe_num(minutes_model.get('play'))))
        sixty = min(play,availability*max(0.,min(1.,safe_num(minutes_model.get('sixty_plus')))))
        # Condition event rates on playing: no goals/assists/CS on a DNP.
        # Expected component totals are unchanged, including availability.
        appearance_states = [(0.,1.-play,False),(1.,play-sixty,False),(2.,sixty,True)]
        appearance_states = [(score,prob,eligible) for score,prob,eligible in appearance_states if prob>0.]
        static_score = (static_score-safe_num(comp.get('appearance')))/play if play>0 else 0.
        goal_lambda = goal_lambda/play if play>0 else 0.
        assist_lambda = assist_lambda/play if play>0 else 0.
        cs_probability = (max(0.,min(1.,safe_num(comp.get('clean_sheet'))/(cs_points*sixty)))
                          if cs_points>0 and sixty>0 else 0.)
    else:
        # Frozen older forecasts keep their original diagnostic interpretation.
        appearance_states = [(None,1.,True)]

    states = []
    goal_states = (
        _poisson_states(goal_lambda, safe_num)
        if goal_points > 0
        else [(0, 1.0)]
    )
    assist_states = (
        _poisson_states(assist_lambda, safe_num)
        if pos != "GKP"
        else [(0, 1.0)]
    )
    cs_states = [(0, 1.0)]
    if cs_points > 0.0:
        cs_states = [
            (0, 1.0 - cs_probability),
            (1, cs_probability),
        ]

    dnp_mass = 0.
    for appearance, pm, eligible in appearance_states:
        if appearance == 0.:
            states.append((0.,pm));dnp_mass+=pm
            continue
        for goals, pg in goal_states:
            for assists, pa in assist_states:
                for clean_sheet, pcs in (cs_states if eligible else [(0,1.)]):
                    prob = pm * pg * pa * pcs
                    if prob <= 0.0:
                        continue
                    score = (
                        static_score + (appearance if appearance is not None else 0.)
                        + goals * goal_points
                        + assists * 3.0
                        + clean_sheet * cs_points
                    )
                    states.append((score, prob))

    total_prob = sum(prob for _, prob in states) or 1.0
    states = [(score, prob / total_prob) for score, prob in states]
    raw_mean = sum(score * prob for score, prob in states)
    mean_shift = (predicted_xp - raw_mean)/max(1e-12,1.-dnp_mass)
    aligned_states = [(0.,dnp_mass)] if dnp_mass else []
    # Preserve the explicit DNP atom instead of shifting it above zero.
    remaining_dnp=dnp_mass
    for score,prob in states:
        if score==0. and remaining_dnp>0:
            removed=min(remaining_dnp,prob);prob-=removed;remaining_dnp-=removed
        if prob>0:aligned_states.append((max(0.,score+mean_shift),prob))

    def chance_at_least(threshold):
        return 100.0 * sum(
            prob
            for score, prob in aligned_states
            if score >= threshold
        )

    return {
        "floor_p20": round(_weighted_percentile(aligned_states, 0.20), 2),
        "ceiling_p90": round(_weighted_percentile(aligned_states, 0.90), 2),
        "chance_5_plus": round(chance_at_least(5.0), 1),
        "chance_8_plus": round(chance_at_least(8.0), 1),
        "chance_10_plus": round(chance_at_least(10.0), 1),
    }

def weekly_risk_metrics(player, gw):
    """Evaluate the existing Floor/Ceiling distribution for the requested GW."""
    component_map = (player.get('xp_components_by_gw') or {})
    key = f'GW{gw}'
    selected = component_map.get(key)
    if not isinstance(selected, dict):
        return {'floor_p20': 0.0, 'chance_5_plus': 0.0, 'chance_8_plus': 0.0}
    row = dict(player)
    row['xp_components_by_gw'] = {key: selected}
    row['predicted_xP'] = float((player.get('gw_xp_map') or player.get('predicted_xp_by_gw') or {}).get(key, 0) or 0)
    def safe_num(value, default=0.0):
        try:return float(value)
        except (TypeError,ValueError):return default
    return _floor_ceiling_diagnostics(row,safe_num)
