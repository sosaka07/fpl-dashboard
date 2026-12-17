"""Shared, deterministic captaincy advice. Does not alter canonical xP.

Floor and ceiling are modeled risk indicators, not statistically validated quantiles.
Avoid double-counting form/fixtures by using ranges only as a small close-call tie breaker.
"""
import math


def _num(v, default=0.0):
    try:
        n = float(v)
        return n if math.isfinite(n) else default
    except (TypeError, ValueError):
        return default


def _field(p, *keys, default=None):
    for key in keys:
        value = p.get(key)
        if value is not None:
            return value
    return default


def weekly_xp(p, gw):
    for key in ('predicted_xp_by_gw', 'gw_xp_map', 'optimizer_xp_by_gw'):
        m = p.get(key)
        if isinstance(m, dict) and f'GW{gw}' in m:
            return max(0.0, _num(m[f'GW{gw}']))
    return max(0.0, _num(_field(p, 'predicted_xP', 'predicted_xp', default=0)))


def _profile(p, gw):
    """Reuse the canonical Predictions Floor/Ceiling P20/P90 model for this GW."""
    from utils.selection_risk import _floor_ceiling_diagnostics
    xp = weekly_xp(p, gw)
    comp = (p.get('xp_components_by_gw') or {}).get(f'GW{gw}', {})
    if not isinstance(comp, dict):
        comp = {}
    # The diagnostic function targets the earliest component map and predicted_xP.
    # Pass one exact GW to avoid using GW8 numbers for later gameweeks.
    scoped = dict(p)
    scoped['predicted_xP'] = xp
    scoped['xp_components_by_gw'] = {f'GW{gw}': comp}
    diag = _floor_ceiling_diagnostics(scoped, _num)
    minutes = _num(p.get('expected_minutes'), 75)
    cs = _num((p.get('fixture_cs_prob_by_gw') or {}).get(f'GW{gw}', p.get('fixture_cs_prob')), 0)
    if cs > 1:
        cs /= 100
    if not 0 <= cs <= 1:
        cs = 0
    history = p.get('current_season_history') or []
    pts = [_num(h.get('total_points')) for h in history
           if isinstance(h, dict) and _num(h.get('minutes')) >= 60][-5:]
    pos = str(_field(p, 'position', default='')).upper()
    if not pos:
        pos = {1:'GKP',2:'DEF',3:'MID',4:'FWD'}.get(int(_num(p.get('element_type'))),'')
    return dict(xp=xp, floor=diag['floor_p20'], ceiling=diag['ceiling_p90'],
                prob_5=diag['chance_5_plus'], prob_8=diag['chance_8_plus'],
                prob_10=diag['chance_10_plus'], minutes=minutes, cs=cs,
                pos=pos, attacking=_num(comp.get('goal')) + _num(comp.get('assist')),
                sample=len(pts))


def _gw_map_value(p, key, gw, fallback=None):
    values = p.get(key) or {}
    if isinstance(values, dict):
        value = values.get(f"GW{gw}")
        if value is not None:
            return value
    return fallback


def _specific_risks(p, m, gw):
    """Reasons grounded in this player's current-GW fixture and scoring routes.

    No generic certainty disclaimer; avoid treating FDR as independent from xP.
    """
    reasons = []
    fixtures = p.get('upcoming_fixtures') or {}
    fixture = fixtures.get(f'GW{gw}', {}) if isinstance(fixtures, dict) else {}
    opponent = (fixture.get('opponent_display') if isinstance(fixture, dict) else None) or p.get('opponent_team') or 'the opponent'
    opponent = str(opponent)
    # Opposition defensive difficulty (higher is harder) is already priced into xP.
    difficulty = _num(_gw_map_value(p, 'dynamic_opponent_fdr_by_gw', gw, p.get('fdr')), 0)
    team_xg = _num(_gw_map_value(p, 'fixture_team_xg_by_gw', gw, p.get('fixture_team_xg')), -1)
    conceded_xg = _num(_gw_map_value(p, 'projected_opponent_xg_by_gw', gw, p.get('fixture_opponent_xg')), -1)
    components = _gw_map_value(p, 'xp_components_by_gw', gw, {})
    if not isinstance(components, dict):
        components = {}
    attack_points = _num(components.get('goal')) + _num(components.get('assist'))
    pos = m['pos']
    cs = m['cs']
    minutes = m['minutes']

    if difficulty >= 4.0:
        reasons.append(f"Difficult GW{gw} fixture against {opponent}; opponent strength limits attacking opportunity")
    elif difficulty >= 3.25:
        reasons.append(f"{opponent} offers meaningful resistance, limiting the likelihood of a multi-return haul")
    # Fixture projections already incorporate form/FDR and (upstream) H2H.
    # Cite the concrete xG/FDR values rather than asserting an unsupported
    # head-to-head trend based on unavailable match-level history.
    if pos in ('MID', 'FWD') and team_xg >= 0 and difficulty >= 3.0:
        reasons.append(f"{opponent} is rated {difficulty:.2f}/5 in the dynamic matchup model; team projects {team_xg:.2f} goals")
    if pos in ('GKP', 'DEF'):
        if cs < .25:
            reasons.append(f"Only {cs:.0%} modeled clean-sheet chance against {opponent}; defensive captaincy relies on other scoring routes")
        elif cs < .4:
            reasons.append(f"Just {cs:.0%} modeled clean-sheet chance against {opponent}; losing the clean sheet removes a major scoring route")
        if conceded_xg >= 1.5:
            reasons.append(f"Opponent projects around {conceded_xg:.2f} xG, increasing clean-sheet risk")
        if attack_points < 0.65:
            reasons.append("Limited modeled goal/assist contribution; scoring is heavily dependent on clean sheet and bonus/DefCon")
    elif pos in ('MID', 'FWD'):
        if team_xg >= 0 and team_xg < 1.4:
            reasons.append(f"Team forecast is only {team_xg:.2f} xG against {opponent}, restricting goal and assist opportunities")
        if attack_points < 1.4:
            reasons.append("Limited predicted goal/assist points; a high captaincy score needs an attacking return")
        if m['prob_8'] < 15:
            reasons.append(f"Only {m['prob_8']:.1f}% modeled chance of 8+ points, below a strong haul profile")
    if minutes < 70:
        reasons.append(f"Only {minutes:.0f} expected minutes; substitution or missed-start risk")
    elif minutes < 85:
        reasons.append(f"Around {minutes:.0f} expected minutes; a full match is not certain")
    # Availability fields can disagree in archived snapshots. The normalized
    # label/chance is the forecast pipeline's current eligibility source;
    # raw FPL 'chance_of_playing_this_round' may reflect an old warning.
    availability_label = str(p.get('availability_label') or '').upper()
    normalized_chance = _num(p.get('availability_chance'), -1)
    raw_chance = p.get('chance_of_playing_this_round')
    current_status = str(p.get('status') or '').lower()
    if availability_label in ('AVAILABLE', 'FIT') and normalized_chance >= 99 and current_status == 'a':
        pass  # Don't report stale raw 25% as an active injury flag.
    elif normalized_chance >= 0 and normalized_chance < 100:
        reasons.append(f"Model availability estimate is {normalized_chance:.0f}%; confirm latest team news")
    elif current_status in ('d', 'i', 's', 'u') and raw_chance is not None:
        reasons.append(f"Availability concern in source data ({raw_chance}%); verify current team news")
    history = p.get('current_season_history') or []
    if isinstance(history, list):
        recent = [h for h in history if isinstance(h, dict) and _num(h.get('minutes')) >= 60][-5:]
        low = sum(_num(h.get('total_points')) <= 2 for h in recent)
        if len(recent) >= 3 and low >= 2:
            reasons.append(f"Low returns (0–2 points) in {low} of the last {len(recent)} full appearances")
    if m['floor'] < 2:
        reasons.append(f"Modeled P20 floor is {m['floor']:.1f} points, indicating meaningful blank risk")
    if not reasons:
        if pos in ('MID', 'FWD'):
            reasons.append(f"Only {m['prob_8']:.1f}% modeled probability of an 8+ point haul; a captaincy double-return is not the most likely outcome against {opponent}")
        else:
            reasons.append(f"The {cs:.0%} clean-sheet probability against {opponent} leaves substantial downside if a goal is conceded")
    return '. '.join(reasons[:3])


def ranked(players, gw, strategy='Balanced', limit=None):
    strategy = str(strategy).lower()
    result = []
    for player in players:
        p = player.to_dict() if hasattr(player,'to_dict') else dict(player)
        # [KEYWORD: SPARSE_CAPTAINCY_INPUTS] DataFrame rows turn absent nested
        # maps/lists into NaN floats. Normalize only the local copy before any
        # profile, optimizer or matchup reader accesses these structured fields.
        # Valid forecast components and canonical xP remain untouched.
        for key in ('xp_components_by_gw','fixture_cs_prob_by_gw','upcoming_fixtures',
                    'predicted_xp_by_gw','gw_xp_map','optimizer_xp_by_gw',
                    'dynamic_opponent_fdr_by_gw','fixture_team_xg_by_gw','projected_opponent_xg_by_gw'):
            if not isinstance(p.get(key),dict):p[key]={}
        for key in ('xp_components_by_gw','upcoming_fixtures'):
            p[key]={k:v for k,v in p[key].items() if isinstance(v,dict)}
        if not isinstance(p.get('current_season_history'),list):p['current_season_history']=[]
        if str(p.get('status', 'a')).lower() in ('u','i','s'):
            continue
        m = _profile(p, gw)
        # Captaincy strategies are risk preferences, not new player forecasts.
        # Compare modeled P20/P90 with the player's own xP, so that a large
        # ceiling is not rewarded merely because the mean is large.
        # The adjustment stays bounded: clear xP gaps still determine ranking.
        downside = m['floor'] - m['xp']
        upside = m['ceiling'] - m['xp']
        chance = max(0.0, min(100.0, m['prob_8'])) / 100.0
        minutes = m['minutes']
        availability_penalty = max(0.0, (80.0 - minutes) / 35.0)
        if strategy == 'safe':
            # Better lower tail, reliable appearances, limited downside.
            factor = (0.24 * downside - 0.35 * availability_penalty)
            factor = max(-0.85, min(0.55, factor))
        elif strategy == 'aggressive':
            # More haul probability / upper tail at the cost of downside.
            factor = (0.095 * upside + 1.35 * chance - 0.15 * availability_penalty - 0.45)
            factor = max(-0.55, min(0.85, factor))
        else:
            from utils.shared_team_optimizer import captain_selection_bonus
            factor = captain_selection_bonus(p,gw)
        optimizer_map = p.get('optimizer_xp_by_gw') or {}
        decision_base = m['xp'] if strategy=='balanced' else _num(optimizer_map.get(f'GW{gw}'), m['xp'])
        m['decision_score'] = round(decision_base + factor, 4)
        m['strategy'] = strategy.title()
        m['risk_adjustment'] = round(factor, 4)
        good = []
        bad = []
        if m['xp'] >= 5: good.append('Strong fixture-adjusted projected points')
        else: bad.append('Lower projected points than leading options')
        if m['minutes'] >= 80: good.append('High expected playing time')
        elif m['minutes'] < 65: bad.append('Playing-time or substitution risk')
        if m['attacking'] >= 1.5: good.append('Meaningful modeled goal/assist upside')
        components = p['xp_components_by_gw'].get(f'GW{gw}', {})
        goal_points = {'DEF': 6., 'MID': 5., 'FWD': 4.}.get(m['pos'])
        if goal_points and components.get('goal') is not None:
            projected_xg = _num(components['goal']) / goal_points
            projected_xa = _num(components.get('assist')) / 3.
            good.append(f"{projected_xg:.2f} player xG and {projected_xa:.2f} xA")
        if m['pos'] in ('GKP','DEF') and m['cs'] >= 0.4: good.append('Favorable modeled clean-sheet chance')
        if m['pos'] in ('GKP','DEF') and m['cs'] < 0.3: bad.append('Limited clean-sheet probability')
        if m['sample'] < 3: bad.append('Limited recent full-match sample; modeled range uncertain')
        if m['prob_8'] >= 20: good.append('Meaningful modeled chance of an 8+ point return')
        if m['floor'] < 2: bad.append('Low-score downside remains possible')
        m.update(player=p, name=_field(p,'web_name','name',default='Player'),
                 why='. '.join(good) or 'Competitive fixture-adjusted forecast',
                 why_not=_specific_risks(p, m, gw))
        from utils.matchup_context import player_context
        m['matchup_context'] = player_context(p, gw)
        result.append(m)
    if strategy=='balanced' and result:
        from utils.shared_team_optimizer import CAPTAIN_NEAR_TIE_XP
        threshold=max(r['xp'] for r in result)-CAPTAIN_NEAR_TIE_XP
        result.sort(key=lambda x:(x['xp']<threshold-1e-9,-x['decision_score'],-x['xp'],str(x['player'].get('id'))))
    else:result.sort(key=lambda x:(-x['decision_score'],-x['xp'],str(x['name'])))
    return result[:limit] if limit else result
