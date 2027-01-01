"""Shared deterministic Team optimizer used by Team and Transfers.

This module contains the football-agnostic squad/XI optimization logic so both
pages resolve the same optimal 15 for the same prediction snapshot and horizon.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack as sparse_vstack
from utils.common import normalize_position, extract_cost
from utils.selection_risk import weekly_risk_metrics
from utils.matchup_context import defensive_records, forward_matchup, opponent_defence, venue_position_matchup

OPTIMIZER_POLICY_VERSION = 'shared_xp_lineup_v62_rotated_reliability'

_lineup_signals = ContextVar("lineup_signals", default=None)


@contextmanager
def reuse_weekly_lineup_signals():
    """Reuse immutable forecast evidence within one transfer-route build."""
    token = _lineup_signals.set({})
    try:
        yield
    finally:
        _lineup_signals.reset(token)


def _lineup_signal(function, player, gw):
    cache = _lineup_signals.get()
    if cache is None:
        return function(player, gw)
    key = (function, id(player), gw)
    if key not in cache:
        # Keep the player object alive so a different record cannot reuse its id.
        cache[key] = (player, function(player, gw))
    return cache[key][1]

# [KEYWORD: BOUNDED_MANAGER_PREFERENCE] Decision preferences, not calibrated
# points. No names, clubs or formations are prescribed. Protect the raw XI +
# captain expectation while allowing small differences to be decided by role,
# recent underlying involvement, repeatability and clean-sheet dependence.
BALANCED_SINGLE_WEEK_TOLERANCE = 1.50
BALANCED_HORIZON_TOLERANCE_PER_GW = .35
ROTATED_SQUAD_TIE_PER_GW = .25
CAPTAIN_NEAR_TIE_XP = 1.0
MATCHUP_XP_BAND = .25
REGULAR_ATTACKER_XP_BAND = .50


def close_call_profile(player, gw, records=None):
    """Causal evidence for selection only; missing observations stay unknown."""
    cutoff = min(int(gw), int(_fh_float(player.get('next_gameweek'), gw)))
    history = sorted((r for r in (player.get('current_season_history') or [])
                      if isinstance(r, dict) and _fh_float(r.get('round'), 999) < cutoff
                      and _fh_float(r.get('minutes')) >= 60), key=lambda r: r['round'])[-5:]
    rates = []
    for row in history:
        try:
            rate = 90 * (float(row['expected_goals']) + float(row['expected_assists'])) / float(row['minutes'])
            if np.isfinite(rate) and rate >= 0:
                rates.append(rate)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            pass
    repeatable = None
    if len(rates) >= 3:
        ordered = sorted(rates)
        # [KEYWORD: CLOSE_CALL_REPEATABILITY] Cap the largest observation at
        # the second largest; one haul cannot define repeatable involvement.
        capped = ordered[:-1] + [ordered[-2]]
        repeatable = .5 * float(np.median(ordered)) + .5 * float(np.mean(capped))
    fixture = (player.get('upcoming_fixtures') or {}).get(f'GW{gw}') or {}
    display = fixture.get('team_display', '')
    opponent = fixture.get('opponent_display', '').rsplit(' (', 1)[0]
    defence = None
    if opponent and display.endswith(('(H)', '(A)')):
        defence = opponent_defence(defensive_records() if records is None else records,
                                   opponent, cutoff, display.endswith('(A)'))
    return {'expected_minutes': max(0., min(90., _fh_float(player.get('expected_minutes')))),
            'repeatable_xgi90': repeatable, 'underlying_matches': len(rates),
            'opponent': opponent, 'opponent_home': display.endswith('(A)'),
            'opponent_defence': defence}


def emerging_player_evidence(player, gw):
    """Identify repeatable opportunity growth, not a points haul or a name.

    This is selection evidence, not extra forecast points. The fixture gate is
    supplied by the caller so good process alone cannot force a difficult buy.
    """
    cutoff = min(int(gw), int(_fh_float(player.get('next_gameweek'), gw)))
    rows = sorted((r for r in (player.get('current_season_history') or [])
                   if isinstance(r, dict) and 0 < _fh_float(r.get('round'),999) < cutoff),
                  key=lambda r: r['round'])[-6:]
    latest = rows[-3:]
    full = len(latest) == 3 and all(_fh_float(r.get('minutes')) >= 60 for r in latest)
    starts = full and all(_fh_float(r.get('starts'), 1.) > 0 for r in latest)
    complete = starts and all(r.get('expected_goals') is not None
                              and r.get('expected_assists') is not None for r in latest)
    rates = [90*(_fh_float(r.get('expected_goals'))+_fh_float(r.get('expected_assists')))
             /max(60.,_fh_float(r.get('minutes'))) for r in latest] if complete else []
    # Median plus a winsorised mean excludes a lone high-xGI appearance.
    ordered = sorted(rates)
    repeatable = (.5*ordered[1]+.5*(ordered[0]+2*ordered[1])/3.) if rates else None
    now = sum(_fh_float(r.get('minutes')) for r in latest)/3. if len(latest)==3 else 0.
    previous = rows[:-3]
    before = (sum(_fh_float(r.get('minutes')) for r in previous)/len(previous)) if previous else None
    rising_role = bool(starts and now >= 75 and before is not None and now-before >= 15)
    emerging = bool(rising_role and repeatable is not None and repeatable >= .25
                    and sum(v >= .20 for v in rates) >= 2)
    return {'emerging': emerging, 'rising_role': rising_role,
            'recent_minutes': now, 'previous_minutes': before,
            'recent_repeatable_xgi90': repeatable}


def player_selection_evidence(player, pool, gws):
    """Separate a proven asset's benchable fixture from persistent role/form risk."""
    position = int(player.get('element_type', 0))
    points = float(player.get('total_points', 0) or 0)
    rank = 1 + sum(float(p.get('total_points', 0) or 0) > points
                   for p in pool if int(p.get('element_type', 0)) == position)
    cutoff = min(int(gws[0]), int(player.get('next_gameweek') or gws[0]))
    history = sorted((r for r in player.get('current_season_history', []) if r.get('round', 999) < cutoff),
                     key=lambda r:r['round'])[-5:]
    recent = [r for r in history if float(r.get('minutes', 0) or 0) > 0]
    minutes = float(player.get('expected_minutes', 0) or 0)
    chance = float(player.get('chance_of_playing_next_round') if player.get('chance_of_playing_next_round') is not None else 100)
    fit = player.get('status') not in ('i', 's', 'u') and chance >= 100
    def fdr(gw):
        key = f'GW{gw}'
        return float((player.get('dynamic_opponent_fdr_by_gw') or {}).get(key,
                     ((player.get('upcoming_fixtures') or {}).get(key) or {}).get('team_fdr', 3)))
    fixtures = [fdr(g) for g in gws[:3]]
    profile = close_call_profile(player, gws[0], records=())
    repeated_blanks = len(recent) >= 2 and all(float(r.get('total_points', 0) or 0) <= 2 for r in recent[-2:])
    consecutive_blanks = 0
    for row in reversed(recent):
        if float(row.get('total_points',0) or 0)>2:
            break
        consecutive_blanks += 1
    gi = profile['repeatable_xgi90']
    # [KEYWORD: OWNED_CORE_NOT_WEEKLY_TARGET] Season totals are corroboration,
    # never a quota or xP boost. Two blanks need role/process deterioration too.
    process_weak = gi is not None and gi < .15 and position in (3, 4)
    # [KEYWORD: SUSTAINED_ATTACKER_BLANK_REVIEW] Normal minutes must not hide
    # three consecutive low returns. This is a repair priority, not a change
    # to forecast xP or an automatic sale: a legal positive upgrade is required.
    sustained_attack_blank = position in (3,4) and consecutive_blanks >= 3
    repair = (not fit or minutes < 55 or sustained_attack_blank
              or (repeated_blanks and (minutes < 72 or process_weak)))
    proven = len(history) >= 3 and points > 0 and rank <= {1:2, 2:5, 3:5, 4:3}.get(position, 0)
    core = proven and fit and minutes >= 75 and not repair
    form = float(player.get('form', 0) or 0)
    emerging = emerging_player_evidence(player, gws[0])
    secure_role = minutes >= 75 or (minutes >= 65 and emerging['emerging'])
    incoming_good = (fit and not repair and secure_role and fixtures[0] <= 3.25
                     and sum(fixtures)/len(fixtures) <= 3.6 and len(history) >= 3
                     and (form >= 4 or (gi is not None and gi >= .25)))
    # Require evidence relevant to the player's position. An attacking team
    # advantage alone does not support a goalkeeper or defender hold.
    current_forecast = int(player.get('next_gameweek') or 0) == int(gws[0])
    attacking = position in (3, 4)
    team_xg = float(player.get('fixture_team_xg') or 0)
    opponent_xg = float(player.get('fixture_opponent_xg') or 0)
    clean_sheet_chance = float(player.get('fixture_cs_prob') or 0)
    strong_matchup = current_forecast and (
        (team_xg >= 1.7 and 0 < opponent_xg <= team_xg - 0.5)
        if attacking else clean_sheet_chance >= 40
    )
    green_fixture = fixtures[0] <= 2.5 and (
        attacking or not current_forecast or clean_sheet_chance >= 30
    )
    can_hold = proven and fit and minutes >= 70 and _fh_float(player.get("availability_multiplier"), 1.) >= .99
    matchup_support = fixture_matchup_evidence(player, gws[0]) if can_hold else ""
    fixture_hold = (
        can_hold and (
            bool(matchup_support) or ((green_fixture or strong_matchup)
                                      and (not repair or (attacking and gi is not None and gi >= .25)))
        )
    )
    return {'season_position_rank':rank, 'proven_core':core, 'repair_priority':repair,
            'repeated_blanks':repeated_blanks, 'expected_minutes':minutes,
            'consecutive_blanks':consecutive_blanks,
            'repeatable_xgi90':gi, 'upcoming_fdr':fixtures, 'incoming_good':incoming_good,
            'emerging_evidence':emerging, 'fixture_hold':fixture_hold, 'matchup_reason':matchup_support,
            'benchable_fixture':core and fixtures[0] >= 3.5 and any(f <= 3.25 for f in fixtures[1:])}



def close_call_selection_values(players, gw):
    """Reorder existing preference values only inside same-position 0.10 xP groups."""
    values = {id(p): player_gw_xp(p, gw) + _lineup_signal(involvement_selection_bonus, p, gw) for p in players}
    evidence = []
    cache = _lineup_signals.get()
    if cache is None:
        records = defensive_records()
    else:
        if defensive_records not in cache:
            cache[defensive_records] = defensive_records()
        records = cache[defensive_records]
    for position in (1, 2, 3, 4):
        remaining = sorted((p for p in players if p.get('element_type') == position
                            and player_gw_xp(p, gw) >= 1 and _fh_float(p.get('expected_minutes')) >= 45
                            and p.get('status') not in ('i', 's', 'u')),
                           key=lambda p: (-player_gw_xp(p, gw), str(p.get('id'))))
        while remaining:
            top = player_gw_xp(remaining[0], gw)
            group = [p for p in remaining if top - player_gw_xp(p, gw) <= .10 + 1e-9]
            remaining = remaining[len(group):]
            if len(group) < 2:
                continue
            profiles = {id(p): close_call_profile(p, gw, records) for p in group}
            assessments = {id(p): player_selection_evidence(p, players, [gw]) for p in group}
            max_minutes = max(profiles[id(p)]['expected_minutes'] for p in group)
            complete_gi = all(profiles[id(p)]['repeatable_xgi90'] is not None for p in group)
            complete_defence = all(profiles[id(p)]['opponent_defence'] is not None for p in group)
            best_gi = max((profiles[id(p)]['repeatable_xgi90'] or 0) for p in group)
            def priority(p):
                profile = profiles[id(p)]
                # [KEYWORD: CLOSE_CALL_SELECTION_ORDER] Five-minute and 0.10
                # xGI90 bands avoid treating tiny estimate differences as fact.
                minutes_band = -int((max_minutes - profile['expected_minutes'] + 1e-9) / 5.)
                gi_band = (-int((best_gi - profile['repeatable_xgi90'] + 1e-9) / .10)
                           if complete_gi and position != 1 else 0)
                # Conceding opponents help attackers. Keepers/defenders instead
                # use the existing fixture clean-sheet estimate, never GA alone.
                if position in (3, 4):
                    matchup = profile['opponent_defence']['defensive_weakness'] if complete_defence else 0.
                else:
                    matchup = _fh_float((p.get('fixture_cs_prob_by_gw') or {}).get(f'GW{gw}'))
                emerging = assessments[id(p)]['emerging_evidence']['emerging']
                return (not assessments[id(p)]['repair_priority'], minutes_band, gi_band, emerging,
                        matchup, player_gw_xp(p, gw), str(p.get('id')))
            ranked = sorted(group, key=priority, reverse=True)
            # Reassign, rather than add another form/fixture bonus. The group's
            # existing utility range, raw forecasts and other candidates stay intact.
            slots = sorted((values[id(p)] for p in group), reverse=True)
            if slots[0] - slots[-1] < 1e-6:
                slots = [slots[0] - i * 1e-6 for i in range(len(slots))]
            for p, slot in zip(ranked, slots):
                values[id(p)] = slot
            evidence.append({'position': position, 'xp_span': round(top - player_gw_xp(group[-1], gw), 4),
                             'ranked': [{'id': p.get('id'), 'name': p.get('web_name'),
                                         'raw_xp': player_gw_xp(p, gw), **profiles[id(p)]} for p in ranked]})
    return values, evidence


def involvement_selection_bonus(player,gw,*,captain=False):
    base=player_gw_xp(player,gw)
    known=int(_fh_float(player.get('next_gameweek'),gw))
    cutoff=min(int(gw),known)
    history=[r for r in (player.get('current_season_history') or []) if isinstance(r,dict)
             and int(_fh_float(r.get('round'),999))<cutoff and _fh_float(r.get('minutes'))>=60]
    history=sorted(history,key=lambda r:int(r['round']))[-3:]
    if len(history)<3:return 0.
    weights=np.array([.8**(len(history)-1-i) for i in range(len(history))]);weights/=weights.sum()
    recent_points=sum(w*_fh_float(r.get('total_points')) for w,r in zip(weights,history))
    # Missing xG/xA is not an observed zero. Involvement then stays neutral.
    complete=all(r.get('expected_goals') is not None and r.get('expected_assists') is not None for r in history)
    pos=int(player.get('element_type',0) or 0);goal_points={1:6.,2:6.,3:5.,4:4.}.get(pos,4.)
    comp=(player.get('xp_components_by_gw') or {}).get(f'GW{gw}') or player.get('xp_components') or {}
    forecast_gi=(_fh_float(comp.get('goal'))/goal_points+_fh_float(comp.get('assist'))/3.)
    minutes=max(0.,min(90.,_fh_float(player.get('expected_minutes'),80.)))
    rates=[min(1.5,90*(_fh_float(r.get('expected_goals'))+_fh_float(r.get('expected_assists')))
               /max(60.,_fh_float(r.get('minutes')))) for r in history] if complete else []
    cap=sorted(rates)[-2] if rates else 0.
    recent_gi=sum(w*min(rate,cap) for w,rate in zip(weights,rates))*minutes/90. if complete else forecast_gi
    # Three observations receive half authority. Today's evidence decays for
    # future fixtures; no future actuals or current price enters this signal.
    authority=len(history)/(len(history)+3.) * .8**max(0,int(gw)-known)
    points_delta=max(-4.,min(4.,recent_points-base))*authority
    gi_delta=max(-.30,min(.30,recent_gi-forecast_gi))*authority if complete and comp else 0.
    cs=_fh_float(comp.get('clean_sheet'));dc=_fh_float(comp.get('defcon'))
    if captain:
        bonus=.35*points_delta+.50*gi_delta-.20*cs
        return max(-1.,min(1.,bonus))
    bonus=.10*points_delta+.75*gi_delta+.06*dc-.08*cs
    return max(-.50,min(.50,bonus))


def choose_model_captain(xi,gw,*,minimum_raw=None):
    if not xi:return None
    highest=max(player_gw_xp(p,gw) for p in xi)
    eligible=[p for p in xi if player_gw_xp(p,gw)>=highest-CAPTAIN_NEAR_TIE_XP-1e-9
              and (minimum_raw is None or player_gw_xp(p,gw)>=minimum_raw-1e-9)]
    if not eligible:eligible=list(xi)
    return max(eligible,key=lambda p:(player_gw_xp(p,gw)+_lineup_signal(captain_selection_bonus,p,gw),
                                     player_gw_xp(p,gw),str(p.get('id'))))


def captain_selection_bonus(player, gw, policy=None):
    """Shared, bounded captain preference; never changes published player xP."""
    if policy is None:
        from utils.captaincy_tracking import active_captain_policy
        policy=active_captain_policy(min(int(gw),int(_fh_float(player.get('next_gameweek'),gw))))
    if policy=='raw_xp':return 0.
    if policy=='joint_goal_environment':
        base=involvement_selection_bonus(player,gw,captain=True)
        evidence=captain_goal_environment(player,gw)
        if evidence is None:return base
        # A bounded risk preference, not extra expected FPL points. The joint
        # event avoids multiplying two correlated probabilities as independent.
        return max(-1.,min(1.,base+2.*evidence['player_goal_and_team_two_plus']-1.))
    if policy=='attack_routes':
        comp=((player.get('xp_components_by_gw') or {}).get(f'GW{gw}')
              or player.get('xp_components') or {})
        return max(-.75,min(.75,.25*(_fh_float(comp.get('goal'))+_fh_float(comp.get('assist')))
                           -.5*_fh_float(comp.get('clean_sheet'))))
    return involvement_selection_bonus(player,gw,captain=True)


def captain_goal_environment(player,gw):
    """P(player scores AND team scores >=2), using Poisson goal splitting.

    Given appearance, player goals and teammates' goals split the team's rate.
    P(Gp>=1,T>=2)=1-exp(-lp)-lp*exp(-lt). Appearance is a separate mixture;
    goal xP already includes minutes/availability, so recover its conditional
    rate rather than discounting it twice. Missing/incoherent inputs are neutral.
    """
    import math
    comp=((player.get('xp_components_by_gw') or {}).get(f'GW{gw}')
          or player.get('xp_components') or {})
    team_map=player.get('fixture_team_xg_by_gw') or {}
    raw_team=team_map.get(f'GW{gw}',comp.get('team_attack_xg_budget',player.get('fixture_team_xg')))
    goal_points={1:6.,2:6.,3:5.,4:4.}.get(int(player.get('element_type',0) or 0))
    if raw_team is None or comp.get('goal') is None or goal_points is None:return None
    try:
        team=float(raw_team);unconditional=float(comp['goal'])/goal_points
        if not all(math.isfinite(v) for v in (team,unconditional)) or team<=0 or unconditional<0:return None
    except (TypeError,ValueError):return None
    play=appearance_probability(player,gw)
    if play<=0:return dict(player_goal_probability=0.,player_goal_and_team_two_plus=0.,team_xg=team,player_xg=0.)
    conditional=unconditional/play
    if conditional>team+1e-6:return None
    goal=play*(-math.expm1(-conditional))
    joint=play*(-math.expm1(-conditional)-conditional*math.exp(-team))
    return dict(player_goal_probability=max(0.,min(1.,goal)),
                player_goal_and_team_two_plus=max(0.,min(goal,joint)),
                team_xg=team,player_xg=unconditional)


def extract_gw_xp_map(p, target_gws, optimizer=False):
    """
    Extract individual predicted xP for every GW.

    Raw predicted_xp_by_gw is kept for UI/display.
    optimizer_xp_by_gw is used only for squad/lineup decisions when available.
    """
    by_gw_dict = (
        p.get('optimizer_xp_by_gw')
        if optimizer
        else p.get('predicted_xp_by_gw')
    ) or p.get('predicted_xp_by_gw', {}) or {}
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

def extract_team_info(p, dynamic_team_map):
    team_name = p.get('team_name') or p.get('club') or p.get('team_short_name')
    if team_name and not str(team_name).isdigit():
        return str(team_name), str(team_name)

    team_id = p.get('team') or p.get('team_id') or p.get('team_code') or '1'
    str_team_id = str(team_id).strip()

    if str_team_id in dynamic_team_map:
        return str_team_id, dynamic_team_map[str_team_id]

    return str_team_id, "N/A"

def _historical_optimizer_blend():
    """Conservative adjustment, derived only from prior completed GWs."""
    try:
        feedback_path = Path(__file__).resolve().parents[1] / 'decision_feedback.json'
        d = json.loads(feedback_path.read_text(encoding='utf-8'))
        value = float(d.get('recommended_optimizer_blend', 1.0))
        return max(0.5, min(1.0, value))
    except (OSError, ValueError, TypeError):
        return 1.0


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
    blend = _historical_optimizer_blend()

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
        gw_xp_map = extract_gw_xp_map(p, target_gws, optimizer=False)
        optimizer_gw_xp_map = extract_gw_xp_map(p, target_gws, optimizer=True)
        if blend < 1.0:
            optimizer_gw_xp_map = {
                gw: round((1.0-blend)*gw_xp_map.get(gw,0.0)+blend*xp, 4)
                for gw,xp in optimizer_gw_xp_map.items()
            }
        total_horizon_xp = sum(gw_xp_map.values())
        optimizer_horizon_xp = sum(optimizer_gw_xp_map.values())
        
        p_copy = dict(p)
        p_copy['id'] = p_id
        p_copy['web_name'] = p.get('web_name') or p.get('name') or 'Player'
        p_copy['element_type'] = pos_id
        p_copy['team_id'] = team_id
        p_copy['team_name'] = team_name
        p_copy['gw_xp_map'] = gw_xp_map
        p_copy['optimizer_gw_xp_map'] = optimizer_gw_xp_map
        p_copy['predicted_points'] = round(total_horizon_xp, 2)
        p_copy['optimizer_points'] = round(optimizer_horizon_xp, 2)
        p_copy['team_defensive_reliability'] = float(
            p.get('team_defensive_reliability', 1.0) or 1.0
        )
        p_copy['team_defensive_strength'] = float(
            p.get('team_defensive_strength', 3.0) or 3.0
        )
        p_copy['defensive_team_strength_by_gw'] = (
            p.get('defensive_team_strength_by_gw', {}) or {}
        )
        p_copy['team_defensive_quality_index'] = float(
            p.get('team_defensive_quality_index', 0.35) or 0.35
        )
        p_copy['historical_team_cs_rate'] = float(
            p.get('historical_team_cs_rate', 25.0) or 25.0
        )
        p_copy['historical_team_gc_per_match'] = float(
            p.get('historical_team_gc_per_match', 1.45) or 1.45
        )
        p_copy['now_cost'] = extract_cost(p)
        p_copy['status'] = p.get('status', 'a')
        p_copy['availability_multiplier'] = float(p.get('availability_multiplier', 1.0) or 0.0)
        p_copy['availability_label'] = p.get('availability_label', 'AVAILABLE')
        p_copy['availability_chance'] = p.get('availability_chance', 100.0)
        p_copy['news'] = p.get('news', '')
        players.append(p_copy)

    return players

def horizon_weights(target_gws):
    """
    Opening-squad horizon weighting.

    The Team page is an OPENING-SQUAD builder, not a transfer planner.
    Therefore, when the user explicitly selects GW1-GW19, later fixtures must
    still carry meaningful authority.

    Instead of setting an aggressive per-week decay, define how much the LAST
    selected GW should matter relative to the FIRST selected GW:

      1 GW      -> 100%
      2-3 GWs   -> ~96%
      4-5 GWs   -> ~92%
      6-10 GWs  -> ~84%
      11-19 GWs -> ~75%
      20+ GWs   -> ~70%

    The per-GW decay is derived from that endpoint retention. Weights are then
    normalized to mean 1.0 so the objective scale remains stable.

    Example:
      GW1-GW19: GW19 retains ~75% of GW1's weight, rather than collapsing to
      roughly one-sixth of GW1 under the previous aggressive decay.
    """
    gws = list(target_gws or [])
    if not gws:
        return {}

    horizon_len = len(gws)

    if horizon_len <= 1:
        return {f"GW{gws[0]}": 1.0}
    elif horizon_len <= 3:
        terminal_retention = 0.96
    elif horizon_len <= 5:
        terminal_retention = 0.92
    elif horizon_len <= 10:
        terminal_retention = 0.84
    elif horizon_len <= 19:
        terminal_retention = 0.75
    else:
        terminal_retention = 0.70

    per_gw_decay = terminal_retention ** (1.0 / float(horizon_len - 1))

    raw = [
        (gw, per_gw_decay ** i)
        for i, gw in enumerate(gws)
    ]

    mean_w = sum(w for _, w in raw) / len(raw)
    if mean_w <= 0:
        return {f"GW{gw}": 1.0 for gw in gws}

    return {
        f"GW{gw}": w / mean_w
        for gw, w in raw
    }

def defensive_horizon_scale(target_gws):
    """
    How much structural defensive ceiling should influence squad selection.

    One fixture should still be driven mainly by that fixture.
    As the horizon grows, repeatable team defensive quality matters more.

      1 GW   -> 0.00
      5 GWs -> ~0.33
      10 GWs-> ~0.75
      13+    -> 1.00
    """
    horizon_len = max(1, len(list(target_gws or [])))
    return max(0.0, min(1.0, (horizon_len - 1) / 12.0))

def defensive_quality_multiplier(player, gw, target_gws):
    """
    Decision-only long-horizon team-quality adjustment.

    For GKP/DEF:
      historical clean sheets + goals conceded carry the strongest structural
      importance because those positions receive 4 CS points.

    For MID:
      the same signal is applied at one-quarter strength because midfielders
      receive 1 clean-sheet point.

    FWD:
      no defensive-quality bonus is applied because forwards receive no clean-
      sheet points. Their team quality already reaches them through attacking xG,
      FDR and fixture context in generate_predictions.py.

    No club names are hardcoded.
    """
    pos = player.get('element_type')
    if pos not in (1, 2, 3):
        return 1.0

    scale = defensive_horizon_scale(target_gws)

    try:
        quality = float(player.get('team_defensive_quality_index', 0.50) or 0.50)
    except (TypeError, ValueError):
        quality = 0.50
    quality = max(0.0, min(1.0, quality))

    try:
        reliability = float(player.get('team_defensive_reliability', 0.80) or 0.80)
    except (TypeError, ValueError):
        reliability = 0.80
    reliability = max(0.65, min(1.0, reliability))

    # Convert quality around neutral 0.50 into a modest structural multiplier.
    # At a full long horizon:
    #   elite defence (~1.0) -> about +7%
    #   average (~0.5)       -> neutral
    #   weak (~0.1)          -> about -6%
    adjustment = (quality - 0.50) * 0.14 * scale

    # Low-evidence teams receive a small additional uncertainty discount.
    adjustment += (reliability - 0.85) * 0.05 * scale

    # MID gets only one CS point versus four for DEF/GKP.
    if pos == 3:
        adjustment *= 0.25

    return max(0.90, min(1.08, 1.0 + adjustment))

def team_defensive_profile(players, team_id, target_gws):
    """
    Team structural profile used by defensive-correlation control.
    Returns historical defensive quality (0-1) and evidence reliability.
    """
    defenders = [
        p for p in players
        if str(p.get('team_id')) == str(team_id)
        and p.get('element_type') in (1, 2)
    ]

    if not defenders:
        return 0.50, 1.0

    quality_values = []
    reliability_values = []

    for p in defenders:
        try:
            quality_values.append(
                max(
                    0.0,
                    min(
                        1.0,
                        float(p.get('team_defensive_quality_index', 0.50) or 0.50),
                    ),
                )
            )
        except (TypeError, ValueError):
            quality_values.append(0.50)

        try:
            reliability_values.append(
                max(
                    0.65,
                    min(
                        1.0,
                        float(p.get('team_defensive_reliability', 1.0) or 1.0),
                    ),
                )
            )
        except (TypeError, ValueError):
            reliability_values.append(1.0)

    avg_quality = sum(quality_values) / len(quality_values)
    avg_reliability = sum(reliability_values) / len(reliability_values)

    return avg_quality, avg_reliability

def bench_insurance_weight(player):
    """
    Small generic insurance value for a player while he is BENCHED.

    Starting xP is worth 100%.
    Bench xP is worth only a small fraction because bench players mainly provide
    autosub/rotation cover rather than direct weekly points.

    Backup goalkeepers receive less insurance value than outfield substitutes.
    """
    try:
        availability = float(player.get('availability_multiplier', 1.0) or 0.0)
    except (TypeError, ValueError):
        availability = 1.0

    availability = max(0.0, min(1.0, availability))
    pos = player.get('element_type')

    # Keep genuine autosub/rotation insurance, but do not let a strong expensive
    # player earn too much objective value merely by sitting on the bench.
    base = 0.005 if pos == 1 else 0.02
    return base * availability


def appearance_probability(player,gw):
    """P(appears), with fitness applied once and no target/future observations."""
    comp=((player.get('xp_components_by_gw') or {}).get(f'GW{gw}') or {})
    model=comp.get('minutes_probabilities_if_available') or {}
    if isinstance(model,dict) and model.get('play') is not None:
        probability=_fh_float(model['play'])
    elif player.get('smoothed_appearance_probability') is not None:
        probability=_fh_float(player['smoothed_appearance_probability'])
    else:
        cutoff=min(int(gw),int(_fh_float(player.get('next_gameweek'),gw)))
        rows=sorted((r for r in (player.get('current_season_history') or [])
                     if isinstance(r,dict) and 0<_fh_float(r.get('round'),999)<cutoff),
                    key=lambda r:r['round'])[-6:]
        weights=[.85**(len(rows)-1-i) for i in range(len(rows))]
        prior=max(0.,min(.98,_fh_float(player.get('expected_minutes'))/60.))
        probability=(2*prior+sum(w*(_fh_float(r.get('minutes'))>0) for w,r in zip(weights,rows)))/(2+sum(weights))
    availability=_fh_float(comp.get('availability_multiplier'),
                            _fh_float(player.get('availability_multiplier'),1.))
    return max(0.,min(1.,probability))*max(0.,min(1.,availability))


def bench_cover_weights(players,gw):
    """Approximate autosub opportunity per reserve, not a bonus for buying points.

    A legal forecast XI supplies the risk reference. Expected missing compatible
    starters are shared over three outfield reserve slots. Actual weekly starts
    elsewhere in the horizon already earn full xP in the squad solver.
    """
    bypos={pos:sorted((p for p in players if p.get('element_type')==pos),
                     key=lambda p:(-player_gw_xp(p,gw),str(p.get('id')))) for pos in (1,2,3,4)}
    candidates=[]
    for d in range(3,6):
        for m in range(2,6):
            f=10-d-m
            if not 1<=f<=3:continue
            if any(len(bypos[pos])<n for pos,n in ((1,1),(2,d),(3,m),(4,f))):continue
            xi=bypos[1][:1]+bypos[2][:d]+bypos[3][:m]+bypos[4][:f]
            candidates.append((sum(player_gw_xp(p,gw) for p in xi),xi,{2:d,3:m,4:f}))
    if not candidates:return {p:0. for p in (1,2,3,4)}
    _,xi,counts=max(candidates,key=lambda r:r[0]);result={1:1-appearance_probability(xi[0],gw)}
    for pos in (2,3,4):
        opportunities=0.
        for starter in xi[1:]:
            final=dict(counts);final[starter['element_type']]-=1;final[pos]+=1
            if 3<=final[2]<=5 and 2<=final[3]<=5 and 1<=final[4]<=3:
                opportunities+=1-appearance_probability(starter,gw)
        result[pos]=min(1.,max(0.,opportunities/3.))
    return result

def value_above_replacement(players):
    """
    Compute a light positional Value Above Replacement (VAR) tie-breaker.
    The primary objective remains usable XI xP; VAR only helps allocate budget
    more efficiently between near-equal solutions.
    """
    by_pos = {1: [], 2: [], 3: [], 4: []}
    for p in players:
        if p.get('element_type') in by_pos:
            by_pos[p['element_type']].append(p)

    replacement_by_pos = {}
    for pos, group in by_pos.items():
        if not group:
            replacement_by_pos[pos] = 0.0
            continue

        # Use a lower-quartile viable baseline rather than the absolute minimum,
        # which is often a non-playing player.
        pts = sorted(float(p.get('optimizer_points', p.get('predicted_points', 0.0)) or 0.0) for p in group)
        idx = max(0, min(len(pts) - 1, int(round((len(pts) - 1) * 0.30))))
        replacement_by_pos[pos] = pts[idx]

    vals = []
    for p in players:
        base = replacement_by_pos.get(p.get('element_type'), 0.0)
        vals.append(max(0.0, float(p.get('optimizer_points', p.get('predicted_points', 0.0)) or 0.0) - base))
    return np.array(vals, dtype=float)

CLOSE_CALL_SECONDARY_MAX_BONUS = 0.55

CLOSE_CALL_SECONDARY_MAX_PENALTY = -0.25

def player_reliability_profile(player):
    """Return a dynamic, season-aware reliability profile for completed GWs.

    Reliability is intentionally separate from canonical xP.  It measures how
    repeatably a player has produced a useful FPL floor across meaningful
    appearances and how much of the *season-to-date* reliability target the
    player has actually earned.

    A meaningful appearance is 60+ minutes.  We track:
      * useful scores: 4+ points;
      * strong returns: 5+ points;
      * hard blanks: <=2 points.

    The required number of useful returns rises automatically as the season
    grows.  The target is ~74% of completed GWs, rounded to the nearest whole
    return.  That gives the intended early-season progression (for example
    4/6, 5/7, 6/8, 7/9, 7/10) without hard-coding individual gameweeks.
    Players who miss meaningful appearances also lose evidence/coverage, so a
    short hot spell cannot retain a mature reliability score indefinitely.
    """
    history = player.get("current_season_history") or []
    meaningful = []
    completed_gws = 0
    for row in history if isinstance(history, list) else []:
        if not isinstance(row, dict):
            continue
        try:
            rnd = int(float(row.get("round", 0) or 0))
        except (TypeError, ValueError):
            rnd = 0
        completed_gws = max(completed_gws, rnd)
        try:
            mins = float(row.get("minutes", 0.0) or 0.0)
        except (TypeError, ValueError):
            mins = 0.0
        if mins < 60.0:
            continue
        try:
            pts = float(row.get("total_points", 0.0) or 0.0)
        except (TypeError, ValueError):
            pts = 0.0
        meaningful.append(pts)

    # Fallback for incomplete history rows: infer completed rounds from the
    # player's next GW, but never manufacture more history than we have seen.
    if completed_gws <= 0:
        try:
            completed_gws = max(0, int(player.get("next_gameweek", 1) or 1) - 1)
        except (TypeError, ValueError):
            completed_gws = 0

    n = len(meaningful)
    useful_4 = sum(1 for pts in meaningful if pts >= 4.0)
    returns_5 = sum(1 for pts in meaningful if pts >= 5.0)
    blanks = sum(1 for pts in meaningful if pts <= 2.0)

    # Dynamic season threshold.  74% with round-half-up reproduces the desired
    # progression while remaining generic for every future GW.
    if completed_gws > 0:
        required_useful = max(1, int((0.74 * completed_gws) + 0.5))
    else:
        required_useful = max(1, int((0.74 * max(1, n)) + 0.5))

    target_attainment = min(1.0, useful_4 / float(required_useful)) if required_useful else 0.0
    season_coverage = min(1.0, n / float(completed_gws)) if completed_gws > 0 else 0.0

    # Neutral prior prevents 1/1 or 2/2 samples from looking perfectly reliable.
    prior_n = 1.5
    useful_rate = (useful_4 + 0.50 * prior_n) / (n + prior_n) if n or prior_n else 0.50
    return_rate = (returns_5 + 0.40 * prior_n) / (n + prior_n) if n or prior_n else 0.40
    nonblank_rate = ((n - blanks) + 0.60 * prior_n) / (n + prior_n) if n or prior_n else 0.60

    # Evidence authority now grows with the season denominator instead of
    # becoming permanently "full" after six appearances.  A player who keeps
    # playing 60+ minutes every week can retain full authority; missed starts,
    # cameos and long absences reduce it automatically.
    evidence_denominator = max(6, completed_gws) if completed_gws > 0 else 6
    sample_authority = min(1.0, n / float(evidence_denominator))

    try:
        expected_minutes = max(0.0, min(90.0, float(player.get("expected_minutes", 0.0) or 0.0)))
    except (TypeError, ValueError):
        expected_minutes = 0.0
    role_security = expected_minutes / 90.0

    repeatability = (
        (0.40 * useful_rate)
        + (0.20 * return_rate)
        + (0.15 * nonblank_rate)
        + (0.25 * target_attainment)
    )
    # Coverage matters increasingly as the season grows: reliable players need
    # to keep producing, not merely preserve an old 4/6 record into GW15+.
    coverage_factor = 0.75 + (0.25 * season_coverage)
    repeatability *= coverage_factor
    # Pull repeatability toward neutral until enough season evidence exists.
    repeatability = 0.50 + sample_authority * (repeatability - 0.50)
    reliability_score = 100.0 * ((0.85 * repeatability) + (0.15 * role_security))

    # Active FPL availability doubt is a forward-looking reliability risk.
    # This does not alter canonical xP; it informs the robust Team decision layer.
    try:
        availability = float(player.get("availability_multiplier", 1.0) or 0.0)
    except (TypeError, ValueError):
        availability = 1.0
    availability = max(0.0, min(1.0, availability))
    status = str(player.get("status", "a") or "a").lower()
    if status == "a" and availability >= 0.999:
        availability = 1.0
    availability_penalty = 50.0 * max(0.0, 1.0 - availability)
    adjusted_reliability_score = max(0.0, min(100.0, reliability_score - availability_penalty))

    return {
        "completed_gws": completed_gws,
        "meaningful_apps": n,
        "required_useful_returns": required_useful,
        "target_attainment": target_attainment,
        "season_coverage": season_coverage,
        "useful_4_count": useful_4,
        "returns_5_count": returns_5,
        "blank_count": blanks,
        "useful_4_rate": useful_4 / n if n else 0.0,
        "return_5_rate": returns_5 / n if n else 0.0,
        "blank_rate": blanks / n if n else 0.0,
        "sample_authority": sample_authority,
        "role_security": role_security,
        "availability": availability,
        "raw_score": max(0.0, min(100.0, reliability_score)),
        "score": adjusted_reliability_score,
    }

def comparable_active_window(player):
    """Evidence since the beginning of a sustained 60+ minute playing run.

    Exclude pre-role zero-minute weeks and brief introductory cameos, without
    assuming a transfer date. Require >= 4 starts, and shrink short samples
    toward full-season evidence. Never alter canonical prediction xP here.
    """
    history = player.get('current_season_history') or []
    rows = []
    for r in history if isinstance(history, list) else []:
        if not isinstance(r, dict):
            continue
        try:
            rows.append((int(r.get('round', 0) or 0),
                         float(r.get('minutes', 0) or 0),
                         float(r.get('total_points', 0) or 0)))
        except (ValueError, TypeError):
            continue
    rows.sort()
    meaningful = [r for r in rows if r[1] >= 60]
    if len(meaningful) < 4:
        return None
    # A recently established role counts from its first sustained start;
    # avoid claiming this identifies an actual transfer or injury date.
    first_round = meaningful[0][0]
    window = [r for r in rows if r[0] >= first_round]
    starts = [r for r in window if r[1] >= 60]
    if len(starts) < 4 or len(starts)/max(1, len(window)) < 0.75:
        return None
    return {'from_gw': first_round, 'points': sum(r[2] for r in window),
            'games': len(window), 'starts': len(starts),
            'ppg': sum(r[2] for r in window) / max(1, len(window))}


def common_gameweek_comparison(a, b):
    """Actual points over gameweeks both players were eligible to be assessed.

    Begins with the later established-role GW (when available). This is a
    diagnostic, not a rule that future predictions must have the same order.
    """
    wa, wb = comparable_active_window(a), comparable_active_window(b)
    if not wa or not wb:
        return None
    first = max(wa['from_gw'], wb['from_gw'])
    def window(player):
        return [r for r in player.get('current_season_history', [])
                if isinstance(r, dict) and int(r.get('round', 0) or 0) >= first]
    aa, bb = window(a), window(b)
    return {'from_gw': first,
            'a_points': sum(float(r.get('total_points', 0) or 0) for r in aa),
            'b_points': sum(float(r.get('total_points', 0) or 0) for r in bb),
            'a_rounds': len(aa), 'b_rounds': len(bb)}


def season_core_evidence(player):
    """Position-neutral, season-to-date evidence; no player names or fixed GW.

    Use points *per available game* as well as total points: recent signings
    must not be punished for matches before joining the league/club.
    """
    def num(key, default=0.0):
        try:
            return float(player.get(key, default) or 0.0)
        except (TypeError, ValueError):
            return default
    pts = max(0.0, num('total_points'))
    ppg = max(0.0, num('points_per_match', num('points_per_game')))
    form = max(0.0, num('form'))
    profile = player_reliability_profile(player)
    coverage = float(profile.get('season_coverage', 0.0))
    authority = float(profile.get('sample_authority', 0.0))
    history = player.get('current_season_history') or []
    recent = [float(r.get('total_points', 0) or 0) for r in history[-4:] if isinstance(r, dict) and float(r.get('minutes', 0) or 0) >= 60]
    recent_avg = sum(recent) / len(recent) if recent else form
    # An established 4+-game sample qualifies; minutes and availability still
    # govern whether recent production can be expected to recur.
    sample = min(1.0, len(history) / 5.0) if history else 0.0
    active = comparable_active_window(player)
    # A player with four or more established starts must not be assessed as
    # though they were playing in earlier rounds when they had no settled role.
    # Shorter active windows are deliberately shrunk toward season evidence.
    active_ppg = ppg
    if active is not None:
        confidence = min(0.85, 0.45 + 0.08 * (active['starts'] - 4))
        active_ppg = confidence * active['ppg'] + (1.0 - confidence) * ppg
    quality = (0.44 * min(10.0, active_ppg) + 0.28 * min(10.0, recent_avg) + 0.18 * min(10.0, form) + 0.10 * min(10.0, pts / max(1.0, num('current_season_team_games', 7.0))))
    # A credible run of starts warrants confidence even if it began late;
    # still retain a coverage discount for small samples.
    effective_coverage = max(coverage, min(0.90, active['starts'] / 6.0)) if active is not None else coverage
    quality *= (0.55 + 0.45 * sample) * (0.75 + 0.25 * effective_coverage)
    return quality, authority, profile


def _fh_float(value, default=0.0):
    try:
        x = float(value)
        return x if np.isfinite(x) else float(default)
    except (TypeError, ValueError):
        return float(default)


def free_hit_week_selection_xp(player, raw_xp, gw):
    """One-week risk-aware decision utility, never a replacement for displayed xP.

    Only uses observations preceding the target GW, making it suitable for
    ongoing pipeline runs. Opponent FDR is an *additional uncertainty gate*;
    the underlying xP already reflects matchups, so this is bounded.
    """
    base = max(0.0, _fh_float(raw_xp, 0.0))
    if base == 0:
        return 0.0
    pos = int(player.get('element_type', 0) or 0)
    role = player.get('smoothed_start_probability')
    if role is None:
        role = max(0.0, min(1.0, _fh_float(player.get('expected_minutes'), 75) / 85.0))
    else:
        role = _fh_float(role, 0.85)
        if role > 1.0: role /= 100.0
    role = max(0.0, min(1.0, role))
    # Raw projected points already include expected minutes. This is a
    # manager's one-week downside preference, NOT a second xP multiplier.
    role_cost = 2.2 * max(0.0, 0.93 - role)
    hist = [r for r in (player.get('current_season_history') or [])
            if isinstance(r, dict) and int(_fh_float(r.get('round'), -1)) < int(gw)]
    hist.sort(key=lambda r: _fh_float(r.get('round'), 0))
    recent = hist[-4:]
    played = [r for r in recent if _fh_float(r.get('minutes'), 0) > 0]
    # Two genuine 0/1/2 point blanks matter; a missed week is a role signal,
    # not a fabricated zero-point performance.
    last_two = hist[-2:]
    # Repeated blanks matter only when the player actually appeared.  A lone
    # blank never cancels a run of productive starts (e.g. a difficult fixture).
    # If a 60+ minute blank still contained meaningful xG+xA, regard it as
    # unconverted opportunity rather than evidence of disappearing involvement.
    # These are decision-only discounts: projected xP already uses xG/xA.
    completed_blanks = [r for r in last_two if
                        _fh_float(r.get('minutes'), 0) >= 60 and
                        _fh_float(r.get('total_points'), 0) <= 2]
    evidence = min(1.0, len(played) / 3.0)
    blank_severity = 0.0
    if len(completed_blanks) == 2:
        involvement = [max(0.0, _fh_float(r.get('expected_goals'), 0)) +
                       max(0.0, _fh_float(r.get('expected_assists'), 0))
                       for r in completed_blanks]
        # Reward evidence of chances created, but don't excuse two blanks
        # entirely.  Only applies with genuine underlying FPL observations.
        average_involvement = sum(involvement) / len(involvement)
        blank_severity = max(0.35, 1.0 - 0.65 * min(1.0, average_involvement / 0.45))
    blank_cost = (0.72 if pos in (3, 4) else 0.12) * blank_severity * evidence
    # A DNP followed by a cameo (both below 60 minutes) is repeated role
    # uncertainty, distinct from an ordinary blank against a hard opponent.
    recent_role_minutes = [_fh_float(row.get('minutes'), 0) for row in last_two]
    cameo_role_cost = (0.95 if len(recent_role_minutes) == 2 and
                       max(recent_role_minutes) < 60 and
                       min(recent_role_minutes) == 0 else 0.0)
    # Discount one-off haul dependence when there are enough observed starts.
    returns = [_fh_float(r.get('total_points'), 0) for r in played]
    haul_cost = 0.0
    if len(returns) >= 3 and max(returns) >= 9:
        other = sorted(returns)[:-1]
        if sum(other) / len(other) <= 2.5:
            haul_cost = 0.28
    fdrs = player.get('dynamic_opponent_fdr_by_gw') or {}
    difficulty = _fh_float(fdrs.get(f'GW{gw}', 3.0), 3.0) if isinstance(fdrs, dict) else 3.0
    difficult_cost = max(0.0, difficulty - 3.35) * (0.24 if pos in (1, 2) else 0.15)
    # Favor easy fixtures modestly when two candidates are similarly projected.
    easy_bonus = min(0.16, max(0.0, 2.8 - difficulty) * 0.11)
    return round(max(0.0, base - min(1.8, role_cost + blank_cost + cameo_role_cost + haul_cost + difficult_cost) + easy_bonus), 5)




def horizon_consistent_selection_xp(player, raw_xp, gw, target_gws):
    """Single risk assessment for all horizons; uncertainty decays with lead time.

    The same role, returns, and matchup signals used for the Free Hit compete
    in every planning horizon.  An observed blank or today's uncertain lineup
    must not be projected unchanged 10 weeks ahead: blend the one-week risk
    score with existing long-horizon evidence as forecast lead increases.
    This is decision utility, never a rewrite of displayed expected points.
    """
    gws = list(target_gws or [gw])
    if len(gws) == 1:
        return free_hit_week_selection_xp(player, raw_xp, gw)
    first = min(gws)
    lead = max(0, int(gw) - int(first))
    base = max(0.0, _fh_float(raw_xp))
    risk_today = free_hit_week_selection_xp(player, base, first)
    # Don't use GW9's fixture adjustment as the fixture risk of GW14.
    # Apply today's role and recent-return discount to the FUTURE week's
    # own forecast, and limit that premium as evidence becomes stale.
    current_forecast = _fh_float((player.get('gw_xp_map') or {}).get(f'GW{first}'), base)
    role_recent_discount = max(-1.8, min(0.20, risk_today - current_forecast))
    carry = 0.78 ** lead
    horizon_evidence = evidence_adjusted_decision_xp(player, base, len(gws))
    evidence_delta = max(-1.0, min(1.0, horizon_evidence - base))
    # GW9 uses the same actual downside factors as Free Hit; subsequent GWs
    # retain a diminishing effect, while repeatability evidence matters more.
    score = base + carry * role_recent_discount + (1.0 - carry) * 0.35 * evidence_delta
    return max(0.0, round(score, 5))


def risk_adjusted_selection_bonus(player, base_xp, gw=None, target_gws=None):
    """Bounded reliability/availability utility for multi-GW Team selection.

    Canonical xP remains Stage 1.  Stage 2 asks how trustworthy that xP is.
    The adjustment is intentionally measured in xP-per-GW equivalents so the
    MILP can compare a volatile projected return with a repeatable one without
    pretending reliability is itself expected points.

    Reliability authority rises with horizon length because uncertainty compounds
    over repeated starts.  Current injury/doubt flags add a separate downside
    term that decays over the first few forecast weeks; the current-GW mean xP
    may already contain an availability multiplier upstream, so this is a small
    risk premium rather than a second availability multiplication.
    """
    target_gws = list(target_gws or [])
    h = len(target_gws)
    if h <= 1:
        reliability_scale = 0.08
    elif h <= 3:
        reliability_scale = 0.24
    elif h <= 6:
        reliability_scale = 0.38
    else:
        reliability_scale = 0.46

    profile = player_reliability_profile(player)
    authority = float(profile.get("sample_authority", 0.0) or 0.0)
    score = float(profile.get("score", 50.0) or 50.0)
    # 60 is deliberately near-neutral: established 70-80 reliability earns
    # meaningful credit, while repeated blanks/weak samples are discounted.
    reliability_signal = max(-1.0, min(1.0, (score - 60.0) / 22.0))
    bonus = reliability_scale * authority * reliability_signal

    # Require evidence: tiny samples should not receive a large bonus/penalty.
    if int(profile.get("meaningful_apps", 0) or 0) < 3:
        bonus *= 0.45

    try:
        availability = float(profile.get("availability", 1.0) or 0.0)
    except (TypeError, ValueError):
        availability = 1.0
    availability = max(0.0, min(1.0, availability))
    if availability < 0.999:
        try:
            first_gw = min(int(x) for x in target_gws)
            distance = max(0, int(gw) - first_gw) if gw is not None else 0
        except (TypeError, ValueError):
            distance = 0
        persistence = (1.0, 0.72, 0.50, 0.32, 0.18)[min(distance, 4)] if distance <= 4 else 0.10
        bonus -= 1.00 * (1.0 - availability) * persistence

    return max(-0.55, min(0.55, bonus))

def close_call_secondary_bonus(player, base_xp, gw=None, target_gws=None):
    """Decision-only evidence for near-equal canonical projections.

    The robust layer is NOT a second xP model.  Canonical xP stays primary.
    Inside the Stage-1 close-call band we use, in order of importance:
      * repeatability/reliability across 60+ minute appearances;
      * role/minutes authority;
      * repeated attacking returns;
      * current form and sustained realised output.

    A 4+ score is treated as a useful floor result, 5+ as a strong return, and
    <=2 as a hard blank.  This captures players who repeatedly return 4-8 points
    without pretending every 3-point appearance is a meaningful return.
    """
    try:
        base_xp = max(0.0, float(base_xp or 0.0))
    except (TypeError, ValueError):
        base_xp = 0.0

    profile = player_reliability_profile(player)
    authority = float(profile.get("sample_authority", 0.0) or 0.0)
    # 50 is neutral.  At a full six-match sample a 75 reliability score earns
    # about +0.18 xP/GW of Stage-2 credit; it never touches canonical xP.
    reliability_centered = (float(profile.get("score", 50.0)) - 50.0) / 50.0
    reliability_bonus = 0.60 * authority * reliability_centered

    history = player.get("current_season_history") or []
    attacking_returns = 0
    observed_60 = 0
    total_live_points = 0.0
    if isinstance(history, list):
        for row in history:
            if not isinstance(row, dict):
                continue
            try:
                row_minutes = float(row.get("minutes", 0.0) or 0.0)
            except (TypeError, ValueError):
                row_minutes = 0.0
            if row_minutes < 60.0:
                continue
            observed_60 += 1
            try:
                total_live_points += float(row.get("total_points", 0.0) or 0.0)
                goals = float(row.get("goals_scored", 0.0) or 0.0)
                assists = float(row.get("assists", 0.0) or 0.0)
            except (TypeError, ValueError):
                goals = assists = 0.0
            if goals > 0.0 or assists > 0.0:
                attacking_returns += 1

    # Ignore the first attacking return; repeated events carry the evidence.
    repeat_attack_signal = min(1.0, max(0, attacking_returns - 1) / 3.0)
    repeat_attack_bonus = 0.08 * authority * repeat_attack_signal

    try:
        form = max(0.0, float(player.get("form", 0.0) or 0.0))
    except (TypeError, ValueError):
        form = 0.0
    form_signal = max(-1.0, min(1.0, (form - base_xp) / 4.0))
    form_bonus = 0.06 * authority * form_signal

    realised_bonus = 0.0
    if observed_60 >= 4:
        realised_ppg = total_live_points / max(1, observed_60)
        realised_signal = max(-0.35, min(1.0, (realised_ppg - base_xp) / 3.0))
        sample_strength = min(1.0, observed_60 / 6.0)
        realised_bonus = 0.16 * sample_strength * realised_signal

    # Recent established-role evidence: compare the same latest five GWs for
    # every candidate. This lets a recent transfer/new starter earn credit from
    # full 90-minute games without diluting them with earlier bench cameos.
    # Bounded Stage-2 decision evidence only; never edits canonical xP.
    recent_rows = []
    if isinstance(history, list):
        recent_rows = sorted(
            (r for r in history if isinstance(r, dict) and r.get("round") is not None),
            key=lambda r: int(r.get("round") or 0),
        )[-5:]
    recent_role_bonus = 0.0
    if len(recent_rows) >= 4:
        try:
            recent_minutes = [float(r.get("minutes", 0.0) or 0.0) for r in recent_rows]
            recent_points = [float(r.get("total_points", 0.0) or 0.0) for r in recent_rows]
            regularity = sum(m >= 75.0 for m in recent_minutes) / len(recent_rows)
            useful_rate = sum(m >= 60.0 and pts >= 4.0 for m, pts in zip(recent_minutes, recent_points)) / len(recent_rows)
            # Neutral at 60% reliable starts and 50% useful returns. A poor
            # recent stretch may subtract value as well as a good one adding it.
            recent_role_bonus = (0.11 * (regularity - 0.60) + 0.14 * (useful_rate - 0.50))
            recent_role_bonus *= min(1.0, len(recent_rows) / 5.0)
        except (TypeError, ValueError):
            recent_role_bonus = 0.0

    value = reliability_bonus + repeat_attack_bonus + form_bonus + realised_bonus + recent_role_bonus

    # Thin long-horizon samples deserve less authority.
    try:
        minutes = max(0.0, float(player.get("minutes", 0.0) or 0.0))
    except (TypeError, ValueError):
        minutes = 0.0
    if len(list(target_gws or [])) >= 8:
        if minutes < 270.0:
            value -= 0.16 * (1.0 - (minutes / 270.0))
        elif minutes < 450.0:
            value -= 0.06 * (1.0 - ((minutes - 270.0) / 180.0))

    # Current evidence naturally decays deeper into a long forecast horizon.
    try:
        first_gw = min(int(x) for x in (target_gws or []))
        forecast_distance = max(0, int(gw) - first_gw) if gw is not None else 0
    except (TypeError, ValueError):
        forecast_distance = 0
    if forecast_distance >= 5:
        decay_steps = (forecast_distance - 4) / 2.0
        value *= max(0.45, 0.90 ** decay_steps)

    horizon_len = len(list(target_gws or []))
    if 3 <= horizon_len <= 6:
        value *= 1.20

    return max(
        CLOSE_CALL_SECONDARY_MAX_PENALTY,
        min(CLOSE_CALL_SECONDARY_MAX_BONUS, value),
    )

def horizon_fixture_robustness_adjustment(player, gw, target_gws):
    """Decision-only defensive fixture robustness; canonical xP is unchanged.

    Long-horizon totals can overrate DefCon-heavy defenders because 2 appearance
    points + DC can keep them near 4 xP even through fixtures where clean-sheet
    upside is genuinely poor.  Use the model's own projected opponent-xG profile
    and give extra weight to an immediately difficult cluster.  This acts only in
    Stage 2 and therefore cannot override a clearly superior raw projection.
    """
    if player.get('element_type') not in (1, 2):
        return 0.0

    target_gws = list(target_gws or [])
    if not target_gws:
        return 0.0

    xg_map = player.get('projected_opponent_xg_by_gw', {}) or {}
    fixtures = player.get('upcoming_fixtures', {}) or {}
    xgs = []
    fdrs = []
    for target_gw in target_gws:
        key = f"GW{target_gw}"
        try:
            xg = float(xg_map.get(key))
            if xg > 0:
                xgs.append(xg)
        except (TypeError, ValueError):
            pass
        info = fixtures.get(key, {}) if isinstance(fixtures, dict) else {}
        try:
            fdrs.append(max(1.0, min(5.0, float(info.get('team_fdr', 3.0) or 3.0))))
        except (TypeError, ValueError):
            fdrs.append(3.0)

    adjustment = 0.0
    if xgs:
        red_share = sum(1 for x in xgs if x >= 1.55) / len(xgs)
        green_share = sum(1 for x in xgs if x <= 1.05) / len(xgs)
        front = xgs[: min(4, len(xgs))]
        front_red_share = sum(1 for x in front if x >= 1.55) / max(1, len(front))
        front_severe_share = sum(1 for x in front if x >= 1.90) / max(1, len(front))
        front_avg = sum(front) / max(1, len(front))

        adjustment -= 0.12 * red_share
        adjustment -= 0.37 * front_red_share
        adjustment -= 0.22 * front_severe_share
        adjustment -= 0.25 * max(0.0, front_avg - 1.35)
        adjustment += 0.05 * green_share
    elif fdrs:
        avg_fdr = sum(fdrs) / len(fdrs)
        red_share = sum(1 for v in fdrs if v >= 4.0) / len(fdrs)
        front = fdrs[: min(4, len(fdrs))]
        front_red_share = sum(1 for v in front if v >= 4.0) / max(1, len(front))
        adjustment -= 0.10 * max(0.0, avg_fdr - 3.0)
        adjustment -= 0.12 * red_share
        adjustment -= 0.10 * front_red_share

    # In close calls, reward a genuinely strong defensive environment and
    # discount a defence whose clean-sheet ceiling stays low across the horizon.
    # This is deliberately small because CS probability is already inside raw xP.
    cs_map = player.get('fixture_cs_prob_by_gw', {}) or {}
    cs_vals = []
    for target_gw in target_gws:
        try:
            cs_vals.append(float(cs_map.get(f"GW{target_gw}")))
        except (TypeError, ValueError):
            pass
    if cs_vals:
        avg_cs = sum(cs_vals) / len(cs_vals)
        adjustment += max(-0.07, min(0.07, (avg_cs - 33.0) * 0.006))

    return max(-0.32, min(0.12, adjustment))

ROLE_RELIABLE_MINUTES_PER_COMPLETED_GW = 65.0

ROLE_RELIABILITY_FLOOR = 0.68

ROLE_START_SHARE = 0.65

ROLE_MINUTES_SHARE = 0.35

ROLE_EVIDENCE_DECAY_PER_FUTURE_GW = 0.25

ROLE_EVIDENCE_MIN_FUTURE_WEIGHT = 0.10

def live_role_reliability_multiplier(player, gw, target_gws):
    """
    Decision-only role reliability for the Team optimizer.

    Why this exists:
      Early in a season, a player can still carry an attractive model xP from
      historical/preseason priors despite not playing in the live league data.
      For FPL squad selection that is risky: a £5.0m player with 0 minutes in
      GW1 should not automatically beat a similarly priced player who actually
      started and played 65+ minutes.

    Generic rule — NO player/team hardcoding:
      - infer how many league rounds should have been completed before the first
        optimized GW;
      - treat 65 minutes per completed GW plus starts as strong role evidence;
      - players meeting that evidence receive no penalty (1.00);
      - weak/no live role evidence receives a bounded decision-only shrinkage;
      - the evidence matters most for the immediate GW and fades over later GWs.

    This never changes:
      predicted_xP / displayed xP / prediction history / calibration.
    It only changes who the optimizer prefers when choosing the legal squad/XI.
    """
    target_gws = list(target_gws or [])
    if not target_gws:
        return 1.0

    first_gw = int(target_gws[0])

    # No live-season evidence exists before GW1.
    if first_gw <= 1:
        return 1.0

    # Approximate completed league opportunities before the optimization starts.
    # For GW2 this is exactly one completed GW, which is the current use case.
    completed_gws = max(1, first_gw - 1)

    try:
        live_minutes = max(0.0, float(player.get("minutes", 0.0) or 0.0))
    except (TypeError, ValueError):
        live_minutes = 0.0

    try:
        live_starts = max(0.0, float(player.get("starts", 0.0) or 0.0))
    except (TypeError, ValueError):
        live_starts = 0.0

    minute_target = ROLE_RELIABLE_MINUTES_PER_COMPLETED_GW * completed_gws
    start_target = float(completed_gws)

    minute_rate = min(1.0, live_minutes / max(minute_target, 1.0))
    start_rate = min(1.0, live_starts / max(start_target, 1.0))

    role_evidence = (
        ROLE_START_SHARE * start_rate
        + ROLE_MINUTES_SHARE * minute_rate
    )

    immediate_multiplier = (
        ROLE_RELIABILITY_FLOOR
        + (1.0 - ROLE_RELIABILITY_FLOOR) * role_evidence
    )

    # Current role evidence should strongly influence the next decision, but it
    # should not permanently punish a player several GWs into the future.
    future_distance = max(0, int(gw) - first_gw)
    evidence_weight = max(
        ROLE_EVIDENCE_MIN_FUTURE_WEIGHT,
        1.0 - ROLE_EVIDENCE_DECAY_PER_FUTURE_GW * future_distance,
    )

    return (
        1.0
        - evidence_weight * (1.0 - immediate_multiplier)
    )

KEEPER_PLANNING_END_GW = 19

KEEPER_FUTURE_WEEK_WEIGHT = 1.0

KEEPER_VALUE_HURDLE_XP_PER_M = 4.0

KEEPER_PLANNED_TRANSFER_COST_XP = 1.5

FUTURE_FLEXIBILITY_VALUE_PER_M = 0.02

def choose_keeper_backup(players):
    """Pick one minimum-price insurance goalkeeper only."""
    keepers = [
        p for p in players
        if p.get('element_type') == 1
        and p.get('id') is not None
        and p.get('now_cost') is not None
        and p.get('status') != 'i'
    ]
    if len(keepers) < 2:
        return None, {"status": "insufficient_keeper_pool"}

    def expected_mins(player):
        try:
            return max(
                0.0,
                min(90.0, float(player.get('expected_minutes', 0.0) or 0.0)),
            )
        except (TypeError, ValueError):
            return 0.0

    min_cost = min(float(p.get('now_cost', 9999)) for p in keepers)
    cheapest = [p for p in keepers if float(p.get('now_cost', 9999)) == min_cost]
    backup = max(
        cheapest,
        key=lambda p: (
            expected_mins(p),
            float(p.get('selected_by_percent', 0.0) or 0.0),
        ),
    )

    return backup.get('id'), {
        "status": "backup_selected",
        "backup_keeper": backup.get('web_name'),
        "backup_keeper_cost": round(min_cost / 10.0, 1),
    }

def evaluate_planned_keeper_switch(
    players,
    current_keeper,
    current_end_gw,
    end_gw=KEEPER_PLANNING_END_GW,
):
    """Audit one possible keeper transfer after the current planning horizon."""
    if not current_keeper:
        return {
            "planned_switch_gw": None,
            "planned_future_keeper": None,
            "planned_future_gain_xp": 0.0,
        }

    future_weeks = list(range(int(current_end_gw) + 1, int(end_gw) + 1))
    if not future_weeks:
        return {
            "planned_switch_gw": None,
            "planned_future_keeper": current_keeper.get('web_name'),
            "planned_future_gain_xp": 0.0,
        }

    def gw_xp(player, gw):
        key = f"GW{gw}"
        for field in ("optimizer_xp_by_gw", "predicted_xp_by_gw"):
            mapping = player.get(field, {}) or {}
            if isinstance(mapping, dict) and key in mapping:
                try:
                    return max(0.0, float(mapping[key]))
                except (TypeError, ValueError):
                    pass
        return 0.0

    def expected_mins(player):
        try:
            return max(
                0.0,
                min(90.0, float(player.get('expected_minutes', 0.0) or 0.0)),
            )
        except (TypeError, ValueError):
            return 0.0

    viable = [
        p for p in players
        if p.get('element_type') == 1
        and p.get('id') is not None
        and p.get('status') != 'i'
        and expected_mins(p) >= 75.0
    ]

    hold_xp = sum(gw_xp(current_keeper, gw) for gw in future_weeks)
    best = current_keeper
    best_gain = 0.0
    best_required = 0.0

    for candidate in viable:
        if candidate.get('id') == current_keeper.get('id'):
            continue

        candidate_xp = sum(gw_xp(candidate, gw) for gw in future_weeks)
        gain = candidate_xp - hold_xp
        price_delta = max(
            0.0,
            (
                float(candidate.get('now_cost', 0) or 0)
                - float(current_keeper.get('now_cost', 0) or 0)
            ) / 10.0,
        )
        required = (
            KEEPER_PLANNED_TRANSFER_COST_XP
            + price_delta * KEEPER_VALUE_HURDLE_XP_PER_M
        )

        if gain > best_gain and gain + 1e-9 >= required:
            best = candidate
            best_gain = gain
            best_required = required

    return {
        "planned_switch_gw": (
            int(current_end_gw) + 1
            if best.get('id') != current_keeper.get('id')
            else None
        ),
        "planned_future_keeper": best.get('web_name'),
        "planned_future_gain_xp": round(best_gain, 3),
        "planned_transfer_required_gain_xp": round(best_required, 3),
        "hold_future_xp": round(hold_xp, 3),
        "planned_future_xp": round(
            sum(gw_xp(best, gw) for gw in future_weeks),
            3,
        ),
    }

def prune_optimizer_player_pool(players, target_gws, preserve_ids=None):
    """Reduce the MILP candidate pool without changing the football model.

    The raw prediction JSON contains hundreds of deep reserves who cannot enter a
    rational £100m 15-man optimum but still multiply binary variables for every GW.
    Keep a broad, position-balanced frontier: high xP, high value, cheap playable
    enablers, strong live form, club coverage, and every explicitly preserved player.
    This is used only for multi-GW model-built squads; one-GW and fully locked squads
    remain exhaustive.
    """
    target_gws = list(target_gws or [])
    if len(target_gws) <= 1 or len(players) <= 220:
        return players

    preserve = {str(x).strip() for x in (preserve_ids or []) if str(x).strip()}
    selected = set()

    def ident(p):
        return str(p.get('id')).strip()

    for p in players:
        if ident(p) in preserve or str(p.get('web_name')).strip() in preserve:
            selected.add(ident(p))

    quotas = {1: 16, 2: 42, 3: 42, 4: 28}
    value_quotas = {1: 8, 2: 14, 3: 14, 4: 10}
    cheap_quotas = {1: 8, 2: 14, 3: 12, 4: 8}

    for pos in (1, 2, 3, 4):
        group = [p for p in players if int(p.get('element_type', 0) or 0) == pos]
        if not group:
            continue

        def horizon_xp(p):
            try:
                return float(p.get('predicted_points', 0.0) or 0.0)
            except (TypeError, ValueError):
                return 0.0

        def cost_m(p):
            try:
                return max(3.5, float(p.get('now_cost', 0.0) or 0.0) / 10.0)
            except (TypeError, ValueError):
                return 20.0

        ranked = sorted(group, key=horizon_xp, reverse=True)
        for p in ranked[:quotas[pos]]:
            selected.add(ident(p))

        value_ranked = sorted(
            group,
            key=lambda p: horizon_xp(p) / max(cost_m(p), 0.1),
            reverse=True,
        )
        for p in value_ranked[:value_quotas[pos]]:
            selected.add(ident(p))

        playable = []
        for p in group:
            try:
                mins = float(p.get('expected_minutes', 0.0) or 0.0)
            except (TypeError, ValueError):
                mins = 0.0
            if mins >= 60.0 and p.get('status') != 'i':
                playable.append(p)
        cheap_ranked = sorted(playable, key=lambda p: (cost_m(p), -horizon_xp(p)))
        for p in cheap_ranked[:cheap_quotas[pos]]:
            selected.add(ident(p))

        # Also retain a small set of true minimum-price dead/enabler options.
        # These can be strategically useful even with low expected minutes.
        floor_ranked = sorted(group, key=lambda p: (cost_m(p), -horizon_xp(p)))
        for p in floor_ranked[:6]:
            selected.add(ident(p))

        form_ranked = sorted(
            playable,
            key=lambda p: float(p.get('form', 0.0) or 0.0),
            reverse=True,
        )
        for p in form_ranked[:8]:
            selected.add(ident(p))

        # Reliability/robustness frontier.  A raw-xP-only pruning pass can drop
        # exactly the players the Stage-2 model is supposed to consider (for
        # example a same-price player with slightly lower xP but far stronger
        # repeated returns).  Keep a small, generic set of the most reliable
        # established options at every position before the MILP is built.
        reliability_ranked = sorted(
            playable,
            key=lambda p: (
                float(player_reliability_profile(p).get('score', 0.0) or 0.0),
                float(player_reliability_profile(p).get('sample_authority', 0.0) or 0.0),
                horizon_xp(p),
            ),
            reverse=True,
        )
        for p in reliability_ranked[:14]:
            selected.add(ident(p))

        # Preserve club coverage so the reduced pool cannot manufacture a false
        # max-three-per-club bottleneck.
        clubs = {}
        for p in playable:
            clubs.setdefault(str(p.get('team_id')), []).append(p)
        for club_group in clubs.values():
            for p in sorted(club_group, key=horizon_xp, reverse=True)[:2]:
                selected.add(ident(p))

    reduced = [p for p in players if ident(p) in selected]

    # Safety: only accept the reduction if all legal positional minima remain far
    # above the 2/5/5/3 squad requirements.
    counts = {pos: sum(1 for p in reduced if int(p.get('element_type', 0) or 0) == pos) for pos in (1,2,3,4)}
    if counts[1] < 8 or counts[2] < 20 or counts[3] < 20 or counts[4] < 12:
        return players
    return reduced

def evidence_adjusted_decision_xp(player, forecast_xp, horizon_length):
    """Conservative football utility of a forecast, not a new displayed xP.

    Compare realised production only over meaningful active matches and shrink
    toward the forecast when the sample is sparse.  This lets proven cheaper
    players compete for the same squad budget without forcing named picks.
    """
    base = max(0.0, float(forecast_xp or 0.0))
    profile = player_reliability_profile(player)
    n = int(profile.get('meaningful_apps', 0) or 0)
    if n < 3:
        return base
    active = comparable_active_window(player)
    if active is not None:
        observed = float(active['ppg'])
    else:
        rows = [r for r in (player.get('current_season_history') or [])
                if isinstance(r, dict) and float(r.get('minutes', 0) or 0) >= 60]
        observed = sum(float(r.get('total_points', 0) or 0) for r in rows) / max(1, len(rows))
    # Availability and role risk stay covered by the existing forecast and
    # optimizer multipliers.  The sample threshold prevents a 3-match breakout
    # from overwhelming a mature underlying projection.
    authority = min(1.0, max(0.0, (n - 2) / 5.0))
    reliability = max(0.0, min(1.0, (float(profile.get('score', 50)) - 40) / 40))
    confidence = authority * (0.55 + 0.45 * reliability)
    fraction = 0.36 if horizon_length <= 1 else 1.35
    correction = fraction * confidence * max(-2.0, min(2.0, observed - base))
    return max(0.0, base + correction)


def season_core_shortlist(players, position, limit):
    """Rank eligible players by points, retaining the highest-ranked per club."""
    qualified = [
        player for player in players
        if player.get('element_type') == position
        and float(player.get('expected_minutes', 0) or 0) >= 60
        and player.get('status') not in ('i', 's', 'u')
        and player_reliability_profile(player).get('meaningful_apps', 0) >= 3
    ]
    qualified.sort(key=lambda player: (
        float(player.get('total_points', 0) or 0),
        float(player.get('points_per_match', 0) or 0),
        float(player.get('form', 0) or 0),
    ), reverse=True)
    clubs = {}
    for player in qualified:
        club = player.get('team_id') or player.get('team_name') or player['id']
        clubs.setdefault(str(club), player)
    return list(clubs.values())[:limit]


def _has_green_fixture(player, gw):
    fixture = (player.get('upcoming_fixtures') or {}).get(f'GW{gw}') or {}
    return 1 <= _fh_float(fixture.get('team_fdr'), 5) <= 2


def _has_recent_starter_form(player, gw):
    history = sorted(
        (row for row in (player.get('current_season_history') or [])
         if isinstance(row, dict) and 0 < _fh_float(row.get('round')) < gw),
        key=lambda row: _fh_float(row.get('round')),
    )[-4:]
    return (len(history) >= 3
            and sum(_fh_float(row.get('minutes')) >= 60 for row in history) >= 3
            and sum(_fh_float(row.get('total_points')) for row in history) >= 5 * len(history))


def _fixture_core_player_pool(players, target_gws, lead_forward_id):
    duplicate_leaders = set()
    for position in (2, 3):
        ranked = sorted(
            (player for player in players if player.get('element_type') == position),
            key=lambda player: (_fh_float(player.get('total_points')),
                                _fh_float(player.get('points_per_match'))),
            reverse=True,
        )[:5]
        seen_clubs = set()
        for player in ranked:
            club = player.get('team_name') or player.get('team_id') or player['id']
            if club in seen_clubs:
                duplicate_leaders.add(player['id'])
            seen_clubs.add(club)

    return [player for player in players if player['id'] not in duplicate_leaders
            and (player.get('element_type') != 4 or player['id'] == lead_forward_id
                 or any(_has_green_fixture(player, gw) for gw in target_gws))]


def _minutes_selection_copy(player, gw):
    """Discount unreliable outfield minutes only in the one-week solver."""
    if player['element_type'] == 1 or _fh_float(player.get('expected_minutes')) < 60:
        return player
    history = sorted(
        (r for r in player.get('current_season_history') or []
         if isinstance(r, dict) and 0 < _fh_float(r.get('round')) < gw),
        key=lambda r: _fh_float(r['round']),
    )[-4:]
    if len(history) < 4 or sum(_fh_float(r.get('minutes')) >= 60 for r in history) >= 3:
        return player
    key = f'GW{gw}'
    xp = player_gw_xp(player, gw)
    penalty = .10 * xp
    opt = player.get('optimizer_gw_xp_map') or {}
    return dict(player, predicted_points=xp - penalty,
                gw_xp_map={key: xp - penalty},
                optimizer_gw_xp_map={key: max(0., _fh_float(opt.get(key), xp) - penalty)})


def _reliable_recent_midfielder(player, gw):
    history = sorted((h for h in player.get('current_season_history') or []
                      if isinstance(h, dict) and 0 < _fh_float(h.get('round')) < gw),
                     key=lambda h: _fh_float(h['round']))[-5:]
    return (len(history) == 5 and sum(_fh_float(h.get('minutes')) >= 75 for h in history) >= 4
            and sum(_fh_float(h.get('total_points')) >= 4 for h in history) >= 3)


def _one_week_close_calls(xi, bench, captain, pool, gw, budget, shortlists, minimums):
    """Use published forecasts for close calls. Fund midfield before keeper."""
    from collections import Counter

    changes = []
    proven = {p['id'] for group in shortlists.values() for p in group}

    def xp(p):
        return player_gw_xp(p, gw)

    def minutes(p):
        return _fh_float(p.get('expected_minutes'))

    def available(p):
        return p.get('status', 'a') == 'a' and _fh_float(p.get('availability_multiplier', 1)) > 0

    def legal(squad):
        ids = {str(p['id']) for p in squad}
        return (len(ids) == 15 and sum(p['now_cost'] for p in squad) <= budget
                and max(Counter(p['team_id'] for p in squad).values()) <= 3
                and all(len(ids & group) >= limit for group, limit in minimums))

    def replace(out, new, reserve_floor, reason):
        nonlocal xi, bench
        if any(p['id'] == new['id'] for p in xi):
            return False
        starters = [new if p is out else p for p in xi]
        reserves = [out if p['id'] == new['id'] else p for p in bench]
        if not legal(starters + reserves):
            # Allow one same-position bench downgrade with the smallest xP loss.
            owned = {p['id'] for p in xi + bench}
            if new['id'] in owned:
                return False
            best_loss = float('inf')
            reserves = None
            for b in bench:
                for p in pool:
                    if (p['element_type'] != b['element_type'] or p['now_cost'] >= b['now_cost']
                            or p['id'] in owned or p['id'] == new['id']
                            or minutes(p) < reserve_floor or not available(p)):
                        continue
                    trial = [p if r is b else r for r in bench]
                    loss = xp(b) - xp(p)
                    if loss < best_loss and legal(starters + trial):
                        best_loss, reserves = loss, trial
            if reserves is None:
                return False
        xi, bench = starters, reserves
        changes.append((reason, out['id'], new['id']))
        return True

    key = f'GW{gw}'

    def goal_threat(p):
        if p.get('next_gameweek', gw) == gw:
            return _fh_float(p.get('predicted_xg'), np.nan)
        components = (p.get('xp_components_by_gw') or {}).get(key) or {}
        return _fh_float(components.get('goal'), np.nan) / 5

    mids = sorted((p for p in pool if p['element_type'] == 3 and available(p)
                   and minutes(p) >= 75 and xp(p) >= 3.5), key=xp, reverse=True)
    for out in xi:
        if out is captain or out['element_type'] != 3 or minutes(out) < 75 or xp(out) < 3.5:
            continue
        for p in mids:
            if (p['team_id'] == out['team_id'] and 0 < xp(out) - xp(p) <= .35 + 1e-9
                    and abs(minutes(p) - minutes(out)) <= 5
                    and _fh_float(p.get('total_points')) > _fh_float(out.get('total_points'))
                    and goal_threat(p) > goal_threat(out)
                    and (p['id'] in proven) == (out['id'] in proven)
                    and (p['id'] in proven or _has_green_fixture(p, gw) or _has_recent_starter_form(p, gw))
                    and replace(out, p, 0, 'midfield')):
                break

    def keeper_stat(p, field, mapping):
        # Never reuse the next fixture's CS or goal rates for a later Free Hit.
        value = (p.get(mapping) or {}).get(key)
        if p.get('next_gameweek', gw) == gw:
            value = p.get(field, value)
        return _fh_float(value, np.nan)

    # Cross-club comparisons need stronger minutes and return evidence.
    # Preserve teammate decisions and the existing proven/fixture split.
    if not changes:
        for out in xi:
            if out is captain or out['element_type'] != 3:
                continue
            for p in mids:
                if (p['team_id'] != out['team_id'] and 0 < xp(out) - xp(p) <= .35 + 1e-9
                        and minutes(p) >= minutes(out) + 5
                        and _fh_float(p.get('total_points')) > _fh_float(out.get('total_points'))
                        and _reliable_recent_midfielder(p, gw)
                        and (p['id'] in proven) == (out['id'] in proven)
                        and (p['id'] in proven or _has_green_fixture(p, gw) or _has_recent_starter_form(p, gw))
                        and replace(out, p, 0, 'cross_club_midfield')):
                    break
            if changes:
                break

    def clean_sheet(p):
        return keeper_stat(p, 'fixture_cs_prob', 'fixture_cs_prob_by_gw')

    def margin(p):
        return (keeper_stat(p, 'fixture_team_xg', 'fixture_team_xg_by_gw')
                - keeper_stat(p, 'fixture_opponent_xg', 'projected_opponent_xg_by_gw'))

    keeper = next(p for p in xi if p['element_type'] == 1)
    for p in sorted(shortlists[1], key=lambda k: _fh_float(clean_sheet(k)), reverse=True):
        if (keeper is not captain and available(p) and minutes(p) >= 60
                and xp(p) >= xp(keeper) - .35 - 1e-9
                and clean_sheet(p) >= clean_sheet(keeper) + 2
                and margin(p) >= margin(keeper) + .12 - 1e-9
                and replace(keeper, p, 55, 'keeper')):
            break

    protected = safeguard_home_captain(xi, captain, gw)
    if protected is not captain:
        changes.append(('captain', captain['id'], protected['id']))
    return xi, bench, protected, changes


def _keeper_review_options(keeper, squad, pool, gw, budget):
    """Return a rebuild candidate and a legal keeper-only alternative."""
    from collections import Counter

    def stat(p, field, mapping):
        value = (p.get(mapping) or {}).get(f'GW{gw}')
        if p.get('next_gameweek', gw) == gw:
            value = p.get(field, value)
        return _fh_float(value, np.nan)

    def cs(p):
        return stat(p, 'fixture_cs_prob', 'fixture_cs_prob_by_gw')

    def margin(p):
        return (stat(p, 'fixture_team_xg', 'fixture_team_xg_by_gw')
                - stat(p, 'fixture_opponent_xg', 'projected_opponent_xg_by_gw'))

    def xp(p):
        return player_gw_xp(p, gw)

    candidates = []
    for p in pool:
        if (p['element_type'] != 1 or p.get('status', 'a') != 'a'
                or _fh_float(p.get('availability_multiplier', 1)) <= 0
                or _fh_float(p.get('expected_minutes')) < 75
                or not cs(p) >= cs(keeper) + 2):
            continue
        history = sorted((r for r in p.get('current_season_history') or []
                          if 0 < _fh_float(r.get('round')) < gw),
                         key=lambda r: _fh_float(r['round']))[-4:]
        if sum(_fh_float(r.get('minutes')) >= 60 for r in history) >= 3:
            candidates.append(p)

    rebuild = max((p for p in candidates if xp(p) >= xp(keeper)), key=xp, default=None)
    others = [p for p in squad if p['id'] != keeper['id']]
    clubs = Counter(p['team_id'] for p in others)
    remaining = budget - sum(p['now_cost'] for p in others)
    for p in sorted(candidates, key=cs, reverse=True):
        if (p['now_cost'] <= remaining and clubs[p['team_id']] < 3
                and all(q['id'] != p['id'] for q in others)
                and (xp(p) >= xp(keeper) or
                     (xp(p) >= xp(keeper) - .50 - 1e-9 and margin(p) >= margin(keeper) + .12 - 1e-9))):
            return rebuild, p
    return rebuild, None


def safeguard_home_captain(xi, captain, gw):
    """Protect a home xP leader against a close away pick with a harder fixture."""
    key = f'GW{gw}'

    def xp(p):
        return player_gw_xp(p, gw)

    def fixture(p):
        game = (p.get('upcoming_fixtures') or {}).get(key) or {}
        venue = game.get('team_display') or (p.get('team_display') if p.get('next_gameweek') == gw else '')
        return venue or '', _fh_float((p.get('dynamic_opponent_fdr_by_gw') or {}).get(key), np.nan)

    leader = max(xi, key=xp)
    home, easy = fixture(leader)
    away, hard = fixture(captain)
    if (.10 - 1e-9 <= xp(leader) - xp(captain) <= .35 + 1e-9
            and '(H)' in home and '(A)' in away and hard - easy >= .50):
        return leader
    return captain


def _multiweek_features(pool, opening):
    """Version D. Normalize against the unpruned position pool at the deadline."""
    def recent_score(row, pos):
        def value(key):
            return _fh_float(row.get(key))
        if pos == 1:
            return value('saves') / 3 + 2 * value('clean_sheets') - .5 * value('goals_conceded')
        xgi = value('expected_goals') + value('expected_assists')
        dc = min(1., value('defensive_contribution') / (10 if pos == 2 else 12))
        if pos == 2:
            return 2 * dc + 4 * value('clean_sheets') + 4 * xgi
        return 5 * xgi + dc if pos == 3 else 4 * xgi + value('goals_scored')

    features = {}
    for pos in range(1, 5):
        rows = []
        for p in pool:
            if p['element_type'] != pos:
                continue
            history = sorted((r for r in p.get('current_season_history') or []
                              if 0 < _fh_float(r.get('round')) < opening),
                             key=lambda r: _fh_float(r['round']))[-5:]
            minutes = _fh_float(p.get('expected_minutes'))
            starts = sum(_fh_float(r.get('starts')) for r in history) / max(1, len(history))
            reliable = minutes >= 75 and sum(_fh_float(r.get('minutes')) >= 60 for r in history[-4:]) >= 3
            form = sum(recent_score(r, pos) for r in history) / max(1, len(history))
            rows.append((p['id'], _fh_float(p.get('total_points')), (minutes / 90 + starts) / 2,
                         form, reliable))
        peak = max(1., max((r[1] for r in rows), default=0.))
        low, high = np.percentile([r[3] for r in rows if r[2] > .25] or [0.], [5, 95])
        for pid, points, role, form, reliable in rows:
            normalized = min(1., max(0., (form - low) / max(.001, high - low)))
            features[pid] = (points / peak, role, normalized, reliable)
    return features


def _multiweek_merit(player, gw, features):
    points, role, form, reliable = features[player['id']]
    fdr = _fh_float((player.get('dynamic_opponent_fdr_by_gw') or {}).get(f'GW{gw}')) or 3.
    fixture = max(0., min(1., (5 - fdr) / 4))
    return .40 * points + .25 * role + .20 * form + .15 * fixture - (0 if reliable else .25)


def _choose_rotated_squad(plans, gws, features, weighted_floor):
    """Compare actual rotations, counting season points only when a player starts."""
    weights = horizon_weights(gws)
    rows = []
    seen = set()
    for name, squad in plans:
        ids = frozenset(p['id'] for p in squad)
        if ids in seen:
            continue
        seen.add(ids)
        weeks = [weekly_lineup_projection(squad, gw) for gw in gws]
        if not all(weeks):
            continue
        projected = sum(w['total_xp'] for w in weeks)
        weighted = sum(weights[f'GW{gw}'] * w['total_xp'] for gw, w in zip(gws, weeks))
        points = sum(_fh_float(p.get('total_points')) for w in weeks for p in w['xi'])
        merit = sum(_multiweek_merit(p, gw, features)
                    for gw, w in zip(gws, weeks) for p in w['xi'])
        rows.append((name, squad, projected, weighted, points, merit))
    candidates = [r for r in rows if r[3] >= weighted_floor - 1e-8]
    if not candidates:
        candidates = [max(rows, key=lambda r: r[3])]
    floor = max(r[2] for r in candidates) - ROTATED_SQUAD_TIE_PER_GW * len(gws)
    close = [r for r in candidates if r[2] >= floor - 1e-8]
    best = max(close, key=lambda r: (r[4], r[5], r[2]))
    return best[1], dict(selected=best[0], minimum_xp=round(floor, 4),
                         candidates=[dict(source=r[0], xp=round(r[2], 4), season_points=r[4],
                                          eligible=any(r is c for c in close)) for r in rows])


def _reliable_opening_squad(squad, pool, gws, budget, shortlists, *, weighted_floor=-np.inf,
                            alternatives=None):
    """Compare close multiweek squads using only evidence available at the opening deadline."""
    from collections import Counter
    from functools import lru_cache

    gw = gws[0]
    weights = horizon_weights(gws)
    first = weekly_lineup_projection(squad, gw)
    if not first:
        return squad
    owned = {p['id'] for p in squad}
    proven = {p['id'] for group in shortlists.values() for p in group}

    def xp(p):
        return sum(player_gw_xp(p, week) for week in gws)

    def ready(p):
        return (p.get('status', 'a') == 'a' and _fh_float(p.get('availability_multiplier', 1)) > 0
                and _fh_float(p.get('expected_minutes')) >= 60)

    def cs(p):
        return _fh_float((p.get('fixture_cs_prob_by_gw') or {}).get(f'GW{gw}'), np.nan)

    keeper = next(p for p in first['xi'] if p['element_type'] == 1)
    keepers = [(keeper, p) for p in shortlists[1] if ready(p) and p['id'] not in owned
               and cs(p) >= cs(keeper) + 2 and xp(p) >= xp(keeper)
               and (player_gw_xp(p, gw) >= player_gw_xp(keeper, gw)
                    or (_fh_float(p.get('total_points')) > _fh_float(keeper.get('total_points'))
                        and player_gw_xp(p, gw) >= player_gw_xp(keeper, gw) - ROTATED_SQUAD_TIE_PER_GW))]
    keepers.sort(key=lambda pair: cs(pair[1]), reverse=True)
    mids = [(a, b) for a in first['xi'] if a['element_type'] == 3 and a['id'] not in proven
            for b in shortlists[3] if ready(b) and b['id'] not in owned and _reliable_recent_midfielder(b, gw)
            and _fh_float(b.get('expected_minutes')) >= _fh_float(a.get('expected_minutes')) + 5
            and _fh_float(b.get('total_points')) > _fh_float(a.get('total_points'))
            and player_gw_xp(b, gw) >= player_gw_xp(a, gw) and xp(b) > xp(a)]
    mids.sort(key=lambda pair: xp(pair[1])-xp(pair[0]), reverse=True)
    if not mids and not keepers:
        return squad
    base = [first] + [weekly_lineup_projection(squad, week) for week in gws[1:]]
    if not all(base):
        return squad

    # Funding may change rotation, but never sell an opening starter or core reserve.
    reserves = [b for b in first['bench'] if b['element_type'] != 1 and b['id'] not in proven]
    options = [(b,p) for b in reserves for p in pool if p['id'] not in owned and ready(p)
               and p['element_type'] == b['element_type'] and p['now_cost'] < b['now_cost']
               and p['id'] not in proven]
    # Rate reserve funding by the XI it supports in each week, not bench totals.
    forecasts = {p['id']: tuple(player_gw_xp(p,w) for w in gws) for p in pool}

    @lru_cache(maxsize=4096)
    def cover(ids):
        total = 0.
        for gi in range(len(gws)):
            extra = []
            for position, (players, required) in enumerate(zip(ids, (1, 3, 2, 1))):
                values = sorted((forecasts[i][gi] for i in players), reverse=True)
                total += sum(values[:required])
                if position != 0:
                    extra.extend(values[required:])
            total += sum(sorted(extra, reverse=True)[:4])
        return total
    def fund(moves):
        need = sum(p['now_cost'] for p in squad) - budget + sum(b['now_cost']-a['now_cost'] for a,b in moves)
        for count in range(3):
            best, best_value = None, -np.inf
            for funding in combinations(options, count):
                if len({a['id'] for a,b in funding}) != count:
                    continue
                if sum(a['now_cost']-b['now_cost'] for a,b in funding) < need:
                    continue
                changes = {a['id']:b for a,b in moves+funding}
                trial = [changes.get(p['id'],p) for p in squad]
                if len({p['id'] for p in trial}) != 15 or max(Counter(p['team_id'] for p in trial).values()) > 3:
                    continue
                if not any(p['element_type'] in (2, 4) and p['id'] not in proven
                           and _has_green_fixture(p, gw) for p in trial):
                    continue
                ids = tuple(frozenset(p['id'] for p in trial if p['element_type'] == pos)
                            for pos in (1, 2, 3, 4))
                value = cover(ids) + .001 * sum(xp(b)-xp(a) for a,b in funding)
                if value > best_value:
                    best, best_value = trial, value
            if best:
                return best
    for mid in mids + [None]:
        for pair in keepers + [None]:
            moves = tuple(x for x in (mid,pair) if x)
            if not moves:
                continue
            trial = fund(moves)
            if not trial:
                continue
            plan = [weekly_lineup_projection(trial, week) for week in gws]
            if not all(plan):
                continue
            starters = {p['id'] for p in plan[0]['xi']}
            # A cheaper reserve can legitimately start after the rebuild. Keep
            # the core and fixture balance, then compare the complete rotations.
            expected = ({p['id'] for p in first['xi']} - {a['id'] for a,b in moves}) | {b['id'] for a,b in moves}
            if len(starters & proven) < 8:
                continue
            if starters != expected:
                if alternatives is None or not all(b['id'] in starters for _, b in moves):
                    continue
                if not any(p['element_type'] in (2, 4) and _has_green_fixture(p, gw)
                           for p in plan[0]['xi'] if p['id'] not in proven):
                    continue
                if not all(p['id'] in proven or _has_green_fixture(p, gw) or _has_recent_starter_form(p, gw)
                           for p in plan[0]['xi'] if p['id'] not in expected):
                    continue
            if (plan[0]['total_xp'] < first['total_xp'] - (ROTATED_SQUAD_TIE_PER_GW if pair else 0.)
                    or plan[0]['captain']['id'] != first['captain']['id']):
                continue
            # Bound the loss against the original displayed, rotated plan including captains.
            loss = sum(a['total_xp'] - b['total_xp'] for a, b in zip(base, plan))
            weighted = sum(weights[f'GW{w}'] * row['total_xp'] for w, row in zip(gws, plan))
            if weighted >= weighted_floor - 1e-9 and loss <= min(1., .30 * len(gws)) + 1e-9:
                if alternatives is None:
                    return trial
                alternatives.append(trial)
    return squad


def solve_joint_squad_and_xi(players, target_gws, locked_player_ids=None, budget=1000, chip_schedule=None,
                             *, risk_preference='standard', core_policy='flexible', bench_policy=None,
                             _allow_fixture_core=True, _review_keeper_id=None):
    """
    Joint MILP:
      - chooses the legal 15-player squad;
      - chooses a legal XI for every selected GW;
      - maximizes weighted usable XI xP;
      - optimizes one captain per selected GW as part of the MILP;
      - gives bench players only a small insurance value;
      - uses VAR and cost only as tiny tie-breakers.

    Returns a dict compatible with the existing Team page structure.
    """
    if locked_player_ids is None:
        locked_player_ids = []
    if risk_preference not in ('standard', 'diversified'):
        raise ValueError('Unknown squad risk preference')
    if bench_policy is None:
        from utils.prediction_review import active_bench_policy
        bench_policy=active_bench_policy(int(target_gws[0])) if target_gws else 'legacy'
    if core_policy not in ('flexible','strict') or bench_policy not in ('usable','legacy'):
        raise ValueError('Unknown construction policy')
    chip_schedule = {
        int(gw): str(chip)
        for gw, chip in (chip_schedule or {}).items()
        if chip
    }

    target_gws = list(target_gws or [])
    if not players or not target_gws:
        return None, "No players/Gameweeks available for optimization."

    n = len(players)
    g = len(target_gws)

    # A complete 15-player user-owned squad (manual or imported from an FPL
    # Entry ID) must be evaluated EXACTLY as owned.  Do not force the model's
    # preferred cheap backup goalkeeper into that squad: doing so can create a
    # 16th forced player and make an otherwise legal imported FPL squad
    # infeasible.
    locked_identity_set = {
        str(pid).strip()
        for pid in (locked_player_ids or [])
        if pid is not None and str(pid).strip()
    }
    complete_user_owned_squad = len(locked_identity_set) == 15
    fixture_core_eligible = (
        not locked_identity_set and core_policy == 'flexible' and risk_preference == 'standard'
        and (not chip_schedule or (g == 1 and chip_schedule == {target_gws[0]: 'Free Hit'}))
    )
    use_fixture_core = fixture_core_eligible and _allow_fixture_core
    single_week_points_first = g == 1 and fixture_core_eligible and not use_fixture_core
    fixture_core_status = ('applied' if use_fixture_core else
                           'fallback' if fixture_core_eligible else 'inactive')
    original_players = players
    one_week_selection = use_fixture_core and g == 1
    selection_changes = []
    if one_week_selection:
        players = [_minutes_selection_copy(p, target_gws[0]) for p in players]
    core_targets = {1: (2, 1), 2: (5, 3), 3: (5, 3), 4: (3, 2)}
    if use_fixture_core:
        core_targets = {1: (3, 1), 2: (5, 3), 3: (5, 3), 4: (3, 1)}
    use_core = not complete_user_owned_squad and not single_week_points_first
    core_shortlists = {
        pos: season_core_shortlist(players, pos, limit)
        for pos, (limit, _) in core_targets.items()
    } if use_core else {}
    if _review_keeper_id is not None:
        candidate = next(p for p in players if p['id'] == _review_keeper_id)
        if all(p['id'] != _review_keeper_id for p in core_shortlists[1]):
            core_shortlists[1].append(candidate)
    if use_fixture_core:
        proven_forwards = core_shortlists[4]
        lead_forward_id = proven_forwards[0]['id'] if proven_forwards else None
        players = _fixture_core_player_pool(players, target_gws, lead_forward_id)

    backup_keeper_id = None
    keeper_pair_audit = {
        "status": (
            "user_owned_squad_preserved"
            if complete_user_owned_squad
            else "not_applied"
        )
    }
    locked_keepers=[p for p in players if p.get('element_type')==1 and str(p.get('id')) in locked_identity_set]
    if (not single_week_points_first and not complete_user_owned_squad and len(locked_keepers)<2
            and not any(v=='Bench Boost' for v in chip_schedule.values())):
        backup_keeper_id,keeper_pair_audit=choose_keeper_backup(players)

    # [KEYWORD: CORE_RANK_BEFORE_PRUNING] Rank the complete player universe.
    # A Pareto shortlist must never promote its surviving low-scoring reserves
    # into artificial top-five/top-ten season leaders.
    season_rank_by_id={}
    for pos in (1,2,3,4):
        positional=[p for p in players if int(p.get('element_type',0) or 0)==pos]
        for p in positional:
            points=float(p.get('total_points',0) or 0)
            season_rank_by_id[str(p['id'])]=1+sum(float(q.get('total_points',0) or 0)>points for q in positional)

    # Multi-GW MILP speed: solve over the broad Pareto frontier rather than every
    # deep reserve in the raw API pool. Preserve locks and the chosen backup GK.
    _preserve_optimizer_ids = list(locked_identity_set)
    _preserve_optimizer_ids.extend(str(p['id']) for p in players
        if season_rank_by_id[str(p['id'])]<={1:2,2:10,3:5,4:3}.get(int(p.get('element_type',0) or 0),0))
    _preserve_optimizer_ids.extend(str(p['id']) for shortlist in core_shortlists.values() for p in shortlist)
    if backup_keeper_id is not None:
        _preserve_optimizer_ids.append(str(backup_keeper_id))
    eligible_pool = players
    if not complete_user_owned_squad:
        players = prune_optimizer_player_pool(
            players, target_gws, preserve_ids=_preserve_optimizer_ids
        )
    n = len(players)
    g = len(target_gws)

    # Extend keeper planning to GW19 for short multi-GW wildcard horizons.
    # Outfield selection/captaincy remains optimized only over target_gws.
    keeper_future_gws = []
    kg = len(keeper_future_gws)

    # Variables:
    # [ squad_i for i in n,
    #   starter_(gw,i) for gw in g for i in n,
    #   captain_(gw,i) for gw in g for i in n,
    #   keeper_start_(future_gw,i) for future keeper-only weeks ]
    #
    # Future keeper variables model the best rotating keeper from the owned pair
    # through GW19 without forcing the whole outfield squad onto that long horizon.
    starter_offset = n
    captain_offset = n + (g * n)
    keeper_future_offset = n + (2 * g * n)
    # Extra binary variables model a second (or third) GKP/DEF starter
    # from the same club in the same gameweek. They impose a soft cost, not
    # a club ban, proportional to that week's forecast clean-sheet risk.
    covariance_offset = n + (2 * g * n) + (kg * n)
    club_defender_indices = {}
    for i, player in enumerate(players):
        if int(player.get('element_type', 0) or 0) in (1, 2):
            club_defender_indices.setdefault(str(player.get('team_id')), []).append(i)
    covariance_keys = [
        (gi, team) for gi in range(g)
        for team, inds in sorted(club_defender_indices.items()) if len(inds) >= 2
    ] if g > 1 else []
    covariance_var = {key: covariance_offset + j for j, key in enumerate(covariance_keys)}
    # Fixture-based attack-versus-defence variables are activated only when a
    # starting attacker directly opposes a starting goalkeeper/defender.  The
    # penalty is applied in the JOINT MILP for every planned GW, not afterward.
    # Each variable represents one club matchup, keeping the model sparse.
    opposing_keys = []
    opposing_groups = {}
    if g > 1:
        # Prediction snapshots commonly contain opponent_display, not an opponent ID.
        # Resolve from the same snapshot's club labels so the constraints activate.
        known_clubs = {str(p.get('team_id')).strip().casefold(): str(p.get('team_id')).strip() for p in players if p.get('team_id')}
        for gi, gw in enumerate(target_gws):
            gw_key = f"GW{gw}"
            for defensive_team, defensive_indices in club_defender_indices.items():
                opponent_id = None
                for di in defensive_indices:
                    fixture = (players[di].get('upcoming_fixtures') or {}).get(gw_key, {})
                    candidate = fixture.get('opponent_team_id') or fixture.get('opponent_id')
                    if not candidate:
                        label = str(fixture.get('opponent_display', '')).split(' (')[0].strip()
                        candidate = known_clubs.get(label.casefold())
                    if candidate is not None and str(candidate).strip():
                        opponent_id = str(candidate).strip()
                        break
                if not opponent_id or opponent_id == defensive_team:
                    continue
                attacking_indices = [
                    ai for ai, attacker in enumerate(players)
                    if int(attacker.get('element_type', 0) or 0) in (3, 4)
                    and str(attacker.get('team_id')) == opponent_id
                ]
                if not attacking_indices:
                    continue
                k = (gi, defensive_team, opponent_id)
                opposing_keys.append(k)
                opposing_groups[k] = (defensive_indices, attacking_indices)
    opposing_offset = covariance_offset + len(covariance_keys)
    opposing_var = {key: opposing_offset + j for j, key in enumerate(opposing_keys)}
    core_exception_offset = opposing_offset + len(opposing_keys)
    total_vars = core_exception_offset + 1

    # Raw xP is retained for display/reporting.
    # Selection utility additionally accounts for credible realised scoring.
    xp_by_gw = np.zeros((g, n), dtype=float)
    # Decision-only xP includes defensive reliability shrinkage.
    optimizer_xp_by_gw = np.zeros((g, n), dtype=float)
    selection_xp_by_gw = np.zeros((g, n), dtype=float)

    for gi, gw in enumerate(target_gws):
        key = f"GW{gw}"
        for i, p in enumerate(players):
            raw_local = p.get('gw_xp_map', {}) or {}
            raw_source = p.get('predicted_xp_by_gw', {}) or {}
            opt_local = p.get('optimizer_gw_xp_map', {}) or {}
            opt_source = p.get('optimizer_xp_by_gw', {}) or {}

            raw_val = (
                raw_local.get(key)
                if isinstance(raw_local, dict) and key in raw_local
                else raw_source.get(key)
                if isinstance(raw_source, dict) and key in raw_source
                else p.get('predicted_points', 0.0)
            )
            opt_val = (
                opt_local.get(key)
                if isinstance(opt_local, dict) and key in opt_local
                else opt_source.get(key)
                if isinstance(opt_source, dict) and key in opt_source
                else raw_val
            )

            try:
                xp_by_gw[gi, i] = max(0.0, float(raw_val))
            except (TypeError, ValueError):
                xp_by_gw[gi, i] = 0.0

            try:
                optimizer_base = max(0.0, float(opt_val))
            except (TypeError, ValueError):
                optimizer_base = xp_by_gw[gi, i]

            # generate_predictions.py owns football/player xP. When upstream
            # optimizer_xp_by_gw is available, its defensive fixture/team treatment
            # has already been applied there, so Team.py must not apply a second
            # defensive-quality multiplier.
            #
            # Keep the Team-only live-role reliability layer because it is a
            # decision safeguard against stale/non-playing roles and does not alter
            # displayed prediction xP.
            has_upstream_optimizer = (
                (
                    isinstance(opt_local, dict)
                    and key in opt_local
                )
                or (
                    isinstance(opt_source, dict)
                    and key in opt_source
                )
            )

            defensive_fallback = (
                1.0
                if has_upstream_optimizer
                else defensive_quality_multiplier(p, gw, target_gws)
            )

            _decision_base = (
                optimizer_base
                * defensive_fallback
                * live_role_reliability_multiplier(p, gw, target_gws)
            )
            optimizer_xp_by_gw[gi, i] = (
                _decision_base
                + close_call_secondary_bonus(p, optimizer_base, gw=gw, target_gws=target_gws)
                + risk_adjusted_selection_bonus(p, optimizer_base, gw=gw, target_gws=target_gws)
                + horizon_fixture_robustness_adjustment(p, gw, target_gws)
            )
            # Single-gameweek Free Hit: the squad solver and final XI must use
            # the SAME fixture-adjusted per-player forecast. Previously Stage 1
            # used a historical evidence transform, but the displayed XI was
            # reselected with raw xP. That mismatch could make the chosen squad
            # suboptimal for the actual Free Hit lineup.
            selection_xp_by_gw[gi, i] = horizon_consistent_selection_xp(
                p, xp_by_gw[gi, i], gw, target_gws
            )

    weights = horizon_weights(target_gws)

    # Keepers are evaluated across the full keeper-planning horizon, but their
    # total influence is normalized to one positional slot over the user's
    # selected horizon. This prevents 14 keeper weeks from overpowering five
    # outfield weeks while still choosing the pair on GW6-GW19 rotation value.
    selected_horizon_weight = max(
        1e-9,
        sum(float(weights.get(f"GW{gw}", 1.0)) for gw in target_gws),
    )
    keeper_planning_week_count = len(target_gws) + len(keeper_future_gws)
    keeper_week_weight = (
        selected_horizon_weight / keeper_planning_week_count
        if keeper_planning_week_count > 0
        else 1.0
    )

    weighted_xi_coeff = np.zeros(total_vars, dtype=float)
    # Stage 1 uses displayed/raw XI + captain xP. Stage 2 is allowed to use the
    # existing decision-only role/form/consistency evidence, but only inside a
    # bounded raw-xP close-call window. Stage 3 then handles bench/bank economics
    # inside a much tighter window so money-saving cannot undo a football upgrade.
    primary_xi_coeff = np.zeros(total_vars, dtype=float)
    performance_xi_coeff = np.zeros(total_vars, dtype=float)

    # ------------------------------------------------------------------
    # ROLE + CAPTAIN-AWARE OBJECTIVE
    #
    # Per player/per GW:
    #   benched  -> only bench_weight × xP contributes
    #   starter  -> full xP contributes
    #   captain  -> one ADDITIONAL copy of xP contributes
    #
    # Linear form:
    #   Squad_i   += bench_weight × xP
    #   Starter_i += (1 - bench_weight) × xP
    #   Captain_i += 1.0 × xP
    #
    # This makes the optimized squad maximize actual normal-captain FPL
    # expectation rather than base XI points alone.
    # ------------------------------------------------------------------
    for gi, gw in enumerate(target_gws):
        gw_w = weights.get(f"GW{gw}", 1.0)
        start = starter_offset + gi * n
        captain_start = captain_offset + gi * n
        planned_chip = chip_schedule.get(gw)

        close_values, _ = close_call_selection_values(players, gw)
        cover=bench_cover_weights(players,gw) if bench_policy=='usable' else None

        for i, p in enumerate(players):
            xp_val = optimizer_xp_by_gw[gi, i]
            bench_w = bench_insurance_weight(p)
            if bench_policy=='usable':
                # Forecast xP already includes reserve availability. Do not
                # discount that availability a second time here.
                bench_w=cover.get(int(p.get('element_type',0)),0.)
            elif len(target_gws) == 1 and planned_chip != 'Bench Boost':
                # One-GW squad: preserve the XI + captain raw-xP optimum while
                # valuing usable automatic substitutes more than banked cash.
                # These weights act ONLY in the Stage-3 tie-break objective;
                # Stage 1 and Stage 2 still protect starting-XI quality.
                bench_w = (0.05 if p.get('element_type') == 1 else 0.14) * max(
                    0.0, min(1.0, float(p.get('availability_multiplier', 1.0) or 0.0))
                )

            # Outfield slots use the selected-horizon GW weight. Goalkeepers use
            # a normalized GW6-GW19 planning weight because managers rarely spend
            # routine free transfers changing a fit keeper.
            player_week_weight = (
                keeper_week_weight
                if p.get('element_type') == 1
                else gw_w
            )
            # [KEYWORD: SELECTED_HORIZON_XP_AUTHORITY] Multiweek Stage 1 values
            # the points actually displayed, including a full GK slot per week.
            # Role/form and future keeper planning remain secondary preferences.
            primary_xp = xp_by_gw[gi,i]
            primary_week_weight = gw_w

            if planned_chip == 'Bench Boost':
                weighted_xi_coeff[i] += xp_val * player_week_weight
                primary_xi_coeff[i] += primary_xp * primary_week_weight
                performance_xi_coeff[i] += xp_val * player_week_weight
            else:
                weighted_xi_coeff[i] += (
                    xp_val * player_week_weight * bench_w
                )
                weighted_xi_coeff[start + i] += (
                    xp_val * player_week_weight * (1.0 - bench_w)
                )
                primary_xi_coeff[start + i] += (
                    primary_xp * primary_week_weight
                )
                performance_xi_coeff[start + i] += (
                    close_values[id(p)] * gw_w
                )

            # Normal captaincy = one extra copy. Triple Captain = two extra
            # copies on top of the starter's normal points. Captaincy is primary.
            captain_multiplier = 2.0 if planned_chip == 'Triple Captain' else 1.0
            weighted_xi_coeff[captain_start + i] += (
                xp_val * gw_w * captain_multiplier
            )
            primary_xi_coeff[captain_start + i] += (
                primary_xp * gw_w * captain_multiplier
            )
            performance_xi_coeff[captain_start + i] += (
                (xp_by_gw[gi,i]+captain_selection_bonus(p,gw)) * gw_w * captain_multiplier
            )

    # ------------------------------------------------------------------
    # LONG-HORIZON GOALKEEPER ROTATION
    # ------------------------------------------------------------------
    # These weeks are SECONDARY only. Stage 1 still maximizes the selected
    # GW6-GW10 (or user-selected) XI + captain objective. Stage 2 asks which
    # keeper pair is best to own through GW19 and chooses the better owned
    # goalkeeper in each future week.
    for kgi, gw in enumerate(keeper_future_gws):
        start = keeper_future_offset + kgi * n
        for i, p in enumerate(players):
            if p.get('element_type') != 1:
                continue

            key = f"GW{gw}"
            opt_map = p.get('optimizer_xp_by_gw', {}) or {}
            raw_map = p.get('predicted_xp_by_gw', {}) or {}
            value = (
                opt_map.get(key)
                if isinstance(opt_map, dict) and key in opt_map
                else raw_map.get(key)
                if isinstance(raw_map, dict) and key in raw_map
                else 0.0
            )
            try:
                value = max(0.0, float(value))
            except (TypeError, ValueError):
                value = 0.0

            weighted_xi_coeff[start + i] += (
                value * keeper_week_weight * KEEPER_FUTURE_WEEK_WEIGHT
            )
            performance_xi_coeff[start + i] += (
                value * keeper_week_weight
            )

    # ------------------------------------------------------------------
    # BENCH BUDGET EFFICIENCY
    #
    # A fixed multi-GW squad can legitimately contain a £6m defender who is on
    # the GW4 bench if he starts often later in the horizon. What we want to
    # discourage is *money parked on the bench for most of the horizon*.
    #
    # Charge a small penalty only on spend above a cheap viable positional
    # baseline, then rebate that penalty in proportion to weighted GW starts.
    # Therefore:
    #   - starts essentially every selected GW -> penalty cancels;
    #   - rotates in regularly                -> partial penalty only;
    #   - expensive permanent bench player    -> full penalty.
    #
    # This is decision-only and never changes displayed player xP.
    # ------------------------------------------------------------------
    cost = np.array([float(p.get('now_cost', 0) or 0) for p in players], dtype=float)
    total_horizon_weight = max(
        1e-9,
        sum(float(weights.get(f"GW{gw}", 1.0)) for gw in target_gws),
    )
    cheap_baseline_m = {1: 4.0, 2: 4.0, 3: 4.5, 4: 4.5}
    # The budget constraint already prices money diverted from the XI. Under
    # probability-based cover, an additional arbitrary reserve-price charge
    # double-counts that cost and rewards unused cash over affordable cover.
    bench_budget_penalty_per_m = 0.22 if bench_policy=='legacy' else 0.

    for i, p in enumerate(players):
        pos = int(p.get('element_type', 0) or 0)
        cost_m = cost[i] / 10.0
        excess_cost_m = max(0.0, cost_m - cheap_baseline_m.get(pos, 4.5))
        full_bench_cost_penalty = bench_budget_penalty_per_m * excess_cost_m

        if full_bench_cost_penalty <= 0:
            continue

        # Squad selection pays the full "luxury reserve" cost first.
        weighted_xi_coeff[i] -= full_bench_cost_penalty

        # Every weighted start earns back its proportional share.
        for gi, gw in enumerate(target_gws):
            gw_w = float(weights.get(f"GW{gw}", 1.0))
            start = starter_offset + gi * n
            weighted_xi_coeff[start + i] += (
                full_bench_cost_penalty * (gw_w / total_horizon_weight)
            )

    # ------------------------------------------------------------------
    # XI-FIRST BUDGET CONCENTRATION — MULTI-GW DECISION LAYER
    # ------------------------------------------------------------------
    # A fixed 15-man squad can gain a tiny theoretical xP edge by spreading
    # budget across several rotating players.  In practice, that can leave a
    # stronger weekly starter unfunded while expensive assets sit out selected
    # weeks.  Penalise only the money ABOVE a cheap viable positional floor for
    # every weighted bench-week.  Minimum-price/dead bench slots are therefore
    # intentionally unpenalised.
    #
    # This is generic, position-aware and decision-only:
    #   - no player/team/formation hardcoding;
    #   - a player who starts every selected GW pays no concentration penalty;
    #   - a £6m+ rotation asset pays more than a £4.0-4.5m bench enabler;
    #   - Stage 1 still protects raw XI + captain xP with an explicit floor.
    # ------------------------------------------------------------------
    if len(target_gws) > 1 and bench_policy=='legacy':
        # A recurring rotation starter is not an idle luxury reserve: charge
        # only half the former penalty for a bench week, while preserving the
        # ownership/starter credit accounting and Stage-1 raw-xP constraint.
        core_bench_penalty_per_m_per_week = 0.22

        for i, p in enumerate(players):
            pos = int(p.get('element_type', 0) or 0)
            cost_m = cost[i] / 10.0
            excess_cost_m = max(
                0.0,
                cost_m - cheap_baseline_m.get(pos, 4.5),
            )
            if excess_cost_m <= 0.0:
                continue

            per_week_penalty = (
                core_bench_penalty_per_m_per_week * excess_cost_m
            )

            # Owning the player pays the reserve/opportunity-cost charge.
            weighted_xi_coeff[i] -= (
                per_week_penalty * total_horizon_weight
            )

            # Every week he starts earns that week's charge back in full.
            for gi, gw in enumerate(target_gws):
                gw_w = float(weights.get(f"GW{gw}", 1.0))
                start = starter_offset + gi * n
                weighted_xi_coeff[start + i] += (
                    per_week_penalty * gw_w
                )

    # ------------------------------------------------------------------
    # CLUB-SLOT OPPORTUNITY COST — GKP ONLY, STAGE 2
    # ------------------------------------------------------------------
    # A goalkeeper can be individually excellent yet consume the third slot of
    # a club with three unusually strong outfield options.  Max-3-per-club is
    # already enforced by the MILP; this small close-call charge makes the
    # *opportunity cost* explicit when an alternative keeper is nearly equal.
    # No club/player names are hard-coded.
    if len(target_gws) > 1:
        team_third_outfield_avg = {}
        for team in teams if 'teams' in locals() else sorted(set(str(p.get('team_id')) for p in players)):
            candidates = []
            for p in players:
                if str(p.get('team_id')) != str(team) or p.get('element_type') == 1:
                    continue
                try:
                    mins = float(p.get('expected_minutes', 0.0) or 0.0)
                except (TypeError, ValueError):
                    mins = 0.0
                if mins < 60.0:
                    continue
                avg = float(p.get('optimizer_points', p.get('predicted_points', 0.0)) or 0.0) / max(1, len(target_gws))
                candidates.append(avg)
            candidates.sort(reverse=True)
            team_third_outfield_avg[str(team)] = candidates[2] if len(candidates) >= 3 else 0.0

        for i, p in enumerate(players):
            if p.get('element_type') != 1:
                continue
            third_avg = team_third_outfield_avg.get(str(p.get('team_id')), 0.0)
            # Only activate when the third outfield option itself projects like a
            # credible recurring starter.  The cap keeps this strictly close-call.
            slot_pressure = max(0.0, third_avg - 4.0)
            performance_xi_coeff[i] -= min(3.00, slot_pressure * 10.0)

    # ------------------------------------------------------------------
    # SEASON-LEADER CHECKLIST — STAGE 2, MULTI-GW ONLY
    # ------------------------------------------------------------------
    # 1 GK, 3 DEF, 3 MID and 2 FWD are priority *evaluation slots* rather
    # than mandatory picks: a weak fixture, injury, minutes risk, poor form,
    # cost or better alternate can defeat a season leader. All 15 players can
    # rotate; these bonuses reward ownership, NOT a fixed XI assignment.
    if len(target_gws) > 1 and not complete_user_owned_squad:
        core_counts = {1: 1, 2: 3, 3: 3, 4: 2}
        for pos, desired in core_counts.items():
            eligible = []
            for i, p in enumerate(players):
                if p.get('element_type') != pos:
                    continue
                quality, authority, rel = season_core_evidence(p)
                minutes = float(p.get('expected_minutes', 0.0) or 0.0)
                avail = float(p.get('availability_multiplier', 1.0) or 0.0)
                if minutes < 58 or avail < 0.7 or rel.get('meaningful_apps', 0) < 3:
                    continue
                # Rank by *both* points and per-match output: missed early
                # rounds should not disqualify a new high-performing starter.
                eligible.append((i, p, quality, authority))
            eligible.sort(key=lambda t: (
                t[2], float(t[1].get('points_per_match', 0) or 0),
                float(t[1].get('total_points', 0) or 0)), reverse=True)
            if not eligible:
                continue
            cutoff = eligible[min(desired, len(eligible))-1][2]
            for rank, (i, p, quality, authority) in enumerate(eligible):
                # Smooth ranking frontier: players just below top-N still
                # compete on fixtures, xP, price and recent form.
                relative = max(0.0, min(1.0, (quality - (cutoff - 1.5)) / 2.5))
                if relative <= 0:
                    continue
                form = float(p.get('form', 0.0) or 0.0)
                ppg = float(p.get('points_per_match', 0.0) or 0.0)
                # Max ~1.8 season-equivalent points/week for true leaders;
                # Stage-1 xP floor remains an independent hard safeguard.
                signal = max(0.0, min(1.0, 0.60 * (ppg / 7.0) + 0.40 * (form / 7.0)))
                horizon_w = sum(float(weights.get(f'GW{gw}', 1.0)) for gw in target_gws)
                core_bonus = min(1.8, 1.8 * relative * signal * authority) * horizon_w
                weighted_xi_coeff[i] += core_bonus

    # ------------------------------------------------------------------
    # STABLE CORE OWNERSHIP — STAGE 2 ONLY
    # ------------------------------------------------------------------
    # In multi-GW set-and-forget horizons, repeatedly useful players deserve a
    # small ownership-level preference beyond one-week xP noise.  This is not
    # added to canonical xP and is capped tightly; it can only act inside the
    # Stage-1 close-call floor.  The threshold is generic for every position.
    if len(target_gws) >= 3:
        for i, p in enumerate(players):
            rel = player_reliability_profile(p)
            if int(rel.get('meaningful_apps', 0) or 0) < 4:
                continue
            rel_score = float(rel.get('score', 0.0) or 0.0)
            useful_rate = float(rel.get('useful_4_rate', 0.0) or 0.0)
            authority = float(rel.get('sample_authority', 0.0) or 0.0)
            if rel_score < 70.0 or useful_rate < 0.60:
                continue
            horizon_core_scale = 1.0 if len(target_gws) <= 6 else 1.25
            # Repeated real returns can tip a multi-GW XI close call, while the
            # Stage-1 raw-xP floor prevents choosing a materially weaker squad.
            # Reward proven core ownership without hard-coding any player.
            stability_bonus = min(2.25, 0.18 * (rel_score - 70.0) * authority * horizon_core_scale)
            weighted_xi_coeff[i] += stability_bonus

    # Season leader shortlist: evaluate 1 GK, 3 DEF, 3 MID and 2 FWD,
    # using like-for-like active-week evidence, not first-GW season totals.
    # Rewards are applied to owned starters/rotators, never hard constraints.
    if len(target_gws) >= 1:
        leaders = {1: 1, 2: 3, 3: 3, 4: 2}
        for position, keep in leaders.items():
            candidates = []
            for i, player in enumerate(players):
                if int(player.get('element_type', 0) or 0) != position:
                    continue
                profile = player_reliability_profile(player)
                authority = float(profile.get('sample_authority', 0.0) or 0.0)
                active = comparable_active_window(player)
                if active is None or active.get('starts', 0) < 3:
                    continue
                quality, _, _ = season_core_evidence(player)
                candidates.append((quality * (0.65 + 0.35 * authority), i))
            candidates.sort(reverse=True)
            for rank, (_, i) in enumerate(candidates[:keep]):
                player = players[i]
                quality, authority, _ = season_core_evidence(player)
                # A short one-GW fixture still dominates. Multi-GW squads
                # reward established high-performing owned assets more.
                strength = (0.12 if len(target_gws) == 1 else 0.50)
                weighted_xi_coeff[i] += strength * (1.0 - 0.14 * rank) * authority * total_horizon_weight

    # Midfield attacking ceiling: distinguish goal-involvement upside from
    # defensive contribution accumulated in a small historical sample.
    # This is positional and data-driven; it does not mandate any player.
    if len(target_gws) > 1:
        for i, player in enumerate(players):
            if int(player.get('element_type', 0) or 0) != 3:
                continue
            minutes = max(1.0, float(player.get('minutes', 0) or 0))
            if minutes < 270:
                continue
            xgi = max(0.0, float(player.get('expected_goal_involvements', 0) or 0))
            actual_gi = max(0.0, float(player.get('goals_scored', 0) or 0) +
                            float(player.get('assists', 0) or 0))
            xgi90 = 90.0 * xgi / minutes
            gi90 = 90.0 * actual_gi / minutes
            authority = min(1.0, minutes / 540.0)
            upside = min(1.0, 0.65 * xgi90 + 0.35 * gi90)
            weighted_xi_coeff[i] += 2.20 * authority * upside * total_horizon_weight

    # Cheap autosub defender quality — Stage 3 only.  When two squad structures
    # are already virtually tied, prefer a low-cost, secure-minute defender with
    # repeatable defensive-contribution volume over a similarly priced low-floor
    # placeholder.  This rewards the Thomas/Egan/Mendy/O'Shea *type* generically;
    # no player or club is hard-coded and starting-XI xP remains primary.
    if len(target_gws) > 1:
        for i, p in enumerate(players):
            if p.get('element_type') != 2:
                continue
            try:
                cost_m = float(p.get('now_cost', 0.0) or 0.0) / 10.0
                mins = float(p.get('expected_minutes', 0.0) or 0.0)
                dc90 = float(p.get('current_dc_per_90', p.get('predicted_dc_per_90', 0.0)) or 0.0)
                dc_xp = float(p.get('predicted_dc_xP', 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if cost_m > 4.5 or mins < 65.0:
                continue
            dc_signal = max(0.0, min(1.0, (dc90 - 6.0) / 7.0))
            dc_xp_signal = max(0.0, min(1.0, dc_xp / 0.75))
            weighted_xi_coeff[i] += 0.18 * (0.65 * dc_signal + 0.35 * dc_xp_signal)

    # Reserves have genuine injury/rotation insurance value across longer
    # horizons. Count credible forecast and role, not merely purchase price.
    if len(target_gws) > 1 and bench_policy=='legacy':
        for i, player in enumerate(players):
            role = max(0.0, min(1.0, float(player.get('expected_minutes', 0.0) or 0.0) / 85.0))
            avg = sum(float(optimizer_xp_by_gw[gi, i]) for gi in range(g)) / g
            position = int(player.get('element_type', 0) or 0)
            insurance = 0.08 if position == 1 else 0.10
            weighted_xi_coeff[i] += insurance * min(5.0, avg) * role * total_horizon_weight

    # Secondary tie-breakers.
    var = value_above_replacement(players)
    weighted_xi_coeff[:n] += var * 0.003

    # Bank is allowed and useful. Within the tiny Stage-1 XI tolerance, reward a
    # cheaper 15-man structure so future returning/form players are easier to
    # reach with one transfer instead of forcing a second funding transfer.
    if len(target_gws) > 1:
        # Do not systematically reward unspent cash when usable substitutes
        # are available. Bank is neutral; stronger XI/bench wins on merit.
        pass

    rows = []
    lbs = []
    ubs = []

    def add_row(coeff, lb, ub):
        # The joint squad + weekly-XI model is extremely sparse: most
        # constraints touch only a handful of the thousands of binary variables.
        # Convert each row immediately so GW1-19 does not retain thousands of
        # dense all-zero arrays in memory.
        rows.append(csr_matrix(np.asarray(coeff, dtype=float).reshape(1, -1)))
        lbs.append(lb)
        ubs.append(ub)

    if _review_keeper_id is not None:
        index = next((i for i, p in enumerate(players) if p['id'] == _review_keeper_id), None)
        if index is None:
            return None, 'Keeper unavailable for review'
        row = np.zeros(total_vars)
        row[starter_offset + index] = 1
        add_row(row, 1, 1)

    # Squad constraints.
    squad_slice = slice(0, n)
    pos_masks = {
        1: np.array([1.0 if p.get('element_type') == 1 else 0.0 for p in players]),
        2: np.array([1.0 if p.get('element_type') == 2 else 0.0 for p in players]),
        3: np.array([1.0 if p.get('element_type') == 3 else 0.0 for p in players]),
        4: np.array([1.0 if p.get('element_type') == 4 else 0.0 for p in players]),
    }

    coeff = np.zeros(total_vars); coeff[squad_slice] = 1.0
    add_row(coeff, 15, 15)

    for pos, required in [(1,2),(2,5),(3,5),(4,3)]:
        coeff = np.zeros(total_vars); coeff[squad_slice] = pos_masks[pos]
        add_row(coeff, required, required)

    # [KEYWORD: OWNED_KEEPER_PUBLISHED_XP_AUTHORITY] The horizon MILP must
    # agree with the shared fixed-squad selector: with two owned keepers, start
    # the higher published weekly xP. Keeper-planning/form preferences cannot
    # quietly reverse it. One bound per keeper avoids quadratic pair rows.
    if risk_preference == 'standard':
        keeper_indices = [i for i,p in enumerate(players) if p.get('element_type')==1]
        for gi,gw in enumerate(target_gws):
            if chip_schedule.get(gw)=='Bench Boost':
                continue
            maximum = max((float(xp_by_gw[gi,i]) for i in keeper_indices),default=0.)
            if maximum<=0:
                continue
            for i in keeper_indices:
                coeff=np.zeros(total_vars)
                for j in keeper_indices:
                    coeff[starter_offset+gi*n+j]=xp_by_gw[gi,j]
                coeff[i]-=maximum
                add_row(coeff,float(xp_by_gw[gi,i])-maximum-1e-8,np.inf)

    # Season-leader checklist: select the established top-scoring core within
    # each position. Unlike a fixed-name list, this updates automatically each
    # time the data pipeline refreshes. It applies to model-built squads only;
    # imported/locked user squads must remain possible.
    # Eligibility protects against unavailable players and one-match outliers.
    # [KEYWORD: CONSISTENT_PROVEN_CORE] Every horizon keeps a proven core:
    # target two differential DEF, one MID and one FWD. One controlled defender
    # exception prevents a third core purchase from overruling XI/bench value.
    # Points rank establishes
    # the core; xP still chooses the squad/XI and rotation within that policy.
    # User-owned locked squads remain legal and are never rebuilt by this rule.
    enforced_core_ids={}
    core_minimums={}
    if use_core:
        # A differential is a usable player, not a near-zero-minute cash slot.
        for i,p in enumerate(players):
            if str(p.get('id')) not in locked_identity_set and int(p.get('element_type',0) or 0)!=1 and float(p.get('expected_minutes',0) or 0)<60:
                row=np.zeros(total_vars);row[i]=1.;add_row(row,0.,0.)
        for pos, (_, required) in core_targets.items():
            pool = [ (i, p) for i, p in enumerate(players)
                     if int(p.get('element_type', 0) or 0) == pos
                     and float(p.get('expected_minutes', 0) or 0) >= 60
                     and p.get('status') not in ('i','s','u')
                     and int(player_reliability_profile(p).get('meaningful_apps', 0) or 0) >= 3 ]
            leader_ids = {str(p['id']) for p in core_shortlists[pos]}
            leaders = [(i, p) for i, p in pool if str(p['id']) in leader_ids]
            if pos==2:
                # [KEYWORD: STRICT_TOP_FIVE_DEFENDER_CORE] Ranks 6-10 remain
                # rotation options, but cannot replace the three top-five core
                # defenders. Rank uses the full original pool for every horizon.
                # Low-ranked defensive punts need both a viable starting role
                # and a playable fixture during the selected horizon. This
                # excludes rotation gambles and cheap all-red bench occupants.
                for i,p in pool:
                    if season_rank_by_id[str(p['id'])]<=10:continue
                    if str(p.get('id')) in locked_identity_set:continue
                    fixtures=p.get('dynamic_opponent_fdr_by_gw') or {}
                    if float(p.get('expected_minutes',0) or 0)<70 or (fixtures and not any(float(fixtures.get(f'GW{g}',5.))<=3.25 for g in target_gws)):
                        row=np.zeros(total_vars);row[i]=1.;add_row(row,0.,0.)
            if len(leaders) >= required:
                row = np.zeros(total_vars)
                for i, _ in leaders:
                    row[i] = 1.0
                minimum=required
                if pos==2 and core_policy=='flexible':
                    # Keep two top-five defenders as a foundation. The third
                    # is a bounded preference, so club/budget cascades cannot
                    # make him an unconditional purchase for the bench.
                    hard=row.copy();add_row(hard,required-1,np.inf)
                    row[core_exception_offset]=1.
                    minimum=required-1
                    penalty=.25*total_horizon_weight
                    performance_xi_coeff[core_exception_offset]-=penalty
                    weighted_xi_coeff[core_exception_offset]-=penalty
                add_row(row, required, np.inf)
                enforced_core_ids[pos]={str(p['id']) for _,p in leaders}
                core_minimums[pos]=minimum

    # Keeper architecture:
    # one minimum-price backup is fixed; the MAIN goalkeeper is selected by the
    # full 15-man optimization, so his extra cost is compared with every possible
    # outfield use of that budget rather than an arbitrary keeper-only hurdle.
    if backup_keeper_id is not None:
        for i, p in enumerate(players):
            if p.get('element_type') != 1:
                continue

            if p.get('id') == backup_keeper_id:
                coeff = np.zeros(total_vars)
                coeff[i] = 1.0
                add_row(coeff, 1.0, 1.0)
                continue

            try:
                keeper_expected_minutes = max(
                    0.0,
                    min(90.0, float(p.get('expected_minutes', 0.0) or 0.0)),
                )
            except (TypeError, ValueError):
                keeper_expected_minutes = 0.0

            if keeper_expected_minutes < 70.0 or p.get('status') == 'i':
                coeff = np.zeros(total_vars)
                coeff[i] = 1.0
                add_row(coeff, 0.0, 0.0)

    coeff = np.zeros(total_vars); coeff[squad_slice] = cost
    add_row(coeff, 0, budget)

    teams = sorted(set(str(p.get('team_id')) for p in players))
    for team in teams:
        mask = np.array([1.0 if str(p.get('team_id')) == team else 0.0 for p in players])
        coeff = np.zeros(total_vars); coeff[squad_slice] = mask
        add_row(coeff, 0, 3)
        if use_fixture_core or (g > 1 and not locked_identity_set):
            midfielders = mask * pos_masks[3]
            if np.count_nonzero(midfielders) > 1:
                coeff = np.zeros(total_vars)
                coeff[squad_slice] = midfielders
                add_row(coeff, 0, 1)

    # --------------------------------------------------------------
    # DEFENSIVE CORRELATION CONTROL
    #
    # One cheap defender from a weak/uncertain defence can be a rational
    # enabler. Two defensive slots tied to the same low-ceiling defence is a
    # different risk, especially across a multi-GW planning horizon.
    #
    # This is generic: no promoted team or club name is hardcoded.
    # --------------------------------------------------------------
    horizon_len = len(target_gws)

    if horizon_len >= 4:
        for team in teams:
            avg_strength, avg_reliability = team_defensive_profile(
                players,
                team,
                target_gws,
            )

            # Use the actual horizon clean-sheet environment as the decisive
            # concentration test.  This allows doubles from genuinely strong
            # defences while preventing two slots being tied to a defence with a
            # low CS ceiling and a cluster of red fixtures.
            team_defs = [
                p for p in players
                if str(p.get('team_id')) == str(team)
                and p.get('element_type') in (1, 2)
            ]
            cs_values = []
            fdr_values = []
            if team_defs:
                ref = team_defs[0]
                cs_map = ref.get('fixture_cs_prob_by_gw', {}) or {}
                fixtures = ref.get('upcoming_fixtures', {}) or {}
                for target_gw in target_gws:
                    key = f"GW{target_gw}"
                    try:
                        cs_values.append(float(cs_map.get(key)))
                    except (TypeError, ValueError):
                        pass
                    info = fixtures.get(key, {}) if isinstance(fixtures, dict) else {}
                    try:
                        fdr_values.append(float(info.get('team_fdr', 3.0) or 3.0))
                    except (TypeError, ValueError):
                        fdr_values.append(3.0)

            avg_cs = (sum(cs_values) / len(cs_values)) if cs_values else 40.0
            red_count = sum(1 for v in fdr_values if v >= 4.0)
            red_share = red_count / max(1, len(fdr_values))

            low_ceiling_defence = (
                avg_cs < 35.0
                and (red_count >= 1 or red_share >= 0.20)
            )

            if not low_ceiling_defence:
                continue

            defensive_mask = np.array([
                1.0
                if (
                    str(p.get('team_id')) == team
                    and p.get('element_type') in (1, 2)
                )
                else 0.0
                for p in players
            ])

            # At most one GKP/DEF from a low-ceiling defence by default.
            #
            # IMPORTANT: manual locks are explicit user requirements. If the user
            # locks two defensive assets from the same team (e.g. GK + DEF), this
            # diversification safeguard must NOT make the MILP infeasible.
            locked_set_preview = {
                str(pid).strip()
                for pid in (locked_player_ids or [])
                if pid is not None and str(pid).strip()
            }
            locked_defensive_count = sum(
                1
                for p in players
                if (
                    str(p.get('team_id')) == team
                    and p.get('element_type') in (1, 2)
                    and (
                        str(p.get('id')).strip() in locked_set_preview
                        or str(p.get('web_name')).strip() in locked_set_preview
                    )
                )
            )

            defensive_cap = max(1, locked_defensive_count)

            coeff = np.zeros(total_vars)
            coeff[squad_slice] = defensive_mask
            add_row(coeff, 0, defensive_cap)

    # Lock players into squad.
    # Compare IDs as strings because FPL API element IDs and prediction JSON IDs
    # can arrive as int/string representations of the same value.
    locked_set = {
        str(pid).strip()
        for pid in (locked_player_ids or [])
        if pid is not None and str(pid).strip()
    }
    lower_bounds = np.zeros(total_vars, dtype=float)
    upper_bounds = np.ones(total_vars, dtype=float)
    if core_policy=='strict' or complete_user_owned_squad:
        upper_bounds[core_exception_offset]=0.

    # [KEYWORD: KEEPER_COMPETES_WITH_FULL_SQUAD] The three-per-club constraint
    # prices scarce club slots in the joint solve. Do not pre-exclude keepers
    # based on hypothetical outfield picks the final squad may never select.

    represented_gws = target_gws
    single_gw_mode = len(represented_gws) == 1

    for i, p in enumerate(players):
        player_is_locked = (
            str(p.get('id')).strip() in locked_set
            or str(p.get('web_name')).strip() in locked_set
        )

        # For a complete imported/user-owned 15-man squad, availability affects
        # XI choice/xP but must NOT remove the player from ownership.  Otherwise
        # loading a real squad containing one injured/suspended player silently
        # changes the squad or makes the locked solve infeasible.
        if (
            single_gw_mode
            and float(p.get('availability_multiplier', 1.0) or 0.0) <= 0.0
            and not (complete_user_owned_squad and player_is_locked)
        ):
            upper_bounds[i] = 0.0
        if single_week_points_first and p.get('status') == 'u':
            upper_bounds[i] = 0.0

        if player_is_locked and upper_bounds[i] > 0.0:
            lower_bounds[i] = 1.0

    # GW-specific XI + captain constraints.
    for gi, gw in enumerate(target_gws):
        start = starter_offset + gi * n
        end = start + n
        captain_start = captain_offset + gi * n
        captain_end = captain_start + n

        # Exactly 11 starters.
        coeff = np.zeros(total_vars); coeff[start:end] = 1.0
        add_row(coeff, 11, 11)

        # Exactly 1 GK.
        coeff = np.zeros(total_vars); coeff[start:end] = pos_masks[1]
        add_row(coeff, 1, 1)

        # Legal formation bounds.
        coeff = np.zeros(total_vars); coeff[start:end] = pos_masks[2]
        add_row(coeff, 3, 5)

        coeff = np.zeros(total_vars); coeff[start:end] = pos_masks[3]
        # For model-generated horizons prioritize a balanced XI over 5-2-3;
        # preserve legal 2-mid formations for imported/user-owned squads.
        add_row(coeff, 2 if complete_user_owned_squad or single_week_points_first else 3, 5)

        coeff = np.zeros(total_vars); coeff[start:end] = pos_masks[4]
        add_row(coeff, 1, 3)

        # Exactly one captain each GW.
        coeff = np.zeros(total_vars); coeff[captain_start:captain_end] = 1.0
        add_row(coeff, 1, 1)

        if not single_week_points_first:
            # [KEYWORD: CAPTAIN_BOUNDED_PREFERENCE] A captain may differ
            # from the highest mean only within this explicit raw-xP gap.
            for i in range(n):
                coeff = np.zeros(total_vars)
                coeff[captain_start:captain_end] = xp_by_gw[gi,:]
                coeff[start+i] -= xp_by_gw[gi,i]
                add_row(coeff,-CAPTAIN_NEAR_TIE_XP,np.inf)

        for i in range(n):
            # Starter_i <= Squad_i
            coeff = np.zeros(total_vars)
            coeff[start + i] = 1.0
            coeff[i] = -1.0
            add_row(coeff, -np.inf, 0.0)

            # Captain_i <= Starter_i
            coeff = np.zeros(total_vars)
            coeff[captain_start + i] = 1.0
            coeff[start + i] = -1.0
            add_row(coeff, -np.inf, 0.0)

    # Do not hard-cap a one-week defensive double-up by a generic CS threshold.
    # Squad decisions already use fixture-calibrated clean sheet, opponent xG,
    # attacking involvement, DefCon, minutes and projected points. A
    # covariance-based risk preference may be added once backtested; prohibiting
    # two defenders simply because P(CS) < 35% discards legitimate upside.

    # Future keeper-only weeks: exactly one owned goalkeeper is selected.
    # Non-goalkeepers are explicitly disabled for these variables.
    for kgi, gw in enumerate(keeper_future_gws):
        start = keeper_future_offset + kgi * n
        end = start + n

        coeff = np.zeros(total_vars)
        coeff[start:end] = pos_masks[1]
        add_row(coeff, 1, 1)

        for i, p in enumerate(players):
            if p.get('element_type') != 1:
                upper_bounds[start + i] = 0.0
                continue

            # future_keeper_start_i <= Squad_i
            coeff = np.zeros(total_vars)
            coeff[start + i] = 1.0
            coeff[i] = -1.0
            add_row(coeff, -np.inf, 0.0)

    # Keep the joint MILP sparse. This preserves the exact optimization model
    # while substantially reducing the dense matrix build/memory cost on long
    # horizons such as GW1-GW19.
    # Position-aware bad-matchup exposure: this is decision risk, not a second
    # modification of published player xP. The penalty varies smoothly with
    # actual conceding forecast and relative strength; no club or player is
    # excluded. The one-week Free Hit is deliberately unaffected.
    if len(target_gws) > 1:
        for gi, gw in enumerate(target_gws):
            for i, player in enumerate(players):
                pos = int(player.get('element_type', 0) or 0)
                if pos not in (1, 2, 3, 4):
                    continue
                key = f'GW{gw}'
                info = (player.get('upcoming_fixtures') or {}).get(key, {})
                try:
                    relative = float(info.get('relative_fdr', info.get('team_fdr', 3.0)))
                except (TypeError, ValueError):
                    relative = 3.0
                try:
                    conceded = float((player.get('projected_opponent_xg_by_gw') or {}).get(key, 1.35))
                except (TypeError, ValueError):
                    conceded = 1.35
                try:
                    cs = float((player.get('fixture_cs_prob_by_gw') or {}).get(key, .33))
                    if cs > 1.0:
                        cs /= 100.0
                except (TypeError, ValueError):
                    cs = .33
                disadvantage = max(0.0, (relative - 3.0)/2.0)
                if pos in (1, 2):
                    risk = disadvantage * (0.9 + max(0, conceded-1.0)*0.9 + max(0,.35-cs)*1.1)
                else:
                    risk = disadvantage * max(0.0, conceded - 1.4) * 0.16
                penalty = min(2.0 if pos in (1, 2) else .25, risk) * float(weights.get(key,1.0))
                ix = starter_offset + gi*n + i
                # Matchup risk belongs in the bounded secondary preference;
                # the multiweek primary objective is published expected points.
                performance_xi_coeff[ix] -= penalty
                weighted_xi_coeff[ix] -= penalty

    # Pairwise defensive fixture correlation is part of the SAME joint MILP
    # objective as the 15-man squad and each week's starting XI. A positive
    # binary activates when two or more defensive assets from one club start.
    # Unlike a hard 1-per-club rule, a sufficiently valuable defensive pair
    # can still win; the adjustment is limited to correlated downside.
    for (gi, team), index in covariance_var.items():
        gw = target_gws[gi]
        defensive_indices = club_defender_indices[team]
        # A = selected defensive starters. y >= (A-1)/2. With at most three
        # same-club assets, y is forced to one whenever A >= 2.
        coeff = np.zeros(total_vars)
        for player_index in defensive_indices:
            coeff[starter_offset + gi*n + player_index] = 1.0
        # [KEYWORD: OPTIONAL_DEFENSIVE_DIVERSIFICATION] Comparison mode only:
        # at most two same-club GK/DEF starters each week. Preserve the default
        # objective and every standard squad/cache/history path exactly.
        if risk_preference == 'diversified':
            add_row(coeff.copy(), -np.inf, 2.0)
        coeff[index] = -2.0
        add_row(coeff, -np.inf, 1.0)
        ref = players[defensive_indices[0]]
        key = f'GW{gw}'
        try:
            conceded = float((ref.get('projected_opponent_xg_by_gw') or {}).get(key, 1.35))
        except (TypeError, ValueError):
            conceded = 1.35
        try:
            clean_sheet = float((ref.get('fixture_cs_prob_by_gw') or {}).get(key, .33))
            if clean_sheet > 1.0:
                clean_sheet /= 100.0
        except (TypeError, ValueError):
            clean_sheet = .33
        # Soft per-gameweek opportunity cost; mild for good defences and
        # larger when a difficult fixture makes clean-sheet returns co-move.
        risk = max(0.0, conceded-0.9)*0.42 + max(0.0, .45-clean_sheet)*1.05
        penalty = min(1.45, risk) * float(weights.get(key, 1.0))
        performance_xi_coeff[index] -= penalty
        weighted_xi_coeff[index] -= penalty

    # Penalize direct attacker-versus-defence conflicts in each weekly XI.
    # This models lineup covariance: a goal from the opposing attacker removes
    # the clean sheet from all selected defenders of the same club.  It does
    # NOT assume that either side necessarily blanks (attackers can return
    # other points, defenders can score, and both teams can score).
    for (gi, defending_team, attacking_team), variable_index in opposing_var.items():
        defensive_indices, attacking_indices = opposing_groups[(gi, defending_team, attacking_team)]
        for di in defensive_indices:
            for ai in attacking_indices:
                coeff = np.zeros(total_vars)
                coeff[starter_offset + gi*n + di] = 1.0
                coeff[starter_offset + gi*n + ai] = 1.0
                coeff[variable_index] = -1.0
                add_row(coeff, -np.inf, 1.0)
        # [KEYWORD: OPPOSITION_IS_SOFT_PREFERENCE] FPL permits opposing players
        # in one XI. Retain the bounded covariance preference below, without a
        # hard ban that overrides the expected-points objective.

        ref = players[defensive_indices[0]]
        key = f"GW{target_gws[gi]}"
        cs = (ref.get('fixture_cs_prob_by_gw') or {}).get(key, .33)
        try:
            cs = float(cs)
            if cs > 1: cs /= 100.0
        except (TypeError, ValueError):
            cs = .33
        # Strong defences lose more correlated clean-sheet upside; challenging
        # fixtures already have lower CS expectations, so cap the adjustment.
        risk = min(2.1, max(.65, 1.0 + 1.65 * max(0.0, cs)))
        penalty = risk * float(weights.get(key, 1.0))
        objectives = (performance_xi_coeff,weighted_xi_coeff)
        for objective in objectives:
            objective[variable_index] -= penalty

    if use_fixture_core:
        # Constrain the opening XI used to build the squad. The shared weekly
        # selector still decides which players start and captain each week.
        proven_ids = {p['id'] for shortlist in core_shortlists.values() for p in shortlist}
        opening_gw = target_gws[0]
        opening_proven = np.zeros(total_vars)
        opening_green_defender_or_forward = np.zeros(total_vars)
        for i, player in enumerate(players):
            opening_index = starter_offset + i
            if player['id'] in proven_ids:
                opening_proven[opening_index] = 1
                continue

            position = player['element_type']
            green_opener = _has_green_fixture(player, opening_gw)
            if not green_opener and not _has_recent_starter_form(player, opening_gw):
                upper_bounds[opening_index] = 0
            if green_opener and position in (2, 4):
                opening_green_defender_or_forward[opening_index] = 1

            if position != 1:
                for gi, gw in enumerate(target_gws):
                    if _has_green_fixture(player, gw):
                        index = starter_offset + gi * n + i
                        preference = .60 * weights.get(f'GW{gw}', 1.)
                        performance_xi_coeff[index] += preference
                        weighted_xi_coeff[index] += preference

        # Keep the one-week 8+3 split. Longer plans can start additional
        # proven players while retaining a green defender or forward.
        add_row(opening_proven, 8, 8 if g == 1 else np.inf)
        add_row(opening_green_defender_or_forward, 1, np.inf)
        for pos, (_, minimum) in core_targets.items():
            row = opening_proven.copy()
            row[starter_offset:starter_offset + n] *= pos_masks[pos]
            add_row(row, minimum, np.inf)

    A = sparse_vstack(rows, format="csr")
    constraints = LinearConstraint(A, np.array(lbs), np.array(ubs))
    bounds = Bounds(lower_bounds, upper_bounds)
    integrality = np.ones(total_vars)

    # ------------------------------------------------------------------
    # THREE-STAGE LEXICOGRAPHIC OPTIMIZATION
    # ------------------------------------------------------------------
    # Stage 1: maximize single-week risk-adjusted utility for Free Hit;
    # otherwise maximize the original multi-week XI + captain xP.
    # Stage 2: inside a bounded multi-GW robustness window, use the
    # existing decision evidence (role reliability, live form and repeated
    # returns) to decide between similarly projected players. This is where a
    # sustained performer can beat a near-equal raw-xP alternative.
    # Stage 3: bench/bank economics are allowed only inside a much tighter
    # window, so saving money cannot undo the football decision from Stage 2.
    # Horizon-sensitive close-call policy. A one-GW horizon is effectively a
    # Free Hit / best-team-for-this-week problem, so raw fixture-specific xP
    # remains the reference; the constants above bound how much repeatability
    # and involvement preferences may change the selected team's raw total.
    # Future keeper value, matchup risk and defensive correlation stay inside
    # that secondary window, rather than changing the primary xP reference.
    single_gw_free_hit_mode = len(target_gws) == 1
    if single_week_points_first:
        PERFORMANCE_CLOSE_CALL_TOLERANCE_PER_GW = 0.0
        performance_xi_coeff = primary_xi_coeff.copy()
        # Among equally strong starting XIs, use the remaining budget for cover.
        weighted_xi_coeff.fill(0.0)
        weighted_xi_coeff[squad_slice] = xp_by_gw[0]
        weighted_xi_coeff[starter_offset:starter_offset+n] = -xp_by_gw[0]
    elif single_gw_free_hit_mode:
        PERFORMANCE_CLOSE_CALL_TOLERANCE_PER_GW = BALANCED_SINGLE_WEEK_TOLERANCE
    else:
        # [KEYWORD: BOUNDED_CONSISTENCY_TIEBREAK] Evidence can choose a near-tie,
        # not trade away 1+ projected point per week. Banked cash is never a goal
        # in itself; useful spending competes in the protected Stage-1 objective.
        PERFORMANCE_CLOSE_CALL_TOLERANCE_PER_GW = BALANCED_HORIZON_TOLERANCE_PER_GW
    BUDGET_TIEBREAK_TOLERANCE_PER_GW = 0.0 if single_week_points_first else 0.01

    _milp_options = {"presolve": True, "mip_rel_gap": 0.0 if single_week_points_first else 0.0005}
    primary_res = milp(
        c=-primary_xi_coeff,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options=_milp_options,
    )

    if not primary_res.success or primary_res.x is None:
        # Early-season samples, blank weeks and tight budgets can prevent a
        # legal fixture-core squad. Retry with the previous construction rules.
        if use_fixture_core and primary_res.status == 2 and _review_keeper_id is None:
            return solve_joint_squad_and_xi(
                original_players, target_gws, locked_player_ids, budget, chip_schedule,
                risk_preference=risk_preference, core_policy=core_policy,
                bench_policy=bench_policy, _allow_fixture_core=False,
            )
        return None, (
            f"Optimizer failed: status={primary_res.status}; "
            f"reason={primary_res.message}"
        )

    primary_optimum = float(np.dot(primary_xi_coeff, primary_res.x))
    performance_close_call = (
        PERFORMANCE_CLOSE_CALL_TOLERANCE_PER_GW * total_horizon_weight
    )
    # [KEYWORD: SHARED_CAPTAIN_PREFERENCE] Apply the same captain rule as the
    # fixed-squad helper, inside the raw-xP floor. A higher-utility starter only
    # competes if no selected teammate exceeds his raw forecast by >1 point.
    # The primary solve above remains an unrestricted expectation reference.
    captain_preference_rows=[]
    for gi,gw in enumerate([] if single_week_points_first else target_gws):
        utility=np.array([max(0.,xp_by_gw[gi,i]+captain_selection_bonus(p,gw))
                          for i,p in enumerate(players)])
        relaxation=float(utility.max()+1.)
        for i in range(n):
            coeff=np.zeros(total_vars)
            coeff[captain_offset+gi*n:captain_offset+(gi+1)*n]=utility
            coeff[starter_offset+gi*n+i]-=utility[i]
            higher=xp_by_gw[gi,:]>xp_by_gw[gi,i]+CAPTAIN_NEAR_TIE_XP+1e-9
            coeff[starter_offset+gi*n:starter_offset+(gi+1)*n]+=relaxation*higher
            captain_preference_rows.append(csr_matrix(coeff.reshape(1,-1)))

    # Stage 2: performance evidence may only operate inside the raw-xP close-call
    # band. It cannot rescue a clearly inferior football projection.
    primary_floor_row = csr_matrix(primary_xi_coeff.reshape(1, -1))
    A_stage2 = sparse_vstack([A, primary_floor_row,*captain_preference_rows], format="csr")
    constraints_stage2 = LinearConstraint(
        A_stage2,
        np.r_[np.array(lbs),primary_optimum-performance_close_call,np.zeros(len(captain_preference_rows))],
        np.r_[np.array(ubs),np.inf,np.full(len(captain_preference_rows),np.inf)],
    )

    multiweek_review = use_fixture_core and g > 1
    if multiweek_review:
        features = _multiweek_features(original_players, target_gws[0])
        performance_xi_coeff.fill(0.)
        for gi, gw in enumerate(target_gws):
            start = starter_offset + gi * n
            performance_xi_coeff[start:start+n] = [
                _multiweek_merit(p, gw, features) for p in players]

    performance_res = primary_res if single_week_points_first else milp(
        c=-performance_xi_coeff,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints_stage2,
        options=_milp_options,
    )

    if not performance_res.success or performance_res.x is None:
        performance_res = primary_res

    performance_optimum = float(
        np.dot(performance_xi_coeff, performance_res.x)
    )
    performance_raw_score = float(
        np.dot(primary_xi_coeff, performance_res.x)
    )
    budget_tolerance = BUDGET_TIEBREAK_TOLERANCE_PER_GW * total_horizon_weight

    # Stage 3: price/bench/flexibility only break near-identical Stage-2
    # solutions. Preserve both the performance decision and nearly all of its raw
    # XI/captain xP.
    performance_floor_row = csr_matrix(performance_xi_coeff.reshape(1, -1))
    raw_stage3_floor_row = csr_matrix(primary_xi_coeff.reshape(1, -1))
    A_stage3 = sparse_vstack(
        [A, performance_floor_row, raw_stage3_floor_row,*captain_preference_rows],
        format="csr",
    )
    constraints_stage3 = LinearConstraint(
        A_stage3,
        np.r_[np.append(
            np.array(lbs),
            [
                performance_optimum - budget_tolerance,
                max(primary_optimum-performance_close_call,performance_raw_score-budget_tolerance),
            ],
        ),np.zeros(len(captain_preference_rows))],
        np.r_[np.array(ubs),np.inf,np.inf,np.full(len(captain_preference_rows),np.inf)],
    )

    res = milp(
        c=-weighted_xi_coeff,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints_stage3,
        options=_milp_options,
    )

    # Defensive fallbacks: Stage 2 and Stage 1 are already legal solutions.
    if not res.success or res.x is None:
        res = performance_res if performance_res.x is not None else primary_res

    if g == 1 and use_fixture_core:
        # A close-call preference can otherwise leave a weaker second defender
        # from the same club ahead of a higher-xP legal replacement. Keep the
        # rest of the chosen squad and the captain fixed when checking a swap.
        defenders = sorted(np.flatnonzero(pos_masks[2]), key=lambda i: xp_by_gw[0, i], reverse=True)
        defender_clubs = {i: str(players[i]['team_id']) for i in defenders}
        captain_xp = xp_by_gw[0, int(np.argmax(res.x[captain_offset:captain_offset+n]))]
        lower, upper = np.asarray(lbs), np.asarray(ubs)
        for outgoing in reversed(defenders):
            if res.x[starter_offset+outgoing] <= .5 or res.x[captain_offset+outgoing] > .5:
                continue
            starting_clubs = [defender_clubs[i] for i in defenders if res.x[starter_offset+i] > .5]
            if starting_clubs.count(defender_clubs[outgoing]) < 2:
                continue
            for incoming in defenders:
                if xp_by_gw[0, incoming] <= xp_by_gw[0, outgoing] + 1e-9:
                    break
                if (defender_clubs[incoming] in starting_clubs
                        or xp_by_gw[0, incoming] > captain_xp + CAPTAIN_NEAR_TIE_XP + 1e-9):
                    continue
                trial = res.x.copy()
                trial[starter_offset+outgoing], trial[starter_offset+incoming] = 0., 1.
                if trial[incoming] <= .5:
                    trial[outgoing], trial[incoming] = 0., 1.
                totals = A @ trial
                if (np.all(trial <= upper_bounds + 1e-8)
                        and np.all(totals >= lower - 1e-8) and np.all(totals <= upper + 1e-8)):
                    res.x = trial
                    break

    if one_week_selection:
        # Restore original records before any scoring, reporting or close calls.
        published = {p['id']: p for p in original_players}
        players = [published[p['id']] for p in players]
        core_shortlists = {pos: [published[p['id']] for p in group]
                           for pos, group in core_shortlists.items()}
    squad_idx = np.where(res.x[:n] > 0.5)[0]
    squad = [players[i] for i in squad_idx]
    if multiweek_review:
        original_squad = squad
        reliability_floor = primary_optimum - performance_close_call
        solutions = [('version_d', res), ('reliability', performance_res), ('projection', primary_res)]
        # An upgrade may require several changes to fund it. Rebuild the entire
        # squad before applying the final xP cutoff, rather than rejecting it on price.
        owned = {p['id'] for p in squad}
        opening = weekly_lineup_projection(squad, target_gws[0])['xi']
        def horizon_xp_of(player):
            return sum(player_gw_xp(player, w) for w in target_gws)

        challengers = [
            i for i, p in enumerate(players)
            if p['id'] in proven_ids and p['id'] not in owned and features[p['id']][3]
            and p.get('status', 'a') == 'a' and _fh_float(p.get('availability_multiplier', 1)) > 0
            and any(q['element_type'] == p['element_type']
                    and features[p['id']][0] > features[q['id']][0]
                    and horizon_xp_of(p) >= horizon_xp_of(q) - ROTATED_SQUAD_TIE_PER_GW * g
                    for q in opening)]
        # Compare each eligible outfield upgrade independently. A single "any"
        # constraint can just return the projection squad for every alternative.
        # Keeper upgrades are funded by the reserve search below.
        for i in challengers:
            if players[i]['element_type'] == 1 or primary_res.x[starter_offset + i] > .5:
                continue
            row = np.zeros(total_vars)
            row[starter_offset + i] = 1.
            trial = milp(c=-primary_xi_coeff, integrality=integrality, bounds=bounds,
                         constraints=[constraints, LinearConstraint(row, 1., np.inf)],
                         options=_milp_options)
            if trial.success and trial.x is not None:
                solutions.append((f"proven_{players[i]['id']}", trial))

        plans = []
        with reuse_weekly_lineup_signals():
            for name, solution in solutions:
                team = [players[i] for i in np.flatnonzero(solution.x[:n] > .5)]
                if any({p['id'] for p in team} == {p['id'] for p in s} for _, s in plans):
                    continue
                plans.append((name, team))
                alternatives = []
                _reliable_opening_squad(team, eligible_pool, target_gws, budget, core_shortlists,
                                        weighted_floor=reliability_floor, alternatives=alternatives)
                plans.extend((f'{name}_review_{j}', revised) for j, revised in enumerate(alternatives))
            squad, rotation_audit = _choose_rotated_squad(plans, target_gws, features, reliability_floor)
        removed = sorted((p for p in original_squad if p not in squad), key=lambda p: p['element_type'])
        added = sorted((p for p in squad if p not in original_squad), key=lambda p: p['element_type'])
        selection_changes = [('multiweek', a['id'], b['id'])
                             for a, b in zip(removed, added)]
    final_ids={str(p['id']) for p in squad}
    if any(len(final_ids & ids)<core_minimums[pos] for pos,ids in enforced_core_ids.items()):
        raise RuntimeError('Final squad violates the proven-core construction policy')

    # [KEYWORD: ONE_WEEKLY_LINEUP_AUTHORITY] Squad construction chooses the
    # legal 15. Every displayed week then uses the same weekly selector as
    # transfer routes, regardless of horizon length or chip.
    first_gw = target_gws[0]
    horizon_xp = 0.0
    horizon_captain_bonus_xp = 0.0
    reported_raw_objective = 0.0
    weekly_xi = {}
    weekly_captain = {}
    weekly_bench = {}
    weekly_base_xp = {}
    weekly_total_xp = {}
    weekly_selection_reasons = {}
    for gw in target_gws:
        if g == 1 and (use_fixture_core or single_week_points_first):
            xi = [players[i] for i in squad_idx if res.x[starter_offset+i] > .5]
            xi.sort(key=lambda p: (p['element_type'], -player_gw_xp(p, gw)))
            week_bench = [players[i] for i in squad_idx if res.x[starter_offset+i] <= .5]
            week_bench.sort(key=lambda p: (p['element_type'] != 1, -player_gw_xp(p, gw)))
            captain = players[int(np.argmax(res.x[captain_offset:captain_offset+n]))]
            if one_week_selection:
                xi, week_bench, captain, selection_changes = _one_week_close_calls(
                    xi, week_bench, captain, original_players, gw, budget, core_shortlists,
                    [(ids, core_minimums[pos]) for pos, ids in enforced_core_ids.items()])
                keeper = next(p for p in xi if p['element_type'] == 1)
                if _review_keeper_id is None and keeper is not captain:
                    rebuild, direct = _keeper_review_options(
                        keeper, xi + week_bench, original_players, gw, budget)
                    if rebuild is not None:
                        # One bounded retry. Preserve the baseline if funding the keeper costs XI points.
                        trial, _ = solve_joint_squad_and_xi(
                            original_players, target_gws, locked_player_ids, budget, chip_schedule,
                            risk_preference=risk_preference, core_policy=core_policy,
                            bench_policy=bench_policy, _review_keeper_id=rebuild['id'])
                        baseline = sum(player_gw_xp(p, gw) for p in xi) + player_gw_xp(captain, gw)
                        if (trial and rebuild['id'] in trial['weekly_xi_ids'][f'GW{gw}']
                                and trial['captain_adjusted_total_xp'] >= round(baseline, 2)):
                            trial['optimization_audit']['selection_changes'].append(
                                ('keeper_rebuild', keeper['id'], rebuild['id']))
                            return trial, None
                    elif direct is not None:
                        xi = [direct if p is keeper else p for p in xi]
                        selection_changes.append(('keeper_fixture', keeper['id'], direct['id']))
                        if direct['id'] not in proven_ids:
                            core_shortlists[1].append(direct)
                            proven_ids.add(direct['id'])
                            if 1 in enforced_core_ids:
                                enforced_core_ids[1].add(str(direct['id']))
                if selection_changes:
                    xi.sort(key=lambda p: (p['element_type'], -player_gw_xp(p, gw)))
                    week_bench.sort(key=lambda p: (p['element_type'] != 1, -player_gw_xp(p, gw)))
                    squad = xi + week_bench
                    final_ids = {str(p['id']) for p in squad}
            formation = "-".join(str(sum(p['element_type'] == pos for p in xi)) for pos in (2, 3, 4))
            projection = {
                'xi': xi, 'bench': week_bench, 'captain': captain, 'formation': formation,
                'base_xp': sum(player_gw_xp(p, gw) for p in xi), 'selection_reason': '',
            }
        else:
            projection = weekly_lineup_projection(squad, gw)
        if projection is None:
            return None, f'Could not select a legal published-xP XI for GW{gw}'
        xi = projection['xi']
        week_bench = projection['bench']
        captain = projection['captain']
        base = projection['base_xp']
        planned_chip = chip_schedule.get(gw)
        if planned_chip == 'Bench Boost':
            base += sum(player_gw_xp(p, gw) for p in week_bench)
        captain_copies = 2.0 if planned_chip == 'Triple Captain' else 1.0
        captain_bonus = player_gw_xp(captain, gw) * captain_copies
        key = f'GW{gw}'
        weekly_xi[key] = [p.get('id') for p in xi]
        weekly_captain[key] = captain.get('id')
        weekly_bench[key] = [p.get('id') for p in week_bench]
        weekly_base_xp[key] = round(base, 4)
        weekly_total_xp[key] = round(base + captain_bonus, 4)
        if projection["selection_reason"]:
            weekly_selection_reasons[key] = projection["selection_reason"]
        horizon_xp += base
        horizon_captain_bonus_xp += captain_bonus
        reported_raw_objective += float(weights.get(key, 1.0)) * (base + captain_bonus)
        if gw == first_gw:
            first_xi = xi
            bench = week_bench
            formation = projection['formation']

    squad_keepers = [p for p in squad if p.get('element_type') == 1]
    if single_week_points_first or one_week_selection:
        primary_keeper = next(p for p in first_xi if p.get('element_type') == 1)
    else:
        primary_keeper = next(
            (p for p in squad_keepers if p.get('id') != backup_keeper_id),
            squad_keepers[0] if squad_keepers else None,
        )
    keeper_pair_audit = {
        **keeper_pair_audit,
        "current_keeper": (
            primary_keeper.get('web_name') if primary_keeper else None
        ),
        "current_keeper_cost": (
            round(float(primary_keeper.get('now_cost', 0) or 0) / 10.0, 1)
            if primary_keeper else None
        ),
        "current_pair_cost": round(
            sum(float(p.get('now_cost', 0) or 0) for p in squad_keepers) / 10.0,
            1,
        ),
        **evaluate_planned_keeper_switch(
            players,
            primary_keeper,
            max(target_gws),
            KEEPER_PLANNING_END_GW,
        ),
    }

    return {
        "formation": formation,
        "risk_preference": risk_preference,
        "total_xp": round(horizon_xp, 2),
        "captain_bonus_xp": round(horizon_captain_bonus_xp, 2),
        "captain_adjusted_total_xp": round(
            horizon_xp + horizon_captain_bonus_xp,
            2,
        ),
        "squad_cost": round(sum(float(p.get('now_cost', 0) or 0) for p in squad) / 10.0, 1),
        "starting_xi": first_xi,
        "bench": bench,
        "squad": squad,
        "weekly_xi_ids": weekly_xi,
        "weekly_captain_ids": weekly_captain,
        "weekly_bench_ids": weekly_bench,
        "weekly_base_xp": weekly_base_xp,
        "weekly_total_xp": weekly_total_xp,
        "weekly_selection_reasons": weekly_selection_reasons,
        "optimization_method": OPTIMIZER_POLICY_VERSION,
        "optimization_audit": {
            **({'rotation_comparison': rotation_audit} if multiweek_review else {}),
            **({'selection_changes': selection_changes} if use_fixture_core else {}),
            "candidate_pool_size": int(n),
            "stage1_squad": [players[i].get('web_name') for i in np.where(primary_res.x[:n] > 0.5)[0]],
            "stage2_squad": [players[i].get('web_name') for i in np.where(performance_res.x[:n] > 0.5)[0]],
            "stage1_raw_objective": round(primary_optimum, 4),
            "stage2_raw_objective": round(performance_raw_score, 4),
            "stage2_performance_objective": round(performance_optimum, 4),
            "final_raw_objective": round(reported_raw_objective,4),
            "milp_raw_objective": round(float(np.dot(primary_xi_coeff,res.x)),4),
            "performance_sacrifice_limit": round(performance_close_call,4),
            **({'reliability_weighted_floor': round(reliability_floor, 4)}
               if use_fixture_core and g > 1 else {}),
            "primary_objective_basis": 'displayed_xi_and_captain_xp',
            "selection_preference": 'published_xp' if single_week_points_first else 'bounded_recent_involvement',
            "weekly_lineup_policy": (
                'fixture_core_opening_xi' if g == 1 and use_fixture_core else
                'published_xp' if single_week_points_first else
                'published_xp_with_one_matchup_or_regular_attacker_swap'
            ),
            "close_call_policy": 'version_d_rotated_season_points' if multiweek_review else
            'equal_xi_and_captain_xp_then_bench_xp' if single_week_points_first else
            'within_0.10_xp_minutes_then_repeatable_xgi_then_position_specific_matchup',
            "player_evidence_source": 'utils.shared_team_optimizer.player_selection_evidence',
            "close_call_evidence": close_call_selection_values(squad, target_gws[0])[1],
            "single_week_reserve_leader_quota": core_policy if not complete_user_owned_squad else 'user_owned_squad_preserved',
            "core_exception_used":bool(res.x[core_exception_offset]>.5),
            "bench_policy":bench_policy,
            "horizon_fixture_core": fixture_core_status,
            "planned_opening_proven_starters": (
                sum(p['id'] in proven_ids for p in first_xi) if g > 1 and selection_changes else
                int(round(np.dot(opening_proven, res.x))) if use_fixture_core else None
            ),
            "bench_cover_reference":'legal_forecast_XI; compatible vacancies shared over three reserve slots',
            "bench_cover_weights_used":{f'GW{gw}':bench_cover_weights(players,gw) for gw in target_gws},
            "selected_squad_cover_weights":{f'GW{gw}':bench_cover_weights(squad,gw) for gw in target_gws},
            "proven_core": {str(pos):{'minimum':core_minimums[pos],'target':core_targets[pos][1],
                'selected':len(final_ids & ids),'rank_source':'full_unpruned_player_pool',
                'shortlist':[p.get('web_name') for p in core_shortlists[pos]]}
                for pos,ids in enforced_core_ids.items()},
        },
        "keeper_pair_audit": keeper_pair_audit,
        "keeper_planning_gws": keeper_future_gws,
        "future_keeper_rotation_ids": {
            f"GW{gw}": next(
                (
                    players[i].get('id')
                    for i in range(n)
                    if res.x[keeper_future_offset + kgi * n + i] > 0.5
                ),
                None,
            )
            for kgi, gw in enumerate(keeper_future_gws)
        },
        "planned_chip_schedule": {
            str(gw): chip for gw, chip in sorted(chip_schedule.items())
        },
        "horizon_weights": {
            str(gw): round(weights.get(f"GW{gw}", 1.0), 4)
            for gw in target_gws
        },
    }, None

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

def fixed_squad_decision_xp(player, gw):
    """Base weekly selection and reporting use the published xP."""
    return player_gw_xp(player, gw)


def fixture_matchup_evidence(player, gw):
    """Require a strong forecast and earlier venue evidence relevant to the position."""
    if int(player.get("next_gameweek") or 0) != gw:
        return ""
    position = player.get("element_type")
    team_xg = _fh_float(player.get("fixture_team_xg"))
    player_xg = _fh_float(player.get("predicted_xg"))
    player_xgi = player_xg + _fh_float(player.get("predicted_xa"))
    opponent_xg = _fh_float(player.get("fixture_opponent_xg"))
    clean_sheet = _fh_float(player.get("fixture_cs_prob"))
    if position in (1, 2):
        if not (0 < opponent_xg <= 1.15 and clean_sheet >= 40):
            return ""
        role, limit = "TEAM", 1.10
    elif position in (3, 4):
        if team_xg < 1.8 or (player_xg < .40 if position == 4 else player_xgi < .45):
            return ""
        role, limit = ("FWD", .45) if position == 4 else ("MID", .40)
    else:
        return ""
    fixture = (player.get("upcoming_fixtures") or {}).get(f"GW{gw}") or {}
    opponent = str(fixture.get("opponent_display") or "")
    if not opponent.endswith((" (H)", " (A)")):
        return ""
    name = opponent[:-4]
    home = opponent.endswith(" (H)")
    evidence = (forward_matchup(name, gw, home) if role == "FWD"
                else venue_position_matchup(name, gw, home, role))
    if evidence is None:
        return ""
    games, goals, xg = evidence
    if games < 4:
        return ""
    if role == "TEAM":
        if xg / games > limit:
            return ""
        return f"{name} averaged {xg / games:.2f} xG in {games} matches at this venue."
    if xg / games < limit:
        return ""
    listed = "forwards" if role == "FWD" else "midfielders"
    return f"{name} conceded {goals} goals from {xg:.2f} xG to listed {listed} in {games} matches at this venue."


def _close_matchup_swap(xi, candidates, gw, raw_xp, minimum_total_xp):
    """Allow one tightly bounded swap with stronger position-specific evidence."""
    starter_ids = {id(p) for p in xi}
    baseline = sum(raw_xp[id(p)] for p in xi)
    best = None
    for alternative, formation, total in candidates:
        loss = baseline - total
        if not -1e-9 <= loss <= MATCHUP_XP_BAND + 1e-9:
            continue
        added = [p for p in alternative if id(p) not in starter_ids]
        if len(added) != 1:
            continue
        player = added[0]
        benched = next(p for p in xi if p not in alternative)
        if not all(int(p.get("next_gameweek") or 0) == gw for p in (player, benched)):
            continue
        if (_fh_float(player.get("expected_minutes")) < 70
                or _fh_float(player.get("availability_multiplier"), 1.) < .99
                or player.get("status") in ("i", "s", "u")):
            continue
        position, other_position = player.get("element_type"), benched.get("element_type")
        if position in (3, 4) and other_position in (3, 4):
            team, rival_team = (_fh_float(p.get("fixture_team_xg")) for p in (player, benched))
            xg, rival_xg = (_fh_float(p.get("predicted_xg")) for p in (player, benched))
            xgi, rival_xgi = (xg + _fh_float(player.get("predicted_xa")),
                              rival_xg + _fh_float(benched.get("predicted_xa")))
            if rival_team <= 0 or team - rival_team < .50 or rival_xgi <= 0 or xgi < rival_xgi:
                continue
            if xg - rival_xg < .10 and xgi - rival_xgi < .12:
                continue
            comparison = (f"Team xG {team:.2f} vs {rival_team:.2f}, player xG {xg:.2f} vs "
                          f"{rival_xg:.2f} and xGI {xgi:.2f} vs {rival_xgi:.2f}.")
        elif position == other_position and position in (1, 2):
            cs, rival_cs = (_fh_float(p.get("fixture_cs_prob")) for p in (player, benched))
            opp, rival_opp = (_fh_float(p.get("fixture_opponent_xg")) for p in (player, benched))
            if rival_cs <= 0 or cs - rival_cs < 12 or opp <= 0 or rival_opp - opp < .30:
                continue
            comparison = f"Clean-sheet chance {cs:.0f}% vs {rival_cs:.0f}%, opponent xG {opp:.2f} vs {rival_opp:.2f}."
        else:
            continue
        evidence = fixture_matchup_evidence(player, gw)
        if not evidence:
            continue
        score = (-loss, raw_xp[id(player)])
        if best is None or score > best[0]:
            reason = (
                f"{player['web_name']} over {benched['web_name']} within {max(0.,loss):.2f} xP. "
                f"{comparison} {evidence}"
            )
            best = (score, alternative, formation, reason, total)
    if best is None:
        return None
    _, alternative, formation, reason, total = best
    original_captain = choose_model_captain(xi, gw)
    captain = choose_model_captain(alternative, gw)
    if captain is not original_captain or total + raw_xp[id(captain)] < (minimum_total_xp or 0.) - 1e-9:
        return None
    return alternative, formation, reason


def _regular_attacker_signal(player, gw):
    """Return a selection preference and eligibility, never projected points."""
    pos = player.get('element_type')
    minutes = _fh_float(player.get('expected_minutes'))
    if (pos not in (3, 4) or _fh_float(player.get('next_gameweek')) != gw or minutes < 60
            or _fh_float(player.get('availability_multiplier')) != 1
            or player.get('status') not in (None, 'a')):
        return 0., False
    rows = [r for r in player.get('current_season_history') or []
            if isinstance(r, dict) and gw - 4 <= _fh_float(r.get('round')) < gw]
    if {_fh_float(r['round']) for r in rows} != set(range(gw - 4, gw)) or len(rows) != 4:
        return 0., False
    if any(r.get('team_name') and r['team_name'] != player.get('team_name') for r in rows):
        return 0., False
    played = [_fh_float(r.get('minutes')) for r in rows]
    total = sum(played)
    xg, xa = (_fh_float(player.get(k), -1) for k in ('predicted_xg', 'predicted_xa'))
    if total < 240 or min(xg, xa) < 0 or any(
            _fh_float(r.get(k), -1) < 0 for r in rows for k in ('expected_goals', 'expected_assists')):
        return 0., False
    preference = .01 * (total / 4 - minutes)
    if sum(m >= 80 for m in played) >= 3 and xg + xa < .45:
        goal_value = 5 if pos == 3 else 4
        recent = sum(goal_value * float(r['expected_goals']) + 3 * float(r['expected_assists'])
                     for r in rows) * minutes / total
        preference += min(.5, .2 * max(0., recent - goal_value * xg - 3 * xa))
    return preference, minutes >= 80 and min(played) >= 60


def _regular_attacker_swap(xi, squad, gw, raw_xp, min_midfielders, minimum_total_xp):
    starters = {id(p) for p in xi}
    captain = None
    best, margin = None, 1e-8
    for reserve in squad:
        if id(reserve) in starters or reserve.get('element_type') not in (3, 4):
            continue
        preference, eligible = _lineup_signal(_regular_attacker_signal, reserve, gw)
        if not eligible:
            continue
        for starter in xi:
            gap = raw_xp[id(starter)] - raw_xp[id(reserve)]
            if (starter['element_type'] == 1 or not 0 <= gap <= REGULAR_ATTACKER_XP_BAND
                    or _fh_float(starter.get('expected_minutes'), 91) > float(reserve['expected_minutes'])):
                continue
            gain = preference - _lineup_signal(_regular_attacker_signal, starter, gw)[0] - gap
            if gain <= margin:
                continue
            trial = [reserve if p is starter else p for p in xi]
            d, m, f = (sum(p['element_type'] == pos for p in trial) for pos in (2, 3, 4))
            if d < 3 or m < min_midfielders or f < 1:
                continue
            captain = captain or choose_model_captain(xi, gw)
            if starter is captain or choose_model_captain(trial, gw) is not captain:
                continue
            if sum(raw_xp[id(p)] for p in trial) + raw_xp[id(captain)] < (minimum_total_xp or 0.) - 1e-9:
                continue
            margin = gain
            reason = (f"{reserve['web_name']} over {starter['web_name']} within {gap:.2f} xP. "
                      f"Projected for {float(reserve['expected_minutes']):.1f} minutes after 60+ in "
                      "each of the last four gameweeks. Recent minutes and attacking involvement "
                      "favoured the switch.")
            best = trial, f'{d}-{m}-{f}', reason
    return best


def choose_best_weekly_xi(squad, gw, min_midfielders=2, horizon_length=1,minimum_total_xp=None,
                          *, selection_notes=None, points_only=False):
    """
    Pick the best legal XI from an existing 15-player squad for one GW.

    Rank by published xP, then allow at most one matchup or regular attacker swap.
    """
    if not squad:
        return [], [], '', 0.0

    gkps = [p for p in squad if p.get('element_type') == 1]
    defs = [p for p in squad if p.get('element_type') == 2]
    mids = [p for p in squad if p.get('element_type') == 3]
    fwds = [p for p in squad if p.get('element_type') == 4]

    if len(gkps) < 2 or len(defs) < 5 or len(mids) < 5 or len(fwds) < 3:
        return [], [], '', 0.0

    formations = [
        (3, 5, 2), (3, 4, 3), (4, 4, 2), (4, 5, 1),
        (4, 3, 3), (5, 4, 1), (5, 3, 2), (5, 2, 3),
    ]
    formations = [f for f in formations if f[1] >= min_midfielders]
    raw_xp = {id(p): player_gw_xp(p, gw) for p in squad}
    if points_only:
        ranked = [sorted(group, key=lambda p: raw_xp[id(p)], reverse=True)
                  for group in (gkps, defs, mids, fwds)]
        best_xi, best_formation, best_score = [], '', -1.0
        for formation in formations:
            xi = [p for group, count in zip(ranked, (1, *formation)) for p in group[:count]]
            score = sum(raw_xp[id(p)] for p in xi)
            if score > best_score + 1e-9:
                best_xi, best_score = xi, score
                best_formation = '-'.join(map(str, formation))
        selected = {id(p) for p in best_xi}
        bench = sorted((p for p in squad if id(p) not in selected),
                       key=lambda p: (p['element_type'] != 1, -raw_xp[id(p)]))
        return best_xi, bench, best_formation, best_score

    xi_values, close_evidence = close_call_selection_values(squad, gw)
    captain_values={id(p):raw_xp[id(p)]+_lineup_signal(captain_selection_bonus,p,gw) for p in squad}
    starting_gkp = max(gkps, key=lambda p:(raw_xp[id(p)],xi_values[id(p)]))
    bench_gkp = next(p for p in gkps if p is not starting_gkp)

    # Multiweek lineups retain a small same-fixture concentration preference.
    # One-week decisions already price CS dependence in the bounded signal.
    def matchup_concentration_cost(xi):
        if horizon_length <= 1:
            return 0.0
        team_defenders = {}
        team_attackers = {}
        for p in xi:
            club = str(p.get('team_id', p.get('team_name', '')))
            if p.get('element_type') in (1, 2):
                team_defenders.setdefault(club, []).append(p)
            else:
                team_attackers.setdefault(club, []).append(p)
        cost = 0.0
        for club, defensive_players in team_defenders.items():
            ref = defensive_players[0]
            key = f'GW{gw}'
            opp_xg = (ref.get('projected_opponent_xg_by_gw') or {}).get(key)
            cs = (ref.get('fixture_cs_prob_by_gw') or {}).get(key)
            try:
                opp_xg = float(opp_xg)
            except (TypeError, ValueError):
                opp_xg = 1.35
            try:
                cs = float(cs)
                if cs > 1.0:
                    cs /= 100.0
            except (TypeError, ValueError):
                cs = 0.30
            # Defensive outcomes are correlated, but that only matters when
            # there are several starters exposed to the SAME fixture.
            shared_risk = max(0.0, (opp_xg - 1.0)) * 0.23 + max(0.0, 0.34 - cs) * 0.40
            number = len(defensive_players)
            if number > 1:
                cost += shared_risk * number * (number - 1) / 2.0
            # An attacker directly opposing selected defenders adds further
            # covariance. Fixture metadata is safer than club-name guesses.
            fixture = (ref.get('upcoming_fixtures') or {}).get(key, {})
            opponent = str(fixture.get('opponent_team_id') or fixture.get('opponent_id') or '')
            if opponent and opponent in team_attackers:
                cost += min(0.45, 0.08 * number * len(team_attackers[opponent]) * max(1.0, opp_xg))
        return cost

    # Maximize the established XI utility first.  Floor/Ceiling is a
    # SECONDARY tie-breaker only among XIs within 0.05 points of the best.
    # Within that narrow tolerance, prioritize P90, P(5+), P(8+), P20, P(10+).
    # Apply the existing maximum-base-xP filter before calculating captain and
    # tie-break utilities. Those utilities cannot rescue a lineup discarded by
    # that filter. Enumerate in the same order and retain the same 1e-9 ties.
    # Precompute the positional groups once. A lineup outside the bounded
    # matchup-swap band cannot affect either the initial XI or the final swap.
    group_scores = {
        (position, count): [(group, sum(raw_xp[id(p)] for p in group))
                            for group in combinations(players, count)]
        for position, players, counts in ((0, defs, (3, 4, 5)),
                                          (1, mids, (2, 3, 4, 5)),
                                          (2, fwds, (1, 2, 3)))
        for count in counts
    }
    best_group = {key: max(score for _, score in groups) for key, groups in group_scores.items()}
    keeper_xp = raw_xp[id(starting_gkp)]
    max_base = max((keeper_xp + sum(best_group[i, count] for i, count in enumerate(formation))
                    for formation in formations), default=0.0)
    minimum_candidate = max_base - MATCHUP_XP_BAND - 1e-8
    raw_candidates = []
    for d_count, m_count, f_count in formations:
        formation = f'{d_count}-{m_count}-{f_count}'
        for d_group, d_score in group_scores[0, d_count]:
            for m_group, m_score in group_scores[1, m_count]:
                for f_group, f_score in group_scores[2, f_count]:
                    if keeper_xp + d_score + m_score + f_score < minimum_candidate:
                        continue
                    xi = [starting_gkp, *d_group, *m_group, *f_group]
                    raw = sum(raw_xp[id(p)] for p in xi)
                    raw_candidates.append((xi, formation, raw))
    highest_base = max((row[2] for row in raw_candidates), default=0.)
    evaluated = []
    for xi, formation, raw in raw_candidates:
        if raw < highest_base-1e-9:
            continue
        highest=max(raw_xp[id(p)] for p in xi)
        eligible=[p for p in xi if raw_xp[id(p)]>=highest-CAPTAIN_NEAR_TIE_XP-1e-9
                  and (minimum_total_xp is None or raw_xp[id(p)]>=minimum_total_xp-raw-1e-9)]
        captain=max(eligible or xi,key=lambda p:(captain_values[id(p)],raw_xp[id(p)],str(p.get('id'))))
        value=sum(xi_values[id(p)] for p in xi)+captain_values[id(captain)]-matchup_concentration_cost(xi)
        actual=raw+raw_xp[id(captain)]
        reference=raw+highest
        evaluated.append((value, xi, formation,actual,reference,raw))

    best_xi, best_formation = [], ''
    if evaluated:
        # [KEYWORD: PUBLISHED_XP_BEFORE_LINEUP_PREFERENCE] A fixed squad must
        # not bench a materially higher-xP legal alternative for a hidden form
        # boost. Evidence can decide only between exact published-xP ties.
        highest_base = max(row[5] for row in evaluated)
        evaluated = [row for row in evaluated if row[5] >= highest_base-1e-9]
        # The preference cannot hide a large expected-points sacrifice.
        reference=max(row[4] for row in evaluated)
        floor=max(reference-BALANCED_SINGLE_WEEK_TOLERANCE,minimum_total_xp or 0.)
        eligible=[row for row in evaluated if row[3]>=floor-1e-8]
        if eligible:evaluated=eligible
        top_value = max(row[0] for row in evaluated)
        # Don't let the old ceiling tie-break reverse a close-call preference.
        tolerance = 1e-9 if close_evidence else 0.05 + 1e-9
        near_best = [row for row in evaluated if row[0] >= top_value - tolerance]
        risk_cache = {}
        def secondary_score(row):
            # Only evaluated for XI scores within 0.05 of the best xP utility.
            # Use the agreed priority as lexicographic tie-breakers, not
            # arbitrary weights that could promote an inflated P20 floor.
            p90 = p5 = p8 = p20 = p10 = 0.0
            for p in row[1]:
                pid = p.get('id')
                if pid not in risk_cache:
                    risk_cache[pid] = _lineup_signal(weekly_risk_metrics, p, gw)
                metrics = risk_cache[pid]
                p90 += float(metrics.get('ceiling_p90', 0))
                p5 += float(metrics.get('chance_5_plus', 0))
                p8 += float(metrics.get('chance_8_plus', 0))
                p20 += float(metrics.get('floor_p20', 0))
                p10 += float(metrics.get('chance_10_plus', 0))
            return (p90, p5, p8, p20, p10, row[0])
        chosen = max(near_best, key=secondary_score)
        best_xi, best_formation = chosen[1], chosen[2]

    if not best_xi:
        return [], [], '', 0.0
    reserve_xi = [bench_gkp if p is starting_gkp else p for p in best_xi]
    raw_candidates.append((reserve_xi, best_formation, sum(raw_xp[id(p)] for p in reserve_xi)))
    matchup = _close_matchup_swap(best_xi, raw_candidates, gw, raw_xp, minimum_total_xp)
    if not matchup:
        matchup = _regular_attacker_swap(best_xi, squad, gw, raw_xp, min_midfielders, minimum_total_xp)
    if matchup:
        best_xi, best_formation, reason = matchup
        if bench_gkp in best_xi:
            bench_gkp = starting_gkp
        if selection_notes is not None:
            selection_notes.append(reason)
    remaining = [p for p in squad if p not in best_xi and p is not bench_gkp]
    remaining.sort(key=lambda p: player_gw_xp(p, gw), reverse=True)
    week_bench = [bench_gkp] + remaining
    return best_xi, week_bench, best_formation, max(0.0, sum(player_gw_xp(p, gw) for p in best_xi))



def weekly_lineup_projection(squad, gw, *, points_only=False):
    """One forecast-accounting contract for a fixed squad: XI plus captain xP."""
    notes = []
    xi, bench, formation, base = choose_best_weekly_xi(
        squad, gw, min_midfielders=2, selection_notes=notes, points_only=points_only
    )
    if len(xi) != 11:
        return None
    captain = max(xi, key=lambda p: player_gw_xp(p, gw)) if points_only else choose_model_captain(xi, gw)
    return {'xi': xi, 'bench': bench, 'captain': captain, 'formation': formation,
            'selection_reason': notes[0] if notes else '',
            'base_xp': float(base), 'total_xp': float(base + player_gw_xp(captain, gw))}


def compute_model_optimal_target(start_gw, end_gw, prediction_path=None, chip_schedule=None, budget=1000):
    """Compute the exact shared model-optimal 15 for one horizon.

    This is the transfer-first fallback: when Team has not yet populated the
    cross-tab registry, Transfers can resolve the same deterministic target
    directly from the latest prediction snapshot.
    """
    start_gw, end_gw = int(start_gw), int(end_gw)
    if end_gw < start_gw:
        start_gw, end_gw = end_gw, start_gw
    gws = list(range(start_gw, end_gw + 1))
    path = Path(prediction_path or Path(__file__).resolve().parents[1] / "fpl_predictions_latest.json")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None, "Prediction file unavailable or invalid."
    players = load_all_players(raw, gws)
    result, err = solve_joint_squad_and_xi(
        players,
        gws,
        locked_player_ids=[],
        budget=int(budget),
        chip_schedule=chip_schedule or {},
    )
    if err or not result:
        return None, err or "Could not compute model-optimal target."
    ids = [str(p.get("id")) for p in (result.get("squad", []) or []) if p.get("id") is not None]
    if len(ids) != 15 or len(set(ids)) != 15:
        return None, "Shared optimizer did not return a legal 15-player target."
    return {"player_ids": ids, "result": result, "gws": gws}, None

