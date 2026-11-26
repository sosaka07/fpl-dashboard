"""Bounded availability inputs for the active fixture head; no I/O or player xP."""
from datetime import datetime, timezone
import math

from dynamic_fdr import normalize_team_name

VERSION = 'current_gw_availability_v1'


def _bounded(value, low, high):
    try:
        value = float(value)
        if math.isfinite(value):
            return min(high, max(low, value))
    except (TypeError, ValueError):
        pass
    return 1.0


# ==============================================================================
# [KEYWORD: FIXTURE_AVAILABILITY_SCOPE]
# Reuse the established role/xGI-weighted, 5%-capped team factors. Current FPL
# flags describe the next GW, not every future fixture or historical game. Never
# infer a return date from free text or apply today's flags to a past replay.
# ==============================================================================
def build_context(factors, target_gw, reference_gw, *, source, players=(), as_of=None):
    if reference_gw is None or int(target_gw) != int(reference_gw):
        return None
    teams = {}
    for team, values in factors.items():
        teams[normalize_team_name(team)] = {
            'attack': _bounded(values.get('attack_modifier', 1), .95, 1),
            'conceding': _bounded(values.get('defence_conceding_modifier', 1), 1, 1.05),
            'unavailable': [],
        }
    for player in players:
        team = teams.get(normalize_team_name(player.get('team_name', '')))
        status = str(player.get('status', 'a')).lower()
        if team is not None and status in ('i', 's', 'd'):
            team['unavailable'].append({key: player.get(key) for key in
                                       ('id', 'web_name', 'status', 'news',
                                        'news_added', 'chance_of_playing_next_round')})
    return dict(version=VERSION, target_gw=int(target_gw), reference_gw=int(reference_gw),
                as_of=as_of or datetime.now(timezone.utc).isoformat(), source=source,
                teams=teams)


def fixture_context(context, home, away, target_gw):
    """Take a self-contained snapshot for this fixture's future audit."""
    if context is None:
        return None
    if context.get('version') != VERSION:
        raise ValueError('Unknown fixture availability version')
    if not (int(context['target_gw']) == int(context['reference_gw']) == int(target_gw)):
        return None
    neutral = dict(attack=1., conceding=1., unavailable=[])
    teams = context['teams']
    return {**{key: context[key] for key in
               ('version', 'target_gw', 'reference_gw', 'as_of', 'source')},
            'home': dict(teams.get(normalize_team_name(home), neutral)),
            'away': dict(teams.get(normalize_team_name(away), neutral))}


# [KEYWORD: FIXTURE_AVAILABILITY_FOOTBALL_BRANCH]
# Adjust only the independent team rates BEFORE market blending. The market
# rates and H/D/A probabilities stay untouched. Existing blend weights attenuate
# the residual and prevent applying the full penalty to market news a second time.
def rate_modifiers(snapshot, target_gw):
    if snapshot is None:
        return (1., 1.)
    if snapshot.get('version') != VERSION or not (
        int(snapshot['target_gw']) == int(snapshot['reference_gw']) == int(target_gw)
    ):
        raise ValueError('Availability snapshot does not match target/reference GW')
    for side in ('home', 'away'):
        values = snapshot[side]
        for key, low, high in (('attack', .95, 1), ('conceding', 1, 1.05)):
            value = float(values[key])
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError('Availability factor outside its safety bound')
    return (snapshot['home']['attack'] * snapshot['away']['conceding'],
            snapshot['away']['attack'] * snapshot['home']['conceding'])
