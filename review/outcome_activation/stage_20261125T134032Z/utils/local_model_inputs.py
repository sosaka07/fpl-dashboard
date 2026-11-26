"""Reconstruct the fixture engine's required FPL fields from existing local data."""
import json
from pathlib import Path


# ==============================================================================
# [KEYWORD: OFFLINE_FIXTURE_INPUTS]
# This is an explicit cached-data path, never a silent replacement for live data.
# No invented player statistics: team IDs come from archived official actuals;
# current player fields and future opponents come from the existing features.
# ==============================================================================
def load_local_fixture_inputs(root=Path('.')):
    root = Path(root)
    load = lambda name: json.loads((root/name).read_text(encoding='utf-8'))
    features = load('fpl_features.json')
    history = load('fixture_prediction_history.json')
    actuals = load('fpl_actual_history_26_27.json')
    teams = {}
    for bucket in actuals.values():
        for player in bucket.values():
            if player.get('team_id') and player.get('team_name'):
                teams[player['team_name']] = int(player['team_id'])
    target = {int(p['next_gameweek']) for p in features}
    if len(target) != 1 or len(teams) != 20:
        raise ValueError('Local context must identify one target GW and all 20 teams')
    gw = target.pop()
    elements = [{**p, 'team': teams[p['team_name']]} for p in features]
    fixtures = []
    for g, bucket in history.items():
        if int(g) >= gw:
            continue
        for record in bucket.values():
            a = record.get('actual') or {}
            if a.get('finished') is not True:
                continue
            fixtures.append({**a, 'event':int(g), 'team_h':teams[record['home_team']],
                             'team_a':teams[record['away_team']],
                             'team_h_score':a['home_goals'], 'team_a_score':a['away_goals']})
    # One representative per club; verify each home fixture has its inverse.
    representatives = {p['team_name']: p for p in features}
    for home, player in representatives.items():
        f = player['upcoming_fixtures'].get(f'GW{gw}')
        if not f or not f['team_display'].endswith('(H)'):
            continue
        away = f['opponent_display'][:-3].strip()
        inverse = representatives[away]['upcoming_fixtures'][f'GW{gw}']
        if inverse['opponent_display'][:-3].strip() != home:
            raise ValueError(f'Inconsistent local fixture {home} / {away}')
        fixtures.append({'event':gw, 'team_h':teams[home], 'team_a':teams[away],
                         'team_h_difficulty':f['team_fdr'],
                         'team_a_difficulty':inverse['team_fdr'], 'finished':False})
    if sum(f['event'] == gw for f in fixtures) != 10:
        raise ValueError('Local target fixture set is incomplete; refusing regeneration')
    return {'teams':[{'id':i, 'name':n} for n,i in teams.items()],
            'elements':elements, 'events':[{'id':gw, 'is_next':True}]}, fixtures
