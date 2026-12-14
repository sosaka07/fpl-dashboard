"""Reconstruct the fixture engine's required FPL fields from existing local data."""
import json
from datetime import datetime,timezone
from pathlib import Path


def reconcile_completed_fixture_results(root=Path('.'), before_gw=None):
    """Attach verified cached official results, never edit saved predictions.

    Dynamic FDR can obtain completed fixtures after the initial fetch (including
    in a partially completed GW). All calibration consumers must see that same
    evidence. Validate the entire batch before atomically publishing it.
    """
    from dynamic_fdr import normalize_team_name
    from utils.common import atomic_write_json
    from utils.prediction_archive import utc_time
    root = Path(root)
    handoff = root/'dynamic_team_ratings.json'
    if not handoff.exists():
        return 0
    if before_gw is None:
        features = json.loads((root/'fpl_features.json').read_text(encoding='utf8'))
        targets = {int(p['next_gameweek']) for p in features}
        if len(targets) != 1:
            raise ValueError('Result handoff requires one unambiguous target GW')
        before_gw = targets.pop()
    path = root/'fixture_prediction_history.json'
    history = json.loads(path.read_text(encoding='utf8'))
    updates = json.loads(handoff.read_text(encoding='utf8')).get('prediction_updates', [])
    changed = 0
    now = datetime.now(timezone.utc)
    for row in updates:
        if row.get('actual_result_source') != 'official_fpl_api' or row.get('completed') is not True:
            continue
        gw = int(row['gw'])
        if not 0 < gw < int(before_gw):
            continue
        kickoff = utc_time(row.get('kickoff_time'))
        if kickoff is None or kickoff >= now:
            raise ValueError('Completed official result requires a past zoned kickoff')
        home, away = (normalize_team_name(row[k]) for k in ('home_team', 'away_team'))
        hg, ag = map(int, row['score'].split('-'))
        if min(hg, ag) < 0 or not home or not away or home == away:
            raise ValueError('Invalid completed official result')
        bucket = history.setdefault(str(gw), {})
        matches = [r for r in bucket.values()
                   if normalize_team_name(r.get('home_team')) == home
                   and normalize_team_name(r.get('away_team')) == away]
        if len(matches) > 1:
            raise ValueError('Ambiguous archived fixture in result handoff')
        if matches:
            record = matches[0]
        else:
            key = home.casefold().replace(' ', '_')+'__'+away.casefold().replace(' ', '_')
            if key in bucket:
                raise ValueError('Fixture identity collision in result handoff')
            record = bucket.setdefault(key, {'home_team':row['home_team'], 'away_team':row['away_team']})
        actual = record.get('actual') or {}
        if actual.get('finished') is True:
            if (actual.get('home_goals'), actual.get('away_goals')) != (hg, ag):
                raise ValueError('Conflicting completed official result; archive unchanged')
            continue
        record['actual'] = {**actual, 'fixture_id':row.get('fixture_id'), 'event':gw,
                            'home_team':row['home_team'], 'away_team':row['away_team'],
                            'home_goals':hg, 'away_goals':ag, 'score':row['score'],
                            'finished':True, 'kickoff_time':row['kickoff_time'],
                            'source':'official_fpl_api', 'result_handoff':'dynamic_team_ratings'}
        changed += 1
    if changed:
        atomic_write_json(path, history, indent=2, ensure_ascii=False)
    return changed


def order_fixture_predictions(rows, root=Path('.')):
    """Kickoff order, with the original archived order for older time-less rows."""
    try:
        history=json.loads((Path(root)/'fixture_prediction_history.json').read_text(encoding='utf8'))
    except (OSError,ValueError):
        history={}
    def identity(row):
        return (str(row.get('home_team','')).strip().casefold(),
                str(row.get('away_team','')).strip().casefold())
    archived={}
    for gw,bucket in history.items():
        for i,record in enumerate(bucket.values()):
            archived[(str(gw),identity(record))]=(i,record.get('prediction') or {})
    def key(item):
        i,row=item
        gw=str(int(row.get('event',0) or 0))
        ordinal,old=archived.get((gw,identity(row)),(i,{}))
        value=row.get('kickoff_time') or old.get('kickoff_time')
        try:
            stamp=datetime.fromisoformat(str(value).replace('Z','+00:00'))
            if stamp.tzinfo is None:raise ValueError('Unknown kickoff timezone')
            return (0,stamp.astimezone(timezone.utc).timestamp(),ordinal,i)
        except (ValueError,TypeError):
            return (1,0,ordinal,i)
    return [row for _,row in sorted(enumerate(rows),key=key)]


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
        record=next((r for r in history.get(str(gw),{}).values()
                     if r.get('home_team')==home and r.get('away_team')==away),{})
        archived=[record.get('prediction') or {}]+(record.get('prediction_reruns') or [])
        prior=next((p for p in reversed(archived) if p.get('kickoff_time')),archived[0])
        fixtures.append({'event':gw, 'team_h':teams[home], 'team_a':teams[away],
                         'home_team':home,'away_team':away,
                         'kickoff_time':prior.get('kickoff_time'),'id':prior.get('fixture_id'),
                         'team_h_difficulty':f['team_fdr'],
                         'team_a_difficulty':inverse['team_fdr'], 'finished':False})
    if sum(f['event'] == gw for f in fixtures) != 10:
        raise ValueError('Local target fixture set is incomplete; refusing regeneration')
    fixtures=order_fixture_predictions(fixtures,root)
    return {'teams':[{'id':i, 'name':n} for n,i in teams.items()],
            'elements':elements, 'events':[{'id':gw, 'is_next':True}]}, fixtures
