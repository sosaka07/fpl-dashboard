"""Read-only chance-quality audit; pending fixtures never count as zero returns."""
import json
from pathlib import Path
from datetime import datetime, timezone
from dynamic_fdr import normalize_team_name
from utils.matchup_context import completed_results
from utils.prediction_archive import gameweek_cutoff, select_player_snapshot


def read_json(root, name, default):
    try:
        return json.loads((Path(root)/name).read_text(encoding='utf8'))
    except (OSError, ValueError):
        return default


def timestamp(value):
    try:
        parsed = datetime.fromisoformat(str(value).replace('Z','+00:00'))
        return (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).timestamp()
    except (ValueError, TypeError):
        return None


def last_snapshot(snapshots, cutoff=None):
    valid = [r for r in snapshots if isinstance(r, dict) and r.get('saved_at_utc')
             and timestamp(r['saved_at_utc']) is not None
             and (cutoff is None or (timestamp(cutoff) is not None
                                      and timestamp(r['saved_at_utc']) < timestamp(cutoff)))]
    return max(valid, key=lambda r:timestamp(r['saved_at_utc'])) if valid else None


def gameweek_review(gw, root=Path('.')):
    # [KEYWORD: CHANCE_QUALITY_SEPARATE_FROM_RETURNS] Report points, minutes,
    # xG/xA and finishing separately. No calibration or model writes occur here.
    gw = int(gw)
    player_bucket = read_json(root, 'player_prediction_history.json', {}).get(str(gw), {})
    bucket = read_json(root, 'fixture_prediction_history.json', {}).get(str(gw), {})
    actual = read_json(root, 'fpl_actual_history_26_27.json', {}).get(str(gw), {})
    finished = {(h,a):(hg,ag) for g,h,a,hg,ag in completed_results(root) if g==gw}
    # Legacy archived finals remain usable even when the dynamic file is absent.
    for r in bucket.values():
        result = r.get('actual') or {}
        if result.get('finished') is True and result.get('home_goals') is not None and result.get('away_goals') is not None:
            finished[(normalize_team_name(r['home_team']),normalize_team_name(r['away_team']))] = (result['home_goals'],result['away_goals'])
    # [KEYWORD: REVIEW_SAME_DEADLINE_AS_CALIBRATION] A rerun between the FPL
    # deadline and kickoff is not the manager's original selection evidence.
    # Reuse the production calibration selector, including verified reruns.
    cutoff_time = gameweek_cutoff(bucket)
    cutoff = cutoff_time.isoformat() if cutoff_time else None
    snapshot = select_player_snapshot(player_bucket, bucket)
    players = (snapshot or {}).get('players', {})
    teams = {t for fixture in finished for t in fixture}
    rows = []
    for pid, p in players.items():
        a = actual.get(str(pid))
        if not a or normalize_team_name(a.get('team_name')) not in teams:
            continue
        row = {'Player':p.get('web_name'), 'Team':p.get('team_name'),
               'Pred xP':p.get('predicted_xp'), 'Actual pts':a.get('total_points'),
               'Pred mins':p.get('expected_minutes'), 'Actual mins':a.get('minutes'),
               'Pred xG':p.get('predicted_xg'), 'Actual xG':a.get('expected_goals'),
               'Pred xA':p.get('predicted_xa'), 'Actual xA':a.get('expected_assists'),
               'Goals':a.get('goals_scored'), 'Assists':a.get('assists')}
        if row['Actual xG'] is not None and row['Goals'] is not None:
            row['Goals minus xG'] = round(row['Goals']-float(row['Actual xG']), 3)
        row['id'] = str(pid)
        rows.append(row)
    fixtures = []
    for r in bucket.values():
        home, away = normalize_team_name(r['home_team']), normalize_team_name(r['away_team'])
        if (home,away) not in finished:
            continue
        kickoff = (r.get('actual') or {}).get('kickoff_time')
        snapshots = [r.get('prediction')] + r.get('prediction_reruns', [])
        # A player archive timestamp is only a consistency cap when kickoff is
        # unavailable; recorded captain orders still require kickoff to be graded.
        pred = last_snapshot(snapshots, kickoff or (snapshot or {}).get('saved_at_utc'))
        if not pred:
            continue
        for i, team in enumerate((home,away)):
            team_rows = [a for a in actual.values() if normalize_team_name(a.get('team_name'))==team
                         and float(a.get('minutes',0) or 0)>0]
            observed_xg = (sum(float(a['expected_goals']) for a in team_rows)
                           if team_rows and all(a.get('expected_goals') is not None for a in team_rows) else None)
            fixtures.append({'Team':r['home_team'] if i==0 else r['away_team'],
                             'Opponent':r['away_team'] if i==0 else r['home_team'],
                             'Venue':'H' if i==0 else 'A',
                             'Pred xG':pred.get('predicted_home_xg' if i==0 else 'predicted_away_xg'),
                             'Actual xG':round(observed_xg,3) if observed_xg is not None else None,
                             'Goals':finished[(home,away)][i]})
    ranked = sorted(rows, key=lambda r:-(float(r['Pred xP'] or 0)))
    # Freeze selection by forecast before attaching actual points. Never choose
    # the model captain retrospectively from realised performance.
    full_ranked = sorted(players.values(), key=lambda p:-(float(p.get('predicted_xp') or 0)))
    points = {r['id']:r['Actual pts'] for r in rows}
    captain = [{'Rank':i+1,'Player':p.get('web_name'),'Pred xP':p.get('predicted_xp'),
                'Actual pts':points.get(str(p['id']))} for i,p in enumerate(full_ranked[:10])]
    recorded = read_json(root,'captaincy_prediction_history.json',{})
    comparisons = []
    for saved in recorded.values():
        if int(saved.get('gw',0))!=gw:
            continue
        issued = timestamp(saved.get('saved_at_utc'))
        starts = timestamp(cutoff)
        eligible = issued is not None and starts is not None and issued < starts
        for label, order in (('Published '+saved.get('strategy',''),saved.get('ranked',[])),
                             ('Raw xP',saved.get('xp_order',[])),
                             ('Alternative',saved.get('alternative',[]))):
            if not order:
                continue
            comparisons.append({'Order':label, 'Captain':order[0]['name'],
                                'Actual captain pts':points.get(str(order[0]['id'])) if eligible else None,
                                'Saved at UTC':saved.get('saved_at_utc'),
                                'Timing':'Verified before first kickoff' if eligible else 'Unverified or late; excluded from grading'})
    # [KEYWORD: XI_AND_CAPTAIN_ERROR_ATTRIBUTION] Grade the frozen decision,
    # not today's optimal team. Do not invent autosubs for non-appearances.
    team_bucket = read_json(root,'fpl_prediction_history.json',{}).get(str(gw),{})
    team_snapshot = select_player_snapshot(team_bucket,bucket) or {}
    team_review = {'status':'no_verified_pre_deadline_team'}
    xi = team_snapshot.get('starting_xi') or []
    if len(xi)==11:
        actual_xi = [actual.get(str(p.get('id'))) for p in xi]
        complete = all(a and normalize_team_name(a.get('team_name')) in teams for a in actual_xi)
        played = complete and all(float(a.get('minutes',0) or 0)>0 for a in actual_xi)
        team_review = {'status':'complete' if played else 'pending_results_or_autosub_evaluation',
                       'snapshot_saved_at':team_snapshot.get('saved_at_utc'),
                       'captain':team_snapshot.get('captain_name')}
        if played:
            actual_captain = actual.get(str(team_snapshot.get('captain_id')))
            if actual_captain:
                base = sum(float(a.get('total_points',0) or 0) for a in actual_xi)
                predicted_base = float(team_snapshot.get('base_xi_xp',0) or 0)
                predicted_captain = float(team_snapshot.get('captain_xp',0) or 0)
                extra = float(actual_captain.get('total_points',0) or 0)
                team_review.update(predicted_base_xp=predicted_base, actual_base_points=base,
                                   base_error=round(base-predicted_base,3),
                                   predicted_captain_extra=predicted_captain, actual_captain_extra=extra,
                                   captain_error=round(extra-predicted_captain,3),
                                   predicted_total=round(predicted_base+predicted_captain,3),
                                   actual_total=base+extra,
                                   total_error=round(base+extra-predicted_base-predicted_captain,3))
    return {'gw':gw,'completed_fixtures':len(finished),'scheduled_fixtures':len(bucket),
            'snapshot_saved_at':(snapshot or {}).get('saved_at_utc'),
            'players':ranked,'fixtures':fixtures,'captain_xp_order':captain,
            'recorded_captain_comparisons':comparisons,'team_review':team_review}
