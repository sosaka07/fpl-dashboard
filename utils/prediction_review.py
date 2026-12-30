"""Read-only chance-quality audit; pending fixtures never count as zero returns."""
import json
from pathlib import Path
from datetime import datetime, timezone
from functools import lru_cache
from dynamic_fdr import normalize_team_name
from utils.matchup_context import completed_results
from utils.prediction_archive import gameweek_cutoff, select_player_snapshot


@lru_cache(maxsize=4)
def _bench_learning_payload(path,stamp,size):
    try:return json.loads(Path(path).read_text(encoding='utf8')).get('bench_learning') or {}
    except (OSError,ValueError):return {}


def active_bench_policy(gw,root=Path(__file__).resolve().parents[1]):
    """Experimental cover must improve earlier data and survive a later check."""
    path=Path(root)/'model_calibration.json'
    try:
        stat=path.stat();r=_bench_learning_payload(str(path),stat.st_mtime_ns,stat.st_size)
        from utils.shared_team_optimizer import OPTIMIZER_POLICY_VERSION
        if r.get('version')!=OPTIMIZER_POLICY_VERSION:return 'legacy'
        if r.get('validation_passed') and int(r.get('training_through_gw',gw))<int(gw):return 'usable'
    except (OSError,ValueError,TypeError):pass
    return 'legacy'


def select_bench_policy(records,target_gw):
    rows=sorted((r for r in records if int(r['gw'])<int(target_gw)),key=lambda r:r['gw'])
    report=dict(selected_bench_policy='legacy',validation_passed=False,
                training_through_gw=max((r['gw'] for r in rows),default=0))
    if len(rows)<8:return {**report,'reason':'insufficient_prior_complete_weeks'}
    development,validation=rows[:-4],rows[-4:]
    def points(group,name):return sum(r['candidates'][name]['actual'] for r in group)
    dev={n:points(development,n) for n in ('legacy','usable')}
    val={n:points(validation,n) for n in ('legacy','usable')}
    passed=dev['usable']>dev['legacy'] and val['usable']>=val['legacy']
    return {**report,'selected_bench_policy':'usable' if passed else 'legacy',
            'validation_passed':passed,'reason':'prior_checks_passed' if passed else 'later_regression_or_no_development_gain',
            'development_weeks':[r['gw'] for r in development],'validation_weeks':[r['gw'] for r in validation],
            'development_points':dev,'validation_points':val}


class IncompleteReplayActuals(ValueError):
    """Finished fixtures can precede the final player stats fetch."""


def learn_bench_policy(target_gw,root=Path('.')):
    """Cache fixed-recipe counterfactuals; new results cannot rewrite issued teams."""
    import hashlib
    from utils.shared_team_optimizer import load_all_players,solve_joint_squad_and_xi,OPTIMIZER_POLICY_VERSION
    from utils.captaincy_tracking import active_captain_policy
    root=Path(root)
    archives=tuple(read_json(root,n,{}) for n in ('player_prediction_history.json',
        'fixture_prediction_history.json','fpl_actual_history_26_27.json'))
    ph,fh,ah=archives
    previous=read_json(root,'model_calibration.json',{}).get('bench_learning') or {}
    cached={r['gw']:r for r in previous.get('records',[])};records=[]
    deferred=[]
    for gw in range(1,int(target_gw)):
        bucket=fh.get(str(gw),{})
        if not bucket or any(not (r.get('actual') or {}).get('finished') for r in bucket.values()):continue
        raw=historical_selection_pool(gw,root,archives)
        if not raw:continue
        signature=hashlib.sha256(json.dumps([OPTIMIZER_POLICY_VERSION,raw,ah.get(str(gw),{}),
                           active_captain_policy(gw,root)],sort_keys=True).encode()).hexdigest()
        if cached.get(gw,{}).get('signature')==signature:
            records.append(cached[gw]);continue
        pool=load_all_players(raw,[gw]);candidates={}
        for name in ('legacy','usable'):
            result,error=solve_joint_squad_and_xi(pool,[gw],core_policy='flexible',bench_policy=name)
            if error:raise ValueError(f'Bench replay GW{gw}: {error}')
            try:
                scored=grade_selection_replay(result,ah.get(str(gw)) or {},gw)
            except IncompleteReplayActuals as exc:
                # Only compare matched pairs. Leave this week uncached so
                # the next calibration can retry it after the player refresh.
                print(f'[Bench validation] GW{gw} deferred: {exc}',flush=True)
                deferred.append(gw)
                break
            candidates[name]={k:scored[k] for k in ('actual','predicted','bench_cost','captain_points')}
        if gw in deferred:
            continue
        records.append(dict(gw=gw,signature=signature,candidates=candidates))
        print(f'[Bench validation] GW{gw}: legacy={candidates["legacy"]["actual"]:.0f}, usable={candidates["usable"]["actual"]:.0f}',flush=True)
    report=select_bench_policy(records,target_gw)
    return {**report,'version':OPTIMIZER_POLICY_VERSION,'target_gw':int(target_gw),'records':records,
            'deferred_gameweeks':deferred,
            'evidence':'Counterfactual comparisons on examined frozen forecasts, not rewritten history or untouched validation.'}


def read_json(root, name, default):
    try:
        return json.loads((Path(root)/name).read_text(encoding='utf8'))
    except (OSError, ValueError):
        return default


def historical_selection_pool(gw, root=Path('.'), archives=None):
    """Reconstruct selection inputs from frozen forecasts and earlier actuals.

    No present-day prices, ranks, injuries, forecasts or target-week actuals
    enter the returned pool. This is a counterfactual replay, not issued teams.
    """
    import copy
    gw=int(gw);key=str(gw)
    ph,fh,ah=archives if archives is not None else (
        read_json(root,'player_prediction_history.json',{}),
        read_json(root,'fixture_prediction_history.json',{}),
        read_json(root,'fpl_actual_history_26_27.json',{}))
    snapshot=select_player_snapshot(ph.get(key,{}),fh.get(key,{}))
    if snapshot is None:return []
    from datetime import timedelta
    from utils.prediction_archive import utc_time
    cutoff=gameweek_cutoff(fh.get(key,{}));history={}
    for prior,bucket in ah.items():
        if not str(prior).isdigit() or int(prior)>=gw:continue
        # Fail closed on overlapping/postponed prior rounds. Their complete
        # event totals were not yet known at this forecast's deadline.
        finishes=[utc_time((r.get('actual') or {}).get('kickoff_time'))
                  for r in fh.get(str(prior),{}).values()]
        if not finishes or any(t is None or t+timedelta(hours=3)>=cutoff for t in finishes):continue
        for pid,row in bucket.items():history.setdefault(str(pid),[]).append({**row,'round':int(prior)})
    output=[]
    for raw in snapshot.get('players',{}).values():
        if raw.get('live_total_points') is None or raw.get('expected_minutes') is None:continue
        p=copy.deepcopy(raw);past=sorted(history.get(str(p['id']),[]),key=lambda r:r['round'])
        xp=float(p.get('predicted_xp',0) or 0);availability=float(p.get('availability_multiplier',1) or 0)
        apps=sum(float(r.get('minutes',0) or 0)>0 for r in past)
        p.update(total_points=float(p['live_total_points']),minutes=float(p.get('live_minutes',0) or 0),
                 starts=p.get('live_starts',0),next_gameweek=gw,current_season_history=past,
                 predicted_xp_by_gw={f'GW{gw}':xp},optimizer_xp_by_gw={f'GW{gw}':xp},
                 xp_components_by_gw={f'GW{gw}':p.get('xp_components') or {}},
                 status='i' if availability<=0 else 'd' if availability<1 else 'a',
                 chance_of_playing_next_round=p.get('availability_chance',100),
                 points_per_match=float(p['live_total_points'])/apps if apps else 0.,
                 dynamic_opponent_fdr_by_gw={f'GW{gw}':float(p.get('opponent_fdr',3) or 3)},
                 fixture_cs_prob_by_gw={f'GW{gw}':p.get('fixture_cs_prob',0)},
                 fixture_team_xg_by_gw={f'GW{gw}':p.get('fixture_team_xg',0)},
                 projected_opponent_xg_by_gw={f'GW{gw}':p.get('fixture_opponent_xg',0)},
                 upcoming_fixtures={f'GW{gw}':dict(team_display=p.get('team_display',''),
                    opponent_display=p.get('opponent_display',''),team_fdr=p.get('team_fdr',3))})
        output.append(p)
    return output


def grade_selection_replay(result,actual,gw):
    """Attach outcomes only after selection; simulate preordered legal subs."""
    from collections import Counter
    from itertools import combinations
    from utils.shared_team_optimizer import choose_model_captain
    squad,xi,bench=result['squad'],result['starting_xi'],result['bench']
    missing_ids = []
    for p in squad:
        row = actual.get(str(p['id']))
        if not isinstance(row, dict) or row.get('minutes') is None or row.get('total_points') is None:
            missing_ids.append(str(p['id']))
    if missing_ids:
        raise IncompleteReplayActuals('Incomplete actuals for player IDs ' + ', '.join(missing_ids))
    def played(p):return float(actual[str(p['id'])].get('minutes',0) or 0)>0
    def points(p):return float(actual[str(p['id'])]['total_points'])
    captain=next(p for p in xi if str(p['id'])==str(result['weekly_captain_ids'][f'GW{gw}']))
    vice=choose_model_captain([p for p in xi if p is not captain],gw)
    bonus=points(captain) if played(captain) else points(vice) if vice and played(vice) else 0.
    raw=sum(points(p) for p in xi)+bonus;subs=[]
    keeper=next(p for p in xi if p['element_type']==1)
    reserve=next(p for p in bench if p['element_type']==1)
    if not played(keeper) and played(reserve):subs.append(reserve)
    missing=[p for p in xi if p['element_type']!=1 and not played(p)]
    available=[p for p in bench if p['element_type']!=1 and played(p)]
    counts=Counter(p['element_type'] for p in xi);found=False
    for n in range(min(len(missing),len(available)),-1,-1):
        for incoming in combinations(available,n):
            for outgoing in combinations(missing,n):
                final=counts.copy();final.subtract(p['element_type'] for p in outgoing);final.update(p['element_type'] for p in incoming)
                if 3<=final[2]<=5 and 2<=final[3]<=5 and 1<=final[4]<=3:
                    subs.extend(incoming);found=True;break
            if found:break
        if found:break
    return dict(actual=raw+sum(points(p) for p in subs),raw_actual=raw,captain=captain['web_name'],
                captain_points=bonus,predicted=result['captain_adjusted_total_xp'],
                bench_cost=sum(p['now_cost'] for p in bench)/10.,
                bench_points=sum(points(p) for p in bench),
                substitutes=[p['web_name'] for p in subs],
                squad={str(p['id']):p['web_name'] for p in squad},
                xi=[dict(id=p['id'],name=p['web_name'],actual=points(p)) for p in xi],
                core_exception=result.get('optimization_audit',{}).get('core_exception_used'))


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
