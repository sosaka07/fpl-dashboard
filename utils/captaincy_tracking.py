"""Frozen captain orders and causal validation of bounded captain preferences."""
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from functools import lru_cache
from utils.matchup_context import completed_results

CAPTAIN_POLICIES=('balanced','raw_xp','attack_routes','joint_goal_environment')


@lru_cache(maxsize=4)
def _captain_learning_payload(path,stamp,size):
    try:return json.loads(Path(path).read_text(encoding='utf8')).get('captaincy_learning') or {}
    except (OSError,ValueError):return {}


def active_captain_policy(gw,root=Path(__file__).resolve().parents[1]):
    path=Path(root)/'model_calibration.json'
    try:
        stat=path.stat();report=_captain_learning_payload(str(path),stat.st_mtime_ns,stat.st_size)
    except OSError:return 'balanced'
    name=report.get('selected_policy','balanced')
    if not report.get('validation_passed') or int(report.get('training_through_gw',gw))>=int(gw):return 'balanced'
    return name if name in CAPTAIN_POLICIES else 'balanced'


def select_captain_policy(records,target_gw):
    """One development choice, one later check; no target-week outcomes."""
    rows=sorted((r for r in records if int(r['gw'])<int(target_gw)),key=lambda r:r['gw'])
    fallback=dict(selected_policy='balanced',validation_passed=False,reason='insufficient_prior_weeks',
                  training_through_gw=max((r['gw'] for r in rows),default=0))
    if len(rows)<7:return fallback
    development,validation=rows[:-3],rows[-3:]
    # Older saved comparisons can predate a new candidate. Do not invent its
    # historic outcomes or break readers of those reports; compare only policies
    # present in every row. Fresh learning evaluates the full fixed family.
    policies=tuple(name for name in CAPTAIN_POLICIES
                   if all(name in r.get('policies',{}) for r in rows))
    if 'balanced' not in policies:return fallback
    def metrics(group,name):
        values=[r['policies'][name] for r in group]
        return dict(points=sum(v['actual'] for v in values),blanks=sum(v['actual']<=2 for v in values),
                    forecast_sum=sum(v['xp'] for v in values),weeks=len(group))
    dev={name:metrics(development,name) for name in policies}
    chosen=max(policies,key=lambda n:(dev[n]['points'],-dev[n]['blanks'],n=='balanced'))
    control=metrics(validation,'balanced');candidate=metrics(validation,chosen)
    passed=(chosen!='balanced' and dev[chosen]['points']>dev['balanced']['points']
            and dev[chosen]['blanks']<=dev['balanced']['blanks']
            and candidate['points']>control['points'] and candidate['blanks']<=control['blanks'])
    return dict(selected_policy=chosen if passed else 'balanced',validation_passed=passed,
                reason='prior_development_and_later_check_passed' if passed else 'balanced_retained',
                training_through_gw=max(r['gw'] for r in rows),development_choice=chosen,
                development_weeks=[r['gw'] for r in development],validation_weeks=[r['gw'] for r in validation],
                development=dev,validation={name:metrics(validation,name) for name in policies})


def learn_captaincy_policy(target_gw,root=Path('.')):
    from utils.prediction_review import historical_selection_pool,read_json
    from utils.shared_team_optimizer import player_gw_xp,captain_selection_bonus
    root=Path(root)
    archives=tuple(read_json(root,name,{}) for name in (
        'player_prediction_history.json','fixture_prediction_history.json','fpl_actual_history_26_27.json'))
    ph,fh,ah=archives;records=[];skipped=[]
    for gw in range(1,int(target_gw)):
        fixtures=fh.get(str(gw),{})
        if not fixtures or any(not (r.get('actual') or {}).get('finished') for r in fixtures.values()):
            skipped.append(gw);continue
        players=[p for p in historical_selection_pool(gw,root,archives) if p.get('status') not in ('i','s','u')]
        if not players:skipped.append(gw);continue
        top=max(player_gw_xp(p,gw) for p in players)
        eligible=[p for p in players if player_gw_xp(p,gw)>=top-1.-1e-9]
        policies={}
        for name in CAPTAIN_POLICIES:
            captain=max(eligible,key=lambda p:(player_gw_xp(p,gw)+captain_selection_bonus(p,gw,name),
                                               player_gw_xp(p,gw),str(p['id'])))
            actual=ah.get(str(gw),{}).get(str(captain['id']))
            if actual is None:break
            policies[name]=dict(id=str(captain['id']),name=captain['web_name'],xp=player_gw_xp(captain,gw),
                                actual=float(actual['total_points']))
        if len(policies)==len(CAPTAIN_POLICIES):
            top10=sorted(players,key=lambda p:(-player_gw_xp(p,gw),str(p['id'])))[:10]
            graded=[dict(id=str(p['id']),name=p['web_name'],xp=player_gw_xp(p,gw),
                         actual=float(ah[str(gw)][str(p['id'])]['total_points']))
                    for p in top10 if str(p['id']) in ah.get(str(gw),{})]
            records.append(dict(gw=gw,policies=policies,frozen_xp_top10=graded,
                hindsight_diagnostic_only=max(graded,key=lambda p:p['actual']) if graded else None))
    report=select_captain_policy(records,target_gw)
    report.update(version='bounded_captain_policy_v2_joint_goal_environment',target_gw=int(target_gw),records=records,skipped=skipped,
                  generated_at_utc=datetime.now(timezone.utc).isoformat(),
                  joint_goal_event_formula='P(play)*(1-exp(-player_xG/P(play))-(player_xG/P(play))*exp(-team_xG))',
                  joint_goal_adjustment='clip(balanced_bonus + 2*P(player_goal_and_team_2plus) - 1, -1, 1); decision preference only',
                  evidence='Reconstructed fixed-policy comparison on examined frozen forecasts; not rewritten issued captain rankings.',
                  walk_forward=[dict(gw=r['gw'],**select_captain_policy(records,r['gw'])) for r in records])
    return report


def snapshot_captaincy_orders(players,gw):
    """Freeze actual strategy orders before results, inside the player archive."""
    from utils.captaincy_decisions import ranked
    # Missing-ID rows may remain in the all-player diagnostics, but cannot be
    # joined reliably to future results and must not break snapshot generation.
    players=[p for p in players if p.get('id') is not None]
    return {strategy:[dict(id=str(r['player']['id']),name=r['name'],xp=float(r['xp']),
                decision_score=float(r['decision_score']),team=r['player'].get('team_name'),
                expected_minutes=float(r['minutes'])) for r in ranked(players,gw,strategy,10)]
            for strategy in ('Balanced','Safe','Aggressive')}


def captaincy_history_review(gw,player_history,fixture_history,actual_history,*,strategy='Balanced',recorded=None,team_history=None):
    # [KEYWORD: CAPTAIN_HISTORY_FROZEN_ORDER] Select forecasts first, attach
    # actuals afterwards. Never reconstruct old strategy scores with today's
    # coefficients or sort the suggested list by hindsight. Pending isn't zero.
    from utils.prediction_archive import select_player_snapshot,gameweek_cutoff,utc_time
    from dynamic_fdr import normalize_team_name
    import math
    gw=int(gw);fixtures=fixture_history.get(str(gw),{}) or {}
    store=player_history.get(str(gw),{}) or {};cutoff=gameweek_cutoff(fixtures)
    snapshot=select_player_snapshot(store,fixtures)
    verified=snapshot is not None
    if snapshot is None:
        candidates=[store.get(k) for k in ('canonical','latest')]
        snapshot=max((s for s in candidates if isinstance(s,dict) and utc_time(s.get('saved_at_utc'))),
                     key=lambda s:utc_time(s['saved_at_utc']),default={})
    players=snapshot.get('players',{}) or {};saved_at=snapshot.get('saved_at_utc')
    order=(snapshot.get('captaincy_orders') or {}).get(strategy)
    source='Saved '+strategy+' ranking' if order else 'Archived raw xP order (strategy ranking was not saved)'
    if not order:
        eligible=[r for r in (recorded or {}).values() if int(r.get('gw',0))==gw
                  and str(r.get('strategy','')).casefold()==strategy.casefold()
                  and cutoff and utc_time(r.get('saved_at_utc'))
                  and utc_time(r['saved_at_utc'])<cutoff]
        saved=max(eligible,key=lambda r:utc_time(r['saved_at_utc']),default=None)
        if saved:
            order=saved.get('ranked');source='Recorded '+strategy+' ranking'
            saved_at=saved['saved_at_utc'];verified=True
    if not order:
        def xp(p):
            try:
                value=float(p.get('predicted_xp',0) or 0)
                return value if math.isfinite(value) else 0.
            except (TypeError,ValueError):return 0.
        order=[dict(id=str(p.get('id',pid)),name=p.get('web_name'),xp=xp(p),
                    team=p.get('team_name'),expected_minutes=p.get('expected_minutes'))
               for pid,p in sorted(players.items(),key=lambda pair:(-xp(pair[1]),str(pair[0])))[:10]]
    team_done={}
    for record in fixtures.values():
        result=record.get('actual') or {};done=result.get('finished') is True
        for side in ('home','away'):
            team=normalize_team_name(record.get(side+'_team') or result.get(side+'_team'))
            if team:team_done[team]=team_done.get(team,True) and done
    actual=actual_history.get(str(gw),{}) or {};rows=[]
    for rank,item in enumerate(order or [],1):
        pid=str(item['id']);p=players.get(pid,{})
        a=actual.get(pid);team=item.get('team') or p.get('team_name') or (a or {}).get('team_name')
        finished=team_done.get(normalize_team_name(team),False)
        points=(a.get('total_points') if a and finished else None)
        mins=a.get('minutes') if a and finished else None
        forecast=item.get('xp');graded=verified and points is not None and forecast is not None
        rows.append({'Rank':rank,'Player':item.get('name') or p.get('web_name'),'Team':team,
            'Pred xP':forecast,'Captain score':item.get('decision_score'),
            'Actual pts':points,'Captain pts (2x)':2*points if points is not None else None,
            'Error':round(float(points)-float(forecast),2) if graded else None,
            'Pred mins':item.get('expected_minutes',p.get('expected_minutes')),'Actual mins':mins,
            'Pred xG':p.get('predicted_xg'),'Actual xG':a.get('expected_goals') if a and finished else None,
            'Pred xA':p.get('predicted_xa'),'Actual xA':a.get('expected_assists') if a and finished else None,
            'Status':'DNP' if mins==0 else 'Final' if points is not None else 'Missing actual' if finished else 'Pending'})
    complete=verified and bool(rows) and all(r['Actual pts'] is not None for r in rows)
    frozen_team=select_player_snapshot((team_history or {}).get(str(gw),{}),fixtures) or {}
    team_captain=None
    if frozen_team.get('captain_id') is not None:
        pid=str(frozen_team['captain_id']);a=actual.get(pid) or {}
        finished=team_done.get(normalize_team_name(a.get('team_name')),False)
        team_captain=dict(name=frozen_team.get('captain_name'),xp=frozen_team.get('captain_xp'),
                          actual=a.get('total_points') if finished else None)
    return dict(rows=rows,source=source,verified=verified,saved_at=saved_at,
                cutoff=cutoff.isoformat() if cutoff else None,complete=complete,team_captain=team_captain,
                shortlist_best=max((r['Actual pts'] for r in rows),default=None) if complete else None)


def record_ranking(gw, strategy, rows, alternative=None, root=Path('.')):
    # [KEYWORD: PROSPECTIVE_CAPTAIN_COMPARISON] Keep actuals out of selection.
    # Refuse already-started/completed-result weeks; never overwrite a prior
    # strategy record. Timestamp remains visible for later kickoff verification.
    if any(g==int(gw) for g,*_ in completed_results(root)):
        raise ValueError('This Gameweek already has results; its ranking cannot be recorded prospectively.')
    path = Path(root)/'captaincy_prediction_history.json'
    data = json.loads(path.read_text(encoding='utf8')) if path.exists() else {}
    key = f'{int(gw)}:{strategy}'
    if key in data:
        raise ValueError('This Gameweek and strategy already have a recorded ranking; it has been preserved.')
    def compact(r):
        return {'id':str(r['player']['id']), 'name':r['name'], 'xp':r['xp'],
                'decision_score':r['decision_score']}
    data[key] = {'gw':int(gw),'strategy':strategy,
                 'saved_at_utc':datetime.now(timezone.utc).isoformat(),
                 'ranked':list(map(compact,rows[:10])),
                 'xp_order':list(map(compact,sorted(rows,key=lambda r:-r['xp'])[:10])),
                 'alternative':list(map(compact,alternative or [])),
                 'timing_status':'recorded; eligibility requires pre-kickoff timestamp verification'}
    temp = path.with_suffix(f'.tmp.{os.getpid()}')
    temp.write_text(json.dumps(data,indent=2),encoding='utf8')
    os.replace(temp,path)
    return data[key]
