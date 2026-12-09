"""Append-only prospective captain orders; never feeds production scores."""
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from utils.matchup_context import completed_results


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
