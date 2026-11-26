"""Offline expanding-window fixture experiments and player component diagnostics.

Run after update_fixture_calibration.py --local-only. Writes a separate report;
never promotes experiments or modifies production forecasts/weights/history.
"""
import json
import math
from pathlib import Path
from statistics import mean
from collections import defaultdict
from utils.prediction_archive import select_player_snapshot
import update_fixture_calibration as calibration

ROOT = Path(__file__).resolve().parent


# ==============================================================================
# [KEYWORD: WALK_FORWARD_FIXTURE_EXPERIMENTS]
# Fixed candidate list chosen before replay. All fitting uses earlier GWs only.
# Archived lambdas are used as issued; this is not a full historical engine refit.
# A future untouched GW is required before any experimental model is promoted.
# ==============================================================================
def joint_grid(home, away, rho=0.0):
    matrix = {(h,a):p for h,a,p in calibration.score_matrix_probabilities(home, away, 0.0, 0.0)}
    for (h, a), prob in list(matrix.items()):
        tau = (1-home*away*rho if h == a == 0 else
               1+home*rho if h == 0 and a == 1 else
               1+away*rho if h == 1 and a == 0 else
               1-rho if h == a == 1 else 1.0)
        matrix[h,a] = max(1e-15, prob*tau)
    total = sum(matrix.values())
    return {pair:p/total for pair,p in matrix.items()}


def fixture_replay(rows):
    weeks = sorted({r['gameweek'] for r in rows})
    scores = defaultdict(list)
    fitted_rhos = {}
    grid = (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10)
    for gw in weeks:
        train = [r for r in rows if r['gameweek'] < gw and r.get('predicted_home_xg') is not None]
        test = [r for r in rows if r['gameweek'] == gw and r.get('predicted_home_xg') is not None]
        if len(train) < 30:
            continue
        def likelihood(rho):
            return mean([-math.log(max(1e-15, joint_grid(r['predicted_home_xg'], r['predicted_away_xg'], rho)
                        .get((r['actual_home_goals'], r['actual_away_goals']), 1e-15))) for r in train])
        best = min(grid, key=likelihood)
        rho = best * len(train)/(len(train)+100)  # bounded shrinkage, fixed in advance
        fitted_rhos[str(gw)] = rho
        for r in test:
            target = r['actual_outcome']
            market = calibration._source_probability_dict(r, 'market')
            football = calibration._source_probability_dict(r, 'football_model')
            # Paired source comparison: every candidate sees the same fixtures.
            if market and football:
                candidates = {'saved_final':r['outcome_probs'], 'market':market, 'football':football}
                candidates.update({f'market_weight_{w:.2f}':calibration._blend_probability_dict(football,market,w)
                                   for w in (0.25,0.50,0.75)})
                for name, probs in candidates.items():
                    scores[name].append({'gw':gw, 'brier':calibration._multiclass_brier(probs,target),
                        'log_loss':-math.log(max(probs[target],1e-15)),
                        'correct':int(max(probs,key=probs.get)==target)})
            actual_score = (r['actual_home_goals'],r['actual_away_goals'])
            for name, correction in [('poisson_joint',0.0),('shrunk_low_score_correction',rho)]:
                matrix = joint_grid(r['predicted_home_xg'],r['predicted_away_xg'],correction)
                scores[name].append({'gw':gw, 'score_log_loss':-math.log(max(matrix.get(actual_score,1e-15),1e-15)),
                                     'exact':int(max(matrix,key=matrix.get)==actual_score)})
    def summarize(records):
        return {'n':len(records), **{key:round(mean(r[key] for r in records),6)
                  for key in records[0] if key != 'gw'}} if records else {'n':0}
    return {'minimum_training_fixtures':30, 'fitted_rho_by_target_gw':fitted_rhos,
            'candidates':{k:{'overall':summarize(v),
                             'weekly':{str(g):summarize([r for r in v if r['gw']==g])
                                       for g in sorted({r['gw'] for r in v})}}
                          for k,v in scores.items()},
            'promoted':False, 'reason':'Shadow experiments; reserve future untouched GWs before promotion'}


# ==============================================================================
# [KEYWORD: PLAYER_MINUTES_DEFCON_DIAGNOSTICS]
# Cohorts are defined by predictions, never actual participation. A simple
# previous-three-GW minutes baseline uses only earlier actuals, including zeros.
# No new minutes/DefCon formula is enabled by this diagnostic.
# ==============================================================================
def player_diagnostics():
    load = lambda name: json.loads((ROOT/name).read_text(encoding='utf-8'))
    history, actuals, fixtures = (load(n) for n in ('player_prediction_history.json',
                                'fpl_actual_history_26_27.json','fixture_prediction_history.json'))
    weekly = {}
    for key in sorted(actuals, key=int):
        gw = int(key)
        snapshot = select_player_snapshot(history.get(key,{}), fixtures.get(key,{}))
        if not snapshot:
            continue
        cohorts = defaultdict(list)
        for pid,pred in snapshot.get('players',{}).items():
            actual = actuals[key].get(str(pred.get('id',pid)))
            if not actual:
                continue
            expected_minutes = float(pred.get('expected_minutes') or 0)
            dc_points = sum(float(s.get('points',0)) for e in actual.get('explain',[])
                            for s in e.get('stats',[]) if s.get('identifier')=='defensive_contribution')
            past = [actuals.get(str(g),{}).get(str(pred.get('id',pid)),{}).get('minutes')
                    for g in range(max(1,gw-3),gw)]
            past = [float(x) for x in past if x is not None]
            row = {'minutes_error':abs(expected_minutes-actual['minutes']),
                   'minutes_bias':expected_minutes-actual['minutes'],
                   'xp_bias':float(pred.get('predicted_xp') or 0)-actual['total_points'],
                   'predicted_dc_points':float(pred.get('predicted_dc_xp') or 0), 'actual_dc_points':dc_points}
            if past:
                row['rolling_minutes_error'] = abs(mean(past)-actual['minutes'])
            cohorts['all'].append(row)
            if expected_minutes >= 60:
                cohorts['predicted_60_plus'].append(row)
            if expected_minutes >= 75:
                cohorts['predicted_75_plus'].append(row)
        weekly[key] = {name:{'n':len(rs), **{metric:round(mean(r[metric] for r in rs if metric in r),5)
                                     for metric in {k for r in rs for k in r}}}
                       for name,rs in cohorts.items()}
    return {'weekly':weekly, 'production_minutes_or_defcon_changes':False,
            'policy':'Investigate components first; do not increase all xP from selected-team results'}


# ==============================================================================
# [KEYWORD: FEASIBLE_HISTORICAL_TEAM_BASELINE]
# Naive selection uses only the previous three GWs' points, today's archived
# pre-match prices/positions, and the same GBP100m/club/formation/captain rules.
# Realized points are read only after solving; no hindsight team is optimized.
# ==============================================================================
def historical_team_baseline():
    import numpy as np
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import coo_matrix
    load = lambda name: json.loads((ROOT/name).read_text(encoding='utf-8'))
    players, actuals, fixtures, teams = (load(n) for n in ('player_prediction_history.json',
        'fpl_actual_history_26_27.json','fixture_prediction_history.json','fpl_prediction_history.json'))
    results = {}
    for gw in range(5,11):
        key = str(gw)
        snapshot = select_player_snapshot(players.get(key,{}),fixtures.get(key,{}))
        model_team = select_player_snapshot(teams.get(key,{}),fixtures.get(key,{}))
        if not snapshot or not model_team:
            continue
        pool = [p for p in snapshot['players'].values() if p.get('id') is not None
                and p.get('element_type') in (1,2,3,4) and p.get('now_cost')]
        n = len(pool)
        rates = [mean(actuals.get(str(g),{}).get(str(p['id']),{}).get('total_points',0)
                      for g in range(gw-3,gw)) for p in pool]
        rr,cc,vv,lo,hi = [],[],[],[],[]
        def constraint(values,lower,upper):
            row = len(lo)
            for col,value in values:
                rr.append(row);cc.append(col);vv.append(value)
            lo.append(lower);hi.append(upper)
        # Three binary blocks: squad, XI, captain.
        constraint([(i,1) for i in range(n)],15,15)
        constraint([(n+i,1) for i in range(n)],11,11)
        constraint([(2*n+i,1) for i in range(n)],1,1)
        constraint([(i,float(p['now_cost'])) for i,p in enumerate(pool)],0,1000)
        for position,total,minimum,maximum in [(1,2,1,1),(2,5,3,5),(3,5,2,5),(4,3,1,3)]:
            indices = [i for i,p in enumerate(pool) if p['element_type']==position]
            constraint([(i,1) for i in indices],total,total)
            constraint([(n+i,1) for i in indices],minimum,maximum)
        for club in {p['team_name'] for p in pool}:
            constraint([(i,1) for i,p in enumerate(pool) if p['team_name']==club],0,3)
        for i in range(n):
            constraint([(n+i,1),(i,-1)],-np.inf,0)
            constraint([(2*n+i,1),(n+i,-1)],-np.inf,0)
        objective = -np.array([.001*r for r in rates]+rates+rates)
        matrix = coo_matrix((vv,(rr,cc)),shape=(len(lo),3*n)).tocsc()
        solution = milp(objective,integrality=np.ones(3*n),bounds=Bounds(0,1),
            constraints=LinearConstraint(matrix,lo,hi),options={'time_limit':20,'mip_rel_gap':.001})
        if solution.x is None:
            results[key] = {'error':'No feasible baseline solution'}
            continue
        xi = [pool[i] for i in range(n) if solution.x[n+i]>.5]
        captain = next(pool[i] for i in range(n) if solution.x[2*n+i]>.5)
        def points(p):
            return actuals[key].get(str(p['id']),{}).get('total_points',0)
        model_xi = model_team['starting_xi']
        results[key] = {'baseline_actual':sum(points(p) for p in xi)+points(captain),
            'model_actual':sum(points(p) for p in model_xi)+actuals[key].get(str(model_team['captain_id']),{}).get('total_points',0),
            'baseline_xi':[p['web_name'] for p in xi], 'baseline_captain':captain['web_name'],
            'model_snapshot_saved_at_utc':model_team['saved_at_utc'],
            'model_snapshot_role':model_team.get('snapshot_role','legacy_pre_kickoff'),
            'solver_mip_gap':float(solution.mip_gap)}
    return {'weekly':results,'policy':'Fixed XI plus captain, no autosubs; retrospective diagnostic, not promotion evidence'}


def main():
    data = json.loads((ROOT/'fixture_model_calibration.json').read_text(encoding='utf-8'))
    rows = [r for v in data['per_gameweek'].values() for r in v['fixtures']]
    report = {'schema':'offline_model_replay_v1', 'fixture':fixture_replay(rows),
              'players':player_diagnostics(), 'historical_team_baseline':historical_team_baseline(),
              'network_requests':0}
    out = ROOT/'review/model_improvement'
    out.mkdir(parents=True, exist_ok=True)
    (out/'walk_forward_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report['fixture'],indent=2))


if __name__ == '__main__':
    main()
