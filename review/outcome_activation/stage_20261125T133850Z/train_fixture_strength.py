"""Offline model selection on last season, then chronological current-season evaluation."""
import json
from pathlib import Path
from statistics import mean
import math
import numpy as np
from models.fixture_strength import load_matches,fit_strength,forecast,summarize,score_grid
from dynamic_fdr import normalize_team_name

ROOT = Path(__file__).resolve().parent


def aggregate(rows):
    keys = ('brier','log_loss','score_log_loss','goal_mae','correct','exact','cs_brier','over25_brier')
    return {'n':len(rows),**{k:round(mean(r[k] for r in rows if k in r),6)
                            for k in keys if any(k in r for r in rows)}}


# ==============================================================================
# [KEYWORD: LAST_SEASON_MODEL_SELECTION]
# Fit earlier rounds, evaluate later rounds. Hyperparameters are selected without
# any current-season results. Current-season recipe selection uses GW2-7 only;
# GW8-10 is reported separately and never used to fit the model for those games.
# ==============================================================================
def train_and_validate():
    matches = load_matches(ROOT,before_gw=11)
    previous = [r for r in matches if r['season']==0]
    current = [r for r in matches if r['season']==1]
    trials = []
    for half_life in (180,365,730):
        for ridge in (8,24):
            for rho_mode in (False,True):
                scores = []
                for gw in range(29,39):
                    train = [r for r in previous if r['gw']<gw]
                    model = fit_strength(train,half_life,ridge,rho_mode)
                    for row in previous:
                        if row['gw']==gw:
                            scores.append(summarize(forecast(model,row['home'],row['away']),row['hg'],row['ag']))
                trials.append({'half_life':half_life,'ridge':ridge,'rho_mode':rho_mode,**aggregate(scores)})
    best = min(trials,key=lambda r:r['score_log_loss'])
    print('Last-season selected',best,flush=True)
    data = json.loads((ROOT/'fixture_model_calibration.json').read_text(encoding='utf-8'))
    rows = [r for v in data['per_gameweek'].values() for r in v['fixtures'] if r.get('outcome_probs')]
    recipes = [(0,0),(.5,0),(.75,0),(.5,.5),(.5,.75),(.75,.5),(.75,.75),(1,1)]
    results = {f'rate_{rw}_outcome_{ow}':[] for rw,ow in recipes}
    baseline = []; predictions=[]
    for gw in range(2,11):
        train = previous+[r for r in current if r['gw']<gw]
        model = fit_strength(train,best['half_life'],best['ridge'],best['rho_mode'])
        for row in (r for r in rows if r['gameweek']==gw):
            gh,ga = row['actual_home_goals'],row['actual_away_goals']
            actual = 0 if gh>ga else 2 if gh<ga else 1
            p = np.array([row['outcome_probs'][k] for k in ('H','D','A')])
            old_score = tuple(map(int,row['predicted_score'].split('-')))
            reconstructed = summarize(score_grid(row['predicted_home_xg'],row['predicted_away_xg']),gh,ga)
            base = {'gw':gw,'brier':float(sum((p[i]-(i==actual))**2 for i in range(3))),
                    'log_loss':-math.log(p[actual]),'correct':int(np.argmax(p)==actual),
                    'exact':int(old_score==(gh,ga)),
                    'goal_mae':(abs(row['predicted_home_xg']-gh)+abs(row['predicted_away_xg']-ga))/2,
                    'score_log_loss':reconstructed['score_log_loss'],
                    'cs_brier':((row['home_cs_prob']-(ga==0))**2+(row['away_cs_prob']-(gh==0))**2)/2}
            baseline.append(base)
            market_rates = (row['market_home_xg'],row['market_away_xg'])
            market_probs = [row[k] for k in ('market_home_win_prob','market_draw_prob','market_away_win_prob')]
            for rw,ow in recipes:
                name = f'rate_{rw}_outcome_{ow}'
                grid = forecast(model,row['home_team'],row['away_team'],market_rates,market_probs,rw,ow)
                score = summarize(grid,gh,ga)
                results[name].append({'gw':gw,**score})
                predictions.append({'gw':gw,'home':row['home_team'],'away':row['away_team'],
                    'recipe':name,'training_matches':len(train),'last_training_gw':gw-1,
                    **score})
    def segments(rs):
        return {'development':aggregate([r for r in rs if r['gw']<=7]),
                'holdout':aggregate([r for r in rs if r['gw']>=8]),'overall':aggregate(rs)}
    reports = {name:segments(rs) for name,rs in results.items()}
    comparison = segments(baseline)
    # [KEYWORD: SCORE_MODEL_SELECTION_WITH_OUTCOME_GUARDS]
    # Select conditional score quality on development only. A goal-model change
    # must first retain outcome accuracy and improve probability scoring there.
    eligible = [name for name,v in reports.items()
                if v['development']['correct'] >= comparison['development']['correct']
                and v['development']['brier'] <= comparison['development']['brier']
                and v['development']['log_loss'] <= comparison['development']['log_loss']]
    chosen = min(eligible or reports,key=lambda name: reports[name]['development']['score_log_loss'])
    candidate = reports[chosen]
    passed = all(candidate[seg]['brier'] < comparison[seg]['brier']
                 and candidate[seg]['log_loss'] < comparison[seg]['log_loss']
                 and candidate[seg]['correct'] >= comparison[seg]['correct']
                 and candidate[seg]['exact'] > comparison[seg]['exact']
                 and candidate[seg]['score_log_loss'] < comparison[seg]['score_log_loss']
                 and candidate[seg]['goal_mae'] < comparison[seg]['goal_mae']
                 and candidate[seg]['cs_brier'] <= comparison[seg]['cs_brier']+.003
                 for seg in ('development','holdout'))
    report = {'schema':'fixture_two_season_validation_v1','source_matches':{'previous':len(previous),'current':len(current)},
              'last_season_selection':{'evaluation_rounds':[29,38],'trials':trials,'selected':best},
              'baseline':comparison,'candidates':reports,'selected_recipe':chosen,'promotion_passed':passed,
              'score_log_loss_baseline':'Poisson reconstruction from archived lambdas; original full joint grids were not archived',
              'selection_rule':'Lowest development score NLL among candidates preserving accuracy and improving Brier/log loss',
              'policy':'Training excludes target GW; recipe selected on GW2-7; GW8-10 validation. Historical holdout has been examined previously; future performance remains unverified.'}
    # [KEYWORD: GAMEWEEK_CLUSTERED_UNCERTAINTY] Preserve whole-week dependence.
    # A narrow historical improvement is reported without a significance claim.
    delta_by_week = [mean(n['brier']-b['brier'] for n,b in zip(results[chosen],baseline) if n['gw']==gw)
                     for gw in range(2,11)]
    rng=np.random.default_rng(42)
    boot=np.mean(rng.choice(delta_by_week,size=(5000,len(delta_by_week)),replace=True),axis=1)
    report['brier_delta_clustered_95_interval']=list(map(float,np.quantile(boot,[.025,.975])))
    output=ROOT/'review/fixture_strength'
    output.mkdir(parents=True,exist_ok=True)
    (output/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (output/'paired_predictions.json').write_text(json.dumps(predictions,indent=2),encoding='utf-8')
    deployment = fit_strength(matches,best['half_life'],best['ridge'],best['rho_mode'])
    rw,ow = recipes[list(results).index(chosen)]
    deployment.update(rate_weight=rw,outcome_weight=ow,rho_mode=best['rho_mode'],active=passed,
                      validation_gameweeks=[8,9,10],
                      validation=report,training_target_gw=11)
    (output/'candidate_model.json').write_text(json.dumps(deployment,indent=2),encoding='utf-8')
    print(json.dumps({'chosen':chosen,'passed':passed,'baseline':comparison,'candidate':candidate},indent=2),flush=True)
    return deployment


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--promote',action='store_true',help='Install candidate only when chronological checks pass')
    args=parser.parse_args()
    model=train_and_validate()
    if args.promote:
        if not model['active']:
            raise SystemExit('Candidate failed validation; installed model preserved')
        (ROOT/'fixture_strength_model.json').write_text(json.dumps(model,indent=2),encoding='utf-8')
