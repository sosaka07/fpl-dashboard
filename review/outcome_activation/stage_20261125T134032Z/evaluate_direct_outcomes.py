"""Winner-first learner: last-season selection and frozen current-season check."""
import json
from pathlib import Path
from statistics import mean
import math
from models.fixture_strength import load_matches,fit_strength,forecast,summarize
from models.fixture_outcomes import fit_outcomes,predict_outcomes,blend_outcome_grid,apply_tiebreaker
from utils.prediction_archive import select_fixture_snapshot
from dynamic_fdr import normalize_team_name


def aggregate(rows):
    return {arm:{m:mean(r[arm][m] for r in rows) for m in ('brier','log_loss','score_log_loss','cs_brier','correct','exact')}
            for arm in ('baseline','candidate')}


def evaluate(root=Path('.')):
    root=Path(root);cfg=json.loads((root/'fixture_strength_model.json').read_text(encoding='utf8'))
    history=json.loads((root/'fixture_prediction_history.json').read_text(encoding='utf8'))
    matches=load_matches(root,before_gw=100);previous=[r for r in matches if r['season']==0]
    recipes=[(decay,ridge) for decay in (180,365) for ridge in (4,12,36)]
    trials=[]
    for decay,ridge in recipes:
        loss=[]
        for gw in range(21,31):
            model=fit_outcomes([r for r in previous if r['gw']<gw],decay,ridge)
            for r in (r for r in previous if r['gw']==gw):
                p=predict_outcomes(model,r['home'],r['away'])
                outcome=0 if r['hg']>r['ag'] else 2 if r['hg']<r['ag'] else 1
                loss.append(-math.log(p[outcome]))
        trials.append({'half_life':decay,'ridge':ridge,'outcome_log_loss':mean(loss)})
    chosen=min(trials,key=lambda r:r['outcome_log_loss'])
    rows=[]
    for gw in sorted({r['gw'] for r in matches if r['season']==1 and r['gw']>=2}):
        train=[r for r in matches if r['season']==0 or r['gw']<gw]
        football=fit_strength(train,cfg['half_life'],cfg['ridge'],cfg['rho_mode'])
        outcome=fit_outcomes(train,chosen['half_life'],chosen['ridge'])
        for r in (r for r in matches if r['season']==1 and r['gw']==gw):
            record=next((v for v in history[str(gw)].values() if normalize_team_name(v['home_team'])==r['home']
                         and normalize_team_name(v['away_team'])==r['away']),{})
            pred,_=select_fixture_snapshot(record)
            if not pred:continue
            mr=[pred.get('market_lam_h') or 0,pred.get('market_lam_a') or 0]
            mp=[pred.get(k) or 0 for k in ('market_home_win_prob','market_draw_prob','market_away_win_prob')]
            market=min(mr)>0 and sum(mp)>0
            rw,ow=(cfg['rate_weight'],cfg['outcome_weight']) if market else (0,0)
            grid=forecast(football,r['home'],r['away'],mr if market else None,mp if market else None,rw,ow)
            modifiers=pred.get('fixture_availability_rate_modifiers')
            if modifiers is not None:
                grid=forecast(football,r['home'],r['away'],mr if market else None,mp if market else None,rw,ow,
                              rate_modifiers=modifiers)
            adjusted=blend_outcome_grid(grid,predict_outcomes(outcome,r['home'],r['away']),.25)
            gated=apply_tiebreaker(grid,{'weight':.25,'margin':.05,'model':outcome},r['home'],r['away'])
            rows.append({'gw':gw,'home':r['home'],'away':r['away'],
                         'baseline':summarize(grid,r['hg'],r['ag']),
                         'candidate':summarize(adjusted,r['hg'],r['ag']),
                         'gated_candidate':summarize(gated,r['hg'],r['ag'])})
    segments={name:aggregate([r for r in rows if lo<=r['gw']<=hi])
              for name,lo,hi in (('early',2,7),('later',8,11),('all',2,99))}
    checks={name:(s['candidate']['brier']<s['baseline']['brier']-.001
                  and s['candidate']['log_loss']<s['baseline']['log_loss']-.001
                  and s['candidate']['score_log_loss']<=s['baseline']['score_log_loss']
                  and s['candidate']['cs_brier']<=s['baseline']['cs_brier']+.003
                  and s['candidate']['correct']>=s['baseline']['correct']) for name,s in segments.items()}
    gated_segments={name:aggregate([{'baseline':r['baseline'],'candidate':r['gated_candidate']}
                                   for r in rows if lo<=r['gw']<=hi])
                    for name,lo,hi in (('early',2,7),('later',8,11),('all',2,99))}
    # This is a different, explicitly experimental decision: improve the pooled
    # examined sample, preserve later winner accuracy and bound probability harm
    # to 1e-4 on the later check. It is NOT a passing result for the broad blend
    # above, nor evidence of a statistically significant future advantage.
    gated_checks={name:(s['candidate']['correct']>=s['baseline']['correct']
                        and s['candidate']['brier']<=s['baseline']['brier']+.0001
                        and s['candidate']['log_loss']<=s['baseline']['log_loss']+.0001
                        and s['candidate']['score_log_loss']<=s['baseline']['score_log_loss']+.0001
                        and s['candidate']['cs_brier']<=s['baseline']['cs_brier']+.001)
                  for name,s in gated_segments.items()}
    pooled=gated_segments['all']
    gated_checks['pooled_improvement']=(pooled['candidate']['correct']>pooled['baseline']['correct']
                                       and pooled['candidate']['brier']<pooled['baseline']['brier']
                                       and pooled['candidate']['log_loss']<pooled['baseline']['log_loss'])
    return {'selected_on_last_season':chosen,'selection_trials':trials,'segments':segments,
            'promotion_checks':checks,'activation_eligible':all(checks.values()),
            'gated_segments':gated_segments,'gated_experimental_checks':gated_checks,
            'gated_experimental_eligible':all(gated_checks.values()),
            'gated_experimental_note':'Five-point margin policy was formulated after inspecting broad-blend errors; these checks are exploratory, not an untouched holdout. User-authorized reversible experiment only.',
            'blend_weight':.25,'sample_count':len(rows),
            'note':'Outcome recipe selected on prior season; current checks have been examined in earlier research, not pristine validation.',
            'fixtures':rows}


if __name__=='__main__':
    report=evaluate();path=Path('review/direct_outcomes/validation.json');path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('fixtures','selection_trials')},indent=2))
