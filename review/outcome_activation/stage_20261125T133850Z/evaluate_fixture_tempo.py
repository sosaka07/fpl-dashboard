"""Predeclared pace-distribution test; choose on last season, check current."""
import json
from pathlib import Path
from statistics import mean
from models.fixture_strength import load_matches,fit_strength,forecast,summarize
from utils.prediction_archive import select_fixture_snapshot
from dynamic_fdr import normalize_team_name


def aggregate(rows):
    return {arm:{m:mean(r[arm][m] for r in rows) for m in ('brier','log_loss','score_log_loss','goal_mae','cs_brier','correct','exact')}
            for arm in ('baseline','candidate')}


def evaluate(root=Path('.')):
    root=Path(root);cfg=json.loads((root/'fixture_strength_model.json').read_text(encoding='utf8'))
    history=json.loads((root/'fixture_prediction_history.json').read_text(encoding='utf8'))
    matches=load_matches(root,before_gw=100);previous=[r for r in matches if r['season']==0]
    alphas=(0.,.05,.12,.25)
    tuning={alpha:[] for alpha in alphas}
    # [KEYWORD: TEMPO_LAST_SEASON_SELECTION] Do not select from this season or
    # iterate until a desired historical accuracy appears. Include the null.
    for gw in range(21,31):
        model=fit_strength([r for r in previous if r['gw']<gw],cfg['half_life'],cfg['ridge'],cfg['rho_mode'])
        for r in (r for r in previous if r['gw']==gw):
            for alpha in alphas:
                stats=summarize(forecast({**model,'tempo_alpha':alpha},r['home'],r['away']),r['hg'],r['ag'])
                tuning[alpha].append(stats)
    scores={alpha:mean(r['score_log_loss'] for r in rows) for alpha,rows in tuning.items()}
    alpha=min(scores,key=scores.get)
    lastcheck=[]
    for gw in range(31,39):
        model=fit_strength([r for r in previous if r['gw']<gw],cfg['half_life'],cfg['ridge'],cfg['rho_mode'])
        for r in (r for r in previous if r['gw']==gw):
            lastcheck.append({arm:summarize(forecast({**model,'tempo_alpha':a},r['home'],r['away']),r['hg'],r['ag'])
                              for arm,a in (('baseline',0.),('candidate',alpha))})
    current=[]
    for gw in sorted({r['gw'] for r in matches if r['season']==1 and r['gw']>=2}):
        model=fit_strength([r for r in matches if r['season']==0 or r['gw']<gw],cfg['half_life'],cfg['ridge'],cfg['rho_mode'])
        for r in (r for r in matches if r['season']==1 and r['gw']==gw):
            record=next((v for v in history[str(gw)].values() if normalize_team_name(v['home_team'])==r['home']
                         and normalize_team_name(v['away_team'])==r['away']),{})
            pred,_=select_fixture_snapshot(record)
            if not pred:continue
            mr=[pred.get('market_lam_h') or 0,pred.get('market_lam_a') or 0]
            mp=[pred.get(k) or 0 for k in ('market_home_win_prob','market_draw_prob','market_away_win_prob')]
            market=min(mr)>0 and sum(mp)>0
            rw,ow=(cfg['rate_weight'],cfg['outcome_weight']) if market else (0,0)
            current.append({'gw':gw,**{arm:summarize(forecast({**model,'tempo_alpha':a},r['home'],r['away'],
                                                            mr if market else None,mp if market else None,rw,ow),r['hg'],r['ag'])
                                      for arm,a in (('baseline',0.),('candidate',alpha))}})
    segments={'last_season_later':aggregate(lastcheck),
              'current_early':aggregate([r for r in current if r['gw']<=7]),
              'current_later':aggregate([r for r in current if r['gw']>=8]),
              'current_all':aggregate(current)}
    checks={name:(s['candidate']['score_log_loss']<s['baseline']['score_log_loss']-.005
                  and s['candidate']['brier']<=s['baseline']['brier']+.001
                  and s['candidate']['cs_brier']<=s['baseline']['cs_brier']+.003
                  and s['candidate']['correct']>=s['baseline']['correct']) for name,s in segments.items()}
    return {'selected_alpha':alpha,'selection_score_nll':scores,'promotion_checks':checks,
            'activation_eligible':bool(alpha>0 and all(checks.values())),
            'segments':segments,'current_count':len(current),'last_season_check_count':len(lastcheck),
            'note':'Finite candidate family selected on last-season GW21-30; previously examined current-season checks are not pristine validation.',
            'fixtures':current}


if __name__=='__main__':
    report=evaluate();path=Path('review/fixture_tempo/validation.json');path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='fixtures'},indent=2))
