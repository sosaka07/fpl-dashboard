"""Fit a single bounded head on early weeks; freeze it for later-week checks."""
import json
from pathlib import Path
from statistics import mean
import numpy as np
from models.fixture_strength import load_matches,fit_strength,forecast,summarize,hda
from models.fixture_head_calibration import fit_head_calibration,calibrate_grid
from utils.prediction_archive import select_fixture_snapshot
from dynamic_fdr import normalize_team_name


def evaluate(root=Path('.')):
    root=Path(root);cfg=json.loads((root/'fixture_strength_model.json').read_text(encoding='utf8'))
    history=json.loads((root/'fixture_prediction_history.json').read_text(encoding='utf8'))
    matches=load_matches(root,before_gw=100);rows=[]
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
            grid=forecast(model,r['home'],r['away'],mr if market else None,mp if market else None,rw,ow)
            rows.append({**r,'grid':grid,'outcome':0 if r['hg']>r['ag'] else 2 if r['hg']<r['ag'] else 1})
    dev=[r for r in rows if r['gw']<=7];later=[r for r in rows if r['gw']>=8]
    fitted=fit_head_calibration([hda(r['grid']) for r in dev],[r['outcome'] for r in dev])
    def score(sample,calibration):
        result=[]
        for r in sample:
            result.append({'gw':r['gw'],
                           'baseline':summarize(r['grid'],r['hg'],r['ag']),
                           'candidate':summarize(calibrate_grid(r['grid'],calibration),r['hg'],r['ag'])})
        return {arm:{m:mean(r[arm][m] for r in result) for m in ('brier','log_loss','score_log_loss','goal_mae','cs_brier','correct','exact')}
                for arm in ('baseline','candidate')},result
    segments={};scored=[]
    for name,sample in (('development',dev),('later_check',later),('all',rows)):
        segments[name],s=score(sample,fitted)
        if name=='all':scored=s
    # Out-of-sample later check must improve BOTH probability scores, preserve
    # winner accuracy and not materially damage CS/score-distribution quality.
    checks={name:(s['candidate']['brier']<s['baseline']['brier']-.001
                  and s['candidate']['log_loss']<s['baseline']['log_loss']-.001
                  and s['candidate']['score_log_loss']<=s['baseline']['score_log_loss']
                  and s['candidate']['cs_brier']<=s['baseline']['cs_brier']+.003
                  and s['candidate']['correct']>=s['baseline']['correct']) for name,s in segments.items()}
    final=fit_head_calibration([hda(r['grid']) for r in rows],[r['outcome'] for r in rows])
    return {'fitted_on_GW2_7':fitted,'refit_all_prior_weeks':final,'segments':segments,
            'promotion_checks':checks,'activation_eligible':all(checks.values()),
            'sample_count':len(rows),'validation_through_gw':max(r['gw'] for r in rows),
            'note':'One fixed calibration recipe; early fit frozen for later weeks. The base recipe and historical checks were previously examined; this is not pristine validation.',
            'fixtures':scored}


if __name__=='__main__':
    report=evaluate();path=Path('review/fixture_head/validation.json');path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='fixtures'},indent=2))
