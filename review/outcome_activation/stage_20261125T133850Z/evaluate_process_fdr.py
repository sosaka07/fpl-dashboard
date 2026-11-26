"""One frozen process-FDR hypothesis, causal prefix replay, no HTTP/live writes."""
import json
from pathlib import Path
from statistics import mean
from models.fixture_strength import load_matches,fit_strength,predict_rates,forecast,summarize
from models.fixture_process import process_observations,process_rate_factors,VERSION
from evaluate_joint_venue import grid_at_rates
from utils.prediction_archive import select_fixture_snapshot
from dynamic_fdr import normalize_team_name


def evaluate(root=Path('.')):
    root=Path(root)
    recipe=json.loads((root/'fixture_strength_model.json').read_text(encoding='utf8'))
    history=json.loads((root/'fixture_prediction_history.json').read_text(encoding='utf8'))
    actual=json.loads((root/'fpl_actual_history_26_27.json').read_text(encoding='utf8'))
    matches=load_matches(root,before_gw=100)
    observations=process_observations(matches,actual,recipe)
    rows=[]
    for gw in sorted({r['gw'] for r in matches if r['season']==1 and r['gw']>=2}):
        model=fit_strength([r for r in matches if r['season']==0 or r['gw']<gw],recipe['half_life'],recipe['ridge'],recipe['rho_mode'])
        for r in (r for r in matches if r['season']==1 and r['gw']==gw):
            record=next((v for v in history[str(gw)].values() if normalize_team_name(v['home_team'])==r['home']
                         and normalize_team_name(v['away_team'])==r['away']),{})
            snap,_=select_fixture_snapshot(record)
            if not snap:continue
            mr=[snap.get('market_lam_h') or 0,snap.get('market_lam_a') or 0]
            mp=[snap.get(k) or 0 for k in ('market_home_win_prob','market_draw_prob','market_away_win_prob')]
            market=min(mr)>0 and sum(mp)>0
            rw,ow=(recipe['rate_weight'],recipe['outcome_weight']) if market else (0,0)
            rates=predict_rates(model,r['home'],r['away'])
            factors,_=process_rate_factors(observations,r['home'],r['away'],gw)
            args=(mr if market else None,mp if market else None,rw,ow)
            b=forecast(model,r['home'],r['away'],*args)
            c=grid_at_rates(model,r['home'],r['away'],[v*f for v,f in zip(rates,factors)],*args)
            rows.append({'gw':gw,'home':r['home'],'away':r['away'],'factors':factors,
                         'baseline':summarize(b,r['hg'],r['ag']),'candidate':summarize(c,r['hg'],r['ag'])})
    def stats(sample):
        return {arm:{m:mean(r[arm][m] for r in sample) for m in ('brier','score_log_loss','goal_mae','cs_brier','correct','exact')}
                for arm in ('baseline','candidate')} if sample else {}
    segments={name:stats([r for r in rows if lo<=r['gw']<=hi])
              for name,lo,hi in (('development',2,7),('later_check',8,11),('all',2,99))}
    checks={name:(s['candidate']['brier']<s['baseline']['brier'] and
                  s['candidate']['score_log_loss']<s['baseline']['score_log_loss']-.005 and
                  s['candidate']['cs_brier']<=s['baseline']['cs_brier']+.003 and
                  s['candidate']['correct']>=s['baseline']['correct']) for name,s in segments.items()}
    return {'version':VERSION,'production_active':False,'promotion_checks':checks,
            'segments':segments,'sample_count':len(rows),'observed_process_matches':len(observations),
            'note':'Fixed recipe, no target-GW observations. Previously examined historical data; prospective accuracy not established.',
            'fixtures':rows}


if __name__=='__main__':
    report=evaluate()
    path=Path('review/gw12_diagnosis/process_validation.json');path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='fixtures'},indent=2))
