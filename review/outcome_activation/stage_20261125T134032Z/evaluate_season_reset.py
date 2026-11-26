"""Fixed season-reset hypothesis: current results get twice the prior authority."""
import json
from pathlib import Path
from statistics import mean
from models.fixture_strength import load_matches,fit_strength,forecast,summarize
from dynamic_fdr import normalize_team_name
from utils.prediction_archive import select_fixture_snapshot


def evaluate(root=Path('.')):
    root=Path(root)
    recipe=json.loads((root/'fixture_strength_model.json').read_text(encoding='utf8'))
    history=json.loads((root/'fixture_prediction_history.json').read_text(encoding='utf8'))
    matches=load_matches(root,before_gw=100);rows=[]
    for gw in sorted({r['gw'] for r in matches if r['season']==1 and r['gw']>=2}):
        train=[r for r in matches if r['season']==0 or r['gw']<gw]
        models={arm:fit_strength(train,recipe['half_life'],recipe['ridge'],recipe['rho_mode'],current_season_weight=weight)
                for arm,weight in (('baseline',1.),('candidate',2.))}
        for r in (r for r in matches if r['season']==1 and r['gw']==gw):
            record=next((v for v in history[str(gw)].values() if normalize_team_name(v['home_team'])==r['home']
                         and normalize_team_name(v['away_team'])==r['away']),{})
            snap,_=select_fixture_snapshot(record)
            if not snap:continue
            mr=[snap.get('market_lam_h') or 0,snap.get('market_lam_a') or 0]
            mp=[snap.get(k) or 0 for k in ('market_home_win_prob','market_draw_prob','market_away_win_prob')]
            market=min(mr)>0 and sum(mp)>0
            rw,ow=(recipe['rate_weight'],recipe['outcome_weight']) if market else (0,0)
            rows.append({'gw':gw,'home':r['home'],'away':r['away'],
                         **{arm:summarize(forecast(model,r['home'],r['away'],mr if market else None,
                                                  mp if market else None,rw,ow),r['hg'],r['ag'])
                            for arm,model in models.items()}})
    def stats(sample):
        return {arm:{m:mean(r[arm][m] for r in sample) for m in ('brier','log_loss','score_log_loss','goal_mae','cs_brier','correct','exact')}
                for arm in ('baseline','candidate')}
    segments={name:stats([r for r in rows if lo<=r['gw']<=hi])
              for name,lo,hi in (('development',2,7),('later_check',8,11),('all',2,99))}
    checks={name:(s['candidate']['brier']<s['baseline']['brier'] and
                  s['candidate']['score_log_loss']<s['baseline']['score_log_loss']-.005 and
                  s['candidate']['cs_brier']<=s['baseline']['cs_brier']+.003 and
                  s['candidate']['correct']>=s['baseline']['correct']) for name,s in segments.items()}
    return {'version':'fixed_current_season_weight2_v1','production_active':False,
            'promotion_checks':checks,'segments':segments,'sample_count':len(rows),
            'note':'Fixed 2x current-season weight; other settings unchanged. Historical checks have been examined previously; prospective improvement not established.',
            'fixtures':rows}


if __name__=='__main__':
    report=evaluate()
    path=Path('review/gw12_diagnosis/season_reset_validation.json');path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='fixtures'},indent=2))
