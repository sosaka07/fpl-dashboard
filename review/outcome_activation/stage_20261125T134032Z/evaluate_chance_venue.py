"""Fixed chance-aware hypothesis, baseline and venue ablation. Offline only."""
import json
from pathlib import Path
from models.fixture_strength import load_matches,fit_strength,forecast,summarize,predict_rates
from models.fixture_chances import fit_chance_strength
from models.fixture_venue import fit_joint_venue,joint_venue_rates
from evaluate_joint_venue import grid_at_rates
from dynamic_fdr import normalize_team_name
from utils.matchup_context import completed_results
from utils.prediction_archive import select_fixture_snapshot
from utils.prediction_review import last_snapshot
from statistics import mean


def evaluate(root=Path('.')):
    root=Path(root)
    recipe=json.loads((root/'fixture_strength_model.json').read_text(encoding='utf8'))
    archive=json.loads((root/'fixture_prediction_history.json').read_text(encoding='utf8'))
    actual=json.loads((root/'fpl_actual_history_26_27.json').read_text(encoding='utf8'))
    matches=load_matches(root,before_gw=100)
    observations={(r['gw'],r['home'],r['away']):r for r in matches if r['season']==1}
    for g,h,a,hg,ag in completed_results(root):
        observations.setdefault((g,h,a),{'gw':g,'home':h,'away':a,'hg':hg,'ag':ag})
    rows=[]
    for gw in sorted({r['gw'] for r in observations.values() if r['gw']>=2}):
        train=[r for r in matches if r['season']==0 or r['gw']<gw]
        base=fit_strength(train,recipe['half_life'],recipe['ridge'],recipe['rho_mode'])
        chance,targets=fit_chance_strength(train,actual,base)
        venue=fit_joint_venue(targets,chance,108.)
        for r in (r for r in observations.values() if r['gw']==gw):
            record=next((v for v in archive.get(str(gw),{}).values()
                         if normalize_team_name(v['home_team'])==r['home'] and normalize_team_name(v['away_team'])==r['away']),{})
            snap,_=select_fixture_snapshot(record)
            verified=snap is not None
            if snap is None:
                snap=last_snapshot([record.get('prediction')]+record.get('prediction_reruns',[]))
            if snap is None:continue
            mr=[snap.get('market_lam_h') or 0,snap.get('market_lam_a') or 0]
            mp=[snap.get(k) or 0 for k in ('market_home_win_prob','market_draw_prob','market_away_win_prob')]
            market=min(mr)>0 and sum(mp)>0
            rw,ow=(recipe['rate_weight'],recipe['outcome_weight']) if market else (0,0)
            modifiers=snap.get('fixture_availability_rate_modifiers')
            args=(mr if market else None,mp if market else None,rw,ow)
            grids={'baseline':forecast(base,r['home'],r['away'],*args,rate_modifiers=modifiers),
                   'chance':forecast(chance,r['home'],r['away'],*args,rate_modifiers=modifiers),
                   'chance_venue':grid_at_rates(venue,r['home'],r['away'],joint_venue_rates(venue,r['home'],r['away']),*args,modifiers)}
            rows.append({'gw':gw,'home':r['home'],'away':r['away'],'verified':verified,
                         'trained_through_gw':base['current_training_through_gw'],
                         'chance_training_matches':chance['chance_training_matches'],
                         **{arm:summarize(grid,r['hg'],r['ag']) for arm,grid in grids.items()}})
    def stats(sample):
        return {arm:{m:mean(r[arm][m] for r in sample)
                     for m in ('brier','score_log_loss','goal_mae','cs_brier','correct','exact')}
                for arm in ('baseline','chance','chance_venue')} if sample else {}
    segments={name:stats([r for r in rows if r['verified'] and start<=r['gw']<=end])
              for name,start,end in (('development',2,7),('historical_check',8,10),('verified_all',2,99))}
    def passes(arm):
        return all(s and s[arm]['score_log_loss']<s['baseline']['score_log_loss']-.005
                   and s[arm]['brier']<s['baseline']['brier']
                   and s[arm]['cs_brier']<=s['baseline']['cs_brier']+.003
                   and s[arm]['correct']>=s['baseline']['correct']
                   for s in (segments['development'],segments['historical_check']))
    return {'hypothesis':'fixed_half_goals_half_xg_v1; venue ridge108 fixed from last-season selection',
            'production_active':False,'promotion_checks':{arm:passes(arm) for arm in ('chance','chance_venue')},
            'segments':segments,'exploratory_undated':stats([r for r in rows if not r['verified']]),
            'note':'Historical checks have already been examined in earlier research; no pristine holdout or significance claim.',
            'fixtures':rows}


if __name__=='__main__':
    report=evaluate()
    path=Path('review/venue_review/chance_validation.json');path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='fixtures'},indent=2))
