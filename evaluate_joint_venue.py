"""Joint venue research: last-season selection, then locked chronological checks.

No HTTP. Writes only review artifacts; never retunes a live prediction file.
"""
import json
import math
from pathlib import Path
import numpy as np
from dynamic_fdr import normalize_team_name
from models.fixture_strength import load_matches,fit_strength,forecast,summarize,predict_rates
from models.fixture_venue import fit_joint_venue,joint_venue_rates
from utils.matchup_context import completed_results
from utils.prediction_review import last_snapshot


METRICS=('brier','log_loss','score_log_loss','goal_mae','cs_brier','correct','exact')


def aggregate(rows):
    return {arm:{metric:float(np.mean([r[arm][metric] for r in rows])) for metric in METRICS}
            for arm in ('baseline','candidate')} if rows else {}


def grid_at_rates(model, home, away, rates, market_rates=None, market_probs=None,
                  rate_weight=0, outcome_weight=0, modifiers=None):
    # Reuse the production distribution/blend exactly, without a second grid
    # implementation. Synthetic intercepts encode the explicit candidate rates.
    proxy={**model,'baseline':math.log(rates[1]),'home_advantage':math.log(rates[0]/rates[1]),
           'attack':{},'defence':{}}
    return forecast(proxy,home,away,market_rates,market_probs,rate_weight,outcome_weight,
                    rate_modifiers=modifiers)


def evaluate(root=Path('.')):
    root=Path(root)
    recipe=json.loads((root/'fixture_strength_model.json').read_text(encoding='utf8'))
    matches=load_matches(root,before_gw=100)
    previous=[r for r in matches if r['season']==0]
    # [KEYWORD: LAST_SEASON_ONLY_VENUE_SELECTION] These three shrinkages are
    # chosen before seeing this season's scores. GW21-30 selects one; GW31-38
    # and this season are checks only. Do not pick a new winner from those checks.
    penalties=(12.,36.,108.)
    tuning={str(r):[] for r in penalties}
    for gw in range(21,31):
        train=[r for r in previous if r['gw']<gw]
        model=fit_strength(train,recipe['half_life'],recipe['ridge'],recipe['rho_mode'])
        for penalty in penalties:
            candidate=fit_joint_venue(train,model,penalty)
            for r in (r for r in previous if r['gw']==gw):
                b=forecast(model,r['home'],r['away'])
                c=grid_at_rates(candidate,r['home'],r['away'],joint_venue_rates(candidate,r['home'],r['away']))
                tuning[str(penalty)].append({'baseline':summarize(b,r['hg'],r['ag']),
                                            'candidate':summarize(c,r['hg'],r['ag'])})
    tuning_summary={k:aggregate(v) for k,v in tuning.items()}
    chosen=min(penalties,key=lambda k:tuning_summary[str(k)]['candidate']['score_log_loss'])
    selected=[]
    for gw in range(31,39):
        train=[r for r in previous if r['gw']<gw]
        model=fit_strength(train,recipe['half_life'],recipe['ridge'],recipe['rho_mode'])
        candidate=fit_joint_venue(train,model,chosen)
        for r in (r for r in previous if r['gw']==gw):
            selected.append({'season':0,'gw':gw,
                             'baseline':summarize(forecast(model,r['home'],r['away']),r['hg'],r['ag']),
                             'candidate':summarize(grid_at_rates(candidate,r['home'],r['away'],joint_venue_rates(candidate,r['home'],r['away'])),r['hg'],r['ag'])})
    archive=json.loads((root/'fixture_prediction_history.json').read_text(encoding='utf8'))
    observations={(r['gw'],r['home'],r['away']):r for r in matches if r['season']==1}
    # Partly finished weeks can be scored from local official results, but never
    # enter fitting without a dated archived result. No invented kickoff dates.
    for gw,h,a,hg,ag in completed_results(root):
        observations.setdefault((gw,h,a),{'season':1,'gw':gw,'home':h,'away':a,'hg':hg,'ag':ag})
    for gw in sorted({r['gw'] for r in observations.values() if r['gw']>=2}):
        train=[r for r in matches if r['season']==0 or r['gw']<gw]
        model=fit_strength(train,recipe['half_life'],recipe['ridge'],recipe['rho_mode'])
        candidate=fit_joint_venue(train,model,chosen)
        for r in (r for r in observations.values() if r['gw']==gw):
            record=next((v for v in archive.get(str(gw),{}).values()
                         if normalize_team_name(v['home_team'])==r['home'] and normalize_team_name(v['away_team'])==r['away']),{})
            snap=last_snapshot([record.get('prediction')]+record.get('prediction_reruns',[]),r.get('date'))
            if snap is None:
                continue
            mr=[snap.get('market_lam_h') or 0,snap.get('market_lam_a') or 0]
            mp=[snap.get(k) or 0 for k in ('market_home_win_prob','market_draw_prob','market_away_win_prob')]
            market=min(mr)>0 and sum(mp)>0
            rw,ow=(recipe['rate_weight'],recipe['outcome_weight']) if market else (0,0)
            modifiers=snap.get('fixture_availability_rate_modifiers')
            b=forecast(model,r['home'],r['away'],mr if market else None,mp if market else None,rw,ow,rate_modifiers=modifiers)
            c=grid_at_rates(candidate,r['home'],r['away'],joint_venue_rates(candidate,r['home'],r['away']),
                            mr if market else None,mp if market else None,rw,ow,modifiers)
            selected.append({'season':1,'gw':gw,'home':r['home'],'away':r['away'],
                             'training_through_gw':model['current_training_through_gw'],
                             'snapshot_time':snap['saved_at_utc'],
                             'kickoff_verified':bool(r.get('date')),
                             'baseline':summarize(b,r['hg'],r['ag']),
                             'candidate':summarize(c,r['hg'],r['ag'])})
    current=[r for r in selected if r['season']==1]
    season_holdout=[r for r in selected if r['season']==0]
    verified=[r for r in current if r['kickoff_verified']]
    folds=[]
    for gw in sorted({r['gw'] for r in verified}):
        fold=aggregate([r for r in verified if r['gw']==gw]);folds.append({'gw':gw,'metrics':fold})
    def passes(rows):
        metrics=aggregate(rows)
        if not metrics:return False
        b,c=metrics['baseline'],metrics['candidate']
        return c['score_log_loss']<b['score_log_loss']-.005 and c['brier']<=b['brier'] and c['cs_brier']<=b['cs_brier']
    eligible=(passes(season_holdout) and passes(verified) and len(verified)>=60
              and sum(f['metrics']['candidate']['score_log_loss']<f['metrics']['baseline']['score_log_loss'] for f in folds)>=.6*len(folds))
    # Live preview uses only real dated matches, never the partially archived
    # observations above. It is a review artifact, not a production forecast.
    model=fit_strength(matches,recipe['half_life'],recipe['ridge'],recipe['rho_mode'])
    candidate=fit_joint_venue(matches,model,chosen)
    preview=[]
    live=json.loads((root/'fpl_fixture_predictions.json').read_text(encoding='utf8'))
    for row in live:
        h,a=row['home_team'],row['away_team']
        preview.append({'home':h,'away':a,'baseline_football_rates':predict_rates(model,h,a),
                        'candidate_football_rates':joint_venue_rates(candidate,h,a)})
    return {'candidate':'joint_centered_venue_v2','production_active':False,
            'selected_venue_ridge':chosen,'activation_eligible':bool(eligible),
            'selection_last_season_gws':list(range(21,31)), 'tuning':tuning_summary,
            'last_season_check':aggregate(season_holdout),'last_season_check_count':len(season_holdout),
            'current_verified_check':aggregate(verified),'current_verified_count':len(verified),
            'current_all_observed':aggregate(current),'current_observed_count':len(current),
            'unverified_kickoff_note':'Locally completed but undated fixtures are exploratory only, excluded from the promotion gate.',
            'validation_note':'The baseline recipe was previously selected on current-season data. These are comparative diagnostics, not a newly untouched baseline holdout.',
            'folds':folds,'fixtures':selected,'preview':preview}


if __name__=='__main__':
    report=evaluate()
    path=Path('review/venue_review/joint_validation.json');path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('fixtures','folds','preview','tuning')},indent=2))
