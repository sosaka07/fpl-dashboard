"""Causal, offline source/error diagnosis; no prediction or history writes."""
import json
from pathlib import Path
from statistics import mean
from collections import defaultdict
import numpy as np
from models.fixture_strength import load_matches,fit_strength,forecast,summarize
from utils.prediction_archive import select_fixture_snapshot,utc_time
from dynamic_fdr import normalize_team_name


def scoreline_error_breakdown(rows):
    # [KEYWORD: SCORELINE_ERROR_CATEGORIES] Wrong winners and wrong scores
    # despite the right outcome are separate problems. Total/margin/clean-sheet
    # errors may overlap; all figures are descriptive, not fitting targets.
    if not rows:return {'fixtures':0}
    correct=[r for r in rows if r['stats']['correct']]
    missed=[r for r in correct if not r['stats']['exact']]
    def pred(r):return r['stats']['score']
    return {'fixtures':len(rows),'outcomes_correct':len(correct),
            'exact_scores_correct':sum(r['stats']['exact'] for r in rows),
            'wrong_outcome':len(rows)-len(correct),'right_outcome_wrong_score':len(missed),
            'draws':{'actual':sum(r['hg']==r['ag'] for r in rows),
                     'predicted':sum(int(np.argmax(r['stats']['probs']))==1 for r in rows),
                     'correct':sum(r['hg']==r['ag'] and r['stats']['correct'] for r in rows)},
            'right_outcome_errors':{
                'wrong_total':sum(sum(pred(r))!=r['hg']+r['ag'] for r in missed),
                'wrong_margin':sum(pred(r)[0]-pred(r)[1]!=r['hg']-r['ag'] for r in missed),
                'wrong_clean_sheet':sum((pred(r)[0]==0)!=(r['hg']==0) or
                                        (pred(r)[1]==0)!=(r['ag']==0) for r in missed)},
            'point_total_mae':mean(abs(sum(pred(r))-r['hg']-r['ag']) for r in rows),
            'point_margin_mae':mean(abs(pred(r)[0]-pred(r)[1]-r['hg']+r['ag']) for r in rows),
            'two_one':{'predicted':sum(pred(r)==[2,1] for r in rows),
                       'actual':sum((r['hg'],r['ag'])==(2,1) for r in rows)},
            'expected_exact_hits':sum(r['stats']['score_probability'] for r in rows)}


def diagnose(root=Path('.')):
    root=Path(root)
    history=json.loads((root/'fixture_prediction_history.json').read_text(encoding='utf8'))
    recipe=json.loads((root/'fixture_strength_model.json').read_text(encoding='utf8'))
    matches=load_matches(root,before_gw=100)
    rows=[];teams=defaultdict(lambda:{'n':0,'pred_for':0.,'actual_for':0.,'pred_against':0.,'actual_against':0.})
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
            if not market:continue
            stats={arm:summarize(forecast(model,r['home'],r['away'],mr,mp,rw,ow),r['hg'],r['ag'])
                   for arm,rw,ow in (('production_replay',recipe['rate_weight'],recipe['outcome_weight']),
                                     ('football_only',0,0),('market_only',1,1))}
            p=stats['production_replay'];leader=int(np.argmax(p['probs']))
            age=None
            issued,updated=utc_time(snap.get('saved_at_utc')),utc_time(snap.get('market_last_update'))
            if issued and updated:age=(issued-updated).total_seconds()/3600
            rows.append({'gw':gw,'home':r['home'],'away':r['away'],'hg':r['hg'],'ag':r['ag'],
                         'market_age_hours':age,'leader':leader,'confidence':max(p['probs']),**stats})
            for team,pf,pa,af,aa in ((r['home'],p['home_xg'],p['away_xg'],r['hg'],r['ag']),
                                     (r['away'],p['away_xg'],p['home_xg'],r['ag'],r['hg'])):
                v=teams[team];v['n']+=1;v['pred_for']+=pf;v['pred_against']+=pa;v['actual_for']+=af;v['actual_against']+=aa
    def aggregate(sample):
        return {arm:{m:mean(r[arm][m] for r in sample)
                     for m in ('brier','log_loss','score_log_loss','goal_mae','cs_brier','correct','exact')}
                for arm in ('production_replay','football_only','market_only')} if sample else {}
    groups=[]
    for low,high in ((0,.45),(.45,.55),(.55,.65),(.65,1.01)):
        sample=[r for r in rows if low<=r['confidence']<high]
        groups.append({'probability_band':[low,high],'n':len(sample),
                       'mean_confidence':mean(r['confidence'] for r in sample) if sample else None,
                       'accuracy':mean(r['production_replay']['correct'] for r in sample) if sample else None})
    return {'fixtures':rows,'sample_count':len(rows),
            'source_comparison':{'all':aggregate(rows),'early_GW2_7':aggregate([r for r in rows if r['gw']<=7]),
                                 'later_GW8_11':aggregate([r for r in rows if r['gw']>=8])},
            'confidence_groups':groups,
            'draws':{'predicted':sum(r['production_replay']['probs'][1] for r in rows),'actual':sum(r['hg']==r['ag'] for r in rows)},
            'team_residuals':dict(teams),
            'note':'Current recipe replay uses strictly earlier results and archived pre-kickoff odds. Baseline recipe was previously selected on this season; this is diagnosis, not untouched validation.'}


if __name__=='__main__':
    report=diagnose()
    output=Path('review/gw12_diagnosis');output.mkdir(parents=True,exist_ok=True)
    (output/'fixture_errors.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('fixtures','team_residuals')},indent=2))
