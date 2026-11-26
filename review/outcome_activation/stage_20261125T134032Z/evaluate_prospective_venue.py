"""Score genuinely archived paired forecasts only. Offline; never promotes a model."""
import json
from pathlib import Path
from statistics import mean
import numpy as np
from models.fixture_strength import summarize
from dynamic_fdr import normalize_team_name
from utils.prediction_archive import select_fixture_snapshot


def evaluate(root=Path('.')):
    root=Path(root)
    history=json.loads((root/'fixture_prediction_history.json').read_text(encoding='utf8'))
    dynamic=json.loads((root/'dynamic_team_ratings.json').read_text(encoding='utf8'))
    dated={}
    for r in dynamic.get('prediction_updates',[]):
        if r.get('completed') is True and r.get('actual_result_source')=='official_fpl_api' and r.get('kickoff_time'):
            hg,ag=map(int,r['score'].split('-'))
            dated[(int(r['gw']),normalize_team_name(r['home_team']),normalize_team_name(r['away_team']))] = {
                'finished':True,'kickoff_time':r['kickoff_time'],'home_goals':hg,'away_goals':ag}
    rows=[]
    for gw,bucket in history.items():
        for record in bucket.values():
            key=(int(gw),normalize_team_name(record['home_team']),normalize_team_name(record['away_team']))
            actual=dated.get(key) or record.get('actual') or {}
            if actual.get('finished') is not True:
                continue
            pred,_=select_fixture_snapshot(record,actual)
            if not pred or not pred.get('fixture_joint_score_grid'):
                continue
            shadow=pred.get('fixture_venue_shadow') or {}
            if (shadow.get('version')!='chance_venue_shadow_v1' or not shadow.get('joint_score_grid')
                    or int(shadow.get('training_through_gw',int(gw)))>=int(gw)):
                continue
            b=np.array(pred['fixture_joint_score_grid'],dtype=float)
            c=np.array(shadow['joint_score_grid'],dtype=float)
            if any(g.shape!=(13,13) or not np.isfinite(g).all() or (g<0).any()
                   or abs(g.sum()-1)>1e-6 for g in (b,c)):
                raise ValueError('Invalid archived prospective grid')
            hg,ag=int(actual['home_goals']),int(actual['away_goals'])
            rows.append({'gw':int(gw),'home':record['home_team'],'away':record['away_team'],
                         'saved_at_utc':pred['saved_at_utc'],
                         'baseline':summarize(b,hg,ag),'candidate':summarize(c,hg,ag)})
    metrics=('brier','score_log_loss','cs_brier','correct','exact')
    aggregate={arm:{m:mean(r[arm][m] for r in rows) for m in metrics}
               for arm in ('baseline','candidate')} if rows else {}
    return {'prospective_fixture_count':len(rows),'promotion_performed':False,
            'status':'collecting paired evidence' if len(rows)<60 else 'ready for separate review; no automatic promotion',
            'aggregate':aggregate,'fixtures':rows}


if __name__=='__main__':
    report=evaluate()
    output=Path('review/venue_review/prospective_validation.json')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='fixtures'},indent=2))
