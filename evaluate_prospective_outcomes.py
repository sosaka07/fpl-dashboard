"""Grade issued experimental outcome forecasts against their simultaneous control."""
import json
from pathlib import Path
from statistics import mean
import numpy as np
from models.fixture_strength import summarize
from utils.prediction_archive import select_fixture_snapshot


def evaluate(root=Path('.')):
    history=json.loads((Path(root)/'fixture_prediction_history.json').read_text(encoding='utf8'))
    rows=[]
    for gw,bucket in history.items():
        for record in bucket.values():
            actual=record.get('actual') or {}
            if actual.get('finished') is not True:continue
            pred,_=select_fixture_snapshot(record)
            if not pred:continue
            policy=pred.get('fixture_dynamic_learning') or pred.get('fixture_outcome_tiebreaker') or {}
            if (policy.get('version') not in ('bounded_davidson_tiebreaker_v1','causal_candidate_controller_v1','causal_candidate_controller_v2','causal_candidate_controller_v3','causal_candidate_controller_v4','causal_candidate_controller_v5','causal_candidate_controller_v6')
                    or int(policy.get('training_through_gw',int(gw)))>=int(gw)):
                continue
            grids=[np.asarray(policy.get('baseline_joint_score_grid'),dtype=float),
                   np.asarray(pred.get('fixture_joint_score_grid'),dtype=float)]
            if any(g.shape!=(13,13) or not np.isfinite(g).all() or (g<0).any()
                   or abs(g.sum()-1)>1e-6 for g in grids):
                raise ValueError('Invalid prospective control/experimental grid')
            hg,ag=int(actual['home_goals']),int(actual['away_goals'])
            rows.append({'gw':int(gw),'home':record['home_team'],'away':record['away_team'],
                         'applied':bool(policy.get('applied',policy.get('recipe')!='established')),
                         'control':summarize(grids[0],hg,ag),
                         # Grade the score selector actually issued with the
                         # prediction, while keeping the simultaneous control.
                         'experimental':summarize(grids[1],hg,ag,
                             score_selection=pred.get('fixture_score_selection','outcome_conditioned'),
                             chance_context=pred.get('fixture_chance_context'))})
    metrics=('correct','exact','brier','log_loss','score_log_loss','cs_brier')
    aggregate={arm:{m:mean(r[arm][m] for r in rows) for m in metrics}
               for arm in ('control','experimental')} if rows else {}
    return {'prospective_fixtures':len(rows),'affected_fixtures':sum(r['applied'] for r in rows),
            'aggregate':aggregate,'fixtures':rows,
            'note':'Same-issued-time controls only; no historical reconstructed improvement claims or automatic retuning.'}


if __name__=='__main__':
    report=evaluate();path=Path('review/outcome_activation/prospective.json');path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k!='fixtures'},indent=2))
