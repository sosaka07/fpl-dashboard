
import copy,json,runpy
from pathlib import Path
from datetime import datetime,timezone
from unittest.mock import patch
import requests,pandas as pd
from models.fixture_production import apply_model,runtime_model
from models.fixture_availability import build_context
from predict_fixtures import archive_fixture_predictions,compute_lineup_availability_factors
from audit_fixture_model import audit_row

with patch('requests.sessions.Session.request',side_effect=AssertionError('Offline activation: HTTP forbidden')):
    live=json.loads(Path('fpl_fixture_predictions.json').read_text(encoding='utf8'))
    features=json.loads(Path('fpl_features.json').read_text(encoding='utf8'))
    gw=int(live[0]['event'])
    if len(live)!=10 or any(int(r['event'])!=gw for r in live):raise ValueError('Incomplete live fixture set')
    if any(int(p['next_gameweek'])!=gw for p in features):raise ValueError('Features/fixture GW mismatch')
    hist=json.loads(Path('fixture_prediction_history.json').read_text(encoding='utf8'))
    if any((r.get('actual') or {}).get('started') or (r.get('actual') or {}).get('home_goals') is not None
           for r in hist.get(str(gw),{}).values()):raise ValueError('Target GW has already started')
    context=build_context(compute_lineup_availability_factors(features),gw,gw,
                          source='cached_fpl_features',players=features,as_of=datetime.now(timezone.utc).isoformat())
    rows=apply_model([copy.deepcopy(r.get('legacy_fixture_forecast',r)) for r in live],gw,
                     availability_context=context)
    model=runtime_model(gw)
    errors=[f.message for i,row in enumerate(rows) for f in audit_row(row,i,{},model) if f.severity=='ERROR']
    if errors:raise ValueError(errors)
    pd.DataFrame(rows).to_json('fpl_fixture_predictions.json',orient='records',indent=2)
    archive_fixture_predictions(pd.DataFrame(rows))
    for script in ('build_relative_fdr_inputs.py','generate_predictions.py','build_fdr_matrix.py',
                   'gen_team.py','audit_team_output.py','regression_pipeline_contracts.py',
                   'archive_fixture_snapshots.py'):
        print('OFFLINE STAGE: '+script,flush=True)
        try:
            runpy.run_path(script,run_name='__main__')
        except SystemExit as exc:
            if exc.code not in (None,0):raise
    from run_pipeline import archive_pipeline_team_snapshot
    archive_pipeline_team_snapshot()
    after=json.loads(Path('fixture_prediction_history.json').read_text(encoding='utf8'))
    for key,value in hist.items():
        if int(key)!=gw and after.get(key)!=value:raise ValueError('Past fixture history changed')
        for fixture,record in value.items():
            if after[key][fixture].get('prediction')!=record.get('prediction'):raise ValueError('Canonical fixture changed')
    json.dump({'gw':gw,'audit_errors':errors,'complete':True},open('activation_result.json','w'),indent=2)
