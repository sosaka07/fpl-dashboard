"""Exercise the normal offline fixture entry point on disposable copies."""
from pathlib import Path
import os
import shutil
import sys
import tempfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='fpl-availability-pipeline-') as folder:
    sandbox=Path(folder)
    for pattern in ('*.py','*.json'):
        for path in ROOT.glob(pattern):
            shutil.copy2(path,sandbox/path.name)
    for name in ('models','utils','premier_league_data'):
        shutil.copytree(ROOT/name,sandbox/name,ignore=shutil.ignore_patterns('__pycache__'))
    previous=Path.cwd()
    try:
        os.chdir(sandbox)
        sys.path.insert(0,str(sandbox))
        with patch('requests.get',side_effect=AssertionError('Offline integration: HTTP forbidden')):
            from predict_fixtures import predict_team_match_outcomes
            result=predict_team_match_outcomes(local_only=True)
            assert len(result)==10,'Offline fixture generation failed'
            from models.fixture_production import runtime_model
            from audit_fixture_model import audit_row
            model=runtime_model(11,sandbox)
            for index,row in enumerate(result.to_dict('records')):
                assert row['fixture_availability']['target_gw']==11
                assert not [f for f in audit_row(row,index,{},model) if f.severity=='ERROR']
            brentford=result[result.home_team=='Brentford'].iloc[0]
            assert brentford['fixture_availability']['home']['attack']<1
            assert any(p['web_name']=='Thiago' for p in brentford['fixture_availability']['home']['unavailable'])
            print('PASS: normal offline entry point generated and audited all ten fixtures with availability.')
    finally:
        os.chdir(previous)
