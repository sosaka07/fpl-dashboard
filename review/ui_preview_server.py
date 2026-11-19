"""Serve an isolated local UI preview; never writes production team/history data."""
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
PREVIEW = ROOT/'review/ui_preview'

def sync():
    PREVIEW.mkdir(parents=True,exist_ok=True)
    for pattern in ('*.py','*.json','*.css'):
        for source in ROOT.glob(pattern):
            shutil.copy2(source,PREVIEW/source.name)
    for name in ('pages','utils','models','prediction_views','transfer_views','styles','assets'):
        source=ROOT/name
        if source.exists():
            shutil.copytree(source,PREVIEW/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    (PREVIEW/'.streamlit').mkdir(exist_ok=True)
    shutil.copy2(ROOT/'.streamlit/config.toml',PREVIEW/'.streamlit/config.toml')

if __name__=='__main__':
    sync()
    if '--sync-only' not in sys.argv:
        os.chdir(PREVIEW)
        sys.path.insert(0,str(PREVIEW))
        import requests
        def offline(*args,**kwargs):
            raise requests.ConnectionError('Isolated UI preview: external requests disabled')
        requests.get=offline
        from streamlit.web import cli
        sys.argv=['streamlit','run','predictions.py','--server.port','8502','--server.address','127.0.0.1',
                  '--server.headless','true','--browser.gatherUsageStats','false']
        cli.main()
