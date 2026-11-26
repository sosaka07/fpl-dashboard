"""Publish the audited local candidate with backups and rollback on write failure."""
import hashlib
import json
import os
import shutil
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REVIEW=ROOT/'review/outcome_activation'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest=json.loads((REVIEW/'manifest.json').read_text(encoding='utf8'))
    stage=Path(manifest['stage'])
    if not stage.resolve().is_relative_to(REVIEW.resolve()):raise ValueError('Stage outside review workspace')
    result=json.loads((stage/'activation_result.json').read_text(encoding='utf8'))
    if not result.get('complete') or result.get('audit_errors'):raise ValueError('Candidate did not pass')
    gw=int(result['gw'])
    for name,expected in manifest['input_hashes'].items():
        if digest(ROOT/name)!=expected:raise ValueError('Live inputs changed during staging: '+name)
    protected_histories=('fixture_prediction_history.json','player_prediction_history.json','fpl_prediction_history.json')
    for name in protected_histories:
        before=json.loads((ROOT/name).read_text(encoding='utf8'))
        after=json.loads((stage/name).read_text(encoding='utf8'))
        for key,value in before.items():
            if str(key)!=str(gw) and after.get(key)!=value:raise ValueError('Past history changed: '+name+'/'+str(key))
        if name!='fixture_prediction_history.json':
            old=(before.get(str(gw)) or {}).get('canonical')
            new=(after.get(str(gw)) or {}).get('canonical')
            if old!=new:raise ValueError('Canonical target snapshot changed: '+name)
    old_players=json.loads((ROOT/'fpl_predictions_latest.json').read_text(encoding='utf8'))
    new_players=json.loads((stage/'fpl_predictions_latest.json').read_text(encoding='utf8'))
    by_id={str(p['id']):p for p in new_players}
    if set(by_id)!={str(p['id']) for p in old_players}:raise ValueError('Player identities changed')
    if any(p.get('expected_minutes')!=by_id[str(p['id'])].get('expected_minutes') for p in old_players):
        raise ValueError('Deferred minutes model changed')
    old_fixture=json.loads((ROOT/'fpl_fixture_predictions.json').read_text(encoding='utf8'))
    new_fixture=json.loads((stage/'fpl_fixture_predictions.json').read_text(encoding='utf8'))
    comparisons=[]
    for old,new in zip(old_fixture,new_fixture):
        if (old['home_team'],old['away_team'])!=(new['home_team'],new['away_team']):raise ValueError('Fixture identities changed')
        delta=max(abs(old[k]-new[k]) for k in ('home_win_prob','draw_prob','away_win_prob'))
        if delta>3.02:raise ValueError('Probability shift exceeds experimental cap')
        comparisons.append({'home':old['home_team'],'away':old['away_team'],
                            'before_score':old['final_predicted_score'],'after_score':new['final_predicted_score'],
                            'before_hda':[old[k] for k in ('home_win_prob','draw_prob','away_win_prob')],
                            'after_hda':[new[k] for k in ('home_win_prob','draw_prob','away_win_prob')],
                            'applied':new.get('fixture_outcome_tiebreaker',{}).get('applied')})
    names=['fpl_fixture_predictions.json','fixture_prediction_history.json','relative_fdr_inputs.json',
           'fpl_predictions_latest.json','player_prediction_history.json','fdr_horizon_matrix.json',
           'fpl_optimal_team.json','fpl_prediction_history.json']
    for folder in ('prediction_snapshots','team_prediction_snapshots'):
        location=stage/folder/f'GW{gw:02d}'
        if location.exists():
            names.extend(str(p.relative_to(stage)) for p in location.rglob('*.json')
                         if not (ROOT/p.relative_to(stage)).exists() or digest(p)!=digest(ROOT/p.relative_to(stage)))
    names.append('fixture_outcome_tiebreaker.json')
    backup=REVIEW/('backup_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    backup.mkdir()
    previous={}
    for name in names:
        destination=ROOT/name
        if not destination.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Publish target outside workspace')
        previous[name]=destination.read_bytes() if destination.exists() else None
        if destination.exists():
            target=backup/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(destination,target)
    try:
        for name in names:
            destination=ROOT/name;destination.parent.mkdir(parents=True,exist_ok=True)
            pending=destination.with_suffix(destination.suffix+'.activation_pending')
            shutil.copy2(stage/name,pending);os.replace(pending,destination)
    except Exception:
        for name,data in previous.items():
            target=ROOT/name
            if data is None:
                if target.exists():target.unlink()
            else:target.write_bytes(data)
        raise
    old_team=json.loads((backup/'fpl_optimal_team.json').read_text(encoding='utf8'))
    new_team=json.loads((ROOT/'fpl_optimal_team.json').read_text(encoding='utf8'))
    report={'published':True,'status':'experimental','backup':str(backup),'gw':gw,'comparisons':comparisons,
            'before_team_xp':old_team['captain_adjusted_total_xp'],'after_team_xp':new_team['captain_adjusted_total_xp'],
            'squad_changed':{str(p['id']) for p in old_team['squad']}!={str(p['id']) for p in new_team['squad']},
            'new_team_cost':new_team['squad_cost'],'minutes_changed':False,'past_history_changed':False,
            'published_files':names}
    (REVIEW/'publication.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('comparisons','published_files')},indent=2))


if __name__=='__main__':main()
