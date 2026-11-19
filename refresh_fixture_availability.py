"""Preview/apply the bounded availability extension using existing local files only."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from audit_fixture_model import audit_row
from models.fixture_availability import build_context
from models.fixture_production import apply_model, runtime_model
from predict_fixtures import archive_fixture_predictions, compute_lineup_availability_factors

ROOT = Path(__file__).resolve().parent
REVIEW = ROOT / 'review/fixture_availability'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# [KEYWORD: OFFLINE_AVAILABILITY_REFRESH]
# Explicitly refresh fixture outputs only. Player forecasts, model weights,
# calibration and completed-GW opinions are protected; no pipeline/HTTP calls.
def main(apply=False,disable=False):
    REVIEW.mkdir(parents=True, exist_ok=True)
    protected = {p.name: digest(p) for p in ROOT.glob('*.json')}
    load = lambda name: json.loads((ROOT / name).read_text(encoding='utf-8'))
    live = load('fpl_fixture_predictions.json')
    players = load('fpl_features.json')
    history = load('fixture_prediction_history.json')
    weeks = {int(r['event']) for r in live}
    reference = {int(p['next_gameweek']) for p in players}
    if len(weeks) != 1 or weeks != reference or len(live) != 10:
        raise ValueError('Refresh requires a complete next-GW fixture set and matching player snapshot')
    gw = weeks.pop()
    if any((r.get('actual') or {}).get('home_goals') is not None
           for r in history.get(str(gw), {}).values()):
        raise ValueError('Started/completed target fixtures require individual pre-match handling')
    stamp = datetime.fromtimestamp((ROOT/'fpl_features.json').stat().st_mtime, timezone.utc).isoformat()
    context = build_context(compute_lineup_availability_factors(players),gw,gw,
                            source='cached_fpl_features',players=players,as_of=stamp)
    if disable:
        context = None
    sources = [copy.deepcopy(r.get('legacy_fixture_forecast',r)) for r in live]
    model = runtime_model(gw)
    baseline = apply_model(sources,gw)
    candidate = apply_model(sources,gw,availability_context=context)
    errors = [f'{f.fixture}: {f.message}' for i,r in enumerate(candidate)
              for f in audit_row(r,i,{},model) if f.severity == 'ERROR']
    if errors:
        raise ValueError('; '.join(errors))
    comparison = []
    for old, new in zip(baseline,candidate):
        deltas = {key: round(new[key]-old[key],6) for key in
                  ('predicted_home_xg','predicted_away_xg','home_win_prob','draw_prob','away_win_prob')}
        if max(abs(deltas[k]) for k in ('home_win_prob','draw_prob','away_win_prob')) > 2:
            raise ValueError('Availability moved an outcome probability by over 2 percentage points')
        comparison.append(dict(fixture=f"{new['home_team']} vs {new['away_team']}",
                               before_score=old['final_predicted_score'],after_score=new['final_predicted_score'],
                               before_hda=[old[k] for k in ('home_win_prob','draw_prob','away_win_prob')],
                               after_hda=[new[k] for k in ('home_win_prob','draw_prob','away_win_prob')],
                               before_xg=[old['predicted_home_xg'],old['predicted_away_xg']],
                               after_xg=[new['predicted_home_xg'],new['predicted_away_xg']],
                               modifiers=new['fixture_availability_rate_modifiers'],deltas=deltas))
    report = dict(target_gw=gw,applied=apply,availability_enabled=not disable,audit_errors=errors,comparison=comparison,
                  historical_availability_coverage=0,
                  validation='Structural/directional safeguards passed; accuracy benefit requires future fixtures',
                  input_hashes=protected)
    (REVIEW/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (REVIEW/'candidate.json').write_text(json.dumps(candidate,indent=2,ensure_ascii=False),encoding='utf-8')
    if apply:
        # Stage/verify the append-only target-GW archive before touching live files.
        archive_path = REVIEW/'candidate_history.json'
        archive_path.write_bytes((ROOT/'fixture_prediction_history.json').read_bytes())
        archive_fixture_predictions(pd.DataFrame(candidate),str(archive_path))
        staged = json.loads(archive_path.read_text(encoding='utf-8'))
        for key, records in history.items():
            if key != str(gw) and staged.get(key) != records:
                raise ValueError('Completed/other-GW history changed')
            for fixture, record in records.items():
                if staged[key][fixture].get('prediction') != record.get('prediction'):
                    raise ValueError('Canonical historical opinion changed')
        staged_rows = {(r['home_team'],r['away_team']):
                       (r.get('prediction_reruns') or [r.get('prediction',{})])[-1]
                       for r in staged[str(gw)].values()}
        for row in candidate:
            saved = staged_rows.get((row['home_team'],row['away_team']),{})
            if (saved.get('fixture_availability') != row['fixture_availability'] or
                    saved.get('fixture_joint_score_grid') != row['fixture_joint_score_grid']):
                raise ValueError('Staged archive does not contain the audited candidate')
        if any(digest(ROOT/name) != value for name,value in protected.items()):
            raise ValueError('Local inputs changed during refresh; rerun with a stable snapshot')
        for name in ('fpl_fixture_predictions.json','fixture_prediction_history.json'):
            backup = REVIEW/('before_'+name)
            if not backup.exists():
                backup.write_bytes((ROOT/name).read_bytes())
        paths = (ROOT/'fpl_fixture_predictions.json',ROOT/'fixture_prediction_history.json')
        previous = [path.read_bytes() for path in paths]
        try:
            (REVIEW/'candidate.json').replace(paths[0])
            archive_path.replace(paths[1])
        except OSError:
            for path, content in zip(paths,previous):
                path.write_bytes(content)
            raise
    allowed = {'fpl_fixture_predictions.json','fixture_prediction_history.json'} if apply else set()
    changed = [name for name, value in protected.items() if digest(ROOT/name) != value]
    if set(changed)-allowed:
        raise ValueError('Unexpected production JSON changes: '+str(changed))
    print(json.dumps(dict(applied=apply,changed_files=changed,comparison=comparison),indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--disable',action='store_true',help='Restore the no-availability fixture baseline')
    with patch('requests.get',side_effect=AssertionError('Offline refresh: HTTP forbidden')):
        args=parser.parse_args()
        main(args.apply,args.disable)
