"""Causal archive selection shared by calibration and local replay; no network I/O."""
from datetime import datetime, timezone
from pathlib import Path
import json


# ==============================================================================
# [KEYWORD: CAUSAL_ARCHIVE_SELECTION]
# Unknown/naive timestamps fail closed. Old archives are never rewritten here.
# Player snapshots use the official deadline when stored, otherwise first kickoff.
# ==============================================================================
def utc_time(value):
    try:
        dt = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        return dt.astimezone(timezone.utc) if dt.tzinfo else None
    except (ValueError, TypeError):
        return None


def gameweek_cutoff(fixtures):
    deadlines = [utc_time(r.get('deadline_time')) for r in fixtures.values() if isinstance(r, dict)]
    deadlines = [t for t in deadlines if t]
    if deadlines:
        return min(deadlines)
    kickoffs = [utc_time((r.get('actual') or {}).get('kickoff_time'))
                for r in fixtures.values() if isinstance(r, dict)]
    return min((t for t in kickoffs if t), default=None)


def select_player_snapshot(store, fixtures):
    cutoff = gameweek_cutoff(fixtures)
    candidates = [store.get(k) for k in ('canonical', 'latest', 'official', 'displayed_final')]
    candidates += store.get('reruns', [])
    valid = [s for s in candidates if isinstance(s, dict)
             and utc_time(s.get('saved_at_utc'))
             and cutoff and utc_time(s['saved_at_utc']) < cutoff]
    return max(valid, key=lambda s: utc_time(s['saved_at_utc']), default=None)


def select_fixture_snapshot(record, actual=None):
    kickoff = utc_time((actual or record.get('actual') or {}).get('kickoff_time'))
    candidates = [record.get('prediction')] + (record.get('prediction_reruns') or [])
    valid = [p for p in candidates if isinstance(p, dict)
             and utc_time(p.get('saved_at_utc'))
             and kickoff and utc_time(p['saved_at_utc']) < kickoff]
    pred = max(valid, key=lambda p: utc_time(p['saved_at_utc']), default=None)
    return pred, ('latest_pre_kickoff' if pred else None)


# ==============================================================================
# [KEYWORD: VERIFIED_SNAPSHOT_RECOVERY]
# Fill missing diagnostics only when an independently saved pre-kickoff payload
# matches the archived forecast. Core predictions and historical files stay intact.
# ==============================================================================
IDENTITY_FIELDS = ('event', 'home_team', 'away_team', 'final_predicted_score',
                   'predicted_home_xg', 'predicted_away_xg', 'home_win_prob',
                   'draw_prob', 'away_win_prob', 'home_cs_prob', 'away_cs_prob')
IDENTITY_FIELDS += ('raw_predicted_home_xg', 'raw_predicted_away_xg',
                    'fixture_calibration_home_factor', 'fixture_calibration_away_factor',
                    'home_goal_dispersion_alpha', 'away_goal_dispersion_alpha')


def recover_fixture_diagnostics(pred, actual, root=Path('.')):
    gw = int(pred['event'])
    folder = Path(root) / 'prediction_snapshots' / f'GW{gw:02d}'
    kickoff = utc_time(actual.get('kickoff_time'))
    paths = [folder / f'latest_pre_kickoff_GW{gw}.json']
    paths += sorted((folder / 'runs').glob('*.json'), reverse=True)
    for path in paths:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        for row in data.get('predictions', []):
            stamp = utc_time(row.get('saved_at_utc') or data.get('created_at_utc'))
            if not kickoff or not stamp or stamp >= kickoff:
                continue
            if not all(row.get(k) == pred.get(k) for k in IDENTITY_FIELDS):
                continue
            enriched = dict(row)
            enriched.update({k: v for k, v in pred.items() if v is not None})
            enriched['diagnostic_recovery_source'] = path.as_posix()
            enriched['diagnostic_recovery_saved_at_utc'] = stamp.isoformat()
            return enriched
    return dict(pred)
