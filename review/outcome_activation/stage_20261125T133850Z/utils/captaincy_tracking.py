"""Append-only prospective captain orders; never feeds production scores."""
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from utils.matchup_context import completed_results


def record_ranking(gw, strategy, rows, alternative=None, root=Path('.')):
    # [KEYWORD: PROSPECTIVE_CAPTAIN_COMPARISON] Keep actuals out of selection.
    # Refuse already-started/completed-result weeks; never overwrite a prior
    # strategy record. Timestamp remains visible for later kickoff verification.
    if any(g==int(gw) for g,*_ in completed_results(root)):
        raise ValueError('This Gameweek already has results; its ranking cannot be recorded prospectively.')
    path = Path(root)/'captaincy_prediction_history.json'
    data = json.loads(path.read_text(encoding='utf8')) if path.exists() else {}
    key = f'{int(gw)}:{strategy}'
    if key in data:
        raise ValueError('This Gameweek and strategy already have a recorded ranking; it has been preserved.')
    def compact(r):
        return {'id':str(r['player']['id']), 'name':r['name'], 'xp':r['xp'],
                'decision_score':r['decision_score']}
    data[key] = {'gw':int(gw),'strategy':strategy,
                 'saved_at_utc':datetime.now(timezone.utc).isoformat(),
                 'ranked':list(map(compact,rows[:10])),
                 'xp_order':list(map(compact,sorted(rows,key=lambda r:-r['xp'])[:10])),
                 'alternative':list(map(compact,alternative or [])),
                 'timing_status':'recorded; eligibility requires pre-kickoff timestamp verification'}
    temp = path.with_suffix(f'.tmp.{os.getpid()}')
    temp.write_text(json.dumps(data,indent=2),encoding='utf8')
    os.replace(temp,path)
    return data[key]
