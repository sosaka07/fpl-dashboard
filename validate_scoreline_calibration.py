"""Causal weekly selection gate for a conservative scoreline alternative.

Uses archived pre-kickoff predictions and completed results only. New candidates
must beat the saved selector on BOTH a development and a later holdout segment.
A failing gate leaves the existing scoreline engine unchanged.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT / 'fixture_prediction_history.json'
OUTPUT = ROOT / 'scoreline_selection_validation.json'


def poisson_conditional(lam_h, lam_a, outcome):
    if not (0.05 <= lam_h <= 6 and 0.05 <= lam_a <= 6):
        return None
    best = None
    for h in range(7):
        for a in range(7):
            family = 'home' if h > a else 'away' if a > h else 'draw'
            if family != outcome:
                continue
            p = math.exp(-lam_h-lam_a) * lam_h**h / math.factorial(h) * lam_a**a / math.factorial(a)
            if best is None or p > best[0]:
                best = (p, h, a)
    return f'{best[1]}-{best[2]}' if best else None


def evaluate(records):
    original_hits = alternate_hits = 0
    original_error = alternate_error = 0.0
    for original, alternative, actual in records:
        original_hits += original == actual
        alternate_hits += alternative == actual
        truth = [int(v) for v in actual.split('-')]
        a = [int(v) for v in original.split('-')]
        b = [int(v) for v in alternative.split('-')]
        original_error += abs(a[0]-truth[0]) + abs(a[1]-truth[1])
        alternate_error += abs(b[0]-truth[0]) + abs(b[1]-truth[1])
    n = len(records)
    return {'n': n, 'saved_hits': original_hits, 'alternate_hits': alternate_hits,
            'saved_goals_mae': round(original_error/(2*n), 4) if n else None,
            'alternate_goals_mae': round(alternate_error/(2*n), 4) if n else None}


def main():
    history = json.loads(HISTORY.read_text(encoding='utf-8')) if HISTORY.exists() else {}
    by_gw = {}
    for gw, fixtures in history.items():
        for entry in fixtures.values():
            pred, actual = entry.get('prediction') or {}, entry.get('actual') or {}
            try:
                original = str(pred['final_predicted_score'])
                actual_score = f"{int(actual['home_goals'])}-{int(actual['away_goals'])}"
                lh, la = float(pred['predicted_home_xg']), float(pred['predicted_away_xg'])
                h, a = [int(x) for x in original.split('-')]
                outcome = 'home' if h > a else 'away' if a > h else 'draw'
                alt = poisson_conditional(lh, la, outcome)
                if alt:
                    by_gw.setdefault(int(gw), []).append((original, alt, actual_score))
            except (ValueError, TypeError, KeyError):
                continue
    weeks = sorted(by_gw)
    split = max(1, len(weeks)-2)
    development = [r for gw in weeks[:split] for r in by_gw[gw]]
    holdout = [r for gw in weeks[split:] for r in by_gw[gw]]
    dev, test = evaluate(development), evaluate(holdout)
    def better(s):
        return (s['alternate_hits'] >= s['saved_hits'] and
                s['alternate_goals_mae'] <= s['saved_goals_mae']-0.015)
    accepted = (len(development) >= 40 and len(holdout) >= 20 and
                better(dev) and better(test))
    payload = {'version': 1, 'mode': 'conditional_poisson' if accepted else 'existing',
               'active': accepted, 'completed_gameweeks': weeks,
               'development': dev, 'holdout': test,
               'reason': 'passed chronological gate' if accepted else 'insufficient or no confirmed out-of-sample improvement'}
    OUTPUT.write_text(json.dumps(payload, indent=2)+'\n', encoding='utf-8')
    print('[Scoreline selector] mode=%s | development=%s | holdout=%s' % (payload['mode'], dev, test))
    return payload

if __name__ == '__main__':
    main()
