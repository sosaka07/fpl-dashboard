"""Offline causal venue experiment. Writes review only; no HTTP or live updates."""
import json
from pathlib import Path
import numpy as np
from dynamic_fdr import normalize_team_name
from models.fixture_strength import load_matches, fit_strength, forecast, summarize, score_grid, hda
from models.fixture_venue import fit_venue_effects, venue_model, adjusted_rates


def evaluate(root=Path('.')):
    root = Path(root)
    recipe = json.loads((root/'fixture_strength_model.json').read_text(encoding='utf8'))
    matches = load_matches(root, before_gw=100)
    archive = json.loads((root/'fixture_prediction_history.json').read_text(encoding='utf8'))
    rows = []
    # [KEYWORD: CAUSAL_VENUE_REPLAY] One frozen candidate, no GW11-driven tuning.
    # Same market inputs/blend for both arms; forecasts precede each GW result.
    for gw in sorted({r['gw'] for r in matches if r['season']==1 and r['gw']>=2}):
        train = [r for r in matches if r['season']==0 or r['gw']<gw]
        model = fit_strength(train, recipe['half_life'], recipe['ridge'], recipe['rho_mode'])
        candidate = venue_model(model, fit_venue_effects(model, train))
        for match in (r for r in matches if r['season']==1 and r['gw']==gw):
            bucket = next((v for v in archive.get(str(gw), {}).values()
                           if normalize_team_name(v['home_team'])==match['home']
                           and normalize_team_name(v['away_team'])==match['away']), {})
            snapshots = [bucket.get('prediction', {})] + bucket.get('prediction_reruns', [])
            snapshots = [s for s in snapshots if s.get('saved_at_utc', '')
                         and s['saved_at_utc']<match['date']]
            if not snapshots:
                continue
            snap = max(snapshots, key=lambda s:s['saved_at_utc'])
            rates = [snap.get('market_lam_h') or 0, snap.get('market_lam_a') or 0]
            probs = [snap.get(k) or 0 for k in ('market_home_win_prob','market_draw_prob','market_away_win_prob')]
            market = min(rates)>0 and sum(probs)>0
            rw, ow = (recipe['rate_weight'], recipe['outcome_weight']) if market else (0, 0)
            baseline = forecast(model, match['home'], match['away'], rates if market else None,
                                probs if market else None, rw, ow)
            lh, la = adjusted_rates(candidate, match['home'], match['away'])
            if market:
                lh, la = [(1-rw)*v+rw*m for v, m in zip((lh,la), rates)]
            grid = score_grid(lh, la, model['rho'])
            if market and ow:
                raw = hda(grid); target = (1-ow)*raw+ow*np.array(probs)/sum(probs)
                for h in range(len(grid)):
                    for a in range(len(grid)):
                        kind = 0 if h>a else 2 if h<a else 1
                        grid[h,a] *= target[kind]/raw[kind]
                grid /= grid.sum()
            rows.append({'gw':gw, 'home':match['home'], 'away':match['away'],
                         'trained_through_gw':gw-1,
                         'baseline':summarize(baseline,match['hg'],match['ag']),
                         'candidate':summarize(grid,match['hg'],match['ag'])})
    metrics = ('brier','score_log_loss','goal_mae','cs_brier','correct','exact')
    aggregate = {arm:{m:float(np.mean([r[arm][m] for r in rows])) for m in metrics}
                 for arm in ('baseline','candidate')}
    folds = []
    for gw in sorted({r['gw'] for r in rows}):
        sample = [r for r in rows if r['gw']==gw]
        folds.append({'gw':gw, **{arm:float(np.mean([r[arm]['score_log_loss'] for r in sample]))
                                  for arm in ('baseline','candidate')}})
    b, c = aggregate['baseline'], aggregate['candidate']
    passed = (len(rows)>=60 and c['score_log_loss']<b['score_log_loss']-.005
              and c['brier']<=b['brier'] and c['cs_brier']<=b['cs_brier']
              and sum(r['candidate']<r['baseline'] for r in folds)>=.6*len(folds))
    return {'candidate':'venue_attack_defence_ridge60_bounds015_v1', 'production_active':False,
            'activation_eligible':bool(passed), 'sample_count':len(rows),
            'note':'Research replay at frozen recipe; not an independent validation of the already-selected baseline recipe. No production activation from this run.',
            'aggregate':aggregate,'folds':folds,'fixtures':rows}


if __name__=='__main__':
    report=evaluate()
    output=Path('review/venue_review');output.mkdir(parents=True,exist_ok=True)
    (output/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('fixtures','folds')},indent=2))
