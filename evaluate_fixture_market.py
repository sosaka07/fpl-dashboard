"""Read-only replay of pre-match odds normalization and fixture calibration."""
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import minimize_scalar

from dynamic_fdr import normalize_team_name
from models.fixture_market_reference import blend_reference, fair_probabilities, market_reference
from models.fixture_outcomes import blend_outcome_grid, market_evidence_freshness
from models.fixture_strength import fit_strength, forecast, hda, load_matches, summarize
from utils.prediction_archive import select_fixture_snapshot, utc_time


METHODS = ('proportional', 'power', 'shin')
OUTCOMES = ('home_win_prob', 'draw_prob', 'away_win_prob')
EPS = 1e-12


def fixture_key(home, away):
    return normalize_team_name(home), normalize_team_name(away)


def archived_quotes(root, *, goal_quotes=None):
    """Use dated cache fetches or committed snapshots with a verifiable cutoff."""
    def git(*args):
        return subprocess.check_output(('git', '-C', str(root), *args))

    quotes = {}
    revisions = git('log', 'HEAD', '--format=%H %cI', '--', 'market_odds.json',
                    'odds_cache.json').decode().splitlines()
    for revision in revisions:
        commit, committed_at = revision.split()
        committed_at = utc_time(committed_at)
        for filename in ('odds_cache.json', 'market_odds.json'):
            if subprocess.run(('git', '-C', str(root), 'cat-file', '-e', f'{commit}:{filename}'),
                              capture_output=True).returncode:
                continue
            data = json.loads(git('show', f'{commit}:{filename}'))
            if filename == 'odds_cache.json':
                stamp = data.get('timestamp')
                available = datetime.fromtimestamp(stamp, timezone.utc) if isinstance(stamp, (float, int)) else committed_at
                if available > committed_at:
                    continue
                records = [(fixture_key(*r['pair']), r['data']) for r in data.get('records', [])]
            else:
                available = committed_at
                records = [(fixture_key(r['home_team'], r['away_team']), r) for r in data]
            for key, record in records:
                books = quotes.setdefault(key, {})
                for book in record.get('bookmaker_breakdown', []):
                    if book['key'].startswith('betfair_ex'):
                        continue  # Exchange quotes lack a comparable commission adjustment.
                    updated = utc_time(book.get('last_update'))
                    if not updated or updated > available:
                        continue
                    if goal_quotes is not None:
                        # Keep winner-only sources for the independent check.
                        # Deduplicate unchanged feed records across commits.
                        identity = json.dumps(book, sort_keys=True)
                        entries = goal_quotes.setdefault(key, {})
                        capture = (available, book, record.get('home_team'), record.get('away_team'))
                        if identity not in entries or available < entries[identity][0]:
                            entries[identity] = capture
                    raw = {normalize_team_name(k): v for k, v in book.get('raw_h2h_odds', {}).items()}
                    prices = (raw.get(key[0]), raw.get('draw'), raw.get(key[1]))
                    if any(v is None or not math.isfinite(v) or v <= 1 for v in prices):
                        continue
                    identity = (book['key'], updated, prices)
                    books[identity] = min(available, books.get(identity, available))
    return quotes


def market_at(archive, key, cutoff, *, exclusive=False):
    """Select the latest complete quote per source within seven days of cutoff."""
    latest = {}
    for (book, updated, prices), available in archive.get(key, {}).items():
        if available > cutoff or exclusive and available == cutoff:
            continue
        if cutoff - updated > timedelta(days=7):
            continue
        if book not in latest or (updated, available, prices) > latest[book]:
            latest[book] = updated, available, prices
    if not latest:
        return None
    common = {book: quote for book, quote in latest.items() if sum(1 / np.array(quote[2])) >= 1 - EPS}
    if not common:
        return None
    result = {}
    for method in METHODS:
        normalized = [fair_probabilities(prices, method) for _, _, prices in common.values()]
        median = np.median(normalized, axis=0)
        result[method] = median / median.sum()
    if 'pinnacle' in common:
        result['pinnacle'] = fair_probabilities(common['pinnacle'][2], 'proportional')
    ages = [(cutoff - updated).total_seconds() / 3600 for updated, _, _ in common.values()]
    result['dispersion'] = float(np.mean(np.std(
        [fair_probabilities(q[2], 'proportional') for q in common.values()], axis=0)))
    result['age_hours'] = float(np.median(ages))
    result['latest_update'] = max(q[0] for q in common.values())
    result['books'] = len(common)
    result['overrounds'] = [float(sum(1 / np.array(q[2])) - 1) for q in common.values()]
    return result


def forecast_rows(root):
    history = json.loads((root / 'fixture_prediction_history.json').read_text(encoding='utf8'))
    matches = load_matches(root, before_gw=100)
    goal_quotes = {}
    quotes = archived_quotes(root, goal_quotes=goal_quotes)
    config = json.loads((root / 'fixture_strength_model.json').read_text(encoding='utf8'))
    goal_line_holdout_start = max(config.get('validation_gameweeks', [10])) + 1
    rows = []
    for gw in sorted(map(int, history)):
        valid = []
        for record in history[str(gw)].values():
            actual = record.get('actual') or {}
            prediction, _ = select_fixture_snapshot(record)
            if (prediction and actual.get('finished') is True
                    and all(prediction.get(k) is not None for k in OUTCOMES)):
                valid.append((prediction, actual))
        if not valid:
            continue
        cutoff = min(utc_time(p['saved_at_utc']) for p, _ in valid)
        training = [m for m in matches if (m['season'] == 0 or m['gw'] < gw)
                    and utc_time(m['date']) + timedelta(hours=3) <= cutoff]
        model = fit_strength(training)
        goal_lines_model = (
            fit_strength(training, config['half_life'], config['ridge'], config['rho_mode'])
            if gw >= goal_line_holdout_start else None
        )
        for prediction, actual in valid:
            key = fixture_key(prediction['home_team'], prediction['away_team'])
            issued = utc_time(prediction['saved_at_utc'])
            kickoff = utc_time(actual['kickoff_time'])
            market = market_at(quotes, key, issued)
            close = market_at(quotes, key, kickoff, exclusive=True)
            if close and (kickoff - close['latest_update'] > timedelta(hours=6)
                          or close['latest_update'] <= issued):
                close = None
            football = hda(forecast(model, *key))
            archived = np.array([prediction[k] for k in OUTCOMES])
            saved_market = np.array([prediction.get('market_' + k) or 0 for k in OUTCOMES])
            market_stamp = utc_time(prediction.get('market_last_update'))
            if not market and saved_market.min() > 0 and (not market_stamp or market_stamp <= issued):
                market = {'archived': saved_market / saved_market.sum()}
            home, away = actual['home_goals'], actual['away_goals']
            joint_grid = prediction.get('fixture_joint_score_grid')
            goal_line_replay = None
            if joint_grid and gw >= goal_line_holdout_start:
                captures = [entry for entry in goal_quotes.get(key, {}).values() if entry[0] <= issued]
                if captures:
                    _, _, market_home, market_away = max(captures, key=lambda entry: entry[0])
                    reference = market_reference({
                        'home_team': market_home or prediction['home_team'],
                        'away_team': market_away or prediction['away_team'],
                        'kickoff_time': actual['kickoff_time'],
                        'bookmaker_breakdown': [entry[1] for entry in captures],
                    }, issued)
                    if reference['status'] == 'fitted':
                        football_grid = forecast(goal_lines_model, *key)
                        freshness = market_evidence_freshness(
                            training, *key, min(q['updated_at_utc'] for q in reference['sources']), issued,
                        )
                        candidate, weight = blend_reference(
                            football_grid, reference, rate_weight=config['rate_weight'], freshness=freshness,
                        )
                        published = summarize(np.array(joint_grid), home, away)
                        published['exact'] = int(prediction['final_predicted_score'] == f'{home}-{away}')
                        goal_line_replay = {
                            'candidate': summarize(candidate, home, away),
                            'published': published,
                            'football': summarize(football_grid, home, away),
                            'weight': weight,
                        }
            rows.append(dict(gw=gw, market=market, close=close, football=football,
                             archived=archived / archived.sum(), issued=issued,
                             result_available=kickoff + timedelta(hours=3),
                             result=0 if home > away else 2 if home < away else 1,
                             home=home, away=away, grid=joint_grid, goal_line_replay=goal_line_replay,
                             issued_score=prediction['final_predicted_score']))
    return rows


def reference(row, method):
    market = row['market'] or {}
    return market.get(method, market.get('proportional', market.get('archived', row['football'])))


def market_quality(row, p):
    market = row['market'] or {}
    age = market.get('age_hours')
    gap = float(abs(row['football'] - p).sum() / 2)
    freshness = .5 if age is None else 2 ** (-age / 48)
    coverage = min(1, market.get('books', 2) / 5)
    consensus = 1 / (1 + market.get('dispersion', .025) / .05)
    return freshness * coverage * consensus, gap


def blend(row, p, weight):
    return (1 - weight) * row['football'] + weight * p


def fit_weight(training, method, adaptive=False):
    prepared = []
    for row in training:
        p = reference(row, method)
        quality, gap = market_quality(row, p)
        # Large disagreements require more evidence before shifting the forecast.
        scale = quality / (1 + gap / .10) if adaptive else 1.
        result = row['result']
        prepared.append((row['football'][result], p[result], scale))
    f, m, s = np.array(prepared).T
    def loss(w):
        return -np.log(np.maximum(EPS, f + w * s * (m - f))).mean() + .01 * (w - .5) ** 2

    return float(minimize_scalar(loss, bounds=(0, 1), method='bounded').x)


def grade(row, probabilities, arm):
    actual = row['result']
    result = {'log_loss': float(-np.log(max(EPS, probabilities[actual]))),
              'brier': float(sum((probabilities - np.eye(3)[actual]) ** 2)),
              'correct': int(np.argmax(probabilities) == actual)}
    if row['grid'] is not None:
        grid = np.asarray(row['grid'], dtype=float)
        if arm != 'published':
            grid = blend_outcome_grid(grid, probabilities, 1)
        summary = summarize(grid, row['home'], row['away'])
        result.update({k: summary[k] for k in ('score_log_loss', 'cs_brier', 'exact')})
        if arm == 'published':
            result['exact'] = int(row['issued_score'] == f"{row['home']}-{row['away']}")
    return result


def score_arms(training, holdout):
    fixed = fit_weight(training, 'proportional')
    adaptive = {method: fit_weight(training, method, True) for method in (*METHODS, 'pinnacle')}
    # Shrink toward the equal blend unless paired training losses favor one
    # source across the uncertainty interval for this degree of disagreement.
    guarded_weights = {}
    for high_gap in (False, True):
        weekly_gaps = {}
        for row in training:
            p = reference(row, 'proportional')
            if (market_quality(row, p)[1] >= .10) != high_gap:
                continue
            i = row['result']
            weekly_gaps.setdefault(row['gw'], []).append(math.log(p[i] / row['football'][i]))
        weight = .5
        if len(weekly_gaps) >= 5:
            differences = np.array([np.mean(v) for v in weekly_gaps.values()])
            rng = np.random.default_rng(17)
            samples = rng.choice(differences, size=(10000, len(differences))).mean(axis=1)
            lo, hi = np.quantile(samples, [.025, .975])
            if lo > 0:
                weight = .75
            elif hi < 0:
                weight = .25
        guarded_weights[high_gap] = weight

    for row in holdout:
        prop = reference(row, 'proportional')
        weight = guarded_weights[market_quality(row, prop)[1] >= .10]
        quality, _ = market_quality(row, prop)
        arms = {'published': row['archived'], 'football': row['football'],
                'market_proportional': prop, 'fixed_half': blend(row, prop, .5),
                'fitted_constant': blend(row, prop, fixed),
                'uncertainty_guarded': blend(row, prop, .5 + quality * (weight - .5))}
        for method, weight in adaptive.items():
            p = reference(row, method)
            quality, gap = market_quality(row, p)
            arms[f'market_{method}'] = p
            arms[f'adaptive_{method}'] = blend(row, p, weight * quality / (1 + gap / .10))
        row['metrics'] = {name: grade(row, p, name) for name, p in arms.items()}
    return {'constant': fixed, 'adaptive': adaptive,
            'guarded_small_gap': guarded_weights[False], 'guarded_large_gap': guarded_weights[True]}


def report(rows):
    if not rows:
        return {}
    results = {}
    for name in rows[0]['metrics']:
        values = [row['metrics'][name] for row in rows]
        results[name] = {k: round(float(np.mean([v[k] for v in values if k in v])), 5)
                         for k in sorted({k for metrics in values for k in metrics})}
        results[name]['correct'] = sum(v['correct'] for v in values)
        results[name]['grid_count'] = sum('exact' in v for v in values)
    return results


def paired_log_loss_interval(rows, arm):
    weeks = sorted({row['gw'] for row in rows})
    blocks = [[row['metrics'][arm]['log_loss'] - row['metrics']['published']['log_loss']
               for row in rows if row['gw'] == gw] for gw in weeks]
    rng = np.random.default_rng(17)
    draws = rng.integers(0, len(blocks), size=(10000, len(blocks)))
    sums, sizes = np.array([sum(b) for b in blocks]), np.array([len(b) for b in blocks])
    return np.quantile(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), [.025, .975]).round(5).tolist()


def main():
    rows = forecast_rows(Path(__file__).resolve().parent)
    train = [r for r in rows if r['gw'] <= 10]
    holdout = [r for r in rows if r['gw'] >= 11]
    frozen_cutoff = min(r['issued'] for r in holdout)
    train = [r for r in train if r['result_available'] <= frozen_cutoff]
    weights = score_arms(train, holdout)
    raw = [r for r in holdout if 'proportional' in (r['market'] or {})]
    closes = [r for r in rows if r['close'] and 'pinnacle' in (r['market'] or {})
              and 'pinnacle' in r['close']]
    shifts = []
    for r in closes:
        entry = r['market']['pinnacle']
        direction = r['football'] - entry
        index = int(np.argmax(direction))
        shifts.append(float(r['close']['pinnacle'][index] - entry[index]))
    output = {'coverage': {
        'training_games': len(train), 'holdout_games': len(holdout),
        'raw_quotes_per_gw': {g: sum(r['gw'] == g and 'proportional' in (r['market'] or {}) for r in rows)
                              for g in sorted({r['gw'] for r in rows})},
        'pinnacle_holdout_games': sum('pinnacle' in (r['market'] or {}) for r in holdout),
        'same_reference_closing_pairs': len(shifts),
        'mean_shift_toward_football_choice': float(np.mean(shifts)) if shifts else None,
        'median_holdout_overround': float(np.median([v for r in raw for v in r['market']['overrounds']])) if raw else None,
    }, 'fitted_weights': weights, 'holdout': report(holdout), 'raw_quote_holdout': report(raw),
        'holdout_paired_95pct_intervals_vs_published': {
            arm: paired_log_loss_interval(holdout, arm) for arm in
            ('football', 'fixed_half', 'uncertainty_guarded', 'adaptive_proportional',
             'adaptive_power', 'adaptive_shin', 'adaptive_pinnacle')}}
    rolling = [r for r in rows if r['gw'] >= 7]
    for gw in sorted({r['gw'] for r in rolling}):
        # Exclude results that were still unavailable at the first forecast.
        testing = [r for r in rolling if r['gw'] == gw]
        cutoff = min(r['issued'] for r in testing)
        training = [r for r in rows if r['gw'] < gw and r['result_available'] <= cutoff]
        score_arms(training, testing)
    output['walk_forward_games'] = len(rolling)
    output['walk_forward'] = report(rolling)
    eligible = [r for r in rows if r['goal_line_replay']]
    metrics = ('log_loss', 'brier', 'score_log_loss', 'correct', 'exact', 'goal_mae', 'cs_brier', 'over25_brier')
    output['paired_goal_lines_replay'] = {
        'fixtures': len(eligible), 'gameweeks': sorted({r['gw'] for r in eligible}),
        'comparison': 'Frozen two-season football settings with historical quote fits versus the archived issued grid',
        'mean_grid_weight': float(np.mean([r['goal_line_replay']['weight'] for r in eligible])) if eligible else None,
        'scores': {
            arm: {m: float(np.mean([r['goal_line_replay'][arm][m] for r in eligible])) for m in metrics}
            for arm in ('published', 'football', 'candidate')
        } if eligible else {},
    }
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
