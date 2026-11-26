"""Chronological promotion gates; fitting and later-gameweek evaluation are separate."""
import math


# ==============================================================================
# [KEYWORD: HELD_OUT_CALIBRATION_PROMOTION]
# Fit bounded candidates on earlier complete GWs, score on later complete GWs.
# Refit on all available past rows only after the family passes this gate.
# Existing public payload keys stay intact for the fixture engine and pages.
# ==============================================================================
def guard_calibration(api, family, rows):
    fit = getattr(api, '_fit_' + family + '_calibration')
    result = fit(rows)
    def eligible(row):
        if family == 'source_weight':
            return all(api._source_probability_dict(row, p) for p in ('analytic', 'monte_carlo'))
        if family == 'market_gate':
            return (row.get('market_form_alignment') in api.MARKET_GATE_BASE_WEIGHTS
                    and all(api._source_probability_dict(row, p) for p in ('football_model', 'market')))
        if family == 'confidence':
            return row.get('representative_outcome') in ('home', 'draw', 'away') and row.get('outcome_confidence') is not None
        return row.get('predicted_home_xg') is not None and row.get('predicted_away_xg') is not None
    valid = [r for r in rows if eligible(r)]
    train, holdout, cutoff = api.chronological_calibration_split(valid)
    fitted = fit(train)

    def score(rs, parameters=None):
        values = []
        for r in rs:
            actual = r['actual_outcome']
            if family == 'source_weight':
                w = parameters['applied_analytic_weight'] if parameters else api.SOURCE_WEIGHT_BASE_ANALYTIC
                a, b = (api._source_probability_dict(r, p) for p in ('analytic', 'monte_carlo'))
                probs = {k: w*a[k] + (1-w)*b[k] for k in a}
                values.append(api._multiclass_brier(probs, actual))
            elif family == 'market_gate':
                regime = r['market_form_alignment']
                w = parameters['applied_weights'][regime] if parameters else api.MARKET_GATE_BASE_WEIGHTS[regime]
                probs = api._blend_probability_dict(api._source_probability_dict(r, 'football_model'),
                                                    api._source_probability_dict(r, 'market'), w)
                values.append(api._multiclass_brier(probs, actual))
            elif family == 'confidence':
                raw = r.get('raw_outcome_confidence') or r['outcome_confidence']
                scale = parameters['applied_scale'] if parameters else 1.0
                correct = {'home':'H', 'draw':'D', 'away':'A'}[r['representative_outcome']] == actual
                values.append(api._binary_brier(api._confidence_scale_probability(raw, scale), correct))
            elif family == 'progressive_fixture':
                for side in ('home', 'away'):
                    baseline = r['predicted_' + side + '_xg']
                    raw = r.get('raw_predicted_' + side + '_xg') or baseline
                    pred = raw * parameters[side + '_lambda']['factor'] if parameters else baseline
                    values.append(abs(pred - r['actual_' + side + '_goals']))
        return sum(values)/len(values) if values else None

    if family == 'totals_dispersion':
        base = api._totals_dispersion_metrics(holdout, 1.0)
        candidate = api._totals_dispersion_metrics(holdout, fitted['applied_multiplier'])
        baseline, proposed = base.get('totals_brier'), candidate.get('totals_brier')
        cs_delta = ((candidate['clean_sheet_brier'] - base['clean_sheet_brier'])
                    if candidate.get('clean_sheet_brier') is not None and base.get('clean_sheet_brier') is not None else None)
        extra_guard = cs_delta is not None and cs_delta <= api.TOTALS_DISPERSION_CS_BRIER_TOLERANCE
    else:
        baseline, proposed = score(holdout), score(holdout, fitted)
        extra_guard = True
    delta = proposed-baseline if baseline is not None and proposed is not None else None
    passed = bool(train and len(holdout) >= 15 and delta is not None and math.isfinite(delta)
                  and delta < -0.001 and extra_guard)
    validation = {
        'method': 'chronological_held_out_gameweeks', 'train_through_gw': cutoff,
        'train_fixture_count': len(train), 'holdout_fixture_count': len(holdout),
        'baseline_metric': api.round_or_none(baseline),
        'candidate_metric': api.round_or_none(proposed),
        'delta_candidate_minus_baseline': api.round_or_none(delta), 'passed': passed,
    }
    result['in_sample_validation'] = result.get('validation', {})
    result['validation'] = {**result.get('validation', {}), **validation}
    def accuracy(rs, parameters=None):
        correct = []
        for r in rs:
            if family == 'source_weight':
                weight = parameters['applied_analytic_weight'] if parameters else api.SOURCE_WEIGHT_BASE_ANALYTIC
                a,b = (api._source_probability_dict(r,p) for p in ('analytic','monte_carlo'))
                probs = {k:weight*a[k]+(1-weight)*b[k] for k in a}
            else:
                weight = (parameters['applied_weights'][r['market_form_alignment']] if parameters
                          else api.MARKET_GATE_BASE_WEIGHTS[r['market_form_alignment']])
                probs = api._blend_probability_dict(api._source_probability_dict(r,'football_model'),
                                                    api._source_probability_dict(r,'market'),weight)
            correct.append(max(probs,key=probs.get)==r['actual_outcome'])
        return sum(correct)/len(correct) if correct else None
    if family in ('source_weight', 'confidence'):
        result['validation'].update(baseline_brier=baseline, candidate_brier=proposed,
                                    brier_delta_candidate_minus_baseline=delta)
    if family == 'source_weight':
        result['validation'].update(baseline_top_outcome_accuracy=accuracy(holdout),
                                    candidate_top_outcome_accuracy=accuracy(holdout,fitted))
    if family == 'totals_dispersion':
        result['validation'].update(baseline_totals_brier=baseline, candidate_totals_brier=proposed,
                                    totals_brier_delta_candidate_minus_baseline=delta,
                                    baseline_clean_sheet_brier=base.get('clean_sheet_brier'),
                                    candidate_clean_sheet_brier=candidate.get('clean_sheet_brier'),
                                    clean_sheet_brier_delta_candidate_minus_baseline=cs_delta)
    if family == 'market_gate':
        # A pooled gain cannot promote a regime that failed on its own later rows.
        for regime, detail in result['regimes'].items():
            subset = [r for r in holdout if r['market_form_alignment'] == regime]
            b, c = score(subset), score(subset, fitted)
            ok = bool(len(subset) >= 5 and b is not None and c is not None and c < b-.001)
            detail['validation'] = {**validation, 'holdout_fixture_count':len(subset),
                                    'baseline_brier': b, 'candidate_brier': c,
                                    'baseline_top_outcome_accuracy':accuracy(subset),
                                    'candidate_top_outcome_accuracy':accuracy(subset,fitted), 'passed':ok}
            detail['active'] = bool(detail['active'] and ok)
            if not detail['active']:
                detail['applied_weight'] = api.MARKET_GATE_BASE_WEIGHTS[regime]
            result['applied_weights'][regime] = detail['applied_weight']
        result['active'] = any(v['active'] for v in result['regimes'].values())
        result['validation']['passed'] = result['active']
    elif family == 'progressive_fixture':
        def goal_errors(parameters=None):
            totals, margins = [], []
            for r in holdout:
                h,a = (r['predicted_'+side+'_xg'] for side in ('home','away'))
                if parameters:
                    h = (r.get('raw_predicted_home_xg') or h)*parameters['home_lambda']['factor']
                    a = (r.get('raw_predicted_away_xg') or a)*parameters['away_lambda']['factor']
                hg,ag = r['actual_home_goals'],r['actual_away_goals']
                totals.append(abs(h+a-hg-ag)); margins.append(abs(h-a-hg+ag))
            return (sum(totals)/len(totals),sum(margins)/len(margins)) if totals else (None,None)
        base_total,base_margin = goal_errors()
        proposed_total,proposed_margin = goal_errors(fitted)
        result['validation'].update(current_goal_mae=baseline, candidate_goal_mae=proposed,
                                    goal_mae_delta_candidate_minus_current=delta,
                                    current_total_goals_mae=base_total, candidate_total_goals_mae=proposed_total,
                                    current_goal_difference_mae=base_margin, candidate_goal_difference_mae=proposed_margin)
        for side in ('home', 'away'):
            detail = result[side+'_lambda']
            detail['active'] = bool(detail['active'] and passed)
            if not detail['active']:
                detail['factor'] = 1.0
        result['validation']['passed'] = all(result[s+'_lambda']['active'] for s in ('home', 'away'))
    else:
        result['active'] = bool(result['active'] and passed)
        if not result['active']:
            if family == 'source_weight':
                result.update(applied_analytic_weight=api.SOURCE_WEIGHT_BASE_ANALYTIC,
                              applied_monte_carlo_weight=1-api.SOURCE_WEIGHT_BASE_ANALYTIC)
            elif family == 'totals_dispersion':
                result['applied_multiplier'] = 1.0
            elif family == 'confidence':
                result['applied_scale'] = 1.0
        result['validation']['passed'] = result['active']
    result['promotion_policy'] = 'earlier_gw_fit_later_gw_validation_v1'
    return result
