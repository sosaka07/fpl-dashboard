#!/usr/bin/env python3
"""
audit_fixture_model.py

Structural/integrity audit for fpl_fixture_predictions.json.

Purpose:
- catch implementation/mapping/semantic mismatches before a Gameweek;
- distinguish real ERRORS from legitimate model disagreements;
- never "grade" a prediction just because it looks surprising.

Exit codes:
  0 = no structural errors
  1 = one or more structural errors
  2 = file/input error

Usage:
  python audit_fixture_model.py
  python audit_fixture_model.py --file fpl_fixture_predictions.json
  python audit_fixture_model.py --json-report fixture_audit_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


EPS = 0.12  # percentage-point tolerance for rounded probability sums
CALIBRATION_TOL = 0.004
ALIAS_TOL = 0.002
CONF_TOL = 0.02
# [KEYWORD: JSON_AVAILABILITY_PRECISION] pandas writes ten decimal places.
# Reconstructing a product from two rounded factors adds their rounding errors
# to the stored product's own rounding: at most about 1.6e-10 for factors <=1.05.
# Keep this tolerance local; probability, grid and safety-bound checks stay strict.
AVAILABILITY_JSON_TOL = 2e-10

# Current model contract.
FULL_MARKET_WEIGHT = 0.40
REDUCED_MARKET_WEIGHT = 0.20
CONCEDING_FACTOR_MIN = 0.65
CONCEDING_FACTOR_MAX = 1.45

REQUIRED_KEYS = {
    "event",
    "home_team",
    "away_team",
    "predicted_home_xg",
    "predicted_away_xg",
    "raw_predicted_home_xg",
    "raw_predicted_away_xg",
    "fixture_calibration_home_factor",
    "fixture_calibration_away_factor",
    "final_predicted_score",
    "final_confidence",
    "confidence_label",
    "outcome_confidence",
    "outcome_confidence_margin",
    "home_win_prob",
    "draw_prob",
    "away_win_prob",
    "representative_outcome",
    "representative_reason",
    "representative_matches_final_hda_leader",
    "representative_is_explicit_double_chance_exception",
    "conditional_analytic_outcome",
    "conditional_sim_outcome",
    "conditional_analytic_top1_score",
    "conditional_sim_top1_score",
    "conditioned_score_selection_method",
    "market_form_alignment",
    "outcome_market_weight",
    "outcome_model_weight",
    "current_result_form_direction",
    "current_result_form_authority",
    "effective_home_conceding_factor",
    "effective_away_conceding_factor",
    "home_expected_gc_penalty",
    "away_expected_gc_penalty",
    "home_fixture_difficulty_model",
    "away_fixture_difficulty_model",
    "home_fixture_difficulty_effective",
    "away_fixture_difficulty_effective",
}


@dataclass
class Finding:
    severity: str
    fixture: str
    check: str
    message: str


def sf(v: Any, default: float | None = None) -> float | None:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def approx(a: Any, b: Any, tol: float) -> bool:
    x, y = sf(a), sf(b)
    return x is not None and y is not None and abs(x - y) <= tol


def score_tuple(value: Any) -> tuple[int, int] | None:
    try:
        h, a = str(value).strip().split("-", 1)
        h, a = int(h), int(a)
        if h < 0 or a < 0:
            return None
        return h, a
    except Exception:
        return None


def score_outcome(value: Any) -> str | None:
    s = score_tuple(value)
    if s is None:
        return None
    if s[0] > s[1]:
        return "home"
    if s[0] < s[1]:
        return "away"
    return "draw"


def hda_leader(row: dict) -> str | None:
    hp = sf(row.get("home_win_prob"))
    dp = sf(row.get("draw_prob"))
    ap = sf(row.get("away_win_prob"))
    if None in (hp, dp, ap):
        return None
    # Mirrors predict_fixtures.py tie ordering.
    if hp >= dp and hp >= ap:
        return "home"
    if ap >= dp and ap >= hp:
        return "away"
    return "draw"


def expected_confidence_label(row: dict) -> tuple[str | None, float | None, float | None]:
    hp = sf(row.get("home_win_prob"))
    dp = sf(row.get("draw_prob"))
    ap = sf(row.get("away_win_prob"))
    rep = row.get("representative_outcome")

    if None in (hp, dp, ap) or rep not in {"home", "draw", "away"}:
        return None, None, None

    selected = {"home": hp, "draw": dp, "away": ap}[rep]
    ordered = sorted([hp, dp, ap], reverse=True)
    # Avoid binary subtraction putting an exact published gap just below a cutoff.
    margin = round(ordered[0] - ordered[1], 2)

    explicit_exception = (
        rep == "draw"
        and not (dp >= hp and dp >= ap)
    )

    if explicit_exception:
        label = "Low"
    elif selected >= 70.0 and margin >= 30.0:
        label = "Very High"
    elif selected >= 55.0 and margin >= 15.0:
        label = "High"
    elif selected >= 40.0 and margin >= 8.0:
        label = "Medium"
    else:
        label = "Low"

    return label, selected, margin


def add(findings, severity, fixture, check, message):
    findings.append(Finding(severity, fixture, check, message))


def audit_row(row: dict, index: int, calibration: dict | None = None, joint_model: dict | None = None,
              prior_matches=None, chances=None) -> list[Finding]:
    findings: list[Finding] = []
    home = str(row.get("home_team", "?"))
    away = str(row.get("away_team", "?"))
    fixture = f"{home} vs {away}"

    # 1. Required schema.
    missing = sorted(k for k in REQUIRED_KEYS if k not in row)
    if missing:
        add(findings, "ERROR", fixture, "schema",
            "Missing required fields: " + ", ".join(missing))

    # 2. Finite/positive core numbers.
    for key in (
        "predicted_home_xg", "predicted_away_xg",
        "source_lam_h", "source_lam_a",
        "independent_lam_h", "independent_lam_a",
        "sim_input_home_lambda", "sim_input_away_lambda",
    ):
        if key in row:
            v = sf(row.get(key))
            if v is None:
                add(findings, "ERROR", fixture, "numeric", f"{key} is not finite.")
            elif v < 0:
                add(findings, "ERROR", fixture, "numeric", f"{key} is negative ({v}).")
            elif v > 6.0:
                add(findings, "WARN", fixture, "numeric",
                    f"{key}={v:.3f} is unusually high; inspect source inputs.")

    # 3. Probability sums.
    prob_groups = [
        ("final H/D/A", ("home_win_prob", "draw_prob", "away_win_prob")),
        ("analytical H/D/A", ("analytic_home_win_prob", "analytic_draw_prob", "analytic_away_win_prob")),
        ("MC H/D/A", ("sim_home_win_prob", "sim_draw_prob", "sim_away_win_prob")),
    ]
    if all(k in row for k in ("market_home_win_prob", "market_draw_prob", "market_away_win_prob")):
        prob_groups.append(
            ("market H/D/A", ("market_home_win_prob", "market_draw_prob", "market_away_win_prob"))
        )

    for label, keys in prob_groups:
        vals = [sf(row.get(k)) for k in keys]
        if all(v is not None for v in vals):
            if any(v < -EPS or v > 100.0 + EPS for v in vals):
                add(findings, "ERROR", fixture, "probabilities",
                    f"{label} contains probability outside 0-100: {vals}")
            if abs(sum(vals) - 100.0) > EPS:
                add(findings, "ERROR", fixture, "probabilities",
                    f"{label} sums to {sum(vals):.3f}, not 100.")

    # 4. Progressive lambda calibration arithmetic.
    rh = sf(row.get("raw_predicted_home_xg"))
    ra = sf(row.get("raw_predicted_away_xg"))
    hf = sf(row.get("fixture_calibration_home_factor"))
    af = sf(row.get("fixture_calibration_away_factor"))
    ph = sf(row.get("predicted_home_xg"))
    pa = sf(row.get("predicted_away_xg"))
    if None not in (rh, hf, ph) and abs(rh * hf - ph) > CALIBRATION_TOL:
        add(findings, "ERROR", fixture, "calibration",
            f"Home xG mismatch: raw {rh:.3f} × {hf:.3f} != final {ph:.3f}.")
    if None not in (ra, af, pa) and abs(ra * af - pa) > CALIBRATION_TOL:
        add(findings, "ERROR", fixture, "calibration",
            f"Away xG mismatch: raw {ra:.3f} × {af:.3f} != final {pa:.3f}.")

    # 5. Headline/result architecture.
    final_score_outcome = score_outcome(row.get("final_predicted_score"))
    rep = row.get("representative_outcome")
    leader = hda_leader(row)
    explicit_exception = bool(row.get("representative_is_explicit_double_chance_exception"))

    if final_score_outcome is None:
        add(findings, "ERROR", fixture, "headline", "final_predicted_score is invalid.")
    elif rep != final_score_outcome:
        add(findings, "ERROR", fixture, "headline",
            f"Headline score is {final_score_outcome}, representative_outcome is {rep}.")

    computed_exception = bool(rep == "draw" and leader is not None and leader != "draw")
    if explicit_exception != computed_exception:
        add(findings, "ERROR", fixture, "headline",
            f"Double-chance exception flag={explicit_exception}, expected {computed_exception}.")

    stored_matches = row.get("representative_matches_final_hda_leader")
    if leader is not None and isinstance(stored_matches, bool):
        expected_matches = rep == leader
        if stored_matches != expected_matches:
            add(findings, "ERROR", fixture, "headline",
                f"representative_matches_final_hda_leader={stored_matches}, expected {expected_matches}.")

    if leader is not None and rep != leader and not explicit_exception:
        add(findings, "ERROR", fixture, "headline",
            f"Representative outcome {rep} does not match H/D/A leader {leader} and is not an explicit exception.")

    if explicit_exception:
        if rep != "draw":
            add(findings, "ERROR", fixture, "headline",
                "Explicit double-chance exception is only valid for a draw headline.")
        else:
            add(findings, "INFO", fixture, "headline",
                f"Intentional draw exception: H/D/A leader is {leader}; reason={row.get('representative_reason')}.")

    # 6. Exact-score selector integrity.
    #
    # Score Distribution v4.2 is outcome-first: the calibrated H/D/A layer
    # fixes the representative outcome family, then an adaptive team-performance
    # profile may choose a score other than either engine's raw conditioned
    # top-1 cell. Therefore engine top-1 agreement is diagnostic only; it is no
    # longer a requirement that the headline equal one of those two cells.
    a_top = row.get("conditional_analytic_top1_score")
    s_top = row.get("conditional_sim_top1_score")
    selected = row.get("final_predicted_score")
    method = str(
        row.get("representative_score_method")
        or row.get("conditioned_score_selection_method", "")
    )

    expected_consensus = bool(a_top and s_top and a_top == s_top)
    stored_consensus = row.get("conditioned_engine_score_consensus")
    if isinstance(stored_consensus, bool) and stored_consensus != expected_consensus:
        add(findings, "ERROR", fixture, "exact_score",
            f"conditioned_engine_score_consensus={stored_consensus}, expected {expected_consensus}.")

    # The headline must belong to the representative H/D/A family.
    selected_outcome = score_outcome(selected)
    if selected_outcome is not None and rep in {"home", "draw", "away"} and selected_outcome != rep:
        add(findings, "ERROR", fixture, "exact_score",
            f"Headline {selected} is {selected_outcome}, outside representative outcome family {rep}.")

    # For the new adaptive selector, validate its own ranked candidate list.
    # The chosen score must be the first candidate produced by the selector,
    # and every diagnostic candidate must remain inside the same outcome family.
    if method.startswith("outcome_first_adaptive_team_performance"):
        candidates = row.get("representative_score_top_candidates")
        if not isinstance(candidates, list) or not candidates:
            add(findings, "ERROR", fixture, "exact_score",
                "Adaptive score selector is missing representative_score_top_candidates diagnostics.")
        else:
            top_score = candidates[0].get("score") if isinstance(candidates[0], dict) else None
            if top_score != selected:
                add(findings, "ERROR", fixture, "exact_score",
                    f"Adaptive selector headline {selected} does not match its ranked top candidate {top_score}.")
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                cand_score = candidate.get("score")
                cand_out = score_outcome(cand_score)
                declared_out = candidate.get("outcome")
                if cand_out is not None and cand_out != rep:
                    add(findings, "ERROR", fixture, "exact_score",
                        f"Adaptive candidate {cand_score} falls outside representative outcome family {rep}.")
                if declared_out in {"home", "draw", "away"} and declared_out != rep:
                    add(findings, "ERROR", fixture, "exact_score",
                        f"Adaptive candidate {cand_score} declares outcome {declared_out}, expected {rep}.")

    # Causally validated conditional-Poisson selector (GW10+).
    #
    # Responsibility: independently reconstruct the score selected by the
    # production selector from final xG and the fixed representative outcome.
    # Dependencies: poisson_conditional is also imported by predict_fixtures.py.
    # Effects: read-only structural checks; no mutation of predictions or gates.
    # This selector may LEGITIMATELY differ from both legacy conditioned-engine
    # leaders. Do not suppress other score-family or probability checks.
    elif method in ('validated_two_season_joint_mode', 'rounded_grid_xg_v1', 'recent_chance_score_v1',
                   'conditioned_chance_score_v1', 'conditioned_chance_score_v2') or (
        (row.get('fixture_market_reference') or {}).get('status') == 'fitted'
    ):
        # [KEYWORD: JOINT_SCORE_MODEL_AUDIT] Independently reconstruct the grid,
        # then verify all public marginals; a version label cannot waive checks.
        from models.fixture_strength import forecast, summarize
        from models.fixture_availability import rate_modifiers
        from models.fixture_market_reference import blend_reference, market_reference
        from models.fixture_score_calibration import SCORE_SELECTION, VERSION, apply_score_bands
        from models.fixture_score_calibration import (CHANCE_SELECTION, COMPONENT_VERSION,
            chance_history, recent_chances, improves, selection_method, venue_evidence, venue_grid)
        from utils.prediction_archive import utc_time
        import numpy as np
        try:
            grid = np.asarray(row.get('fixture_joint_score_grid'),dtype=float)
            if joint_model is None:
                raise ValueError('Missing validated production model')
            if grid.shape != (13,13) or not np.isfinite(grid).all() or (grid<0).any() or abs(grid.sum()-1)>1e-8:
                raise ValueError('Invalid or unnormalized joint score grid')
            rw = sf(row.get('fixture_model_rate_market_weight'))
            ow = sf(row.get('outcome_market_weight'))
            market_rates = [row.get('market_lam_h') or 0,row.get('market_lam_a') or 0]
            market_probs = [row.get(k) or 0 for k in ('market_home_win_prob','market_draw_prob','market_away_win_prob')]
            available = min(market_rates)>0 and sum(market_probs)>0
            available = row.get('fixture_legacy_market_eligible', available)
            modifiers = rate_modifiers(row.get('fixture_availability'),int(row['event']))
            if not np.allclose(row.get('fixture_availability_rate_modifiers',[1.,1.]),modifiers,atol=AVAILABILITY_JSON_TOL,rtol=0):
                raise ValueError('Availability modifiers differ from saved bounded inputs')
            market_fit = row.get('fixture_market_reference') or {}
            if market_fit.get('status') == 'fitted':
                reconstructed = market_reference(row, market_fit.get('forecast_cutoff'))
                if reconstructed['status'] != 'fitted' or not np.allclose(
                        reconstructed['rates'], market_fit['rates'], atol=1e-9, rtol=0):
                    raise ValueError('Goal-line rates do not match eligible archived quotes')
                freshness = float(market_fit['freshness'])
                if not .25 <= freshness <= 1.:
                    raise ValueError('Invalid goal-line quote freshness')
                expected, weight = blend_reference(
                    forecast(joint_model, home, away, rate_modifiers=modifiers),
                    reconstructed, rate_weight=joint_model['rate_weight'], freshness=freshness,
                )
                if not all(approx(v, weight, 1e-9) for v in (rw, ow, market_fit['applied_grid_weight'])):
                    raise ValueError('Market grid weight differs from reconstructed quote checks')
                unadjusted, _ = blend_reference(
                    forecast(joint_model, home, away), reconstructed,
                    rate_weight=joint_model['rate_weight'], freshness=freshness,
                )
            else:
                if abs(rw-(joint_model['rate_weight'] if available else 0))>1e-8 or abs(ow-(joint_model['outcome_weight'] if available else 0))>1e-8:
                    raise ValueError('Blend weights do not match validated recipe')
                expected = forecast(joint_model,home,away,market_rates if available else None,
                                    market_probs if available else None,rw,ow,rate_modifiers=modifiers)
                unadjusted = forecast(joint_model,home,away,market_rates if available else None,
                                      market_probs if available else None,rw,ow)
            selection = row.get('fixture_score_selection','outcome_conditioned')
            expected_selection = joint_model.get('score_selection','outcome_conditioned')
            context = None
            policy = row.get('fixture_score_band_policy') or {}
            if policy.get('version') == COMPONENT_VERSION:
                flags = policy['components']
                if (policy['holdout_fixtures'] < 60 or len(policy['holdout_gameweeks']) != 6
                        or not max(policy['holdout_gameweeks']) <= policy['training_through_gw'] < int(row['event'])
                        or policy['active'] != any(flags.values())
                        or flags['bands'] != bool(policy['factors'])):
                    raise ValueError('Invalid component validation')
                if policy['active'] and not improves(policy['validation']['candidate'], policy['validation']['baseline']):
                    raise ValueError('Selected components did not pass validation')
                guard = policy.get('three_goal_guard') or {}
                if guard.get('active') and (
                    flags != dict(bands=False, venue=False, rounding=False, form=True)
                    or guard['fixtures'] != policy['holdout_fixtures'] or guard['changed'] <= 0
                    or guard['candidate']['exact'] < guard['baseline']['exact']
                    or guard['candidate']['goal_error'] >= guard['baseline']['goal_error']
                ):
                    raise ValueError('Three-goal guard did not pass validation')
                if not np.allclose(row['fixture_pre_score_calibration_grid'], expected, atol=1e-10, rtol=0):
                    raise ValueError('Invalid component control grid')
                if flags['bands']:
                    expected = apply_score_bands(expected, policy['factors'])
                    unadjusted = apply_score_bands(unadjusted, policy['factors'])
                if flags['venue'] or flags['form']:
                    from models.fixture_strength import load_matches
                    if prior_matches is None:
                        prior_matches = load_matches(before_gw=int(row['event']))
                    args = (int(row['event']), utc_time(row['fixture_venue_cutoff']), row['home_team'], row['away_team'])
                    if flags['venue']:
                        evidence = venue_evidence(prior_matches, *args)
                        if evidence != row['fixture_venue_evidence']:
                            raise ValueError('Venue evidence mismatch')
                        expected = venue_grid(expected, evidence)
                        unadjusted = venue_grid(unadjusted, evidence)
                    if flags['form']:
                        if chances is None:
                            chances = chance_history('.', prior_matches)
                        context = recent_chances(chances, *args)
                        if context != row.get('fixture_chance_context'):
                            raise ValueError('Recent chance evidence mismatch')
                expected_selection = selection_method(policy, expected_selection, context)
            elif selection in (SCORE_SELECTION, CHANCE_SELECTION):
                policy = row.get('fixture_score_band_policy') or {}
                if (policy.get('version') != VERSION or policy.get('active') is not True
                        or not 0 < policy.get('training_through_gw', 99) < int(row['event'])
                        or policy.get('holdout_fixtures', 0) < 30):
                    raise ValueError('Missing causal validation for calibrated score bands')
                if not np.allclose(row['fixture_pre_score_calibration_grid'], expected, atol=1e-10, rtol=0):
                    raise ValueError('Archived score-band control does not match its reconstruction')
                expected = apply_score_bands(expected, policy['factors'])
                unadjusted = apply_score_bands(unadjusted, policy['factors'])
                if policy.get('venue', {}).get('active'):
                    from models.fixture_score_calibration import VENUE_VERSION, venue_evidence, venue_grid
                    from utils.prediction_archive import utc_time
                    check = policy['venue']
                    if prior_matches is None:
                        from models.fixture_strength import load_matches
                        prior_matches = load_matches(before_gw=int(row['event']))
                    if check['version'] != VENUE_VERSION or check['fixtures'] < 60 or max(check['weeks']) >= int(row['event']):
                        raise ValueError('Invalid venue validation window')
                    evidence = venue_evidence(prior_matches, int(row['event']), utc_time(row['fixture_venue_cutoff']),
                                              row['home_team'], row['away_team'])
                    if evidence != row['fixture_venue_evidence']:
                        raise ValueError('Venue inputs differ from completed matches')
                    expected = venue_grid(expected, evidence)
                    unadjusted = venue_grid(unadjusted, evidence)
                    if check.get('chance_selection', {}).get('active'):
                        if chances is None:
                            chances = chance_history('.', prior_matches)
                        context = recent_chances(chances, int(row['event']), utc_time(row['fixture_venue_cutoff']),
                                                 row['home_team'], row['away_team'])
                        if context != row.get('fixture_chance_context'):
                            raise ValueError('Recent xG inputs differ from completed matches')
                expected_selection = CHANCE_SELECTION if context is not None else SCORE_SELECTION
            if not np.allclose(grid,expected,atol=1e-10,rtol=0):
                raise ValueError('Archived grid differs from trained-model prediction')
            baseline = row.get('fixture_availability_baseline')
            if baseline is not None:
                if not np.allclose(baseline['joint_score_grid'],unadjusted,atol=1e-10,rtol=0):
                    raise ValueError('Saved no-availability comparison grid is inconsistent')
            if selection!=expected_selection:
                raise ValueError('Saved exact-score policy does not match the target model')
            stats = summarize(grid,score_selection=selection,chance_context=context)
            if selected != '-'.join(map(str,stats['score'])):
                raise ValueError('Headline does not match the declared joint-score selector')
            for field,value,tolerance in [
                ('predicted_home_xg',stats['home_xg'],.001),('predicted_away_xg',stats['away_xg'],.001),
                ('home_cs_prob',100*stats['home_cs'],.01),('away_cs_prob',100*stats['away_cs'],.01),
                ('home_expected_gc_penalty',stats['home_gc_penalty'],.0001),
                ('away_expected_gc_penalty',stats['away_gc_penalty'],.0001),
                ('final_confidence',100*stats['score_probability'],.01),
            ] + [(key,100*p,.01) for key,p in zip(('home_win_prob','draw_prob','away_win_prob'),stats['probs'])]:
                if not approx(row.get(field),value,tolerance):
                    raise ValueError('Joint distribution mismatch: '+field)
            if int(row.get('fixture_model_training_through_gw',99)) >= int(row['event']):
                raise ValueError('Target/future results in fitted model')
        except (TypeError,ValueError,KeyError) as exc:
            add(findings,'ERROR',fixture,'joint_model',str(exc))
    elif method == "causally_validated_conditional_poisson":
        from validate_scoreline_calibration import poisson_conditional

        home_xg = sf(row.get("predicted_home_xg"))
        away_xg = sf(row.get("predicted_away_xg"))
        if home_xg is None or away_xg is None or rep not in {"home", "draw", "away"}:
            add(findings, "ERROR", fixture, "exact_score",
                "Cannot validate Poisson scoreline: missing xG or representative outcome.")
        else:
            expected_score = poisson_conditional(home_xg, away_xg, rep)
            if expected_score is None:
                add(findings, "ERROR", fixture, "exact_score",
                    "Conditional-Poisson selector returned no valid scoreline.")
            elif selected != expected_score:
                add(findings, "ERROR", fixture, "exact_score",
                    f"Validated Poisson headline {selected}, expected {expected_score} "
                    f"from final xG ({home_xg:.3f}, {away_xg:.3f}) and outcome {rep}.")

    # Preserve the stricter legacy checks for historical selector methods.
    else:
        valid_candidates = {x for x in (a_top, s_top) if score_tuple(x) is not None}
        if valid_candidates and selected not in valid_candidates:
            add(findings, "ERROR", fixture, "exact_score",
                f"Headline {selected} is neither conditioned engine leader ({a_top}, {s_top}).")

        if expected_consensus and selected != a_top:
            add(findings, "ERROR", fixture, "exact_score",
                f"Both engines agree on {a_top}, but headline is {selected}.")

        if method == "engine_consensus" and not expected_consensus:
            add(findings, "ERROR", fixture, "exact_score",
                "Selection method says engine_consensus but conditioned leaders disagree.")
        if method.startswith("top2_") and expected_consensus:
            add(findings, "ERROR", fixture, "exact_score",
                "Selection method says top2 disagreement but conditioned leaders agree.")

    # Conditioned result family must itself match selected representative outcome.
    for prefix in ("conditional_analytic", "conditional_sim"):
        o = row.get(f"{prefix}_outcome")
        top = row.get(f"{prefix}_top1_score")
        top_out = score_outcome(top)
        if o in {"home", "draw", "away"} and o != rep:
            add(findings, "ERROR", fixture, "exact_score",
                f"{prefix}_outcome={o}, representative_outcome={rep}.")
        if top_out is not None and top_out != rep:
            add(findings, "ERROR", fixture, "exact_score",
                f"{prefix}_top1_score={top} belongs to {top_out}, not selected {rep}.")

    # 7. Market gating contract.
    alignment = row.get("market_form_alignment")
    mw = sf(row.get("outcome_market_weight"))
    modelw = sf(row.get("outcome_model_weight"))

    if None not in (mw, modelw) and abs((mw + modelw) - 1.0) > 0.002:
        add(findings, "ERROR", fixture, "market_gating",
            f"Outcome weights sum to {mw + modelw:.4f}, not 1.")

    expected_mw = {
        "aligned_full_market": FULL_MARKET_WEIGHT,
        "conflict_market_removed": 0.0,
        "form_neutral_reduced_market": REDUCED_MARKET_WEIGHT,
        "no_market": 0.0,
    }.get(alignment)
    if row.get('fixture_model_version') == 'two_season_poisson_ridge_v1' and joint_model is not None:
        rates = [row.get('market_lam_h') or 0,row.get('market_lam_a') or 0]
        market_mass = sum(row.get(k) or 0 for k in ('market_home_win_prob','market_draw_prob','market_away_win_prob'))
        available = row.get('fixture_legacy_market_eligible', min(rates)>0 and market_mass>0)
        market_fit = row.get('fixture_market_reference') or {}
        expected_mw = (sf(market_fit.get('applied_grid_weight')) if market_fit.get('status') == 'fitted'
                       else joint_model['outcome_weight'] if available else 0.0)
    # [KEYWORD: VALIDATED_MARKET_GATE_CONTRACT]
    # Preserve strict default weights. A learned weight is accepted only from a
    # causal, held-out-validated calibration payload and within semantic bounds.
    block = (calibration or {}).get('market_gate_calibration', {})
    regime = block.get('regimes', {}).get(alignment, {})
    past_gws = (calibration or {}).get('coverage', {}).get('gameweeks_evaluated', [])
    bounds = {'aligned_full_market':(.20,.55), 'form_neutral_reduced_market':(.05,.35),
              'conflict_market_removed':(.0,.15)}
    if (row.get('fixture_model_version') != 'two_season_poisson_ridge_v1'
            and block.get('active') and regime.get('active') and regime.get('validation', {}).get('passed')
            and block.get('promotion_policy') == 'earlier_gw_fit_later_gw_validation_v1'
            and past_gws and max(past_gws) < int(row.get('event', 0))):
        learned = sf(block.get('applied_weights', {}).get(alignment))
        low, high = bounds.get(alignment, (0.0,0.0))
        if learned is not None and low <= learned <= high:
            expected_mw = learned
    if expected_mw is not None and mw is not None and abs(mw - expected_mw) > 0.002:
        add(findings, "ERROR", fixture, "market_gating",
            f"{alignment} requires market weight {expected_mw:.2f}, got {mw:.3f}.")

    # Reconstruct alignment where market exists.
    form_dir = sf(row.get("current_result_form_direction"))
    form_auth = sf(row.get("current_result_form_authority"))
    market_dir = sf(row.get("market_result_direction"))
    if None not in (form_dir, form_auth, market_dir) and alignment != "no_market":
        informative_form = form_auth >= 0.40 and abs(form_dir) >= 0.08
        directional_market = abs(market_dir) >= 0.03
        if informative_form and directional_market:
            expected_alignment = (
                "aligned_full_market"
                if form_dir * market_dir > 0.0
                else "conflict_market_removed"
            )
        else:
            expected_alignment = "form_neutral_reduced_market"
        if alignment != expected_alignment:
            add(findings, "ERROR", fixture, "market_gating",
                f"Stored alignment={alignment}, reconstructed={expected_alignment}.")

    # 8. Defensive-factor semantics/range.
    for key in ("effective_home_conceding_factor", "effective_away_conceding_factor"):
        v = sf(row.get(key))
        if v is None:
            continue
        if not (CONCEDING_FACTOR_MIN - 0.001 <= v <= CONCEDING_FACTOR_MAX + 0.001):
            add(findings, "ERROR", fixture, "defence_factor",
                f"{key}={v:.4f} outside model clamp [{CONCEDING_FACTOR_MIN}, {CONCEDING_FACTOR_MAX}].")

    # 9. FDR audit aliases must match backward-compatible fields.
    alias_pairs = [
        ("home_model_fdr", "home_fixture_difficulty_model"),
        ("away_model_fdr", "away_fixture_difficulty_model"),
        ("home_effective_fdr", "home_fixture_difficulty_effective"),
        ("away_effective_fdr", "away_fixture_difficulty_effective"),
    ]
    for legacy, clear in alias_pairs:
        if legacy in row and clear in row and not approx(row.get(legacy), row.get(clear), ALIAS_TOL):
            add(findings, "ERROR", fixture, "fdr_alias",
                f"{legacy}={row.get(legacy)} != {clear}={row.get(clear)}.")

    for key in ("home_effective_fdr", "away_effective_fdr",
                "home_fixture_difficulty_effective", "away_fixture_difficulty_effective"):
        if key in row:
            v = sf(row.get(key))
            if v is not None and not (1.0 - 0.001 <= v <= 5.0 + 0.001):
                add(findings, "ERROR", fixture, "fdr_range",
                    f"{key}={v:.3f} outside effective FDR range 1-5.")

    # 10. FPL goals-conceded penalty expectation from final score grid.
    # These are positive deduction magnitudes for DEF/GKP and should always be
    # finite/non-negative. Values above ~2 are possible only in extremely high
    # scoring distributions, so flag them for inspection rather than failing.
    for key in ("home_expected_gc_penalty", "away_expected_gc_penalty"):
        v = sf(row.get(key))
        if v is None:
            add(findings, "ERROR", fixture, "gc_penalty", f"{key} is not finite.")
        elif v < 0.0:
            add(findings, "ERROR", fixture, "gc_penalty", f"{key} is negative ({v}).")
        elif v > 2.0:
            add(findings, "WARN", fixture, "gc_penalty",
                f"{key}={v:.3f} is unusually high; inspect the score distribution.")

    # 11. Confidence semantics.
    expected_label, selected_prob, expected_margin = expected_confidence_label(row)
    if expected_label is not None:
        if row.get("confidence_label") != expected_label:
            add(findings, "ERROR", fixture, "confidence",
                f"confidence_label={row.get('confidence_label')}, expected {expected_label}.")
        if not approx(row.get("outcome_confidence"), selected_prob, CONF_TOL):
            add(findings, "ERROR", fixture, "confidence",
                f"outcome_confidence={row.get('outcome_confidence')} != selected H/D/A probability {selected_prob:.2f}.")
        if not approx(row.get("outcome_confidence_margin"), expected_margin, CONF_TOL):
            add(findings, "ERROR", fixture, "confidence",
                f"outcome_confidence_margin={row.get('outcome_confidence_margin')} != {expected_margin:.2f}.")

    if row.get("confidence_basis") not in (None, "selected_hda_probability_plus_runner_up_margin"):
        add(findings, "WARN", fixture, "confidence",
            f"Unexpected confidence_basis={row.get('confidence_basis')}.")

    # final_confidence is exact-score probability; it should equal most_likely_prob.
    if "most_likely_prob" in row and not approx(
        row.get("final_confidence"), row.get("most_likely_prob"), CONF_TOL
    ):
        add(findings, "ERROR", fixture, "confidence",
            "final_confidence (exact-score probability) != most_likely_prob.")

    if row.get("most_likely_score") != row.get("final_predicted_score"):
        add(findings, "ERROR", fixture, "headline",
            "most_likely_score != final_predicted_score.")

    # 11. Legitimate source disagreements: report, don't fail.
    analytic_probs = [
        sf(row.get("analytic_home_win_prob")),
        sf(row.get("analytic_draw_prob")),
        sf(row.get("analytic_away_win_prob")),
    ]
    sim_probs = [
        sf(row.get("sim_home_win_prob")),
        sf(row.get("sim_draw_prob")),
        sf(row.get("sim_away_win_prob")),
    ]
    labels = ["home", "draw", "away"]
    if all(v is not None for v in analytic_probs) and all(v is not None for v in sim_probs):
        a_leader = labels[max(range(3), key=lambda i: analytic_probs[i])]
        s_leader = labels[max(range(3), key=lambda i: sim_probs[i])]
        if a_leader != s_leader:
            add(findings, "INFO", fixture, "engine_disagreement",
                f"Legitimate source disagreement: analytical={a_leader}, MC={s_leader}; final={leader}.")

    # 12. Raw score mode is allowed to differ from H/D/A family leader.
    # Only validate its syntax and stored outcome label.
    for raw_key, score_key in (
        ("raw_analytic_outcome", "analytic_most_likely_score"),
        ("raw_mc_outcome", "sim_top1_score"),
    ):
        if raw_key in row and score_key in row:
            computed = score_outcome(row.get(score_key))
            stored = row.get(raw_key)
            if computed is not None and stored != computed:
                add(findings, "ERROR", fixture, "raw_mode",
                    f"{raw_key}={stored}, but {score_key}={row.get(score_key)} implies {computed}.")

    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit FPL fixture-model output for structural mismatches.")
    parser.add_argument("--file", default="fpl_fixture_predictions.json",
                        help="Prediction JSON file (default: fpl_fixture_predictions.json)")
    parser.add_argument("--json-report", default=None,
                        help="Optional path to save machine-readable audit report.")
    parser.add_argument("--show-info", action="store_true",
                        help="Print informational engine-disagreement notes.")
    args = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        print(f"[AUDIT ERROR] File not found: {path}")
        return 2

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[AUDIT ERROR] Could not parse {path}: {exc}")
        return 2

    if not isinstance(data, list) or not data:
        print("[AUDIT ERROR] Prediction file must contain a non-empty JSON list.")
        return 2

    all_findings: list[Finding] = []
    calibration_path = path.parent / 'fixture_model_calibration.json'
    calibration = json.loads(calibration_path.read_text(encoding='utf-8')) if calibration_path.exists() else {}
    joint_models = {}
    if any(r.get('fixture_model_version') == 'two_season_poisson_ridge_v1' for r in data):
        from models.fixture_production import runtime_model
        joint_models = {int(r['event']):runtime_model(int(r['event']),path.parent) for r in data}
    prior_matches = None
    chances = None
    if any(r.get('fixture_venue_evidence') or r.get('fixture_chance_context') for r in data):
        from models.fixture_strength import load_matches
        prior_matches = load_matches(path.parent, before_gw=max(int(r['event']) for r in data))
        from models.fixture_score_calibration import chance_history
        chances = chance_history(path.parent, prior_matches)
    for i, row in enumerate(data):
        if not isinstance(row, dict):
            all_findings.append(Finding("ERROR", f"row {i}", "schema", "Row is not a JSON object."))
            continue
        all_findings.extend(audit_row(row, i, calibration,joint_models.get(int(row['event'])), prior_matches, chances))

    errors = [f for f in all_findings if f.severity == "ERROR"]
    warnings = [f for f in all_findings if f.severity == "WARN"]
    infos = [f for f in all_findings if f.severity == "INFO"]

    gw_values = sorted({r.get("event") for r in data if isinstance(r, dict) and r.get("event") is not None})

    print("=" * 78)
    print("FIXTURE MODEL STRUCTURAL AUDIT")
    print(f"File: {path}")
    print(f"Fixtures: {len(data)} | Gameweek(s): {gw_values}")
    print("=" * 78)

    if errors:
        print(f"\nERRORS ({len(errors)})")
        for f in errors:
            print(f"[ERROR] {f.fixture} | {f.check} | {f.message}")

    if warnings:
        print(f"\nWARNINGS ({len(warnings)})")
        for f in warnings:
            print(f"[WARN]  {f.fixture} | {f.check} | {f.message}")

    if args.show_info and infos:
        print(f"\nINFO ({len(infos)})")
        for f in infos:
            print(f"[INFO]  {f.fixture} | {f.check} | {f.message}")

    print("\n" + "-" * 78)
    if errors:
        print(f"[FAIL] {len(errors)} structural error(s), {len(warnings)} warning(s), {len(infos)} info note(s).")
        print("Do NOT trust/export this fixture run until the ERROR items are resolved.")
    else:
        print(f"[PASS] 0 structural errors | {len(warnings)} warning(s) | {len(infos)} info note(s).")
        print("The prediction file is internally coherent under the current fixture-model contract.")
        print("This validates implementation consistency, not whether the football prediction will be correct.")
    print("-" * 78)

    if args.json_report:
        report = {
            "source_file": str(path),
            "fixtures": len(data),
            "gameweeks": gw_values,
            "passed": not errors,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "info_count": len(infos),
            "findings": [asdict(f) for f in all_findings],
        }
        Path(args.json_report).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved audit report: {args.json_report}")

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
