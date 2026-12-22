from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.stats import poisson

from models.fixture_market_reference import blend_reference, fair_probabilities, fit_goal_lines, market_reference
from models.fixture_production import apply_model, runtime_model
from models.fixture_strength import score_grid
from odds_calibration import asian_bet_profit


def test_note_example_uses_total_and_handicap_without_winner_odds():
    home, away = fit_goal_lines((4.5, 1 / .51, 1 / .50), (-2.5, 1 / .54, 1 / .47))
    grid = score_grid(home, away, max_goals=20)
    assert np.allclose([home, away], [3.74, .95], atol=.02)
    assert abs(poisson.sf(4, home + away) - 51 / 101) < 1e-10
    assert abs(np.tril(grid, -3).sum() - 54 / 101) < 1e-10


def test_fit_preserves_integer_pushes_and_quarter_line_settlement():
    home, away = 1.7, 1.14
    grid = score_grid(home, away, max_goals=20)
    goals = np.arange(21)
    margins = goals[:, None] - goals
    totals = goals[:, None] + goals

    def prices(metric, line, side):
        unit_return = np.vectorize(lambda g: asian_bet_profit(g, line, 2, side))(metric)
        # Half-win or half-loss on a split line contributes half a settled stake.
        wins = (grid * np.maximum(unit_return, 0)).sum()
        losses = (grid * np.maximum(-unit_return, 0)).sum()
        return (1 + losses / wins) / 1.04, (1 + wins / losses) / 1.04

    assert np.allclose(
        fit_goal_lines((3., *prices(totals, 3., "over")), (-.25, *prices(margins, -.25, "team"))),
        (home, away), atol=1e-8,
    )


def test_reference_rejects_future_and_mismatched_quotes_and_keeps_winner_held_out():
    cutoff = datetime(2026, 12, 19, 12, tzinfo=timezone.utc)
    sharp = {
        "key": "book", "last_update": "2026-12-19T11:00:00Z",
        "totals_lines": [{"name": "Over", "point": 4.5, "price": 1 / .51},
                         {"name": "Under", "point": 4.5, "price": 1 / .50}],
        "spreads_lines": [{"name": "Home", "point": -2.5, "price": 1 / .54},
                          {"name": "Away", "point": 2.5, "price": 1 / .47}],
        "raw_h2h_odds": {"Home": 1 / .88, "Draw": 1 / .08, "Away": 1 / .06},
    }
    record = {"home_team": "Home", "away_team": "Away", "kickoff_time": "2026-12-19T14:00:00Z"}
    fitted = market_reference({**record, "bookmaker_breakdown": [sharp]}, cutoff)
    assert fitted["status"] == "fitted"
    assert fitted["max_1x2_gap"] < .02
    assert market_reference({**record, "bookmaker_breakdown": [
        {**sharp, "last_update": "2026-12-19T13:00:00Z"},
        {**sharp, "spreads_lines": [sharp["spreads_lines"][0],
                                   {**sharp["spreads_lines"][1], "point": 1.5}]},
    ]}, cutoff)["status"] == "no_paired_goal_lines"
    disagreeing = market_reference({**record, "bookmaker_breakdown": [
        {**sharp, "raw_h2h_odds": {"Home": 3, "Draw": 3, "Away": 2}},
    ]}, cutoff)
    assert disagreeing["rates"] == fitted["rates"]
    football = score_grid(2.2, .9, rho=-.06)
    grid, weight = blend_reference(football, fitted, rate_weight=.4, freshness=1.)
    assert 0 < weight <= .175
    assert np.isclose(grid.sum(), 1)
    grid, weight = blend_reference(football, disagreeing, rate_weight=.4, freshness=1.)
    assert weight == 0
    assert np.array_equal(grid, football)


def test_all_margin_removal_methods_produce_a_complete_distribution():
    for method in ("proportional", "power", "shin"):
        normalized = fair_probabilities([1.85, 3.75, 4.20], method)
        assert np.isclose(normalized.sum(), 1)
        assert normalized[0] > normalized[1] > normalized[2]


def test_production_passes_the_pipeline_audit_with_paired_quotes():
    from audit_fixture_model import audit_row

    archived = json.loads(Path('fpl_fixture_predictions.json').read_text(encoding='utf-8'))[0]
    source = dict(archived.get('legacy_fixture_forecast', archived))
    source['fixture_market_home_name'] = source['home_team']
    source['fixture_market_away_name'] = source['away_team']
    now = datetime.now(timezone.utc)
    source['kickoff_time'] = (now + timedelta(hours=2)).isoformat()
    quote_time = (now - timedelta(hours=1)).isoformat()
    source['fixture_market_bookmaker_inputs'] = [{
        'key': 'test-book', 'last_update': quote_time,
        'totals_lines': [{'name': 'Over', 'point': 2.5, 'price': 1.9},
                         {'name': 'Under', 'point': 2.5, 'price': 1.9}],
        'spreads_lines': [{'name': source['home_team'], 'point': -.5, 'price': 1.9},
                          {'name': source['away_team'], 'point': .5, 'price': 1.9}],
        'raw_h2h_odds': {source['home_team']: 1.92, 'Draw': 3.7, source['away_team']: 4.2},
    }]
    gw = int(source['event'])
    model = runtime_model(gw)
    with patch('models.fixture_production.runtime_model', return_value=model), patch(
            'models.fixture_production.prepare_shadow', return_value=(None, 'test')):
        row = apply_model([source], gw)[0]
    assert row['fixture_market_reference']['applied_grid_weight'] > 0
    assert row['score_distribution_family'] == 'football_dc_and_goal_lines_poisson_grid'
    assert not [finding for finding in audit_row(row, 0, {}, model) if finding.severity == 'ERROR']
    row['fixture_joint_score_grid'][0][0] += .01
    assert any(f.severity == 'ERROR' for f in audit_row(row, 0, {}, model))


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(test) for name, test in globals().items()
                              if name.startswith("test_"))
