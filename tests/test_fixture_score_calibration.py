import unittest
from datetime import datetime, timezone

import numpy as np

from models.fixture_score_calibration import SCORE_SELECTION, apply_score_bands, score_bands
from models.fixture_strength import score_grid, summarize
from models.fixture_score_calibration import venue_grid, venue_evidence, validate_components
from models.fixture_score_calibration import (
    CHANCE_SELECTION, FORM_SELECTION, GUARDED_FORM_SELECTION, recent_chances, selection_method, improves,
)


class FixtureScoreCalibrationTests(unittest.TestCase):
    def test_three_goal_guard_preserves_the_grid_and_supported_upgrades(self):
        context = [[2., 1.6], [1., 2.]]
        grid = score_grid(2., 1.1)
        grid[3, 1] = .55 * grid[2, 1]
        grid /= grid.sum()
        for reverse in (False, True):
            candidate = grid.T if reverse else grid
            form = context[::-1] if reverse else context
            old = summarize(candidate, score_selection=FORM_SELECTION, chance_context=form)
            new = summarize(candidate, score_selection=GUARDED_FORM_SELECTION, chance_context=form)
            self.assertEqual(old['score'], [1, 3] if reverse else [3, 1])
            self.assertEqual(new['score'], [1, 2] if reverse else [2, 1])
            for key in ('probs', 'home_xg', 'away_xg', 'home_cs', 'away_cs'):
                self.assertEqual(old[key], new[key])
        supported = summarize(score_grid(2.1, 1.1), score_selection=GUARDED_FORM_SELECTION,
                              chance_context=context)
        self.assertEqual(supported['score'], [3, 1])

    def test_form_does_not_require_rounding_venue_or_bands(self):
        policy = dict(components=dict(form=True, rounding=False, venue=False, bands=False))
        context = [[2., .8], [1., 2.]]
        method = selection_method(policy, 'outcome_conditioned', context)
        self.assertEqual(method, FORM_SELECTION)
        self.assertEqual(selection_method(policy, 'outcome_conditioned', None), 'outcome_conditioned')
        grid = score_grid(2.2, 1.1)
        control = summarize(grid)
        self.assertEqual(control['score'], [2, 1])
        result = summarize(grid, score_selection=method, chance_context=context)
        self.assertEqual(result['score'], [3, 0])
        self.assertEqual(result['top_scores'][0]['score'], '3-0')
        for field in ('home_xg', 'away_xg', 'home_cs', 'away_cs', 'probs'):
            self.assertEqual(result[field], control[field])
        grid = score_grid(1.32, 1.12)
        self.assertEqual(summarize(grid, score_selection=method, chance_context=context)['score'],
                         summarize(grid)['score'])

    def test_more_exacts_cannot_hide_regressions(self):
        baseline = dict(exact=6, outcomes=29, recent_exact=3, recent_outcomes=17,
                        clean_hits=9, clean_calls=31, xg_error=31., score_loss=175., outcome_loss=62.)
        better = dict(baseline, exact=8, clean_hits=10, clean_calls=32)
        self.assertTrue(improves(better, baseline))
        for field, value in [('xg_error', 32.), ('outcomes', 28), ('clean_hits', 8),
                             ('clean_calls', 40), ('recent_outcomes', 16), ('score_loss', 176.)]:
            self.assertFalse(improves({**better, field: value}, baseline))

    def test_recent_chance_selection_preserves_grid_and_outcome(self):
        grid = score_grid(1.9, 1.1)
        for context, score in [([[2., .8], [1., 2.]], [3, 0]),
                               ([[2., 1.6], [.9, 2.]], [3, 1]),
                               ([[1.4, .8], [1., 2.]], [2, 0]),
                               (None, [2, 1])]:
            for reverse in (False, True):
                g = grid.T if reverse else grid
                ctx = context[::-1] if reverse and context else context
                stats = summarize(g, score_selection=CHANCE_SELECTION, chance_context=ctx)
                self.assertEqual(stats['score'], score[::-1] if reverse else score)
                self.assertEqual(stats['score_probability'], g[tuple(stats['score'])])
                self.assertEqual(stats['probs'], summarize(g)['probs'])
        weak = score_grid(1.51, 1.48)
        self.assertEqual(summarize(weak, score_selection=CHANCE_SELECTION,
                                   chance_context=[[2., .8], [.9, 2.]])['score'], [2, 1])

    def test_chance_window_needs_five_known_matches_in_correct_orientation(self):
        cutoff = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
        games = [dict(home='leeds', away='everton', gw=i, date=f'2026-12-{i:02d}T10:00:00Z',
                      hg=2., ag=.8, has_xg=True) for i in range(1, 7)]
        self.assertEqual(recent_chances(games, 6, cutoff, 'Everton', 'Leeds'), [[.8, 2.], [2., .8]])
        games[4]['has_xg'] = False
        self.assertIsNone(recent_chances(games, 6, cutoff, 'Everton', 'Leeds'))
        self.assertIsNone(recent_chances(games, 5, cutoff, 'Everton', 'Leeds'))

    def test_venue_counts_once_and_only_known_same_season_results(self):
        cutoff = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
        match = dict(season=1, gw=15, date='2026-12-19T12:00:00Z',
                     home='everton', away='leeds', hg=2, ag=1)
        matches = [match, dict(match, season=0), dict(match, gw=17),
                   dict(match, date='2026-12-20T11:00:00Z'),
                   dict(match, home='leeds', away='everton'),
                   dict(match, home='chelsea'), dict(match, away='arsenal')]
        evidence = venue_evidence(matches, 17, cutoff, 'Everton', 'Leeds')
        self.assertEqual(evidence, dict(matches=3, home_goals=6, away_goals=3))

    def test_venue_tilt_is_normalized_and_symmetric(self):
        g = score_grid(1.5, 1.4)
        self.assertIs(venue_grid(g, dict(matches=0)), g)
        q = venue_grid(g, dict(matches=10, home_goals=22, away_goals=8))
        self.assertAlmostEqual(q.sum(), 1)
        self.assertGreater(summarize(q)['home_xg'], summarize(g)['home_xg'])
        self.assertLess(summarize(q)['away_xg'], summarize(g)['away_xg'])
        np.testing.assert_allclose(q.T, venue_grid(g.T, dict(matches=10, home_goals=8, away_goals=22)))

    def test_no_activation_for_equal_results(self):
        cutoff = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
        grid = score_grid(2.1, 1.2)
        rows = [(w, cutoff, grid, (1, 1), (2, 1), cutoff, 'Everton', 'Leeds')
                for w in range(1, 7) for _ in range(10)]
        self.assertFalse(validate_components(rows, list(range(1, 7)), [], [])['active'])

    def test_form_can_qualify_by_itself(self):
        from unittest.mock import patch
        cutoff = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
        grid = score_grid(2.2, 1.1)
        rows = [(w, cutoff, grid, (3, 0), (2, 1), cutoff, 'Everton', 'Leeds')
                for w in range(1, 7) for _ in range(10)]
        with patch('models.fixture_score_calibration.recent_chances', return_value=[[2., .8], [1., 2.]]):
            policy = validate_components(rows, list(range(1, 7)), [], [])
        self.assertEqual(policy['components'], dict(bands=False, venue=False, rounding=False, form=True))

    def test_bands_cover_draws_and_wide_results_without_losing_mass(self):
        grid = score_grid(1.6, 1.4)
        np.testing.assert_array_equal(sum(score_bands(grid.shape)), np.ones(grid.shape))
        updated = apply_score_bands(grid, [1, 1, 1.4, .6, 1, 1, .9])
        self.assertAlmostEqual(updated.sum(), 1)
        self.assertGreater(updated[2, 2] / updated[1, 0], grid[2, 2] / grid[1, 0])
        np.testing.assert_allclose(apply_score_bands(grid, [1] * 7), grid)

    def test_calibrated_headline_supports_draws_and_wider_scores(self):
        cases = [(1.3, 1.1, [1, 1]), (2.8, .3, [3, 0]), (1.9, 1.75, [2, 2])]
        for home, away, score in cases:
            with self.subTest(home=home, away=away):
                grid = score_grid(home, away)
                stats = summarize(grid, score_selection=SCORE_SELECTION)
                self.assertEqual(stats['score'], score)
                self.assertEqual(stats['score_probability'], grid[tuple(score)])
                self.assertEqual(stats['probs'], summarize(grid)['probs'])
