import unittest

from utils.fixture_confidence import (
    fixture_confidence, history_outcome_display, history_outcome_result, most_likely_exact_score, percent,
)


class FixtureConfidenceTests(unittest.TestCase):
    def test_exported_confidence_matches_audit_at_rounding_boundaries(self):
        from audit_fixture_model import expected_confidence_label
        from models.fixture_production import _published_confidence

        for probs, outcome, expected in [
            ((.5499699151, .23546, .2145700849), 'home', 'High'),
            ((.54994, .23546, .21460), 'home', 'Medium'),
            ((.11, .19004, .69996), 'away', 'Very High'),
            ((.40006, .32009, .27985), 'home', 'Medium'),
            ((.41, .40, .19), 'draw', 'Low'),
        ]:
            with self.subTest(probs=probs):
                hp, dp, ap = [round(100 * p, 2) for p in probs]
                label, margin = _published_confidence(probs, outcome)
                audit, _, gap = expected_confidence_label(dict(
                    home_win_prob=hp, draw_prob=dp, away_win_prob=ap,
                    representative_outcome=outcome))
                self.assertEqual(label, expected)
                self.assertEqual((label, margin), (audit, gap))

    def test_joint_mode_can_disagree_with_the_issued_score(self):
        row = dict(final_predicted_score='1-0',
                   fixture_joint_score_grid=[[.05, .10], [.25, .30], [.20, .10]])
        self.assertEqual(most_likely_exact_score(row), ('1-1', 30.0))
        self.assertEqual(row['final_predicted_score'], '1-0')
        self.assertEqual(most_likely_exact_score({'fixture_joint_score_grid': [[.5, .5]]}),
                         ('0-0 / 0-1', 50.0))
        for grid in (None, [], [[.5], []], [[float('nan')]], [[.7]]):
            self.assertIsNone(most_likely_exact_score({'fixture_joint_score_grid': grid}))

    def prediction(self, h=48, d=28, a=24):
        return dict(home_win_prob=h, draw_prob=d, away_win_prob=a,
                    final_predicted_score='1-1', final_confidence=11)

    def test_outcome_is_independent_of_exact_score_and_double_chance(self):
        result = fixture_confidence(self.prediction(), 'Home', 'Away')
        self.assertEqual(result['label'], 'Home win')
        self.assertEqual(result['probability'], 48)
        self.assertEqual(result['other'], 52)
        self.assertIsNone(result['correct'])
        self.assertIsNone(result['brier'])

    def test_history_draw_summary_uses_saved_combined_probability(self):
        cases = (
            (self.prediction(39.23, 32.53, 28.24), ('Home win or draw', '71.8%')),
            (self.prediction(25, 30, 45), ('Away win or draw', '75.0%')),
            (self.prediction(25, 50, 25), ('Draw', '50.0%')),
            (dict(self.prediction(), final_predicted_score='2-1'), ('Home win', '48.0%')),
            (self.prediction(None, 30, 20), ('Unavailable', '—')),
        )
        for prediction, expected in cases:
            with self.subTest(prediction=prediction):
                confidence = fixture_confidence(prediction, 'Home', 'Away')
                label, probability = history_outcome_display(prediction, confidence, 'Home', 'Away')
                self.assertEqual((label, percent(probability)), expected)

    def test_history_grades_the_displayed_prediction(self):
        for probs, score, expected in [
            ((29.38, 27.85, 42.77), '2-2', [False, True, True, None]),
            ((39.23, 32.53, 28.24), '1-1', [True, True, False, None]),
            ((29.38, 27.85, 42.77), '1-2', [False, False, True, None]),
            ((25, 50, 25), '1-1', [False, True, False, None]),
            ((None, 30, 20), '1-1', [None]*4),
        ]:
            pred = dict(self.prediction(*probs), final_predicted_score=score)
            for result, correct in zip([(2, 0), (1, 1), (1, 3), None], expected):
                actual = result and dict(home_goals=result[0], away_goals=result[1])
                confidence = fixture_confidence(pred, 'Home', 'Away', actual)
                self.assertIs(history_outcome_result(pred, confidence, 'Home', 'Away')[2], correct)

    def test_draw_actual_scores_the_saved_distribution(self):
        source = self.prediction()
        result = fixture_confidence(source, 'Home', 'Away', dict(home_goals=1, away_goals=1))
        self.assertEqual(result['actual_label'], 'Draw')
        self.assertEqual(result['actual_probability'], 28)
        self.assertFalse(result['correct'])
        self.assertAlmostEqual(result['brier'], (.48**2 + .72**2 + .24**2) / 3)
        self.assertEqual(source, self.prediction())

    def test_correct_away_outcome(self):
        result = fixture_confidence(self.prediction(10, 20, 70), 'Home', 'Away',
                                    dict(home_goals=0, away_goals=2))
        self.assertTrue(result['correct'])
        self.assertEqual(result['actual_probability'], 70)

    def test_missing_and_invalid_legacy_values_stay_unknown(self):
        for values in ((None, 30, 20), (float('nan'), 30, 20), (-1, 51, 50),
                       (0.5, 0.3, 0.2), (50, 30, 30)):
            with self.subTest(values=values):
                result = fixture_confidence(self.prediction(*values), 'Home', 'Away',
                                            dict(home_goals=0, away_goals=0))
                self.assertEqual(result['actual_label'], 'Draw')
                self.assertIsNone(result['probability'])
                self.assertIsNone(result['correct'])
                self.assertIsNone(result['brier'])

    def test_tie_does_not_invent_a_unique_favourite(self):
        result = fixture_confidence(self.prediction(40, 20, 40), 'Home', 'Away',
                                    dict(home_goals=2, away_goals=0))
        self.assertIn('Joint favourites', result['label'])
        self.assertIsNone(result['correct'])
        self.assertIsNotNone(result['brier'])

    def test_probability_formatting_handles_zero_and_unknown(self):
        self.assertEqual(percent(0), '0.0%')
        self.assertEqual(percent('51.27'), '51.3%')
        for value in (None, 'bad', float('inf'), -1, 101):
            self.assertEqual(percent(value), '—')
