import unittest
from unittest.mock import patch
from utils.chip_transfer_plan import build_chip_transfer_plan


class ChipPlanTests(unittest.TestCase):
    def setUp(self):
        self.squad = [dict(id=i, element_type=pos) for i, pos in enumerate([1]*2+[2]*5+[3]*5+[4]*3)]

    @patch('utils.chip_transfer_plan.compute_model_optimal_target')
    def test_free_hit_one_week_and_tenths_budget(self, solve):
        solve.return_value = ({'result': {'squad': self.squad, 'squad_cost': 99.0}, 'gws': [11]}, None)
        plan = build_chip_transfer_plan(self.squad, [11, 12, 13], 'Free Hit', 100.6)
        solve.assert_called_once_with(11, 11, budget=1006)
        self.assertEqual(plan['remaining_m'], 1.6)
        self.assertEqual(plan['changes'], [])

    @patch('utils.chip_transfer_plan.compute_model_optimal_target')
    def test_wildcard_full_horizon_and_position_changes(self, solve):
        replacement = [dict(p) for p in self.squad]
        replacement[3]['id'] = 100
        solve.return_value = ({'result': {'squad': replacement, 'squad_cost': 100.6}, 'gws': list(range(11, 16))}, None)
        plan = build_chip_transfer_plan(self.squad, list(range(11, 16)), 'Wildcard', 100.6)
        solve.assert_called_once_with(11, 15, budget=1006)
        self.assertEqual([(a['id'], b['id']) for a, b in plan['changes']], [(3, 100)])
        self.assertEqual(self.squad[3]['id'], 3)

    def test_incomplete_squad_rejected(self):
        with self.assertRaises(ValueError):
            build_chip_transfer_plan(self.squad[:-1], [11], 'Wildcard', 100)
