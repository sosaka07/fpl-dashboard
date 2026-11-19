import copy
import unittest

from transfer_views.buy_monitor_sell_avoid import _ranked_market_rows


class MarketBoardPresentationTests(unittest.TestCase):
    def test_search_pin_preserves_other_ranks_and_source_rows(self):
        rows = [{'player': {'id': n, 'web_name': 'Player'}, 'horizon_xp': 40-n}
                for n in (1, 2, 3, 4)]
        original = copy.deepcopy(rows)
        result = _ranked_market_rows(rows, searched_id='3', searched_rank=12)
        self.assertEqual([r['player']['id'] for r in result], [3, 1, 2, 4])
        self.assertEqual([r['_true_rank'] for r in result], [12, 1, 2, 4])
        self.assertEqual(rows, original)

    def test_missing_search_hit_does_not_drop_any_players(self):
        rows = [{'player': {'id': 1}}, {'player': {'element': 2}}]
        result = _ranked_market_rows(rows, searched_id='99')
        self.assertEqual([r['_true_rank'] for r in result], [1, 2])
        self.assertEqual(len(result), 2)
