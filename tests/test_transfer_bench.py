import unittest
from utils.transfer_bench import refine_bench


def player(i, price, points, pos=2, club=None):
    return dict(id=i, web_name=str(i), element_type=pos, team_id=club or i,
                status="a", price=price, points=points)


class BenchTest(unittest.TestCase):
    def setUp(self):
        self.old = player(1, 4, [1, 1])
        self.new = player(2, 4.5, [2, 2])
        self.starter = player(3, 6, [4, 4])
        self.out = player(4, 5, [1, 2])
        self.keeper = player(5, 6, [2, 2], 1)
        self.route = [dict(gw=i, transfers=[], squad=[self.starter, self.old, self.keeper],
                           bank_before=1, bank_after=1, ft_remaining_after_moves=1)
                      for i in range(2)]
        self.route[0]["transfers"] = [{"in": self.old, "out": self.out, "paid": False}]

    def run_plan(self, *pool):
        def lineup(squad, g, _):
            top = max(squad, key=lambda p: p["points"][g])
            return dict(xi=[top], captain=top)
        return refine_bench(self.route, [self.out, self.keeper, self.starter], pool, lineup,
                            lambda p, g: p["points"][g], lambda p: p["price"], lambda p: 80, 5)

    def test_funding_move_in_hit_preserves_paid_move(self):
        paid = {"in": self.starter, "out": player(9, 6, [0, 0]), "paid": True}
        self.route[0]["transfers"].append(paid)
        a, b = self.run_plan(self.new)
        self.assertEqual(a["transfers"][1], paid)
        self.assertIn("(-4)", a["description"])
        self.assertEqual((a["bank_after"], b["bank_before"], b["bank_after"]), (.5, .5, .5))
        self.assertEqual(self.route[0]["transfers"][0]["in"], self.old)

    def test_free_and_later_budget(self):
        self.assertIn(self.new, self.run_plan(self.new)[1]["squad"])
        self.route[1]["bank_after"] = .4
        self.assertIn(self.old, self.run_plan(self.new)[1]["squad"])

    def test_future_starter_and_club_limit(self):
        self.new["points"][1] = 5
        self.assertIn(self.old, self.run_plan(self.new)[0]["squad"])
        self.new["points"][1] = 3
        self.route[1]["squad"].extend(player(i, 4, [0, 0], club=2) for i in range(7, 10))
        self.assertIn(self.old, self.run_plan(self.new)[0]["squad"])

    def test_keeper_warning_does_not_spend_future_ft(self):
        self.route[1]["ft_remaining_after_moves"] = 0
        a, b = self.run_plan(player(6, 4.5, [3, 3], 1))
        self.assertIn("1.5m", a["keeper_funding"])
        self.assertIn("extra hit", a["keeper_funding"])
        self.assertEqual(b, self.route[1])
