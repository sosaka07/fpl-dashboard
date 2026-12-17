import unittest
from unittest.mock import patch

from utils.scoreline_lineup import solve_scoreline_lineup


class ScorelineLineupTests(unittest.TestCase):
    def test_published_clean_sheets_change_scenario_points_only(self):
        players = [
            {
                "team_name": team,
                "gw_xp_map": {"GW16": xp},
                "optimizer_gw_xp_map": {"GW16": xp},
                "fixture_cs_prob_by_gw": {"GW16": 40.0},
                "xp_components_by_gw": {"GW16": {"clean_sheet": 1.4, "defcon": 0.5}},
            }
            for team, xp in (("Arsenal", 4.5), ("Bournemouth", 5.0))
        ]
        fixtures = [
            {"event": 16, "home_team": "Arsenal", "away_team": "Man Utd",
             "final_predicted_score": "2-0", "most_likely_score": "1-1"},
            {"event": 16, "home_team": "Bournemouth", "away_team": "Coventry City",
             "final_predicted_score": "2-1"},
        ]
        with patch("utils.scoreline_lineup.solve_joint_squad_and_xi") as optimize:
            solve_scoreline_lineup(players, fixtures, 16, 1000)
        arsenal, bournemouth = optimize.call_args.args[0]
        self.assertEqual(arsenal["gw_xp_map"]["GW16"], 6.6)
        self.assertEqual(bournemouth["gw_xp_map"]["GW16"], 3.6)
        self.assertEqual(arsenal["xp_components_by_gw"]["GW16"]["defcon"], 0.5)
        self.assertEqual(players[0]["gw_xp_map"]["GW16"], 4.5)

    def test_missing_score_does_not_produce_a_partial_scenario(self):
        fixture = {"event": 16, "home_team": "Arsenal", "away_team": "Man Utd"}
        with patch("utils.scoreline_lineup.solve_joint_squad_and_xi") as optimize:
            result, error = solve_scoreline_lineup([], [fixture], 16, 1000)
        self.assertIsNone(result)
        self.assertIn("missing", error)
        optimize.assert_not_called()
