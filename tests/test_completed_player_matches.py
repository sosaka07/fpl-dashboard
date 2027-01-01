import unittest

from fetch_fpl_data import completed_fixture_ids, completed_player_matches


class CompletedPlayerMatchesTests(unittest.TestCase):
    def test_refresh_adds_only_finished_legs_including_unused_subs(self):
        fixtures = [dict(id=1, finished=True), dict(id=2, started=True),
                    dict(id=3, started=False)]
        rows = [dict(fixture=1, round=18, minutes=90),
                dict(fixture=2, round=19, minutes=72),
                dict(fixture=3, round=19, minutes=0)]

        def refresh():
            return list(completed_player_matches(rows, completed_fixture_ids(fixtures)))

        self.assertEqual(refresh(), rows[:1])
        fixtures[1].update(finished_provisional=True)
        self.assertEqual(refresh(), rows[:2])
        fixtures[2].update(started=True, finished=True)
        self.assertEqual(refresh(), rows)

    def test_unknown_matches_are_not_results(self):
        self.assertEqual(list(completed_player_matches([{}, dict(fixture=99)], {1})), [])
