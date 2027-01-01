"""Projected-points protection, legal squads and captaincy consistency."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils.shared_team_optimizer import (compute_model_optimal_target,horizon_weights,load_all_players,solve_joint_squad_and_xi,
    involvement_selection_bonus,choose_model_captain,CAPTAIN_NEAR_TIE_XP,BALANCED_HORIZON_TOLERANCE_PER_GW)
from utils import model_target_registry as registry
from utils.shared_team_optimizer import close_call_profile, close_call_selection_values
from utils.matchup_context import opponent_defence, defensive_records


class MultiweekSelectionTests(unittest.TestCase):
    def test_tie_band_counts_only_rotated_starters(self):
        from utils.shared_team_optimizer import _choose_rotated_squad
        plans = [(str(i), [dict(id=i, total_points=points, xp=xp),
                           dict(id=10+i, total_points=reserve)])
                 for i, (xp, points, reserve) in enumerate(
                     [(5, 50, 200), (4.75, 80, 0), (4.74, 90, 0)])]
        def project(team, gw):
            return dict(xi=team[:1], total_xp=team[0]['xp'])
        with patch('utils.shared_team_optimizer.weekly_lineup_projection', project), \
             patch('utils.shared_team_optimizer._multiweek_merit', return_value=0):
            team, audit = _choose_rotated_squad(plans, [19, 20], {}, 0)
        self.assertEqual(team[0]['id'], 1)
        self.assertEqual(audit['minimum_xp'], 9.5)

    def test_position_leaders_and_pre_deadline_minutes(self):
        from utils.shared_team_optimizer import _multiweek_features
        history = [dict(round=i, starts=1, minutes=90) for i in (16, 17, 18, 19)]
        players = [dict(id=i, element_type=pos, total_points=points,
                        expected_minutes=mins, current_season_history=history)
                   for i, pos, points, mins in [(1, 1, 50, 75), (2, 3, 100, 74), (3, 3, 50, 80)]]
        features = _multiweek_features(players, 19)
        self.assertEqual([features[i][0] for i in (1, 2, 3)], [1, 1, .5])
        self.assertTrue(features[1][-1])
        self.assertFalse(features[2][-1])
        self.assertFalse(_multiweek_features(players, 18)[1][-1])


class OneWeekKeeperReviewTests(unittest.TestCase):
    def keeper(self, pid, xp, cs, cost):
        return dict(id=pid, element_type=1, team_id=pid, now_cost=cost,
                    expected_minutes=80, gw_xp_map={'GW6': xp}, fixture_cs_prob=cs,
                    fixture_team_xg=1.5, fixture_opponent_xg=1.2,
                    current_season_history=[dict(round=g, minutes=90) for g in range(2, 6)])

    def test_rebuild_and_affordable_fixture_candidate_are_distinct(self):
        from utils.shared_team_optimizer import _keeper_review_options
        starter = self.keeper(1, 4, 30, 47)
        better = self.keeper(2, 4.2, 32, 52)
        close = self.keeper(3, 3.5, 33, 47)
        close['fixture_team_xg'] = 1.62
        squad = [starter, self.keeper(4, 1, 20, 38)]
        pool = squad + [better, close]
        self.assertEqual(_keeper_review_options(starter, squad, pool, 6, 85), (better, close))
        close['now_cost'] += 1
        self.assertEqual(_keeper_review_options(starter, squad, pool, 6, 85), (better, None))
        close['now_cost'] -= 1
        close['fixture_team_xg'] = 1.61
        self.assertEqual(_keeper_review_options(starter, squad, pool, 6, 85), (better, None))

    def test_ignore_future_minutes_and_respect_club_limit(self):
        from utils.shared_team_optimizer import _keeper_review_options
        starter = self.keeper(1, 4, 30, 47)
        other = self.keeper(2, 4.2, 34, 45)
        squad = [starter] + [dict(team_id=2, id=i, now_cost=50) for i in range(3, 6)]
        self.assertEqual(_keeper_review_options(starter, squad, [other], 6, 200), (other, None))
        other['current_season_history'] = [dict(round=g, minutes=90) for g in (4, 5, 6, 7)]
        self.assertEqual(_keeper_review_options(starter, squad, [other], 6, 200), (None, None))


class MultiweekReliabilityTests(unittest.TestCase):
    def test_close_upgrade_requires_prior_evidence_budget_and_rotation_cover(self):
        from utils.shared_team_optimizer import _reliable_opening_squad

        def player(i, pos):
            return dict(id=i, element_type=pos, web_name=str(i), team_id=i, now_cost=50,
                        expected_minutes=75, total_points=60,
                        gw_xp_map={'GW6': 4., 'GW7': 4.},
                        fixture_cs_prob_by_gw={'GW6': 30.},
                        upcoming_fixtures={'GW6': {'team_fdr': 2}})

        squad = [player(i, pos) for i, pos in enumerate([1,2,2,2,3,3,3,3,4,4,4,1,2,2,3])]
        keeper, mid = player(16, 1), player(17, 3)
        keeper['fixture_cs_prob_by_gw']['GW6'] = 35.
        mid.update(total_points=80, expected_minutes=85, now_cost=55,
                   current_season_history=[dict(round=g, minutes=90, total_points=5) for g in range(1,6)])
        mid['gw_xp_map']['GW6'] = 4.2
        reserve = player(18, 2)
        reserve['now_cost'] = 45
        core = {1: [squad[0], keeper], 2: squad[1:4], 3: squad[4:7]+[mid], 4: [squad[8]]}

        def projection(team, gw):
            return dict(xi=team[:11], bench=team[11:], captain=team[8],
                        total_xp=sum(p['gw_xp_map'][f'GW{gw}'] for p in team[:11]))

        def run():
            return _reliable_opening_squad(squad, squad+[keeper, mid, reserve], [6,7], 750, core)

        with patch('utils.shared_team_optimizer.weekly_lineup_projection', side_effect=projection):
            improved = run()
            self.assertIn(keeper, improved)
            self.assertIn(mid, improved)
            self.assertIn(reserve, improved)
            self.assertEqual(sum(p['now_cost'] for p in improved), 750)
            self.assertIs(_reliable_opening_squad(
                squad, squad+[keeper, mid, reserve], [6,7], 750, core, weighted_floor=90), squad)
            reserve['now_cost'] = 46
            self.assertNotIn(mid, run())
            reserve['now_cost'] = 45
            mid['current_season_history'][0]['round'] = 6
            self.assertNotIn(mid, run())
            mid['current_season_history'][0]['round'] = 1
            def weak_rotation(team, gw):
                result = projection(team, gw)
                if gw == 7 and reserve in team:
                    result['total_xp'] -= 2
                return result
            with patch('utils.shared_team_optimizer.weekly_lineup_projection', side_effect=weak_rotation):
                self.assertNotIn(mid, run())


class OneWeekSelectionTests(unittest.TestCase):
    def test_cross_club_midfield_requires_reliable_minutes_and_prior_returns(self):
        from utils.shared_team_optimizer import _one_week_close_calls
        def player(i, pos, xp):
            return dict(id=i, team_id=i, element_type=pos, now_cost=50,
                        gw_xp_map={'GW6': xp}, expected_minutes=70, total_points=50)
        squad = [player(i, pos, 4.5) for i, pos in enumerate([1,2,2,2,3,3,3,3,4,4,4,1,2,2,3])]
        new = player(16, 3, 4.2)
        new.update(total_points=70, expected_minutes=80, current_season_history=[
            dict(round=g, minutes=85, total_points=v) for g, v in enumerate([5,2,6,2,4], 1)])
        def run():
            return _one_week_close_calls(squad[:11], squad[11:], squad[8], squad+[new],
                                         6, 750, {1:[squad[0]], 3:[squad[4], new]}, [])[3]
        self.assertEqual(run(), [('cross_club_midfield', 4, 16)])
        new['expected_minutes'] = 74
        self.assertEqual(run(), [])
        new['expected_minutes'] = 80
        new['current_season_history'][-1]['round'] = 6
        self.assertEqual(run(), [])

    def test_minutes_discount_is_private_and_uses_only_prior_games(self):
        from utils.shared_team_optimizer import _minutes_selection_copy
        p = dict(element_type=3, expected_minutes=75, gw_xp_map={'GW5': 5},
                 current_season_history=[dict(round=g, minutes=m)
                                         for g, m in enumerate([5, 75, 80, 20, 90], 1)])
        self.assertEqual(_minutes_selection_copy(p, 5)['gw_xp_map']['GW5'], 4.5)
        self.assertEqual(p['gw_xp_map']['GW5'], 5)
        self.assertIs(_minutes_selection_copy(p, 6), p)

    def test_midfield_funding_keeper_and_captain(self):
        from utils.shared_team_optimizer import _one_week_close_calls
        def player(i, pos, xp, price=50, **kwargs):
            return dict(id=i, element_type=pos, gw_xp_map={'GW5': xp}, now_cost=price,
                        expected_minutes=80, next_gameweek=5, team_id=i // 2, **kwargs)

        keeper = player(0, 1, 4, fixture_cs_prob=30, fixture_team_xg=1, fixture_opponent_xg=1.3)
        other = player(16, 1, 3.75, 55, fixture_cs_prob=33, fixture_team_xg=1.3, fixture_opponent_xg=1)
        mid = player(4, 3, 4.6, total_points=70, predicted_xg=.2)
        better = player(5, 3, 4.3, 60, total_points=80, predicted_xg=.3)
        home = player(6, 3, 6, team_display='A (H)', dynamic_opponent_fdr_by_gw={'GW5': 2})
        away = player(7, 4, 5.85, team_display='A (A)', dynamic_opponent_fdr_by_gw={'GW5': 3})
        xi = [keeper, mid, home, away] + [player(i, 2 if i < 12 else 3, 4) for i in range(8, 15)]
        bench = [player(i, pos, 2) for i, pos in enumerate([1, 2, 4, 4], 20)]
        pool = xi + bench + [better, other, player(24, 4, 1, 40)]
        for budget, expected in [(750, keeper), (755, other)]:
            starters, reserves, cap, _ = _one_week_close_calls(
                xi, bench, away, pool, 5, budget, {1: [keeper, other], 3: [mid, better]}, [])
            self.assertIn(better, starters)
            self.assertIn(expected, starters)
            self.assertIs(cap, home)
            self.assertEqual(sum(p['now_cost'] for p in starters + reserves), budget)
        self.assertIn(mid, xi)


class CloseCallSelectionTests(unittest.TestCase):
    def test_regular_attacker_can_start_without_changing_points_or_captain(self):
        from utils.shared_team_optimizer import weekly_lineup_projection
        squad = []
        for position, values in ((1, [4, 2]), (2, [5, 5, 5, 4.3, 3]),
                                 (3, [6, 6, 6, 3.99, 3]), (4, [8, 6, 4.21])):
            for xp in values:
                p = self.player(len(squad) + 1, xp=xp)
                p.update(element_type=position)
                squad.append(p)
        reserve, starter = squad[10], squad[-1]
        reserve.update(predicted_xg=.26, predicted_xa=.10, availability_multiplier=1.,
                       expected_minutes=82.7)
        for row in reserve['current_season_history']:
            row['expected_goals'] = .72
        original = json.dumps(squad)
        result = weekly_lineup_projection(squad, 13)
        self.assertIn(reserve, result['xi'])
        self.assertIn(starter, result['bench'])
        self.assertEqual(result['formation'], '4-4-2')
        self.assertIn('60+', result['selection_reason'])
        self.assertEqual(json.dumps(squad), original)
        for field, value in [('expected_minutes', 79.9), ('availability_multiplier', .75),
                             ('next_gameweek', 12), ('status', 'i')]:
            with self.subTest(field=field), patch.dict(reserve, {field: value}):
                self.assertIn(starter, weekly_lineup_projection(squad, 13)['xi'])
        with patch.dict(reserve['current_season_history'][-1], minutes=59):
            base = weekly_lineup_projection(squad, 13)
        self.assertIn(starter, base['xi'])
        self.assertIs(result['captain'], base['captain'])
        self.assertAlmostEqual(base['total_xp'] - result['total_xp'], .22)
        projected = weekly_lineup_projection(squad, 13, points_only=True)
        self.assertIn(starter, projected['xi'])
        self.assertIn(reserve, projected['bench'])
        self.assertEqual(projected['selection_reason'], '')
        self.assertAlmostEqual(projected['total_xp'], base['total_xp'])

    def test_close_forward_swap_requires_matchup_evidence_and_respects_xp_band(self):
        from utils.shared_team_optimizer import weekly_lineup_projection
        squad = []
        for position, values in ((1, [4, 2]), (2, [5, 5, 5, 3, 3]),
                                 (3, [6, 6, 6, 6, 4.81]), (4, [8, 6, 4.58])):
            for xp in values:
                player = self.player(len(squad) + 1, xp=xp)
                player["element_type"] = position
                squad.append(player)
        midfield, forward = squad[11], squad[-1]
        midfield.update(fixture_team_xg=1.45, predicted_xg=.34, predicted_xa=.22)
        forward.update(fixture_team_xg=2.24, predicted_xg=.47, predicted_xa=.11)

        with patch("utils.shared_team_optimizer.forward_matchup", return_value=None):
            raw = weekly_lineup_projection(squad, 13)
        self.assertIn(midfield, raw["xi"])

        with patch("utils.shared_team_optimizer.forward_matchup", return_value=(7, 6, 3.68)):
            trial = weekly_lineup_projection(squad, 13)
            self.assertIn(forward, trial["xi"])
            self.assertNotIn(midfield, trial["xi"])
            self.assertEqual(trial["captain"], raw["captain"])
            self.assertAlmostEqual(raw["total_xp"] - trial["total_xp"], .23)
            self.assertIn("6 goals from 3.68 xG", trial["selection_reason"])
            self.assertEqual(trial["formation"], "3-4-3")
            forward["predicted_xp_by_gw"]["GW13"] = 4.55
            self.assertIn(midfield, weekly_lineup_projection(squad, 13)["xi"])

    def test_close_keeper_swap_uses_clean_sheet_evidence_and_keeps_one_keeper(self):
        from utils.shared_team_optimizer import weekly_lineup_projection
        squad = []
        for position, values in ((1, [4.6, 4.4]), (2, [5, 5, 5, 3, 3]),
                                 (3, [6, 6, 6, 6, 5]), (4, [8, 6, 4])):
            for xp in values:
                player = self.player(len(squad) + 1, xp=xp)
                player["element_type"] = position
                squad.append(player)
        starter, reserve = squad[:2]
        starter.update(fixture_cs_prob=28, fixture_opponent_xg=1.45)
        reserve.update(fixture_cs_prob=44, fixture_opponent_xg=.95)
        with patch("utils.shared_team_optimizer.venue_position_matchup", return_value=(6, 5, 6.)):
            result = weekly_lineup_projection(squad, 13)
        self.assertIn(reserve, result["xi"])
        self.assertEqual(result["bench"][0], starter)
        self.assertEqual(sum(p["element_type"] == 1 for p in result["xi"]), 1)
        self.assertIn("Clean-sheet chance 44% vs 28%", result["selection_reason"])

    def player(self, pid, xp=5., minutes=80., rates=(.3, .3, .3, .3, .3), opponent='Weak'):
        return dict(id=pid, web_name=str(pid), element_type=3, expected_minutes=minutes,
                    next_gameweek=13, predicted_xp_by_gw={'GW13': xp},
                    current_season_history=[dict(round=i+8, minutes=90, total_points=2,
                                                expected_goals=r, expected_assists=0.) for i, r in enumerate(rates)],
                    upcoming_fixtures={'GW13': dict(team_display='Own (H)', opponent_display=opponent+' (A)')})

    def values(self, players, records=()):
        with patch('utils.shared_team_optimizer.defensive_records', return_value=records):
            return close_call_selection_values(players, 13)[0]

    def test_minutes_then_repeatable_involvement(self):
        a = self.player(1, 5.05, 65, (.8,)*5)
        b = self.player(2, 5., 83, (.3,)*5)
        values = self.values([a,b])
        self.assertGreater(values[id(b)], values[id(a)])
        a['expected_minutes'] = 83
        values = self.values([a,b])
        self.assertGreater(values[id(a)], values[id(b)])

    def test_one_haul_and_future_actuals_do_not_define_form(self):
        a = self.player(1, rates=(.1,.1,.1,.1,3.))
        b = self.player(2, rates=(.35,)*5)
        values = self.values([a,b])
        self.assertGreater(values[id(b)], values[id(a)])
        before = close_call_profile(a,13,())
        a['current_season_history'].append(dict(round=13,minutes=90,expected_goals=99,expected_assists=99))
        self.assertEqual(before,close_call_profile(a,13,()))

    def test_venue_defence_breaks_equal_process_and_missing_is_neutral(self):
        records = tuple((g, 'own', opponent, goals, 0, float(goals), .3)
                        for g in range(1,7) for opponent, goals in [('weak',3),('strong',0)])
        a,b = self.player(1,5.02,opponent='Strong'), self.player(2,5.,opponent='Weak')
        values = self.values([a,b],records)
        self.assertGreater(values[id(b)],values[id(a)])
        self.assertEqual(close_call_profile(b,13,records)['opponent_defence']['venue_ga'],18)
        self.assertFalse(close_call_profile(b,13,records)['opponent_home'])
        # Missing evidence on either candidate must not be treated as zero GA.
        b['upcoming_fixtures'] = {}
        values = self.values([a,b],records)
        self.assertGreater(values[id(a)],values[id(b)])

    def test_clear_xp_gap_and_inputs_are_preserved(self):
        a,b = self.player(1,5.2),self.player(2,5.,rates=(1.,)*5)
        before = json.dumps([a,b],sort_keys=True)
        values = self.values([a,b])
        self.assertEqual(values[id(a)],5.2+involvement_selection_bonus(a,13))
        self.assertEqual(values[id(b)],5.+involvement_selection_bonus(b,13))
        self.assertEqual(before,json.dumps([a,b],sort_keys=True))

    def test_defensive_players_do_not_prefer_conceding_opponents(self):
        a,b = self.player(1),self.player(2)
        for p,cs in [(a,20),(b,50)]:
            p['element_type']=2
            p['fixture_cs_prob_by_gw']={'GW13':cs}
        values=self.values([a,b])
        self.assertGreater(values[id(b)],values[id(a)])

    def test_defence_excludes_current_week_and_requires_venue_sample(self):
        rows=tuple((g,'own','weak',2,0,1.5,.2) for g in range(1,7))
        self.assertEqual(opponent_defence(rows,'weak',7,False),
                         opponent_defence(rows+((7,'own','weak',99,0,99.,0.),),'weak',7,False))
        self.assertIsNone(opponent_defence(rows,'weak',7,True))

    def test_event_xg_is_not_reused_across_double_gameweek_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def match(h,a):
                return dict(home_team=h,away_team=a,actual=dict(finished=True,home_goals=1,away_goals=0))
            fixtures={'1':{'a':match('own','weak'),'b':match('own','other')}}
            actuals={'1':{str(i):dict(team_name='own',minutes=90,expected_goals=.1) for i in range(11)}}
            (root/'fixture_prediction_history.json').write_text(json.dumps(fixtures),encoding='utf8')
            (root/'fpl_actual_history_26_27.json').write_text(json.dumps(actuals),encoding='utf8')
            records=defensive_records(root)
            self.assertEqual(len(records),2)
            self.assertTrue(all(r[5] is None for r in records))
            fixtures['1'].pop('b')
            (root/'fixture_prediction_history.json').write_text(json.dumps(fixtures),encoding='utf8')
            self.assertAlmostEqual(defensive_records(root)[0][5],1.1)


class OptimizerPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.targets={}
        raw=json.loads(Path('fpl_predictions_latest.json').read_text(encoding='utf8'))
        cls.start=int(raw[0]['next_gameweek'])
        with patch('requests.get',side_effect=AssertionError('No HTTP')):
            for end in (cls.start,cls.start+4,cls.start+7):
                target,error=compute_model_optimal_target(cls.start,end)
                if error:raise AssertionError(error)
                cls.targets[end]=target

    def test_all_squads_and_weekly_captains_are_legal(self):
        from audit_team_output import validate
        for target in self.targets.values():
            result=target['result']
            players={str(p['id']):p for p in result['squad']}
            for gw in target['gws']:
                key=f'GW{gw}'
                xi=[players[str(pid)] for pid in result['weekly_xi_ids'][key]]
                cid=str(result['weekly_captain_ids'][key])
                self.assertGreaterEqual(players[cid]['gw_xp_map'][key]+CAPTAIN_NEAR_TIE_XP+1e-8,
                                        max(p['gw_xp_map'][key] for p in xi))
                vice=next(p['id'] for p in xi if str(p['id'])!=cid)
                validate({**result,'source_gameweek':gw,'starting_xi':xi,
                          'bench':[p for p in result['squad'] if p not in xi],
                          'captain_id':players[cid]['id'],'vice_captain_id':vice})

    def test_multiweek_horizons_match_the_transfer_lineup_authority(self):
        from utils.shared_team_optimizer import weekly_lineup_projection
        for target in self.targets.values():
            if len(target['gws']) == 1:
                continue
            result=target['result'];squad=result['squad']
            for gw in target['gws']:
                key=f'GW{gw}';projection=weekly_lineup_projection(squad,gw)
                self.assertEqual(set(map(str,result['weekly_xi_ids'][key])),
                                 {str(p['id']) for p in projection['xi']})
                self.assertEqual(str(result['weekly_captain_ids'][key]),str(projection['captain']['id']))
                self.assertAlmostEqual(result['weekly_base_xp'][key],projection['base_xp'],places=4)

    def test_one_week_uses_the_fixture_core_with_a_legal_captain(self):
        result = self.targets[self.start]['result']
        key = f'GW{self.start}'
        xp = {p['id']: p['gw_xp_map'][key] for p in result['starting_xi']}
        audit = result['optimization_audit']
        self.assertEqual(audit['horizon_fixture_core'], 'applied')
        self.assertEqual(audit['planned_opening_proven_starters'], 8)
        captain_xp = xp[result['weekly_captain_ids'][key]]
        self.assertGreaterEqual(captain_xp + CAPTAIN_NEAR_TIE_XP, max(xp.values()))
        self.assertAlmostEqual(result['captain_adjusted_total_xp'], sum(xp.values()) + captain_xp, places=2)

    def test_multigw_primary_matches_displayed_xi_and_captain_points(self):
        for end in (self.start+4,self.start+7):
            target=self.targets[end];result=target['result'];audit=result['optimization_audit']
            players={str(p['id']):p for p in result['squad']}
            weights=horizon_weights(target['gws']);total=0
            for gw in target['gws']:
                key=f'GW{gw}';xi=result['weekly_xi_ids'][key]
                total+=weights[key]*(sum(players[str(pid)]['gw_xp_map'][key] for pid in xi)+
                                     players[str(result['weekly_captain_ids'][key])]['gw_xp_map'][key])
            self.assertAlmostEqual(total,audit['final_raw_objective'],places=3)
            self.assertLessEqual(audit['stage1_raw_objective']-audit['final_raw_objective'],
                                 audit['performance_sacrifice_limit']+.001)
            self.assertAlmostEqual(audit['performance_sacrifice_limit'],BALANCED_HORIZON_TOLERANCE_PER_GW*sum(weights.values()),places=3)

    def test_chip_scoring_uses_correct_captain_and_bench_copies(self):
        start=self.start
        target,error=compute_model_optimal_target(start,start+1,chip_schedule={start:'Triple Captain',start+1:'Bench Boost'})
        self.assertIsNone(error)
        result=target['result'];players={str(p['id']):p for p in result['squad']}
        expected=0
        for gw in (start,start+1):
            key=f'GW{gw}';ids=list(players) if gw==start+1 else result['weekly_xi_ids'][key]
            expected+=sum(players[str(pid)]['gw_xp_map'][key] for pid in ids)
            cap=players[str(result['weekly_captain_ids'][key])]
            expected+=cap['gw_xp_map'][key]*(2 if gw==start else 1)
        self.assertAlmostEqual(expected,result['captain_adjusted_total_xp'],places=2)

    def test_registry_rejects_a_previous_optimizer_policy(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(registry,'_REGISTRY_PATH',Path(folder)/'targets.json'):
            ids=list(range(1,16))
            self.assertTrue(registry.save_model_optimal_target(11,15,ids))
            self.assertEqual(registry.load_model_optimal_target(11,15),set(map(str,ids)))
            payload=json.loads(registry._REGISTRY_PATH.read_text())
            payload['targets']['11_15']['prediction_signature']['optimizer_policy']='old_policy'
            registry._REGISTRY_PATH.write_text(json.dumps(payload))
            self.assertIsNone(registry.load_model_optimal_target(11,15))

    def test_optional_diversification_caps_each_week_without_mutating_pool(self):
        from collections import Counter
        raw=json.loads(Path('fpl_predictions_latest.json').read_text(encoding='utf8'))
        start=int(raw[0]['next_gameweek'])
        pool=load_all_players(raw,[start,start+1])
        before=json.dumps(pool,sort_keys=True)
        result,error=solve_joint_squad_and_xi(pool,[start,start+1],budget=1006,risk_preference='diversified')
        self.assertIsNone(error)
        self.assertLessEqual(result['squad_cost'],100.6)
        by_id={str(p['id']):p for p in result['squad']}
        for ids in result['weekly_xi_ids'].values():
            clubs=Counter(str(by_id[str(pid)]['team_id']) for pid in ids if by_id[str(pid)]['element_type'] in (1,2))
            self.assertLessEqual(max(clubs.values()),2)
        self.assertEqual(before,json.dumps(pool,sort_keys=True))

    def test_opposing_keeper_and_forward_can_both_start_when_points_support_it(self):
        raw=json.loads(Path('fpl_predictions_latest.json').read_text(encoding='utf-8'))
        names={'Raya','Verbruggen','De Cuyper','Calafiori','Konsa','Van Hecke','Muharemović',
               'Tavernier','Groß','Rogers','McGinn','Rudoni','Haaland','Isak','Evanilson'}
        pool=load_all_players([p for p in raw if p['web_name'] in names],[12,13])
        for p in pool:
            value=100 if p['web_name']=='Raya' else 60 if p['web_name']=='Haaland' else 1
            for mapping in ('gw_xp_map','optimizer_gw_xp_map','predicted_xp_by_gw','optimizer_xp_by_gw'):
                p[mapping]={f'GW{g}':value for g in (12,13)}
        # Their cached GW12 fixture has City playing Arsenal. Real FPL allows
        # both; this deliberately strong forecast must beat a soft risk preference.
        result,error=solve_joint_squad_and_xi(pool,[12,13],locked_player_ids=[p['id'] for p in pool],budget=1100)
        self.assertIsNone(error)
        xi=set(result['weekly_xi_ids']['GW12'])
        self.assertTrue({p['id'] for p in pool if p['web_name'] in ('Raya','Haaland')}<=xi)

    def test_preference_is_name_independent_causal_and_does_not_mutate_forecasts(self):
        import copy
        player={'id':1,'web_name':'A','team_name':'X','element_type':3,'expected_minutes':80,'next_gameweek':12,
                'predicted_xp_by_gw':{'GW12':4.8},'xp_components_by_gw':{'GW12':{'goal':1.,'assist':1.,'clean_sheet':.3}},
                'current_season_history':[{'round':g,'minutes':90,'total_points':p,'expected_goals':.4,'expected_assists':.4}
                                          for g,p in [(9,2),(10,12),(11,13)]]}
        original=copy.deepcopy(player);value=involvement_selection_bonus(player,12,captain=True)
        self.assertEqual(original,player)
        changed={**copy.deepcopy(player),'web_name':'Other','team_name':'Other'}
        changed['current_season_history'].append({'round':12,'minutes':90,'total_points':99,'expected_goals':9.,'expected_assists':9.})
        self.assertEqual(value,involvement_selection_bonus(changed,12,captain=True))
        self.assertEqual(involvement_selection_bonus({**player,'current_season_history':[]},12),0.)
        self.assertLessEqual(abs(value),1.)

    def test_captain_preference_cannot_override_a_clear_forecast_gap(self):
        a={'id':1,'element_type':3,'expected_minutes':80,'next_gameweek':12,'predicted_xp_by_gw':{'GW12':7.},'current_season_history':[]}
        b={**a,'id':2,'predicted_xp_by_gw':{'GW12':5.5},'current_season_history':[
            {'round':g,'minutes':90,'total_points':15,'expected_goals':1.,'expected_assists':1.} for g in (9,10,11)]}
        self.assertEqual(choose_model_captain([a,b],12)['id'],1)


class KeeperAuthorityTests(unittest.TestCase):
    def test_owned_keeper_rotation_follows_published_xp_in_each_week(self):
        from utils.shared_team_optimizer import weekly_lineup_projection
        raw=json.loads(Path('fpl_optimal_team.json').read_text(encoding='utf8'))['squad']
        gws=[15,16];pool=load_all_players(raw,gws)
        keepers=[p for p in pool if p['element_type']==1]
        self.assertEqual(len(keepers),2)
        for p in pool:
            p.update(expected_minutes=85.,availability_multiplier=1.,status='a')
            for mapping in ('gw_xp_map','optimizer_gw_xp_map','predicted_xp_by_gw','optimizer_xp_by_gw'):
                p[mapping]={f'GW{g}':(8. if p['element_type']==3 else 2.) for g in gws}
        for index,p in enumerate(keepers):
            for mapping in ('gw_xp_map','optimizer_gw_xp_map','predicted_xp_by_gw','optimizer_xp_by_gw'):
                p[mapping]={'GW15':4.05 if index==0 else 4.,'GW16':4. if index==0 else 4.05}
        result,error=solve_joint_squad_and_xi(pool,gws,locked_player_ids=[p['id'] for p in pool],budget=1100)
        self.assertIsNone(error)
        for index,gw in enumerate(gws):
            self.assertIn(keepers[index]['id'],result['weekly_xi_ids'][f'GW{gw}'])
            self.assertEqual(weekly_lineup_projection(pool,gw)['xi'][0]['id'],keepers[index]['id'])


class ExactWeeklyXpTests(unittest.TestCase):
    def squad(self):
        values={1:[4.,3.99],2:[5.,4.8,4.5,1.,1.],3:[7.,6.,5.,4.10,4.09],4:[6.,5.,4.5]}
        rows=[]
        for pos,points in values.items():
            for xp in points:
                pid=len(rows)+1
                rows.append(dict(id=pid,web_name=str(pid),team_name='Club'+str(pid),team_id=pid,element_type=pos,
                    now_cost=40,total_points=50,expected_minutes=85.,status='a',next_gameweek=15,
                    predicted_xp_by_gw={f'GW{g}':xp+(.2*(pid%3) if g%2==0 else 0.) for g in range(15,39)},
                    current_season_history=[dict(round=g,minutes=90,starts=1,total_points=20 if xp==4.09 else 2,
                        expected_goals=1. if xp==4.09 else .1,expected_assists=.1) for g in range(10,15)]))
        return rows

    def maximum(self,squad,gw):
        from itertools import combinations
        from collections import Counter
        from utils.shared_team_optimizer import player_gw_xp
        legal=[]
        for xi in combinations(squad,11):
            counts=Counter(p['element_type'] for p in xi)
            if counts[1]==1 and 3<=counts[2]<=5 and 2<=counts[3]<=5 and 1<=counts[4]<=3:
                legal.append(sum(player_gw_xp(p,gw) for p in xi))
        return max(legal)

    def test_even_a_hundredth_of_xp_beats_form_for_a_fixed_xi(self):
        import copy
        from utils.shared_team_optimizer import weekly_lineup_projection
        squad=load_all_players(self.squad(),[15]);original=copy.deepcopy(squad)
        r=weekly_lineup_projection(squad,15)
        mids=[p for p in r['xi'] if p['element_type']==3]
        self.assertIn(4.10,[p['gw_xp_map']['GW15'] for p in mids])
        self.assertNotIn(4.09,[p['gw_xp_map']['GW15'] for p in mids])
        self.assertAlmostEqual(r['base_xp'],self.maximum(squad,15))
        self.assertEqual(squad,original)

    def test_shifted_and_long_horizons_match_an_independent_legal_xi_search(self):
        from utils.shared_team_optimizer import weekly_lineup_projection
        for start,end in ((15,15),(15,17),(15,19),(16,20),(15,38)):
            gws=list(range(start,end+1));pool=load_all_players(self.squad(),gws)
            result,error=solve_joint_squad_and_xi(pool,gws,locked_player_ids=[p['id'] for p in pool])
            self.assertIsNone(error)
            self.assertEqual({p['id'] for p in result['squad']},{p['id'] for p in pool})
            for gw in gws:
                with self.subTest(start=start,end=end,gw=gw):
                    self.assertAlmostEqual(result['weekly_base_xp'][f'GW{gw}'],self.maximum(pool,gw),places=4)
                    projection=weekly_lineup_projection(pool,gw)
                    self.assertEqual(set(result['weekly_xi_ids'][f'GW{gw}']),{p['id'] for p in projection['xi']})


class SingleWeekBenchBudgetTests(unittest.TestCase):
    def test_single_week_squad_spends_on_xi_before_season_leader_reserves(self):
        rows=[]
        def add(pid,pos,cost,xp,points):
            rows.append(dict(id=pid,web_name=str(pid),team_name='Club'+str(pid),team_id=pid,
                element_type=pos,now_cost=cost,expected_minutes=90.,status='a',
                availability_multiplier=1.,total_points=points,form=4.,points_per_match=4.,
                next_gameweek=6,minutes=450,starts=5,
                predicted_xp_by_gw={'GW6':xp},optimizer_xp_by_gw={'GW6':xp},
                current_season_history=[dict(round=g,minutes=90,starts=1,total_points=4,
                    expected_goals=.1,expected_assists=.1) for g in range(1,6)]))
        add(1,1,40,2.,20);add(2,1,40,1.5,10)
        for pid,pts in zip((10,11,12),(100,90,80)):add(pid,2,70,1.,pts)
        add(13,2,45,4.,70);add(14,2,45,4.,60)
        for pid,pts in zip((15,16,17),(10,9,8)):add(pid,2,40,3.9,pts)
        for pid,xp,pts in ((20,8.,200),(21,7.5,190),(22,7.,180)):add(pid,3,100,xp,pts)
        add(23,3,45,1.,150);add(24,3,80,6.,140);add(25,3,50,3.,130)
        for pid in (30,31,32):add(pid,4,95,7.,100)
        result,error=solve_joint_squad_and_xi(load_all_players(rows,[6]),[6],budget=1000)
        self.assertIsNone(error)
        ids={int(p['id']) for p in result['starting_xi']}
        self.assertTrue({20,21,22}<=ids)
        self.assertLessEqual(result['squad_cost'],100.)
        self.assertEqual(result['optimization_audit']['proven_core'], {})
        self.assertEqual(result['optimization_audit']['performance_sacrifice_limit'], 0)


class ProvenCorePolicyTests(unittest.TestCase):
    def test_core_shortlist_skips_lower_scoring_teammates_at_each_position(self):
        from utils.shared_team_optimizer import season_core_shortlist

        def player(pid, position, club, points):
            return dict(id=pid, team_name=club, element_type=position,
                        total_points=points, status='a', expected_minutes=85,
                        next_gameweek=6, current_season_history=[
                            dict(round=gw, minutes=90, starts=1, total_points=4)
                            for gw in range(1, 6)
                        ])

        for pos in (1, 2, 3, 4):
            with self.subTest(position=pos):
                pool = [player(1, pos, 'A', 90), player(2, pos, 'A', 100),
                        player(3, pos, 'B', 80), player(4, pos, 'C', 70)]
                self.assertEqual([p['id'] for p in season_core_shortlist(pool, pos, 3)], [2, 3, 4])

    def test_bench_cover_tracks_missing_starters_and_applies_availability_once(self):
        import copy
        from utils.shared_team_optimizer import bench_cover_weights,appearance_probability
        players=[]
        for pos,n in ((1,2),(2,5),(3,5),(4,3)):
            for i in range(n):
                players.append(dict(id=len(players)+1,element_type=pos,next_gameweek=6,
                    expected_minutes=90.,predicted_xp_by_gw={'GW6':4.},
                    xp_components_by_gw={'GW6':dict(availability_multiplier=1.,
                        minutes_probabilities_if_available=dict(play=1.))}))
        before=copy.deepcopy(players)
        self.assertEqual(bench_cover_weights(players,6),{1:0.,2:0.,3:0.,4:0.})
        for p in players:p['xp_components_by_gw']['GW6']['minutes_probabilities_if_available']['play']=.8
        risk=bench_cover_weights(players,6)
        self.assertGreater(risk[2],0.)
        p=players[0];p['availability_multiplier']=.5
        p['xp_components_by_gw']['GW6']['availability_multiplier']=.5
        self.assertAlmostEqual(appearance_probability(p,6),.4)
        p=before[0];p.pop('xp_components_by_gw');p['current_season_history']=[dict(round=6,minutes=0)]
        self.assertEqual(appearance_probability(p,6),.98)

    def test_core_and_usable_reserves_survive_multiweek_horizons(self):
        import copy
        rows=[]
        def add(pid,pos,cost,points,xp,minutes=85):
            rows.append(dict(id=pid,web_name=str(pid),team_name='Club'+str(pid),team_id=pid,
                element_type=pos,now_cost=cost,total_points=points,expected_minutes=minutes,
                status='a',availability_multiplier=1.,form=4.,minutes=450,starts=5,next_gameweek=6,
                predicted_xp_by_gw={f'GW{g}':xp for g in range(6,11)},
                # Ranks 6-9 have easier fixtures and higher xP below. They must
                # remain rotation options rather than count as top-five core.
                dynamic_opponent_fdr_by_gw={f'GW{g}':2. for g in range(6,11)},
                current_season_history=[dict(round=g,minutes=90,starts=1,total_points=4,
                    expected_goals=.1,expected_assists=.1) for g in range(1,6)]))
        add(1,1,40,50,4);add(2,1,38,0,.1,18)
        for i in range(5):add(10+i,2,55,100-i*10,2.5)
        for i in range(4):add(15+i,2,40,10-i,5)
        for i in range(5):add(20+i,3,60,100-i*10,4)
        add(25,3,40,10,6);add(26,3,40,0,8,.5)
        for i in range(3):add(30+i,4,75-i*5,100-i*10,3)
        add(33,4,45,20,6);add(34,4,40,0,8,.5)
        original=copy.deepcopy(rows)
        for end in (8,10):
            with self.subTest(end=end):
                result,error=solve_joint_squad_and_xi(load_all_players(rows,list(range(6,end+1))),
                                                     list(range(6,end+1)),budget=1000)
                self.assertIsNone(error)
                ids={int(p['id']) for p in result['squad']}
                self.assertEqual(result['optimization_audit']['horizon_fixture_core'], 'fallback')
                self.assertGreaterEqual(len(ids & set(range(10,15))),2)
                self.assertGreaterEqual(len(ids & set(range(20,25))),3)
                self.assertGreaterEqual(len(ids & set(range(30,33))),2)
                self.assertTrue({26,34}.isdisjoint(ids))
                self.assertIn(2,ids)
                self.assertEqual(len(ids),15)
                self.assertLessEqual(result['squad_cost'],100.)
        self.assertEqual(rows,original)

        # With usable fixture evidence the new policy can fill the two open
        # forward spots without buying the second and third ranked strikers.
        add(35,4,45,15,5)
        for player in rows:
            player['upcoming_fixtures'] = {
                f'GW{gw}': {'team_fdr': 4 if player['id'] in (31, 32) else 2}
                for gw in range(6, 11)
            }
        for gws, chips in (([6, 7, 8], {}), ([6], {6: 'Free Hit'})):
            with self.subTest(gameweeks=gws, chips=chips):
                result, error = solve_joint_squad_and_xi(load_all_players(rows, gws), gws, chip_schedule=chips)
                self.assertIsNone(error)
                audit = result['optimization_audit']
                self.assertEqual(audit['horizon_fixture_core'], 'applied')
                if len(gws) == 1:
                    self.assertEqual(audit['planned_opening_proven_starters'], 8)
                else:
                    self.assertGreaterEqual(audit['planned_opening_proven_starters'], 8)
                self.assertEqual({p['id'] for p in result['squad'] if p['element_type'] == 4}, {30, 33, 35})

        # Only two non-core players qualify as fixture picks. The multiweek
        # solver should start at least nine proven players without falling back.
        for player in rows:
            if player['id'] not in (33, 35):
                player['upcoming_fixtures']['GW6']['team_fdr'] = 4
        gws = [6, 7, 8]
        result, error = solve_joint_squad_and_xi(load_all_players(rows, gws), gws)
        self.assertIsNone(error)
        audit = result['optimization_audit']
        self.assertEqual(audit['horizon_fixture_core'], 'applied')
        self.assertIn(audit['planned_opening_proven_starters'], (9, 10))
