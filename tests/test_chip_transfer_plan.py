import unittest
import copy
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from utils.chip_transfer_plan import build_chip_transfer_plan, owned_transfer_evidence, owned_repair_package


class PublicSquadTransferImportTests(unittest.TestCase):
    def setUp(self):
        import requests

        tree = ast.parse(Path("pages/2_Transfers.py").read_text(encoding="utf8"))
        names = {"normalize_fpl_entry_id", "estimate_public_free_transfers",
                 "fetch_public_fpl_squad", "apply_transfer_fpl_squad"}
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        self.session = {}
        self.env = {"requests": requests, "st": SimpleNamespace(session_state=self.session),
                    "load_prices": lambda *args: {},
                    "reset_transfer_prices": lambda pricing: None,
                    "FPL_API_BASE": "https://fantasy.premierleague.com/api", "TOTAL_GAMEWEEKS": 38}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "fpl_import", "exec"), self.env)

    def test_import_seeds_two_free_transfers_after_a_roll(self):
        picks = {"picks": [{"element": i} for i in range(1, 16)], "entry_history": {"bank": 15}}
        history = {
            "current": [{"event": gw, "event_transfers": 0 if gw == 17 else 1}
                        for gw in range(1, 18)],
            "chips": [],
        }
        with patch("requests.get", side_effect=[
            SimpleNamespace(status_code=200, json=lambda: {"started_event": 1}),
            SimpleNamespace(status_code=404),
            SimpleNamespace(status_code=200, json=lambda: picks),
            SimpleNamespace(status_code=200, json=lambda: history),
        ]):
            imported, error = self.env["fetch_public_fpl_squad"](31729, preferred_gw=18)
        self.assertIsNone(error)
        self.assertEqual(imported["gameweek"], 17)
        self.assertEqual(imported["estimated_free_transfers"], 2)
        self.assertEqual(self.env["apply_transfer_fpl_squad"](imported, [{"id": i} for i in range(1, 16)]),
                         (True, None))
        self.assertEqual(self.session["_pending_transfer_starting_itb"], 1.5)
        self.assertEqual(self.session["_pending_transfer_starting_ft"], 2)

    def test_transfer_chips_preserve_the_bank_and_paid_moves_consume_it(self):
        estimate = self.env["estimate_public_free_transfers"]
        history = {
            "current": [{"event": gw, "event_transfers": used, "event_transfers_cost": cost}
                        for gw, used, cost in [(4, 0, 0), (5, 0, 0), (6, 8, 0), (7, 7, 0), (8, 3, 4)]],
            "chips": [{"event": 6, "name": "freehit"}, {"event": 7, "name": "wildcard"}],
        }
        self.assertEqual(estimate(history, 7, 4), 2)
        self.assertEqual(estimate(history, 8, 4), 1)
        self.assertIsNone(estimate(history, 8, 1))
        self.assertIsNone(estimate({"current": history["current"], "chips": []}, 8, 4))
        self.assertIsNone(estimate(None, 8, 4))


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


class OwnedSquadRepairTests(unittest.TestCase):
    def test_paid_search_finds_club_slot_package_when_free_move_rolls(self):
        from collections import Counter

        tree = ast.parse(Path("pages/2_Transfers.py").read_text(encoding="utf8"))
        names = {"_paid_club_slot_package", "apply_transfer", "transfer_is_legal"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        backup, starter, forward, defender, hill, keeper = [
            dict(id=i, team_id=team, element_type=position)
            for i, team, position in ((1, 1, 1), (2, 1, 3), (3, 1, 4),
                                      (4, 2, 2), (5, 1, 2), (6, 3, 1))
        ]
        squad = [backup, starter, forward, defender]
        env = {
            "Counter": Counter, "player_key": lambda p: p["id"], "get_cost_m": lambda p: 5,
            "get_position_id": lambda p: p["element_type"], "availability_ok": lambda p: True,
            "_availability_chance": lambda p: 100, "get_expected_minutes": lambda p: 90,
            "_lineup_window_score": lambda s, weeks: (51 if hill in s else 50) * len(weeks),
            "best_gameweek_lineup": lambda s, *args: {"xi": [p for p in s if p != backup]},
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "paid_club_slot", "exec"), env)
        self.assertFalse(env["transfer_is_legal"](squad, defender, hill, 2.3))
        result = env["_paid_club_slot_package"](squad, [keeper, hill], {2: {5: hill}}, [16, 17], 2.3, 50)
        key, updated, bank, moves = result
        self.assertEqual(moves, [(backup, keeper), (defender, hill)])
        self.assertEqual(key[:2], (51, 102))
        self.assertIn(starter, updated)
        self.assertAlmostEqual(bank, 2.3)

    def test_club_slot_pair_can_release_backup_keeper_to_keep_starter(self):
        from collections import Counter

        tree = ast.parse(Path("pages/2_Transfers.py").read_text(encoding="utf8"))
        names = {"_retain_starter_when_freeing_club_slot", "apply_transfer", "transfer_is_legal"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        starter, backup, forward, outgoing, hill, midfielder, keeper = [
            dict(id=i, team_id=club, element_type=pos)
            for i, club, pos in ((1, 1, 3), (2, 1, 1), (3, 1, 4), (4, 2, 2),
                                 (5, 1, 2), (6, 3, 3), (7, 4, 1))
        ]
        original = [starter, backup, forward, outgoing]
        planned = [midfielder, backup, forward, hill]
        transfers = [{"out": starter, "in": midfielder}, {"out": outgoing, "in": hill}]

        def score(squad, weeks):
            points = 50 if hill not in squad else (52 if midfielder in squad else 51.6)
            return points * len(weeks)

        env = {
            "Counter": Counter, "player_key": lambda p: p["id"], "get_cost_m": lambda p: 5,
            "get_position_id": lambda p: p["element_type"], "availability_ok": lambda p: True,
            "_availability_chance": lambda p: 100, "get_expected_minutes": lambda p: 90,
            "_lineup_window_score": score,
            "best_gameweek_lineup": lambda squad, *a: {"xi": [p for p in squad if p != backup]},
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "club_slot", "exec"), env)
        alternate = env["_retain_starter_when_freeing_club_slot"](
            original, planned, transfers, [keeper], 2.3, [17, 18], [17, 18], {}
        )
        _, final, bank, moves, _ = alternate
        self.assertEqual(moves[0]["out"], backup)
        self.assertEqual(moves[0]["in"], keeper)
        self.assertEqual(moves[1]["in"], hill)
        self.assertIn(starter, final)
        self.assertNotIn(backup, final)
        self.assertAlmostEqual(bank, 2.3)
        env["_lineup_window_score"] = lambda squad, weeks: (55 if midfielder in squad else 51) * len(weeks)
        self.assertIsNone(env["_retain_starter_when_freeing_club_slot"](
            original, planned, transfers, [keeper], 2.3, [17, 18], [17, 18], {}
        ))

    def test_five_week_route_checks_resale_without_ft_cap_package(self):
        tree = ast.parse(Path("pages/2_Transfers.py").read_text(encoding="utf8"))
        names = {"_build_transfer_route_core", "_lineup_window_score", "apply_transfer"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        original, purchase, replacement = (
            {"id": 1, "web_name": "Original", "xp": 4.0},
            {"id": 2, "web_name": "Purchase", "xp": 5.0},
            {"id": 3, "web_name": "Replacement", "xp": 5.5},
        )

        def recommend(squad, pool, bank, gws, **kwargs):
            incoming = {16: purchase, 17: replacement}.get(gws[0])
            return {"out": squad[0], "in": incoming, "new_bank": bank - 0.1} if incoming else None

        env = {
            "st": SimpleNamespace(session_state={}),
            "_execution_window": list,
            "best_gameweek_lineup": lambda squad, *_: {"total_xp": squad[0]["xp"]},
            "free_transfer_required_gain": lambda *args, **kwargs: 0.4,
            "best_one_transfer": recommend,
            "player_key": lambda p: p["id"],
            "get_position_id": lambda p: 2,
            "_full_horizon_gain_for_move": lambda before, after, gws: after[0]["xp"] - before[0]["xp"],
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "transfer_core", "exec"), env)
        build = env["_build_transfer_route_core"]
        full = build([original], [original, purchase, replacement], [16, 17, 18, 19, 20], starting_bank_m=1)
        first_only = build([original], [original, purchase, replacement], [16, 17, 18, 19, 20],
                           starting_bank_m=1, first_week_only=True)
        self.assertEqual(first_only, full[:1])
        self.assertEqual(full[0]["squad"], [purchase])
        self.assertEqual(full[1]["action"], "ROLL")
        self.assertEqual(full[1]["squad"], [purchase])
        self.assertEqual(full[1]["bank_after"], full[0]["bank_after"])

    def test_favourable_fixture_protects_proven_attacker_with_underlying_threat(self):
        p = self.player(1, 3, 69, 4.9, minutes=74, points=81, blanks=True)
        p.update(dynamic_opponent_fdr_by_gw={"GW13": 1.97}, fixture_team_xg=2.2,
                 fixture_opponent_xg=1.0)
        for row in p["current_season_history"]:
            row.update(expected_goals=0.4, expected_assists=0.15)
        self.assertTrue(owned_transfer_evidence(p, [p], [13])["fixture_hold"])
        self.assertFalse(owned_transfer_evidence(
            {**p, "status": "i"}, [p], [13])["fixture_hold"])
        self.assertFalse(owned_transfer_evidence(
            {**p, "dynamic_opponent_fdr_by_gw": {"GW13": 4.5}, "fixture_team_xg": 1.2},
            [p], [13])["fixture_hold"])

    def test_forward_matchup_protects_a_proven_forward_through_recent_blanks(self):
        p = self.player(1, 4, 67, 4.58, minutes=78.5, points=81, blanks=True)
        p.update(fixture_team_xg=2.24, fixture_opponent_xg=.98, predicted_xg=.47,
                 upcoming_fixtures={"GW13": {"opponent_display": "Opponent (A)"}})
        for row in p["current_season_history"]:
            row.update(expected_goals=.12, expected_assists=.05)
        with patch("utils.shared_team_optimizer.forward_matchup", return_value=(7, 6, 3.68)):
            evidence = owned_transfer_evidence(p, [p], [13, 14])
            self.assertTrue(evidence["repair_priority"])
            self.assertTrue(evidence["fixture_hold"])
            self.assertIn("6 goals from 3.68 xG", evidence["matchup_reason"])
            weakened = {**p, "predicted_xg": .25}
            self.assertFalse(owned_transfer_evidence(weakened, [weakened], [13, 14])["fixture_hold"])
            self.assertFalse(owned_transfer_evidence(p, [p], [14, 15])["fixture_hold"])

    def test_fixture_hold_uses_evidence_for_midfielders_defenders_and_keepers(self):
        for position in (1, 2, 3):
            with self.subTest(position=position):
                p = self.player(1, position, 55, 4.5, minutes=78, points=81, blanks=True)
                p.update(fixture_team_xg=2.1, fixture_opponent_xg=.9, fixture_cs_prob=43,
                         predicted_xg=.23, predicted_xa=.24,
                         upcoming_fixtures={"GW13": {"opponent_display": "Opponent (A)"}})
                for row in p["current_season_history"]:
                    row.update(expected_goals=.05, expected_assists=.04)
                with patch("utils.shared_team_optimizer.venue_position_matchup", return_value=(7, 5, 5.60)) as matchup:
                    evidence = owned_transfer_evidence(p, [p], [13])
                    self.assertTrue(evidence["fixture_hold"])
                    self.assertIn("Opponent", evidence["matchup_reason"])
                    matchup.assert_called_once_with("Opponent", 13, False, "MID" if position == 3 else "TEAM")
                    self.assertFalse(owned_transfer_evidence({**p, "status": "i"}, [p], [13])["fixture_hold"])

    def test_transfer_lineup_cache_preserves_results_order_and_private_containers(self):
        from utils.shared_team_optimizer import weekly_lineup_projection
        tree = ast.parse(Path('pages/2_Transfers.py').read_text(encoding='utf8'))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'best_gameweek_lineup')
        env = {'_WEEKLY_LINEUP_CACHE': {}}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'lineup_cache', 'exec'), env)
        squad = [self.player(i+1, pos, 50, 3+i/10) for i,pos in
                 enumerate([1]*2+[2]*5+[3]*5+[4]*3)]
        original = copy.deepcopy(squad)
        expected = weekly_lineup_projection(squad, 13, points_only=True)
        with patch('utils.shared_team_optimizer.weekly_lineup_projection',
                   wraps=weekly_lineup_projection) as solve:
            first = env['best_gameweek_lineup'](squad, 13, [13,14])
            self.assertEqual(first, expected)
            first['xi'].clear()
            first['bench'].reverse()
            first['total_xp'] = -1
            self.assertEqual(env['best_gameweek_lineup'](squad,13,[13]), expected)
            self.assertEqual(solve.call_count, 1)
            env['best_gameweek_lineup'](squad, 14)
            env['best_gameweek_lineup'](list(reversed(squad)), 13)
            # A newly loaded snapshot may use the same IDs with new forecasts.
            refreshed = copy.deepcopy(squad)
            refreshed[0]['predicted_xp_by_gw']['GW13'] = 20
            self.assertEqual(env['best_gameweek_lineup'](refreshed,13),
                             weekly_lineup_projection(refreshed, 13, points_only=True))
            self.assertEqual(solve.call_count, 4)
        self.assertEqual(squad, original)
        # Another page run/session has an independent, initially empty cache.
        other = {'_WEEKLY_LINEUP_CACHE': {}}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'lineup_cache', 'exec'), other)
        self.assertEqual(other['_WEEKLY_LINEUP_CACHE'], {})

    def player(self,pid,pos,cost,xp,minutes=85,points=50,blanks=False):
        return dict(id=pid,web_name=str(pid),element_type=pos,team_name=str(pid),now_cost=cost,
                    predicted_xp_by_gw={'GW13':xp,'GW14':xp,'GW15':xp},next_gameweek=13,
                    expected_minutes=minutes,total_points=points,form=5.,status='a',
                    dynamic_opponent_fdr_by_gw={'GW13':2.,'GW14':2.,'GW15':2.},
                    current_season_history=[dict(round=g,minutes=minutes,total_points=1 if blanks else 5,
                                                expected_goals=.3,expected_assists=.2) for g in (10,11,12)])

    def test_transfer_captain_preference_and_home_guard_preserve_xi(self):
        from utils.shared_team_optimizer import weekly_lineup_projection
        tree = ast.parse(Path('pages/2_Transfers.py').read_text(encoding='utf8'))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'best_gameweek_lineup')
        env = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'transfer_captain', 'exec'), env)
        squad = [self.player(i+1, pos, 50, 3) for i, pos in
                 enumerate([1]*2+[2]*5+[3]*5+[4]*3)]
        home, away = squad[7], squad[12]
        home['predicted_xp_by_gw']['GW13'] = 6
        away['predicted_xp_by_gw']['GW13'] = 5.8
        home['upcoming_fixtures'] = {'GW13': {'team_display': 'Home (H)'}}
        away['upcoming_fixtures'] = {'GW13': {'team_display': 'Away (A)'}}
        baseline = weekly_lineup_projection(squad, 13, points_only=True)
        with patch('utils.shared_team_optimizer.choose_model_captain', return_value=away):
            for difficulty, expected in [(2.49, away), (2.5, home)]:
                away['dynamic_opponent_fdr_by_gw']['GW13'] = difficulty
                result = env['best_gameweek_lineup'](squad, 13)
                for key in ('xi', 'bench', 'formation', 'base_xp'):
                    self.assertEqual(result[key], baseline[key])
                self.assertIs(result['captain'], expected)
                self.assertAlmostEqual(result['total_xp'], baseline['base_xp'] +
                                       expected['predicted_xp_by_gw']['GW13'])

    def test_lineup_and_horizon_use_published_xp_before_form_preferences(self):
        from utils.shared_team_optimizer import weekly_lineup_projection, player_gw_xp, player_selection_evidence
        values=[(1,3),(1,2),(2,4),(2,4),(2,4),(2,1),(2,1),
                (3,8),(3,7),(3,6),(3,4.09),(3,4.26),(4,8),(4,7),(4,5)]
        squad=[self.player(i+1,pos,50,xp) for i,(pos,xp) in enumerate(values)]
        low,high=squad[10],squad[11]
        for p,points in ((low,20),(high,1)):
            for row in p['current_season_history']:row['total_points']=points
            p['xp_components_by_gw']={'GW13':dict(goal=1.,assist=1.,clean_sheet=.3)}
        before=copy.deepcopy(squad)
        result=weekly_lineup_projection(squad, 13, points_only=True)
        self.assertIn(high,result['xi']);self.assertIn(low,result['bench'])
        expected=sum(player_gw_xp(p,13) for p in result['xi'])+player_gw_xp(result['captain'],13)
        self.assertAlmostEqual(result['total_xp'],expected)
        for p in squad:
            self.assertEqual(owned_transfer_evidence(p,squad,[13,14]),player_selection_evidence(p,squad,[13,14]))
            p['optimizer_xp_by_gw']={'GW13':999.,'GW14':999.}
        tree=ast.parse(Path('pages/2_Transfers.py').read_text(encoding='utf8'))
        names={'best_gameweek_lineup','fixed_squad_horizon_objective_raw','fixed_squad_horizon_objective'}
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        env={'player_key':lambda p:str(p['id']),'_FIXED_SQUAD_OBJECTIVE_CACHE':{}}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'published_xp_accounting','exec'),env)
        self.assertAlmostEqual(env['best_gameweek_lineup'](squad,13)['total_xp'],expected)
        horizon=sum(weekly_lineup_projection(squad, g, points_only=True)['total_xp'] for g in (13,14))
        self.assertAlmostEqual(env['fixed_squad_horizon_objective'](squad,[13,14]),horizon)
        for p in squad:p.pop('optimizer_xp_by_gw')
        self.assertEqual(squad,before)

    def test_bad_fixture_is_benchable_and_two_blanks_need_other_evidence(self):
        p=self.player(1,3,60,5)
        p['dynamic_opponent_fdr_by_gw']['GW13']=4.5
        e=owned_transfer_evidence(p,[p],[13,14,15])
        self.assertTrue(e['proven_core']);self.assertTrue(e['benchable_fixture'])
        for r in p['current_season_history'][-2:]:r['total_points']=1
        self.assertFalse(owned_transfer_evidence(p,[p],[13,14,15])['repair_priority'])
        p['expected_minutes']=65
        self.assertTrue(owned_transfer_evidence(p,[p],[13,14,15])['repair_priority'])

    def test_three_attacker_blanks_are_reviewed_with_normal_minutes(self):
        p=self.player(1,4,72,4.52,76,blanks=True)
        before=copy.deepcopy(p)
        e=owned_transfer_evidence(p,[p],[13])
        self.assertEqual(e['consecutive_blanks'],3)
        self.assertTrue(e['repair_priority'])
        self.assertFalse(e['incoming_good'])
        self.assertEqual(p,before)
        # Future outcomes cannot create a pre-deadline repair signal.
        p['current_season_history'][0]['total_points']=5
        p['current_season_history'].append(dict(round=13,minutes=90,total_points=0,
                                               expected_goals=0,expected_assists=0))
        self.assertFalse(owned_transfer_evidence(p,[p],[13])['repair_priority'])
        # A defender's run of lost clean sheets is not an attacker blank rule.
        p=before;p['element_type']=2
        self.assertFalse(owned_transfer_evidence(p,[p],[13])['repair_priority'])

    def test_funding_pair_is_legal_as_a_package_and_does_not_mutate(self):
        mid=self.player(1,3,55,2,65,blanks=True)
        defender=self.player(2,2,58,2,65,blanks=True)
        upgrade=self.player(3,3,77,6)
        funding=self.player(4,2,51,2.3)
        squad=[mid,defender];pool=squad+[upgrade,funding];before=copy.deepcopy(pool)
        cost=lambda p:p['now_cost']/10
        score=lambda s,g:sum(p['predicted_xp_by_gw'][f'GW{g}'] for p in s)
        def legal(s,a,b,bank):
            return b['id'] not in {p['id'] for p in s} and cost(b)<=cost(a)+bank+1e-9
        result=owned_repair_package(squad,pool,[13,14,15],2.1,2,score,legal,cost)
        self.assertEqual([(a['id'],b['id']) for a,b in result['moves']],[(2,4),(1,3)])
        self.assertAlmostEqual(result['bank'],.6)
        self.assertGreater(result['current_gain'],0)
        self.assertEqual(pool,before)
        self.assertIsNone(owned_repair_package(squad,pool,[13],-5,2,score,legal,cost))

    def test_persistent_unavailability_does_not_get_season_rank_protection(self):
        p=self.player(1,1,50,5)
        p['status']='i'
        e=owned_transfer_evidence(p,[p],[13])
        self.assertTrue(e['repair_priority']);self.assertFalse(e['proven_core'])
        self.assertFalse(e['incoming_good'])

    def test_route_preserves_requested_hit_and_two_ft_equivalence(self):
        # Exercise the real wrapper without executing the Streamlit page/UI.
        tree=ast.parse(Path('pages/2_Transfers.py').read_text(encoding='utf8'))
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef)
               and n.name in {'_build_transfer_route_candidate', '_select_transfer_route_week'}]
        a,b,c,d=[self.player(i,3 if i%2 else 2,50,5) for i in range(1,5)]
        first=dict(gw=13,squad=[a,b],transfers=[],bank_after=2.,gw_after=10.,hit_cost=0.,gain=0.)
        repair=dict(squad=[c,d],bank=1.,current_gain=2.,horizon_gain=2.,evidence={},moves=[(a,c),(b,d)])
        env={'owned_repair_package':lambda *args:copy.deepcopy(repair),
             '_build_transfer_route_multi_hit_reference':lambda **kw:[copy.deepcopy(first)],
             'best_gameweek_lineup':lambda s,g,t:{'total_xp':sum(p['predicted_xp_by_gw']['GW13'] for p in s)},
             'transfer_is_legal':lambda *a:True,'get_cost_m':lambda p:5.,
             'get_position_id':lambda p:p['element_type'],'availability_ok':lambda p:True,
             'get_expected_minutes':lambda p:85.,'_full_horizon_gain_for_move':lambda *a:2.,
             'player_key':lambda p:str(p['id']), '_execution_window':list,
             '_retain_starter_when_freeing_club_slot':lambda *args:None}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'transfer_wrapper','exec'),env)
        paid=env['_build_transfer_route_candidate']([a,b],[a,b,c,d],[13],starting_ft=1,max_hits_per_gw=1)
        free=env['_build_transfer_route_candidate']([a,b],[a,b,c,d],[13],starting_ft=2,max_hits_per_gw=0)
        self.assertEqual(paid[0]['squad'],free[0]['squad'])
        self.assertEqual(paid[0]['hit_cost'],4.)
        self.assertEqual(paid[0]['hits_used'],1)
        self.assertEqual(free[0]['hit_cost'],0.)
        self.assertEqual(free[0]['free_transfers_used'],2)
        self.assertEqual(paid[0]['gw_after_net'],free[0]['gw_after_net']-4.)
        # A proven-core preference must never hide a clearly superior upgrade.
        e,f=self.player(5,3,50,20),self.player(6,2,50,20)
        first.update(squad=[e,f],transfers=[dict(out=a,**{'in':e}),dict(out=b,**{'in':f})],
                     gw_after=40.,gain=30.)
        repair['evidence']={str(a['id']):dict(proven_core=True)}
        superior=env['_build_transfer_route_candidate']([a,b],[a,b,e,f],[13],starting_ft=2,max_hits_per_gw=0)
        self.assertEqual([p['id'] for p in superior[0]['squad']],[5,6])
        # Replanning the tail must retain initial sales, preventing an immediate
        # buyback of the weak asset that was just removed.
        tail_args={}
        def reference(**kw):
            if kw['target_gws']==[14]:
                tail_args.update(kw)
                return [dict(first, gw=14, transfers=[])]
            return [copy.deepcopy(first)]
        env['_build_transfer_route_multi_hit_reference']=reference
        env['owned_repair_package']=lambda squad, pool, gws, *args: None if gws == [14] else copy.deepcopy(repair)
        env['_build_transfer_route_candidate']([a,b],[a,b,e,f],[13,14],starting_ft=2,max_hits_per_gw=0)
        self.assertEqual(tail_args['recent_sales'],{'1':13,'2':13})

    def test_later_week_matches_three_move_capacity_with_different_ft_balances(self):
        tree = ast.parse(Path('pages/2_Transfers.py').read_text(encoding='utf8'))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in {'_build_transfer_route_candidate', '_select_transfer_route_week'}]
        squad = [{'id': i, 'web_name': str(i)} for i in range(3)]
        arrivals = [{'id': i, 'web_name': str(i)} for i in range(3, 6)]

        def reference(**kwargs):
            gw = kwargs['target_gws'][0]
            if gw == 16:
                return [dict(gw=gw, squad=squad, transfers=[], bank_after=2.3, gw_after=50, gain=0)]
            self.assertEqual(kwargs['starting_ft'] + kwargs['max_hits_per_gw'], 3)
            self.assertEqual(kwargs['starting_bank_m'], 2.3)
            moves = [{'out': out, 'in': inc} for out, inc in zip(squad, arrivals)]
            return [dict(gw=gw, squad=arrivals, transfers=moves, bank_after=1.8,
                         gw_after=53, gain=-5, hit_cost=8)]

        env = dict(_build_transfer_route_multi_hit_reference=reference,
                   owned_repair_package=lambda *args: None, transfer_is_legal=None,
                   get_cost_m=None, player_key=lambda p: p['id'])
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'transfer_wrapper', 'exec'), env)
        build = env['_build_transfer_route_candidate']
        for ft, hits in ((2, 0), (1, 1)):
            route = build(squad, squad + arrivals, [16, 17], starting_bank_m=2.3,
                          starting_ft=ft, max_hits_per_gw=hits)
            self.assertEqual(route[0]['action'], 'ROLL')
            self.assertEqual([(t['out']['id'], t['in']['id']) for t in route[1]['transfers']],
                             [(0, 3), (1, 4), (2, 5)])
            self.assertEqual(route[1]['hits_used'], hits)
            self.assertEqual(route[1]['gw_after_net'], 53 - 4 * hits)
        standalone = build(squad, squad + arrivals, [17], starting_bank_m=2.3,
                           starting_ft=1, max_hits_per_gw=2)
        self.assertEqual([t['in']['id'] for t in standalone[0]['transfers']], [3, 4, 5])
        self.assertEqual(standalone[0]['hits_used'], 2)

    def test_hit_package_checks_funding_starter_and_weekly_target(self):
        tree = ast.parse(Path('pages/2_Transfers.py').read_text(encoding='utf8'))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in {'_hit_package_useful', 'player_gw_xp', 'player_key', 'fixture_fdr'}]
        env = {}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'hit_package', 'exec'), env)
        check = env['_hit_package_useful']
        starter = dict(id=1, form=5, team_fdr=2, predicted_xP=4.6)
        cheaper = dict(id=2, predicted_xP=4.0)
        target = dict(id=3)
        moves = [{'out': starter, 'in': cheaper, 'paid': False},
                 {'out': dict(id=4), 'in': target, 'paid': True}]
        before = dict(xi=[starter], total_xp=55)
        after = dict(xi=[target], total_xp=56)
        self.assertFalse(check(moves, before, after, 1, {'3'}, 4))
        after['xi'].append(cheaper)
        self.assertFalse(check(moves[::-1], before, after, 1, {'3'}, 4))
        before['xi'] = []
        self.assertFalse(check(moves, before, after, 1, {'8'}, 4))
        self.assertTrue(check(moves, before, after, 1, {'3'}, 4))
        after['total_xp'] = 59
        self.assertTrue(check(moves, before, after, 1, {'8'}, 4))

    def test_recommendation_compares_complete_net_routes_with_rolling(self):
        tree = ast.parse(Path('pages/2_Transfers.py').read_text(encoding='utf8'))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in {'build_transfer_route', '_hit_week_weights', '_paid_players_start_in_both_weeks'}]
        env = {'_current_gw_optimal_xi_keys': lambda *args: set(),
               '_hit_package_useful': lambda *args: True,
               'best_gameweek_lineup': lambda squad, gw, _: {
                   'total_xp': squad[gw - 18], 'xi': [{'id': 2 if squad in ([51, 52], [54, 52]) else 1}]},
               'player_key': lambda player: player['id'], '_one_free_transfer_openings': lambda *a: []}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'route_selection', 'exec'), env)

        def candidate(points, hits, weeks=(18, 19)):
            return [dict(gw=gw, squad=points, hit_cost=4 if hits and gw == 18 else 0,
                         transfers=[{'in': {'id': 2 if points == [54, 52] else 1}, 'paid': True}] if hits else [],
                         action='HIT' if hits else 'TRANSFER', gain=999)
                    for gw in weeks]

        free = candidate([51, 52], False)
        for paid, expected, net in (
            (candidate([54, 52], True), 'TRANSFER', 103),
            (candidate([52, 53], True), 'HIT', 101),
            (candidate([54, 53], True), 'HIT', 103),
            (candidate([52, 56], True), 'HIT', 104),
            (candidate([50, 60], True), 'TRANSFER', 103),
            (candidate([70, 70], True, (18,)), 'TRANSFER', 103),
        ):
            with self.subTest(expected=expected, paid=paid):
                env['_build_transfer_route_candidate'] = (
                    lambda *args, max_hits_per_gw, opening, **kwargs: paid if max_hits_per_gw or opening else free
                )
                route = env['build_transfer_route']([50, 50], [], [18, 19], max_hits_per_gw=1)
                self.assertEqual(route[0]['action'], expected)
                self.assertEqual(sum(s['gw_after_net'] for s in route), net)
                self.assertEqual(sum(s['gw_after_net'] - s['gw_rolling'] for s in route), net - 100)
                if expected == 'HIT':
                    self.assertEqual(route[0]['opening_hit_gain_vs_free_route'], net - 103)

        # A requested hit may use another starter after the weekly XI search fails.
        env['_current_gw_optimal_xi_keys'] = lambda *args: {99}
        env['_hit_package_useful'] = lambda moves, before, after, gw, targets, cost: not targets
        env['_alternative_paid_openings'] = lambda *args: []
        env['_build_transfer_route_candidate'] = lambda *args, max_hits_per_gw, opening, **kw: (
            candidate([52, 53], True) if max_hits_per_gw or opening else free
        )
        for limit, action in [(0, 'TRANSFER'), (1, 'HIT')]:
            route = env['build_transfer_route']([50, 50], [object()], [18, 19], max_hits_per_gw=limit)
            self.assertEqual(route[0]['action'], action)
            if limit:
                self.assertEqual(route[0]['opening_hit_gain_vs_free_route'], -2)
        env['_hit_package_useful'] = lambda *args: True

        later_paid = candidate([53, 54], True)
        later_paid[1]['hit_cost'] = 4
        env['_build_transfer_route_candidate'] = lambda *args, max_hits_per_gw, opening, **kwargs: (
            later_paid if max_hits_per_gw else candidate([53, 54], True) if opening else free
        )
        route = env['build_transfer_route']([50, 50], [], [18, 19], max_hits_per_gw=1)
        self.assertEqual([step['hit_cost'] for step in route], [4, 0])

        alternative = candidate([53, 52], True)
        env['_alternative_paid_openings'] = lambda *args: [alternative[0]]
        env['_build_transfer_route_candidate'] = lambda *args, max_hits_per_gw, opening, **kwargs: (
            alternative if opening is alternative[0] else candidate([54, 52], True) if max_hits_per_gw or opening else free
        )
        route = env['build_transfer_route']([50, 50], [object()], [18, 19], max_hits_per_gw=1)
        self.assertEqual([step['hit_cost'] for step in route], [4, 0])
        self.assertEqual(route[0]['gw_after'], 53)

        env['best_gameweek_lineup'] = lambda squad, gw, _: {
            'total_xp': squad[gw - 18], 'xi': [{'id': 1}] if gw == 18 else [],
        }
        route = env['build_transfer_route']([50, 50], [], [18, 19], max_hits_per_gw=1)
        self.assertTrue(all(step['hit_cost'] == 0 for step in route))

        env['_build_transfer_route_candidate'] = lambda *args, max_hits_per_gw, **kwargs: (
            candidate([52, 51], True) if max_hits_per_gw else candidate([49, 50], False)
        )
        route = env['build_transfer_route']([50, 50], [], [18, 19], starting_ft=4,
                                            max_hits_per_gw=1)
        self.assertEqual([s['action'] for s in route], ['ROLL', 'ROLL'])
        self.assertEqual([s['ft_for_next_gw'] for s in route], [5, 5])

    def test_recommendation_can_buy_one_player_from_a_two_transfer_package(self):
        tree = ast.parse(Path('pages/2_Transfers.py').read_text(encoding='utf8'))
        names = {'build_transfer_route', '_one_free_transfer_openings', '_hit_week_weights'}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        first = dict(id=1, web_name='Expensive midfielder', cost=8, xp=3)
        second = dict(id=2, web_name='Cheap midfielder', cost=5, xp=3)
        target = dict(id=3, web_name='Target midfielder', cost=7, xp=5)
        alternate = dict(id=4, web_name='Other midfielder', cost=6, xp=4)
        squad = [first, second]
        env = {
            'best_gameweek_lineup': lambda squad, gw, _: {'total_xp': sum(p['xp'] for p in squad)},
            'player_key': lambda p: p['id'], 'get_cost_m': lambda p: p['cost'],
            'transfer_is_legal': lambda squad, out, incoming, bank: bank + out['cost'] >= incoming['cost'],
            'apply_transfer': lambda squad, out, incoming: [incoming if p is out else p for p in squad],
            '_select_transfer_route_week': lambda *a, **kw: {'transfers': []},
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), 'bank_transfer', 'exec'), env)

        def candidate(*args, opening, **kwargs):
            if opening:
                extra = 3 if opening['ft_for_next_gw'] == 2 else 0
                future = [*opening['squad'], dict(xp=extra)]
                return [opening, dict(gw=19, squad=future, hit_cost=0, transfer_count=2)]
            package = [{'out': first, 'in': alternate}, {'out': second, 'in': target}]
            return [dict(gw=gw, squad=[target, alternate], hit_cost=0, transfers=package, transfer_count=2)
                    for gw in (18, 19)]

        env['_build_transfer_route_candidate'] = candidate
        result = env['build_transfer_route'](squad, [*squad, target, alternate], [18, 19], starting_ft=2)
        step = result[0]
        self.assertEqual(step["description"], "Expensive midfielder → Target midfielder")
        self.assertEqual(step["free_transfers_used"], 1)
        self.assertEqual(step["ft_remaining_after_moves"], 1)
        self.assertEqual(step["ft_for_next_gw"], 2)
        self.assertEqual(sum(step["gw_after_net"] for step in result), 19)

    def test_fresh_target_membership_does_not_discard_legal_repairs(self):
        tree=ast.parse(Path('pages/2_Transfers.py').read_text(encoding='utf8'))
        names={'_single_transfer_candidates','_protect_same_horizon_team_core',
               '_prefer_same_horizon_team_destinations','_prefer_team_target_progress'}
        nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        a,b=self.player(1,3,50,4),self.player(2,3,50,4,65,blanks=True)
        c,d=self.player(3,3,50,5),self.player(4,3,50,5)
        env={'player_key':lambda p:str(p['id']),
             'best_replacement_for_player':lambda out,*args,**kw:[dict(player=c if out['id']==1 else d,
                   gain=2.,score=2.,team_target_in=out['id']==1,team_target_out=out['id']==2)],
             'sell_urgency_score':lambda p:0.,'_availability_chance':lambda p:100.,
             'planner_owned_decision_tier':lambda *a:(1,'Hold'),
             'owned_transfer_evidence':lambda *a:{"fixture_hold": False},
             'squad_role_context':lambda *a:dict(role='CORE XI',priority_weight=1.,current_starter=True),
             '_active_team_target_keys':lambda *a:{'2','3'},
             'TEAM_CORE_SELL_PRIORITY_OVERRIDE':1.6,'TEAM_CORE_SELL_URGENCY_OVERRIDE':1.05}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'candidate_logic','exec'),env)
        result=env['_single_transfer_candidates']([a,b],[a,b,c,d],2.,[13,14])
        self.assertEqual({r['out']['id'] for r in result},{1,2})
        env['owned_transfer_evidence'] = lambda p, *args: {"fixture_hold": p is a}
        env['apply_transfer'] = lambda squad, out, inc: [inc if p is out else p for p in squad]
        env['CURRENT_GW_PROTECTION_TOLERANCE'] = 0.50
        env['fixed_squad_horizon_objective'] = lambda squad, gws: 50.5 if c in squad else 50
        result=env['_single_transfer_candidates']([a,b],[a,b,c,d],2.,[13,14])
        self.assertEqual({r['out']['id'] for r in result},{2})
        env['fixed_squad_horizon_objective'] = lambda squad, gws: 50.51 if c in squad else 50
        result=env['_single_transfer_candidates']([a,b],[a,b,c,d],2.,[13,14])
        self.assertEqual({r['out']['id'] for r in result},{1,2})
