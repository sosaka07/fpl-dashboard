import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from utils.prediction_review import gameweek_review, last_snapshot
from utils.matchup_context import team_record, player_context
from utils.captaincy_tracking import record_ranking


class BenchReplayTests(unittest.TestCase):
    def test_partial_pair_is_retried_and_explicit_zero_is_valid(self):
        from utils.prediction_review import learn_bench_policy
        players = [dict(id=i, web_name=str(i), element_type=pos, now_cost=45)
                   for i, pos in enumerate([1, 2, 1, 2, 2])]
        def solve(*args, bench_policy, **kwargs):
            bench = [players[2], players[3 if bench_policy == 'legacy' else 4]]
            return dict(squad=players[:2]+bench, starting_xi=players[:2], bench=bench,
                        weekly_captain_ids={'GW1': 0}, captain_adjusted_total_xp=9), None

        actual = {str(i): dict(minutes=90, total_points=3) for i in range(4)}
        fixtures = {'1': {'a': {'actual': {'finished': True}}}}
        with (patch('utils.prediction_review.read_json') as read,
              patch('utils.prediction_review.historical_selection_pool', return_value=players),
              patch('utils.captaincy_tracking.active_captain_policy', return_value='balanced'),
              patch('utils.shared_team_optimizer.solve_joint_squad_and_xi', side_effect=solve),
              patch('utils.shared_team_optimizer.choose_model_captain', return_value=players[1])):
            read.side_effect = [{}, fixtures, {'1': actual}, {}]
            first = learn_bench_policy(2)
            self.assertEqual(first['deferred_gameweeks'], [1])
            self.assertEqual(first['records'], [])
            actual['4'] = dict(minutes=0, total_points=0)
            read.side_effect = [{}, fixtures, {'1': actual}, {'bench_learning': first}]
            second = learn_bench_policy(2)
            self.assertEqual(second['deferred_gameweeks'], [])
            self.assertEqual(set(second['records'][0]['candidates']), {'legacy', 'usable'})


class CaptainHistoryTests(unittest.TestCase):
    def test_joint_goal_event_uses_player_and_team_rates_without_independence_error(self):
        import math,copy
        from utils.shared_team_optimizer import captain_goal_environment
        p=dict(element_type=4,next_gameweek=15,expected_minutes=90.,
               xp_components_by_gw={'GW15':dict(goal=4.,availability_multiplier=1.,
                    minutes_probabilities_if_available=dict(play=1.))},
               fixture_team_xg_by_gw={'GW15':2.})
        original=copy.deepcopy(p);r=captain_goal_environment(p,15)
        self.assertAlmostEqual(r['player_goal_and_team_two_plus'],1-math.exp(-1)-math.exp(-2))
        self.assertLessEqual(r['player_goal_and_team_two_plus'],r['player_goal_probability'])
        self.assertEqual(p,original)
        p['fixture_team_xg_by_gw']['GW15']=3.
        self.assertGreater(captain_goal_environment(p,15)['player_goal_and_team_two_plus'],r['player_goal_and_team_two_plus'])
        p=original;p['xp_components_by_gw']['GW15']['availability_multiplier']=.5
        p['xp_components_by_gw']['GW15']['goal']=2.
        self.assertAlmostEqual(captain_goal_environment(p,15)['player_goal_and_team_two_plus'],
                               .5*r['player_goal_and_team_two_plus'])

    def test_joint_goal_signal_is_neutral_for_unknown_or_incoherent_inputs(self):
        from utils.shared_team_optimizer import captain_goal_environment,captain_selection_bonus
        p=dict(element_type=3,next_gameweek=15,expected_minutes=85.,current_season_history=[])
        self.assertIsNone(captain_goal_environment(p,15))
        self.assertEqual(captain_selection_bonus(p,15,'joint_goal_environment'),captain_selection_bonus(p,15,'balanced'))
        p.update(xp_components_by_gw={'GW15':dict(goal=10.)},fixture_team_xg_by_gw={'GW15':.2})
        self.assertIsNone(captain_goal_environment(p,15))

    def test_experimental_captain_policy_remains_bounded_and_shared(self):
        from utils.shared_team_optimizer import captain_selection_bonus,choose_model_captain
        from utils.captaincy_decisions import ranked
        players=[dict(id=i,web_name=str(i),position='FWD',element_type=4,status='a',next_gameweek=15,
                      expected_minutes=85.,predicted_xp_by_gw={'GW15':xp},current_season_history=[],
                      xp_components_by_gw={'GW15':dict(goal=3.,availability_multiplier=1.)},
                      fixture_team_xg_by_gw={'GW15':team}) for i,xp,team in [(1,8.,1.5),(2,5.5,3.)]]
        with patch('utils.captaincy_tracking.active_captain_policy',return_value='joint_goal_environment'):
            captain=choose_model_captain(players,15)
            self.assertEqual(captain['id'],1)
            self.assertEqual(ranked(players,15,'Balanced',1)[0]['player']['id'],captain['id'])
            self.assertTrue(all(abs(captain_selection_bonus(p,15))<=1. for p in players))

    def test_new_bench_method_must_survive_later_weeks_without_seeing_target(self):
        from utils.prediction_review import select_bench_policy
        records=[dict(gw=g,candidates={name:dict(actual=(10. if g<8 else 1.) if name=='usable' else 5.)
                                      for name in ('legacy','usable')}) for g in range(2,12)]
        report=select_bench_policy(records,12)
        self.assertEqual(report['selected_bench_policy'],'legacy')
        self.assertFalse(report['validation_passed'])
        self.assertEqual(report,select_bench_policy(records+[dict(gw=12,candidates={
            'legacy':dict(actual=0.),'usable':dict(actual=1000.)})],12))

    def test_replay_pool_keeps_frozen_prices_ranks_and_excludes_future_process(self):
        import copy
        from utils.prediction_review import historical_selection_pool
        player=dict(id=1,web_name='A',team_name='Club',element_type=3,position='MID',
                    now_cost=50,predicted_xp=5.,expected_minutes=85.,live_total_points=7,
                    live_minutes=180,availability_multiplier=1.)
        ph={'3':{'canonical':dict(saved_at_utc='2026-08-21T12:00:00Z',players={'1':player})}}
        fh={'1':{'f':{'actual':dict(kickoff_time='2026-08-01T12:00:00Z')}},
            '2':{'f':{'actual':dict(kickoff_time='2026-08-08T12:00:00Z')}},
            '3':{'f':dict(deadline_time='2026-08-22T12:00:00Z')}}
        ah={str(g):{'1':dict(id=1,minutes=90,total_points=99 if g>=3 else g,
                             expected_goals=99 if g>=3 else .1)} for g in (1,2,3,4)}
        original=copy.deepcopy((ph,fh,ah));p=historical_selection_pool(3,archives=(ph,fh,ah))[0]
        self.assertEqual(p['now_cost'],50);self.assertEqual(p['total_points'],7)
        self.assertEqual([r['round'] for r in p['current_season_history']],[1,2])
        self.assertEqual(p['predicted_xp_by_gw'],{'GW3':5.})
        self.assertEqual((ph,fh,ah),original)

    def test_policy_selection_cannot_see_target_or_future_results(self):
        from utils.captaincy_tracking import select_captain_policy
        records=[dict(gw=g,policies={name:dict(actual=(5 if name=='balanced' else 4),xp=5.)
                    for name in ('balanced','raw_xp','attack_routes')}) for g in range(2,11)]
        expected=select_captain_policy(records,11)
        self.assertEqual(expected['selected_policy'],'balanced')
        future=dict(gw=11,policies={name:dict(actual=(100 if name=='raw_xp' else 0),xp=5.)
                                   for name in ('balanced','raw_xp','attack_routes')})
        self.assertEqual(expected,select_captain_policy(records+[future],11))

    def test_development_winner_cannot_be_promoted_after_failing_later_check(self):
        from utils.captaincy_tracking import select_captain_policy
        records=[]
        for g in range(2,12):
            policies={name:dict(actual=5.,xp=5.) for name in ('balanced','raw_xp','attack_routes')}
            policies['raw_xp']['actual']=10. if g<9 else 1.
            records.append(dict(gw=g,policies=policies))
        result=select_captain_policy(records,12)
        self.assertEqual(result['development_choice'],'raw_xp')
        self.assertEqual(result['selected_policy'],'balanced')
        self.assertFalse(result['validation_passed'])

    def test_policy_promotion_is_used_only_for_future_weeks(self):
        import tempfile,json
        from utils.captaincy_tracking import select_captain_policy,active_captain_policy
        records=[dict(gw=g,policies={name:dict(actual=(6. if name=='raw_xp' else 5.),xp=5.)
                    for name in ('balanced','raw_xp','attack_routes')}) for g in range(2,12)]
        report=select_captain_policy(records,12)
        self.assertTrue(report['validation_passed'])
        self.assertEqual(report['selected_policy'],'raw_xp')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'model_calibration.json').write_text(json.dumps(dict(captaincy_learning=report)),encoding='utf8')
            self.assertEqual(active_captain_policy(12,root),'raw_xp')
            self.assertEqual(active_captain_policy(11,root),'balanced')

    def test_sparse_dataframe_rows_can_be_archived_without_changing_valid_scores(self):
        import copy
        import pandas as pd
        from utils.captaincy_tracking import snapshot_captaincy_orders
        from utils.captaincy_decisions import ranked
        complete=dict(id=1,web_name='Complete',team_name='A',element_type=3,
            position='MID',expected_minutes=85,status='a',next_gameweek=15,
            predicted_xp_by_gw={'GW15':5.},xp_components_by_gw={'GW15':{'goal':1.,'assist':1.}},
            current_season_history=[],upcoming_fixtures={},fixture_cs_prob_by_gw={'GW15':30.})
        sparse=dict(id=2,web_name='Sparse',team_name='B',element_type=4,
            position='FWD',expected_minutes=70,status='a',next_gameweek=15,predicted_xP=3.)
        frame=pd.DataFrame([complete,sparse]);original=frame.copy(deep=True)
        # This is the exact failing boundary used by pipeline snapshot building.
        records=frame.to_dict('records')
        orders=snapshot_captaincy_orders(records,15)
        self.assertEqual(set(orders),{'Balanced','Safe','Aggressive'})
        for strategy,order in orders.items():
            self.assertEqual(len(order),2)
            before=next(r for r in ranked([copy.deepcopy(complete)],15,strategy) if r['name']=='Complete')
            after=next(r for r in order if r['name']=='Complete')
            self.assertEqual(after['xp'],before['xp'])
            self.assertEqual(after['decision_score'],before['decision_score'])
        pd.testing.assert_frame_equal(frame,original)
        json.dumps(orders,allow_nan=False)

    def stores(self):
        snapshot={'saved_at_utc':'2026-11-01T10:00:00Z','players':{
            '1':{'id':1,'web_name':'Higher forecast','team_name':'A','predicted_xp':6},
            '2':{'id':2,'web_name':'Saved captain','team_name':'B','predicted_xp':5}},
            'captaincy_orders':{'Balanced':[dict(id='2',name='Saved captain',xp=5),
                                             dict(id='1',name='Higher forecast',xp=6)]}}
        fixtures={'1':{'match':dict(home_team='A',away_team='B',deadline_time='2026-11-02T10:00:00Z',
            actual=dict(finished=True,kickoff_time='2026-11-02T12:00:00Z'))}}
        actual={'1':{'1':dict(team_name='A',total_points=12,minutes=90),
                     '2':dict(team_name='B',total_points=2,minutes=90)}}
        return {'1':{'canonical':snapshot}},fixtures,actual

    def test_saved_order_is_preserved_before_actuals_are_attached(self):
        import copy
        from utils.captaincy_tracking import captaincy_history_review
        stores=self.stores();before=copy.deepcopy(stores)
        result=captaincy_history_review(1,*stores)
        self.assertTrue(result['verified']);self.assertTrue(result['complete'])
        self.assertEqual([r['Player'] for r in result['rows']],['Saved captain','Higher forecast'])
        self.assertEqual(result['rows'][0]['Captain pts (2x)'],4)
        self.assertEqual(result['rows'][0]['Error'],-3)
        self.assertEqual(result['shortlist_best'],12)
        self.assertEqual(stores,before)

    def test_legacy_order_is_labelled_and_late_rerun_excluded(self):
        from utils.captaincy_tracking import captaincy_history_review
        players,fixtures,actual=self.stores()
        del players['1']['canonical']['captaincy_orders']
        players['1']['latest']={'saved_at_utc':'2026-11-03T10:00:00Z','players':{}}
        result=captaincy_history_review(1,players,fixtures,actual)
        self.assertIn('raw xP',result['source'])
        self.assertEqual(result['rows'][0]['Player'],'Higher forecast')
        self.assertEqual(result['saved_at'],'2026-11-01T10:00:00Z')

    def test_pending_fixture_does_not_become_a_zero_or_completed_shortlist(self):
        from utils.captaincy_tracking import captaincy_history_review
        players,fixtures,actual=self.stores()
        fixtures['1']['another']=dict(home_team='A',away_team='C',actual={'finished':False})
        result=captaincy_history_review(1,players,fixtures,actual)
        self.assertIsNone(result['rows'][1]['Actual pts'])
        self.assertIsNone(result['rows'][1]['Error'])
        self.assertFalse(result['complete']);self.assertIsNone(result['shortlist_best'])

    def test_unknown_timing_excludes_grading_even_with_actuals(self):
        from utils.captaincy_tracking import captaincy_history_review
        players,fixtures,actual=self.stores()
        players['1']['canonical']['saved_at_utc']='2026-11-03T10:00:00Z'
        result=captaincy_history_review(1,players,fixtures,actual)
        self.assertFalse(result['verified']);self.assertFalse(result['complete'])
        self.assertTrue(all(r['Error'] is None for r in result['rows']))

    def test_team_captain_is_reported_separately_from_global_order(self):
        from utils.captaincy_tracking import captaincy_history_review
        players,fixtures,actual=self.stores()
        team={'1':{'canonical':dict(saved_at_utc='2026-11-01T10:00:00Z',
              captain_id=1,captain_name='Higher forecast',captain_xp=6)}}
        result=captaincy_history_review(1,players,fixtures,actual,team_history=team)
        self.assertEqual(result['rows'][0]['Player'],'Saved captain')
        self.assertEqual(result['team_captain'],dict(name='Higher forecast',xp=6,actual=12))


class ReviewTests(unittest.TestCase):
    def write(self, root, name, value):
        (root/name).write_text(json.dumps(value), encoding='utf8')

    def test_partial_week_missing_chances_and_late_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            pred={'saved_at_utc':'2026-11-01T10:00:00Z','players':{
                '1':{'id':1,'web_name':'First','team_name':'A','predicted_xp':6,'predicted_xg':.8},
                '2':{'id':2,'web_name':'Pending','team_name':'C','predicted_xp':7}}}
            late={**pred,'saved_at_utc':'2026-11-03T10:00:00Z','players':{}}
            self.write(root,'player_prediction_history.json',{'1':{'canonical':pred,'latest':late}})
            self.write(root,'fixture_prediction_history.json',{'1':{
                'a__b':{'home_team':'A','away_team':'B','prediction':{'saved_at_utc':'2026-11-01T09:00:00Z','predicted_home_xg':1.5,'predicted_away_xg':1},
                        'actual':{'finished':True,'kickoff_time':'2026-11-02T12:00:00Z','home_goals':1,'away_goals':0}},
                'c__d':{'home_team':'C','away_team':'D'}}})
            self.write(root,'fpl_actual_history_26_27.json',{'1':{
                '1':{'id':1,'team_name':'A','minutes':90,'total_points':2,'goals_scored':0,'expected_goals':1.1},
                '2':{'id':2,'team_name':'C','minutes':0,'total_points':0}}})
            report=gameweek_review(1,root)
            self.assertEqual(report['completed_fixtures'],1)
            self.assertEqual(len(report['players']),1)
            self.assertEqual(report['players'][0]['Goals minus xG'],-1.1)
            self.assertEqual(report['captain_xp_order'][0]['Player'],'Pending')
            self.assertIsNone(report['captain_xp_order'][0]['Actual pts'])
            self.assertIsNone(next(r for r in report['fixtures'] if r['Team']=='B')['Actual xG'])

    def test_context_never_uses_target_or_future_result(self):
        rows=[(1,'a','b',2,0),(2,'a','b',99,99)]
        self.assertEqual(team_record(rows,'A',2,True)['gf'],2)

    def test_snapshot_cutoff_compares_instants_and_excludes_kickoff(self):
        self.assertIsNone(last_snapshot([{'saved_at_utc':'2026-11-02T12:00:00+00:00'}],
                                        '2026-11-02T12:00:00Z'))
        earlier={'saved_at_utc':'2026-11-02T12:59:00+01:00'}
        self.assertEqual(last_snapshot([earlier], '2026-11-02T12:00:00Z'), earlier)

    def test_deadline_selector_and_captain_error_attribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            early='2026-11-01T10:00:00Z'
            late='2026-11-02T11:30:00Z'
            players={str(i):dict(id=i,web_name=str(i),team_name='A',predicted_xp=5,expected_minutes=90)
                     for i in range(1,12)}
            snapshot=dict(saved_at_utc=early,players=players)
            self.write(root,'player_prediction_history.json',{'1':dict(canonical=snapshot,
                       latest=dict(saved_at_utc=late,players={}))})
            self.write(root,'fixture_prediction_history.json',{'1':{'a_b':dict(home_team='A',away_team='B',
                deadline_time='2026-11-02T11:00:00Z',actual=dict(finished=True,
                kickoff_time='2026-11-02T12:00:00Z',home_goals=1,away_goals=0))}})
            actual={str(i):dict(id=i,web_name=str(i),team_name='A',minutes=90,total_points=6) for i in range(1,12)}
            actual['1']['total_points']=2
            self.write(root,'fpl_actual_history_26_27.json',{'1':actual})
            team=dict(saved_at_utc=early,starting_xi=list(players.values()),base_xi_xp=55,
                      captain_id=1,captain_name='1',captain_xp=6)
            self.write(root,'fpl_prediction_history.json',{'1':dict(canonical=team)})
            before={p.name:p.read_bytes() for p in root.glob('*.json')}
            result=gameweek_review(1,root)
            self.assertEqual(result['snapshot_saved_at'],early)
            self.assertEqual(result['team_review']['actual_base_points'],62)
            self.assertEqual(result['team_review']['base_error'],7)
            self.assertEqual(result['team_review']['captain_error'],-4)
            self.assertEqual(result['team_review']['total_error'],3)
            self.assertIsInstance(result['captain_xp_order'],list)
            self.assertEqual(before,{p.name:p.read_bytes() for p in root.glob('*.json')})
            actual['2']['minutes']=0
            self.write(root,'fpl_actual_history_26_27.json',{'1':actual})
            self.assertNotIn('actual_total',gameweek_review(1,root)['team_review'])

    def test_recording_preserves_first_order_and_rejects_completed_week(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[{'player':{'id':1},'name':'A','xp':5,'decision_score':5.1}]
            record_ranking(2,'Balanced',rows,root=root)
            original=(root/'captaincy_prediction_history.json').read_bytes()
            with self.assertRaises(ValueError):record_ranking(2,'Balanced',rows,root=root)
            self.assertEqual(original,(root/'captaincy_prediction_history.json').read_bytes())
            self.write(root,'dynamic_team_ratings.json',{'prediction_updates':[
                {'gw':3,'home_team':'A','away_team':'B','score':'1-0','actual_result_source':'official_fpl_api'}]})
            with self.assertRaises(ValueError):record_ranking(3,'Balanced',rows,root=root)

    def test_context_does_not_change_captaincy_scores(self):
        from utils.captaincy_decisions import ranked
        players=[{'id':1,'web_name':'A','element_type':4,'predicted_xp_by_gw':{'GW12':5},'expected_minutes':80}]
        with patch('utils.matchup_context.player_context',return_value='venue evidence'):
            with_context=ranked(players,12)
        with patch('utils.matchup_context.player_context',return_value=''):
            without=ranked(players,12)
        self.assertEqual(with_context[0]['decision_score'],without[0]['decision_score'])


class VenueTests(unittest.TestCase):
    def test_badges_prefer_the_current_dynamic_fixture_rating(self):
        from utils.matchup_context import displayed_fixture_rating

        player = {
            "next_gameweek": 16, "team_fdr": 2, "fdr": 5,
            "dynamic_opponent_fdr_by_gw": {"GW16": 3.343, "GW17": 2.0},
            "dynamic_team_fdr_by_gw": {"GW16": 4.686},
        }
        self.assertEqual(displayed_fixture_rating(player), 3.343)
        self.assertEqual(displayed_fixture_rating(player, opponent=False), 4.686)
        player["dynamic_opponent_fdr_by_gw"]["GW16"] = float("nan")
        self.assertEqual(displayed_fixture_rating(player), 2)

    def test_candidate_neutrality_and_effect_bounds(self):
        from models.fixture_strength import predict_rates
        from models.fixture_venue import adjusted_rates, venue_model, fit_venue_effects
        model={'baseline':0.,'home_advantage':0.,'attack':{},'defence':{}}
        self.assertEqual(adjusted_rates(model,'A','B'),predict_rates(model,'A','B'))
        matches=[{'home':'a','away':'b','hg':8,'ag':0} for _ in range(40)]
        effects=fit_venue_effects(model,matches)
        self.assertTrue(all(abs(v)<=.1500001 for e in effects.values() for v in e.values()))
        self.assertLessEqual(adjusted_rates(venue_model(model,effects),'A','B')[0],__import__('math').exp(.3))
