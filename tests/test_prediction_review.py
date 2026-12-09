import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from utils.prediction_review import gameweek_review, last_snapshot
from utils.matchup_context import team_record, player_context
from utils.captaincy_tracking import record_ranking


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
    def test_candidate_neutrality_and_effect_bounds(self):
        from models.fixture_strength import predict_rates
        from models.fixture_venue import adjusted_rates, venue_model, fit_venue_effects
        model={'baseline':0.,'home_advantage':0.,'attack':{},'defence':{}}
        self.assertEqual(adjusted_rates(model,'A','B'),predict_rates(model,'A','B'))
        matches=[{'home':'a','away':'b','hg':8,'ag':0} for _ in range(40)]
        effects=fit_venue_effects(model,matches)
        self.assertTrue(all(abs(v)<=.1500001 for e in effects.values() for v in e.values()))
        self.assertLessEqual(adjusted_rates(venue_model(model,effects),'A','B')[0],__import__('math').exp(.3))
