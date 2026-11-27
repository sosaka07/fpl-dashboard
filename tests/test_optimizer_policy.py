"""Projected-points protection, legal squads and captaincy consistency."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils.shared_team_optimizer import (compute_model_optimal_target,horizon_weights,load_all_players,solve_joint_squad_and_xi,
    involvement_selection_bonus,choose_model_captain,CAPTAIN_NEAR_TIE_XP,BALANCED_HORIZON_TOLERANCE_PER_GW)
from utils import model_target_registry as registry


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
