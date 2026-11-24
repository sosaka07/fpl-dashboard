"""Run Streamlit page smoke tests on isolated copies; all HTTP is blocked."""
import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch
import requests
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent


# ==============================================================================
# [KEYWORD: ISOLATED_PAGE_SMOKE_TEST]
# Pages may archive displayed teams. Test copies prevent those UI side effects
# from changing the real prediction history or any user's saved squad/session.
# ==============================================================================
def main():
    report = {}
    with tempfile.TemporaryDirectory(prefix='fpl-page-smoke-') as directory:
        sandbox = Path(directory)
        for pattern in ('*.py','*.json','*.css'):
            for source in ROOT.glob(pattern):
                shutil.copy2(source,sandbox/source.name)
        for name in ('pages','utils','models','prediction_views','transfer_views','styles','assets','.streamlit'):
            source = ROOT/name
            if source.exists():
                shutil.copytree(source,sandbox/name,ignore=shutil.ignore_patterns('__pycache__'))
        previous = Path.cwd()
        try:
            os.chdir(sandbox)
            print('Isolated data copy ready; rendering dashboard',flush=True)
            with patch('requests.get',side_effect=requests.ConnectionError('Offline page smoke test')):
                app = AppTest.from_file(str(sandbox/'predictions.py'), default_timeout=60).run(timeout=60)
                report['predictions.py'] = [e.message for e in app.exception]
                print('Dashboard finished',flush=True)
                app.sidebar.radio(key='predictions_subview').set_value('Fixture Predictions').run(timeout=60)
                report['predictions_fixture_view'] = [e.message for e in app.exception]
                fixture_markup = ''.join(m.value for m in app.markdown)
                assert 'Most-likely outcome' in fixture_markup
                assert 'Exact score probability' in fixture_markup
                assert any('Other outcomes combined' in c.value for c in app.caption)
                print('Fixture prediction view finished',flush=True)
                app.sidebar.radio(key='predictions_subview').set_value('Captaincy Rankings').run(timeout=60)
                report['captaincy_shared_table'] = [e.message for e in app.exception]
                captain_markup = ''.join(m.value for m in app.markdown)
                assert 'data-fpl-shared-table="true"' in captain_markup
                assert 'Captain Score' in captain_markup
                for page in ('pages/1_Team.py','pages/2_Transfers.py','pages/3_History.py'):
                    print('Rendering '+page,flush=True)
                    if page == 'pages/2_Transfers.py':
                        app.session_state['persisted_transfer_squad_ids'] = list(custom_target)
                    app.switch_page(page).run(timeout=60)
                    report[page] = [e.message for e in app.exception]
                    if page=='pages/1_Team.py':
                        cards=[m.value for m in app.markdown if 'data-fpl-component="player-card"' in m.value]
                        assert len(cards)==15,f'Team must retain 11 starters and four bench cards; found {len(cards)}'
                        # [KEYWORD: SCREENSHOT_PREVIEW_SMOKE] Exercise the real
                        # preview/exit buttons in the disposable app session.
                        app.button(key='enter_team_screenshot_mode').click().run(timeout=60)
                        report['team_screenshot_preview']=[e.message for e in app.exception]
                        cards=[m.value for m in app.markdown if 'data-fpl-component="player-card"' in m.value]
                        assert len(cards)==15,'Screenshot preview lost squad cards'
                        assert app.button(key='capture_team_screenshot_mode') is not None
                        app.button(key='exit_team_screenshot_mode').click().run(timeout=60)
                        report['team_screenshot_exit']=[e.message for e in app.exception]
                        # [KEYWORD: BUDGET_CHIP_SMOKE] Custom budgets must not
                        # overwrite standard model history/registry records.
                        protected = {name: (sandbox/name).read_bytes() for name in
                                     ('fpl_prediction_history.json', '.model_optimal_targets.json') if (sandbox/name).exists()}
                        app.number_input(key='team_extra_budget').set_value(0.6).run(timeout=60)
                        report['team_custom_budget']=[e.message for e in app.exception]
                        assert app.session_state['squad_data']['squad_cost'] <= 100.6
                        custom_target = {str(p['id']) for p in app.session_state['squad_data']['squad']}
                        for name, content in protected.items():
                            assert (sandbox/name).read_bytes() == content, name+' changed for custom budget'
                        assert not any(b.key=='compare_defensive_diversification' for b in app.button)
                    if page=='pages/2_Transfers.py':
                        for mode in ('Wildcard', 'Free Hit'):
                            app.radio(key='transfer_chip_mode').set_value(mode).run(timeout=60)
                            app.number_input(key='transfer_chip_budget').set_value(100.6).run(timeout=60)
                            generate = next(b for b in app.button if b.label == f'🚀 Generate {mode} Squad')
                            generate.click().run(timeout=60)
                            report['chip_'+mode]=[e.message for e in app.exception]
                            assert not app.error, [e.value for e in app.error]
                            plan=app.session_state['transfer_chip_plan']
                            assert plan['mode']==mode and plan['result']['squad_cost']<=100.6
                            assert len(plan['result']['squad'])==15
                            if mode=='Wildcard':
                                assert {str(p['id']) for p in plan['result']['squad']}==custom_target
                            else:
                                assert len(plan['gws'])==1
                        app.radio(key='transfer_chip_mode').set_value('Normal transfers').run(timeout=60)
                        app.sidebar.radio(key='transfers_subview').set_value('Buy, Monitor, Sell, Avoid').run(timeout=60)
                        report['market_board_table']=[e.message for e in app.exception]
                        assert not any('market_view_all_' in str(b.key) for b in app.button)
                        for category in ('MONITOR', 'SELL', 'AVOID', 'BUY'):
                            app.button_group(key='market_board_detail_category').set_value(category).run(timeout=60)
                            report[f'market_board_{category.lower()}']=[e.message for e in app.exception]
                            assert app.session_state['market_board_detail_category']==category
                        app.selectbox(key='transfer_market_board_position').set_value('DEF').run(timeout=60)
                        report['market_board_position_filter']=[e.message for e in app.exception]
                        options = app.selectbox(key='transfer_market_board_player_search_v4').options
                        if options:
                            # AppTest select() expects the stable option ID,
                            # even though .options exposes formatted labels.
                            source_players=json.loads((sandbox/'fpl_predictions_latest.json').read_text(encoding='utf-8'))
                            search_player=next(p for p in source_players if p.get('element_type')==2)
                            search_id=str(search_player['id'])
                            app.selectbox(key='transfer_market_board_player_search_v4').set_value(search_id).run(timeout=60)
                            report['market_board_player_search']=[e.message for e in app.exception]
                            assert app.session_state['_market_board_last_search']==search_id
                    if page=='pages/3_History.py':
                        app.selectbox[0].set_value(11).run(timeout=60)
                        report['history_chance_quality_partial_week']=[e.message for e in app.exception]
                        markup=''.join(m.value for m in app.markdown)
                        assert 'Actual xG' in markup and 'Goals minus xG' in markup
                        app.selectbox[0].set_value(10).run(timeout=60)
                        report['history_completed_gameweek']=[e.message for e in app.exception]
                        markup=''.join(m.value for m in app.markdown)
                        assert 'data-fpl-component="player-card"' in markup,'Completed History pitch did not render'
                        app.selectbox(key='fixture_history_gw').set_value(10).run(timeout=60)
                        report['history_fixture_confidence']=[e.message for e in app.exception]
                        markup=''.join(m.value for m in app.markdown)
                        assert 'Probability of actual outcome' in markup
                        assert '1X2 correct' in markup
                        assert any(m.label=='Most-likely outcome accuracy' for m in app.metric)
                    print('Finished '+page,flush=True)
        finally:
            os.chdir(previous)
    output = ROOT/'review/model_improvement/page_smoke.json'
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    if any(report.values()):
        raise SystemExit('Page smoke test failed')


if __name__ == '__main__':
    main()
