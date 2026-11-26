"""Idempotent patch for existing FPL Predictor pages. Run from repository root."""
from pathlib import Path
root=Path(__file__).resolve().parent
pred=root/'predictions.py'
team=root/'pages'/'1_Team.py'
for p in (pred,team):
    if not p.exists(): raise SystemExit(f'Missing {p}; run this installer from your FPL_Predictor root')
s=pred.read_text(encoding='utf-8')
if '"Captaincy Rankings"' not in s:
    needle='["Player Predictions", "Fixture Predictions", "Floor / Ceiling"]'
    if needle not in s: raise SystemExit('Predictions navigation changed; no modifications made')
    s=s.replace(needle,'["Player Predictions", "Fixture Predictions", "Floor / Ceiling", "Captaincy Rankings"]',1)
    anchor='    elif prediction_view == "Floor / Ceiling":'
    if anchor not in s: raise SystemExit('Predictions branch not found')
    inject='''    elif prediction_view == "Captaincy Rankings":
        from utils.captaincy_views import show_captaincy
        from utils.captaincy_decisions import weekly_xp
        _captain_candidates = player_df.to_dict('records')
        _weeks = sorted({int(str(k)[2:]) for p in _captain_candidates
                         for k in (p.get('predicted_xp_by_gw') or {}).keys()
                         if str(k).startswith('GW') and str(k)[2:].isdigit()})
        _week = st.selectbox('Gameweek',_weeks,key='global_captaincy_gw') if _weeks else 8
        show_captaincy(_captain_candidates,_week,limit=10,key='global_captain')
'''
    s=s.replace(anchor,inject+anchor,1)
    pred.write_text(s,encoding='utf-8')
s=team.read_text(encoding='utf-8')
# Unified suggested captain & vice using exactly the same engine as global ranker.
start=s.find('def suggested_captaincy(starting_xi, gw):')
end=s.find('\ndef resolve_captaincy_for_gw(',start)
if start<0 or end<0: raise SystemExit('Team captaincy function not found')
replacement='''def suggested_captaincy(starting_xi, gw):
    """Shared xP/floor-ceiling captain ranking; no changes to team selection."""
    from utils.captaincy_decisions import ranked
    picks = ranked(starting_xi, gw, st.session_state.get('captaincy_shared_strategy', 'Balanced'), limit=2)
    if not picks:
        return None, None
    return picks[0]['player'], picks[1]['player'] if len(picks)>1 else None

'''
if 'from utils.captaincy_decisions import ranked' not in s[start:end]:
    s=s[:start]+replacement+s[end:]
needle='    # Advanced controls above are optional; chip planner remains below.'
if 'CAPTAINCY_SHARED_VIEWS_V1' not in s:
    if needle not in s: raise SystemExit('Team view injection location not found')
    inject='''    # CAPTAINCY_SHARED_VIEWS_V1 — decision support only; canonical xP & optimizer untouched.
    with st.expander('Captaincy & Lineup · Selected Squad', expanded=False):
        from utils.captaincy_views import show_captaincy, show_lineup
        _c_gw = st.selectbox('Review GW', target_gws, key='shared_team_review_gw')
        _c_key = f'GW{_c_gw}'
        _by_id = {str(p.get('id')):p for p in current_squad}
        _ids = (squad_data.get('weekly_xi_ids') or {}).get(_c_key,[])
        _xi = [_by_id[str(pid)] for pid in _ids if str(pid) in _by_id]
        if len(_xi)!=11:
            _xi = active_xi if _c_gw==primary_gw else choose_best_weekly_xi(current_squad,_c_gw)[0]
        _owned_ids = {str(p.get('id')) for p in _xi}
        _bench = [p for p in current_squad if str(p.get('id')) not in _owned_ids]
        _current_c,_,_ = resolve_captaincy_for_gw(_xi,_c_gw,st.session_state.captaincy_choices)
        show_captaincy(_xi,_c_gw,title='Your Starting XI Captaincy',limit=11,
                       key='team_captain',selected=_current_c.get('id') if _current_c else None)
        show_lineup(_xi,_bench,_c_gw)

'''
    s=s.replace(needle,inject+needle,1)
team.write_text(s,encoding='utf-8')
print('Captaincy views installed. Existing prediction formulas and optimizer are unchanged.')
