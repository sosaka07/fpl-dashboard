"""Shared themed captaincy/lineup views; one model source for P20/P90."""
import pandas as pd
import streamlit as st
from utils.captaincy_decisions import ranked, weekly_xp

def _themed_table(columns, records):
    """[KEYWORD: CAPTAINCY_SHARED_TABLE] Same responsive renderer as History.

    Keep captaincy scores and selection logic outside presentation. Shared CSS
    and sorting now follow the app's live theme without a separate iframe.
    """
    from utils.ui import render_neo_table

    render_neo_table(pd.DataFrame(records, columns=columns), max_height=460)


def show_captaincy(players, gw, title='Captaincy Rankings', limit=10, key='captain', selected=None):
    strategy=st.selectbox('Captaincy approach', ['Balanced','Safe','Aggressive'], key='captaincy_shared_strategy')
    rows=ranked(players, gw, strategy, limit)
    st.markdown(f'#### {title} · GW{gw}')
    st.caption('Floor (P20): the model estimates a 20% chance of scoring at or below this points value. Ceiling (P90): the model estimates a 10% chance of scoring above this value. These are modeled ranges, not guarantees. P(8+) estimates the chance of 8 or more points. Safe favors downside protection; Balanced emphasizes expected points; Aggressive favors upside.')
    if not rows:
        st.info('No eligible captain candidates available.')
        return []
    records=[]
    for i,r in enumerate(rows,1):
        name=str(r['name'])
        if selected is not None and str(r['player'].get('id'))==str(selected):
            name+=' (Current C)'
        records.append((i,name,f"{r['xp']:.2f}",f"{r['decision_score']:.2f}",
                        f"{r['floor']:.2f}",f"{r['ceiling']:.2f}",f"{r['prob_8']:.1f}%",f"{r['minutes']:.0f}"))
    _themed_table(['Rank','Player','xP','Captain Score','Floor (P20)','Ceiling (P90)','P(8+)','Minutes'],records)
    # Native Streamlit selectbox supports live type-to-filter dropdown suggestions.
    # Search across every eligible player, including those outside the top ten.
    all_candidates = ranked(players, gw, strategy)
    chosen_idx = st.selectbox(
        'Search any player for captaincy analysis',
        options=list(range(len(all_candidates))),
        index=None,
        placeholder='Type a player name to see matching players…',
        format_func=lambda ix: f"{all_candidates[ix]['name']} — {all_candidates[ix]['xp']:.2f} xP",
        key=f'{key}_player_search_dropdown',
    )
    if chosen_idx is not None:
        r = all_candidates[chosen_idx]
        st.markdown(f"**{r['name']} — GW{gw} captaincy assessment**")
        st.write(f"xP {r['xp']:.2f} · Captain Score {r['decision_score']:.2f} · P20 {r['floor']:.2f} · P90 {r['ceiling']:.2f} · P(8+) {r['prob_8']:.1f}%")
        st.write('**Why captain:**', r['why'])
        st.write('**Why not:**', r['why_not'])
        if r.get('matchup_context'):
            st.caption(r['matchup_context'])
    with st.expander('Track this captaincy ranking', expanded=False):
        st.caption('Save the current order for future evaluation without changing any scores. Optional alternative names must be entered in rank order. Recorded timestamps must precede kickoff before results are graded.')
        alternative_text = st.text_input('Alternative order (optional, comma-separated player names)',
                                         key=f'{key}_alternative_captains')
        if st.button('Record current captaincy ranking', key=f'{key}_record_captains'):
            from utils.captaincy_tracking import record_ranking
            lookup = {str(r['name']).casefold():r for r in all_candidates}
            names = [n.strip().casefold() for n in alternative_text.split(',') if n.strip()]
            if len(names)>10 or len(set(names))!=len(names) or any(n not in lookup for n in names):
                st.error('Enter up to ten distinct eligible player names exactly as shown in the rankings.')
            else:
                try:
                    record_ranking(gw, strategy, all_candidates, [lookup[n] for n in names])
                    st.success('Ranking recorded. Existing predictions and captain choices are unchanged.')
                except ValueError as exc:
                    st.warning(str(exc))
    for i,r in enumerate(rows[:min(5,len(rows))],1):
        with st.expander(f"{i}. {r['name']} — {r['xp']:.2f} xP"):
            st.write('**Why captain:**',r['why'])
            st.caption(f"{strategy} adjustment: {r['risk_adjustment']:+.2f} pts versus optimizer weekly xP.")
            st.write('**Why not:**',r['why_not'])
            if r.get('matchup_context'):
                st.caption(r['matchup_context'])
    return rows


def show_lineup(xi, bench, gw):
    st.markdown(f'#### Start / Bench Order · GW{gw}')
    ordered=sorted(xi,key=lambda p:-weekly_xp(p,gw))
    outfield=sorted((p for p in bench if int(p.get('element_type',0))!=1),key=lambda p:-weekly_xp(p,gw))
    keepers=[p for p in bench if int(p.get('element_type',0))==1]
    records=[]
    for i,p in enumerate(ordered,1):
        records.append((i,p.get('web_name',''), 'Start',f'{weekly_xp(p,gw):.2f}'))
    for i,p in enumerate(outfield,1):
        records.append((11+i,p.get('web_name',''),f'Bench {i}',f'{weekly_xp(p,gw):.2f}'))
    for p in keepers:
        records.append((15,p.get('web_name',''),'Reserve GK',f'{weekly_xp(p,gw):.2f}'))
    _themed_table(['Order','Player','Role','xP'],records)
    st.caption('Outfield substitutions remain subject to FPL formation and automatic-substitution rules.')
