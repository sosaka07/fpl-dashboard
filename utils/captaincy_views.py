"""Shared themed captaincy/lineup views; one model source for P20/P90."""
import html
import pandas as pd
import streamlit as st
from utils.captaincy_decisions import ranked, weekly_xp

def _themed_table(columns, records):
    """Use the same neo-table iframe renderer and style.css as Player Rankings.

    This does not alter any captaincy score, P20/P90 or selection logic.
    """
    from pathlib import Path

    data = pd.DataFrame(records, columns=columns)
    # Player Rankings uses pandas HTML with the neo-table class in a Streamlit
    # iframe. Reuse both rather than maintaining another Markdown table theme.
    html_table = data.to_html(
        index=False, escape=True,
        classes="neo-table predictions-default-table",
        table_id="captaincy-sortable-table",
    )
    css_path = Path(__file__).resolve().parents[1] / "style.css"
    css_styles = css_path.read_text(encoding="utf-8") if css_path.exists() else ""
    html_document = f"""<!doctype html>
<html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700;800;900&display=swap" rel="stylesheet">
<style>
:root {{
    --fpl-bg:#e8e8e3; --fpl-card:#f7f7f2; --fpl-text:#111111;
    --fpl-muted:#555555; --fpl-border:#111111;
    --fpl-border-soft:#dfdfd7; --fpl-table-head:#e0e0d8;
    --fpl-accent:#ff6b00;
}}
html,body {{ background:transparent; margin:0; padding:0; font-family:'Space Grotesk',sans-serif; }}
{css_styles}
/* Match the compact Player Predictions table, with slightly larger type. */
* {{ box-sizing:border-box; }}
table.neo-table.predictions-default-table {{
    width:100% !important; min-width:0 !important; table-layout:auto !important;
    margin:0 !important; border:0 !important; box-shadow:none !important;
    border-collapse:collapse !important;
}}
table.neo-table.predictions-default-table th {{
    background:#fff0e5 !important; color:#111 !important;
    padding:9px 10px !important; border:1px solid #dfdfd7 !important;
    font-weight:850 !important; font-size:15px !important;
    text-transform:uppercase !important; white-space:nowrap !important;
    cursor:pointer; user-select:none;
}}
table.neo-table.predictions-default-table td {{
    background:#fff !important; color:#111 !important;
    padding:8px 10px !important; border:1px solid #e3e3dc !important;
    font-weight:700 !important; font-size:15px !important;
    white-space:nowrap !important;
}}
table.neo-table.predictions-default-table tbody tr:hover td {{background:#fff6ee !important;}}
table.neo-table.predictions-default-table td:nth-child(n+3) {{text-align:right;}}
table.neo-table.predictions-default-table th:hover {{background:#ffe3d0 !important;}}
table.neo-table.predictions-default-table th[aria-sort="ascending"]::after {{content:" ▲";font-size:10px;}}
table.neo-table.predictions-default-table th[aria-sort="descending"]::after {{content:" ▼";font-size:10px;}}
.table-scroll {{overflow-x:auto;overflow-y:visible;width:100%;background:#fff;}}
</style></head><body>
<div class="table-scroll">{html_table}</div>
<script>
(function() {{
 const table=document.getElementById('captaincy-sortable-table');
 if (!table) return;
 const headers=Array.from(table.querySelectorAll('thead th'));
 const body=table.querySelector('tbody');
 const originalRows=Array.from(body.querySelectorAll('tr'));
 let activeIndex=-1;
 let sortDirection='default';
 const numeric=(v)=>{{
   const t=v.trim().replace(/[£,%]/g,'').replace(/,/g,'');
   return t!=='' && /^[-+]?(?:[0-9]+[.]?[0-9]*|[.][0-9]+)$/.test(t) ? Number(t) : null;
 }};
 headers.forEach((head,index)=>{{
   head.tabIndex=0;
   head.title='Sort: descending → ascending → original order';
   const toggle=()=>{{
     if(activeIndex!==index) {{ activeIndex=index; sortDirection='descending'; }}
     else if(sortDirection==='default') sortDirection='descending';
     else if(sortDirection==='descending') sortDirection='ascending';
     else sortDirection='default';
     headers.forEach(h=>h.removeAttribute('aria-sort'));
     if(sortDirection==='default') {{
       originalRows.forEach(row=>body.appendChild(row));
       return;
     }}
     head.setAttribute('aria-sort',sortDirection);
     const rows=originalRows.map((row,originalIndex)=>({{row,originalIndex}}));
     rows.sort((a,b)=>{{
       const va=a.row.cells[index]?.textContent?.trim()||'';
       const vb=b.row.cells[index]?.textContent?.trim()||'';
       const na=numeric(va), nb=numeric(vb);
       const compare=na!==null&&nb!==null ? na-nb : va.localeCompare(vb,undefined,{{numeric:true,sensitivity:'base'}});
       return (sortDirection==='ascending'?compare:-compare)||a.originalIndex-b.originalIndex;
     }});
     rows.forEach(item=>body.appendChild(item.row));
   }};
   head.addEventListener('click',toggle);
   head.addEventListener('keydown',(event)=>{{if(event.key==='Enter'||event.key===' '){{event.preventDefault();toggle();}}}});
 }});
}})();
</script>
</body></html>"""
    # Size the iframe to all rows: no second vertical scrollbar for a 10-player shortlist.
    st.iframe(html_document, height=44 + 36 * len(records) + 10)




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
    for i,r in enumerate(rows[:min(5,len(rows))],1):
        with st.expander(f"{i}. {r['name']} — {r['xp']:.2f} xP"):
            st.write('**Why captain:**',r['why'])
            st.caption(f"{strategy} adjustment: {r['risk_adjustment']:+.2f} pts versus optimizer weekly xP.")
            st.write('**Why not:**',r['why_not'])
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
