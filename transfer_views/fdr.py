"""Transfers → FDR: shared responsive neo-table with fixture-color and horizon metrics."""
import html
import json
from pathlib import Path

import streamlit as st
from utils.matchup_context import FPL_POSITION_LABELS, completed_results, opponent_position_summary, team_record

ROOT = Path(__file__).resolve().parents[1]


def _sum(fixtures, key):
    vals = [f[key] for f in fixtures if isinstance(f.get(key), (int, float))]
    return sum(vals) if vals else None


def _average(fixtures, key):
    vals = [f[key] for f in fixtures if isinstance(f.get(key), (int, float))]
    return sum(vals) / len(vals) if vals else None


def _fdr_class(value):
    """Six-tier, relative matchup palette (not official FPL FDR bands)."""
    if not isinstance(value, (int, float)):
        return "fdr-unknown"
    if value < 2.35: return "fdr-best"
    if value < 2.75: return "fdr-easy"
    if value < 3.15: return "fdr-neutral"
    if value < 3.45: return "fdr-wary"
    if value < 3.85: return "fdr-hard"
    return "fdr-very-hard"


def _relative_fixture_rating(own_strength, opponent_strength, original):
    """Start from original schedule FDR; downgrade apparent easy games when the listed team is weaker.

    Uses the same opponent-facing H/A ratings already in the saved fixture matrix.
    No new player-xP multiplier and no claim of calibrated probabilities.
    """
    if not isinstance(own_strength, (int, float)) or not isinstance(opponent_strength, (int, float)):
        return original
    return max(1.0, min(5.0, float(original) + 1.15 * max(0.0, opponent_strength - own_strength)))


def _format(value):
    return f"{value:.2f}" if isinstance(value, (int, float)) else "—"


def _table(rows, gws, mode):
    # Same shared table shell/typography as the other dashboard pages.
    headers = ["TEAM"] + [f"GW{g}" for g in gws] + [
        "REL. FDR" if mode == "fdr" else ("TOTAL xG" if mode == "attack" else "TOTAL xGC")
    ]
    head = "<thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in headers) + "</tr></thead>"
    bodies = []
    for r in rows:
        # Club H/A strength is the difficulty other clubs face playing against this club.
        home = r.get('own_fdr_home')
        away = r.get('own_fdr_away')
        team = (f'<td class="fdr-team"><span class="fdr-team-name">{html.escape(r["team"])}</span>'
                f'<span class="fdr-own-strength">H {_format(home)} · A {_format(away)}</span>'
                f'<span class="fdr-subline">{_format(r["xg_per_match"])} xG / match</span></td>')
        cells = [team]
        by_gw = r["by_gw"]
        for gw in gws:
            f = by_gw.get(gw)
            if not f:
                cells.append('<td class="fdr-missing">—</td>')
                continue
            rating = f.get("relative_fdr", f.get("dynamic_fdr"))
            tone = _fdr_class(rating)
            fixture = f'{f.get("opponent") or "?"} ({f.get("venue") or "?"})'
            # Always display opponent, with context-specific numeric measure.
            measure = (rating if mode == "fdr" else
                       f.get("predicted_goals_scored") if mode == "attack" else
                       f.get("predicted_goals_conceded"))
            unit = "REL" if mode == "fdr" else ("xG" if mode == "attack" else "xGC")
            original_fdr_text = _format(f.get("dynamic_fdr"))
            cells.append(f'<td class="fdr-fixture-cell {tone}" title="{html.escape(fixture)} · Relative {_format(rating)} · Original FDR {original_fdr_text}">'
                         f'<span class="fdr-opponent">{html.escape(fixture)}</span>'
                         f'<span class="fdr-measure">{_format(measure)} {unit}'
                         + (f' · CS {_format(f.get("clean_sheet_probability"))}%' if mode == 'defense' else '')
                         + '</span></td>')
        value = (r['relative_fdr'] if mode == 'fdr' else r['goals'] if mode == 'attack' else
                 r['conceded'])
        cells.append(f'<td class="fdr-total">{_format(value)}</td>')
        bodies.append('<tr>' + ''.join(cells) + '</tr>')
    return (f'<div class="neo-table-scroll fdr-matrix-scroll" style="--neo-table-max-height:650px">'
            f'<table id="fdr-sortable-table" class="neo-table unified-page-table unified-page-table-compact fdr-matrix-table">'
            + head + '<tbody>' + ''.join(bodies) + '</tbody></table></div>')



def _interactive_table(rows, gws, mode, summary=False):
    """Use the same embedded, 3-state sortable neo-table pattern as Predictions."""
    markup = _summary_table(rows) if summary else _table(rows, gws, mode)
    shared = ROOT / "style.css"
    shared_css = shared.read_text(encoding="utf-8") if shared.exists() else ""
    # Styles and JavaScript are bundled with this module, not separate project assets.
    try:
        configured_theme = str(st.get_option("theme.base") or "").lower()
    except Exception:
        configured_theme = ""
    theme_attr = ""
    return ("<!doctype html><html" + theme_attr + "><head><meta name='viewport' content='width=device-width,initial-scale=1'>"
            + "<style>" + shared_css + _FDR_EMBEDDED_CSS + "</style></head><body>"
            + markup + _FDR_SORT_JS + _FDR_THEME_JS + "</body></html>")

def _summary_table(rows):
    cols = [('TEAM', 'team'), ('REL. FDR', 'relative_fdr'), ('xG TOTAL', 'goals'),
            ('xGC TOTAL', 'conceded'), ('AVG CS %', 'avg_cs'),
            ('PLAYER xG', 'player_xg'), ('PLAYER xA', 'player_xa')]
    head = '<thead><tr>' + ''.join('<th>'+name+'</th>' for name,_ in cols) + '</tr></thead>'
    body=[]
    for r in rows:
        cells=[]
        for label,key in cols:
            v=r.get(key)
            cells.append('<td class="fdr-team" >'+html.escape(str(v))+'</td>' if key=='team' else
                         '<td class="fdr-total">'+_format(v)+'</td>')
        body.append('<tr>'+''.join(cells)+'</tr>')
    return ('<div class="neo-table-scroll fdr-matrix-scroll fdr-summary-scroll">'
            '<table id="fdr-sortable-table" class="neo-table unified-page-table unified-page-table-compact fdr-matrix-table">'
            + head + '<tbody>' + ''.join(body) + '</tbody></table></div>')


_FDR_EMBEDDED_CSS = r"""
/* FDR-only overrides of the existing neo-table design. */
:root { --fdr-cell-bg:#ffffff; --fdr-cell-text:#131313; --fdr-muted:#57545a;
        --fdr-head:#fff0e6; --fdr-rule:#e2e2e2; --fdr-neutral:#f1edf2;
        --fpl-card:#fff; --fpl-table-head:#fff0e6; --fpl-text:#131313;
        --fpl-border:#e2e2e2; color-scheme:light; }
:root[data-fdr-theme="dark"] { --fdr-cell-bg:#24272f; --fdr-cell-text:#fafafa;
        --fdr-muted:#c0c1ca; --fdr-head:#392d2d; --fdr-rule:#3a3e47;
        --fdr-neutral:#32353e; --fpl-card:#24272f; --fpl-table-head:#392d2d;
        --fpl-text:#fafafa; --fpl-border:#3a3e47; color-scheme:dark; }
html,body { padding:0!important; margin:0!important; overflow:hidden!important;
    background:transparent!important; color:var(--fdr-cell-text)!important; }
.neo-table-scroll.fdr-matrix-scroll { margin:0!important; max-height:505px!important;
    overflow:auto!important; width:100%!important; border:0!important;
    border-radius:10px!important; background:var(--fdr-cell-bg)!important;
    box-shadow:none!important; scrollbar-gutter:auto!important; }
.neo-table-scroll table.neo-table.fdr-matrix-table { width:100%!important;min-width:max-content!important;
    margin:0!important; border:0!important; border-collapse:separate!important;
    border-spacing:0!important; box-shadow:none!important; background:var(--fdr-cell-bg)!important; }
.neo-table-scroll table.neo-table.fdr-matrix-table :is(th,td) {
    font-family:'Space Grotesk',sans-serif!important;font-size:13px!important;
    padding:8px 10px!important; border:0!important;
    border-right:1px solid var(--fdr-rule)!important;
    border-bottom:1px solid var(--fdr-rule)!important;
    transition:none!important;animation:none!important;transform:none!important;
    box-shadow:none!important;white-space:nowrap; }
.neo-table-scroll table.neo-table.fdr-matrix-table thead th {
    background:var(--fdr-head)!important; color:var(--fdr-cell-text)!important;
    font-weight:800!important; cursor:pointer!important; user-select:none!important;
    position:sticky; top:0; z-index:7; }
.neo-table-scroll table.neo-table.fdr-matrix-table thead th:first-child {z-index:9;left:0;}
.neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-team {
    background:var(--fdr-cell-bg)!important; color:var(--fdr-cell-text)!important;
    position:sticky;left:0;z-index:5;min-width:165px; }
.neo-table-scroll table.neo-table.fdr-matrix-table td:is(.fdr-total,.fdr-missing) {
    background:var(--fdr-cell-bg)!important;color:var(--fdr-cell-text)!important; }
.neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-fixture-cell {min-width:143px;}
.neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-best {background:#13bb85!important;color:#111!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-easy {background:#a1ebc5!important;color:#111!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-neutral {background:var(--fdr-neutral)!important;color:var(--fdr-cell-text)!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-wary {background:#f6ddd1!important;color:#111!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-hard {background:#ff8a99!important;color:#111!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-very-hard {background:#bd164a!important;color:#fff!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-team .fdr-team-name {color:var(--fdr-cell-text)!important;font-weight:800;}
.neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-team .fdr-subline {color:var(--fdr-muted)!important;opacity:1;}
.neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-fixture-cell :is(.fdr-opponent,.fdr-measure) {color:inherit!important;}
.fdr-own-strength {display:inline-block;margin-left:12px;padding:2px 7px;border-radius:12px;
    background:var(--fdr-neutral);color:var(--fdr-cell-text);font-size:11px;font-weight:800;vertical-align:middle;}
.fdr-team-name {margin-right:3px;}
.neo-table-scroll.fdr-summary-scroll{max-height:420px!important;}
.neo-table-scroll.fdr-summary-scroll table.neo-table.fdr-matrix-table td.fdr-team {min-width:160px;}
.fdr-opponent{display:block;font-weight:700;}.fdr-measure{display:block;font-size:11px;opacity:.9;margin-top:2px;}
.fdr-rating{display:inline-block;padding:2px 5px;border-radius:12px;font-size:11px;font-weight:800;color:#111!important;}
.fdr-rating.fdr-easy{background:#25e4a1}.fdr-rating.fdr-neutral{background:var(--fdr-neutral);color:var(--fdr-cell-text)!important}
.fdr-rating.fdr-hard{background:#ff668a}.fdr-rating.fdr-very-hard{background:#bd164a;color:white!important}
/* Ignore shared hover/odd-even/selected-row rules, including descendant text. */
.neo-table-scroll table.neo-table.fdr-matrix-table tbody tr:is(:hover,:focus-within) {background:transparent!important;transform:none!important;filter:none!important;box-shadow:none!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table tbody tr:is(:hover,:focus-within) td {
   transform:none!important;filter:none!important;box-shadow:none!important;opacity:1!important;
   transition:none!important;animation:none!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table tbody tr:is(:hover,:focus-within) td.fdr-team,
.neo-table-scroll table.neo-table.fdr-matrix-table tbody tr:is(:hover,:focus-within) td.fdr-total,
.neo-table-scroll table.neo-table.fdr-matrix-table tbody tr:is(:hover,:focus-within) td.fdr-missing {background:var(--fdr-cell-bg)!important;color:var(--fdr-cell-text)!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table tbody tr:is(:hover,:focus-within) td.fdr-easy {background:#a1ebc5!important;color:#111!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table tbody tr:is(:hover,:focus-within) td.fdr-best {background:#13bb85!important;color:#111!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table tbody tr:is(:hover,:focus-within) td.fdr-wary {background:#f6ddd1!important;color:#111!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table tbody tr:is(:hover,:focus-within) td.fdr-neutral {background:var(--fdr-neutral)!important;color:var(--fdr-cell-text)!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table tbody tr:is(:hover,:focus-within) td.fdr-hard {background:#ff8a99!important;color:#111!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table tbody tr:is(:hover,:focus-within) td.fdr-very-hard {background:#bd164a!important;color:#fff!important;}
.neo-table-scroll table.neo-table.fdr-matrix-table th:focus-visible{outline:2px solid #ff6b00;outline-offset:-2px}
@media(max-width:680px){.neo-table-scroll table.neo-table.fdr-matrix-table td,
.neo-table-scroll table.neo-table.fdr-matrix-table th{font-size:12px!important;padding:6px!important;}}

/* Responsive FDR grid: only presentation changes; the matrix, ratings and sort logic are untouched.
   A sticky 165px team column used to obscure fixture cells on narrow screens.
   Constrain both the header and body first column, wrap long team names and stack
   team-strength badges. Keep fixtures horizontally scrollable rather than compressing values. */
@media (max-width: 900px) {
  .neo-table-scroll.fdr-matrix-scroll {
    width:100%!important;
    max-width:100%!important;
    overflow-x:auto!important;
    overflow-y:auto!important;
    overscroll-behavior-x:contain;
    -webkit-overflow-scrolling:touch;
  }
  .neo-table-scroll table.neo-table.fdr-matrix-table :is(th:first-child,td.fdr-team) {
    box-sizing:border-box!important;
    width:116px!important;
    min-width:116px!important;
    max-width:116px!important;
    white-space:normal!important;
    overflow-wrap:anywhere!important;
  }
  .neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-team .fdr-team-name {
    display:block!important;
    line-height:1.2!important;
    white-space:normal!important;
  }
  .neo-table-scroll table.neo-table.fdr-matrix-table .fdr-own-strength {
    display:block!important;
    width:max-content!important;
    max-width:100%!important;
    box-sizing:border-box!important;
    margin:3px 0 0!important;
    padding:1px 4px!important;
    white-space:normal!important;
    font-size:10px!important;
  }
  .neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-fixture-cell {
    min-width:124px!important;
  }
}
@media (max-width: 520px) {
  .neo-table-scroll table.neo-table.fdr-matrix-table :is(th,td) {
    padding:6px 5px!important;
    font-size:11px!important;
  }
  .neo-table-scroll table.neo-table.fdr-matrix-table :is(th:first-child,td.fdr-team) {
    width:94px!important;
    min-width:94px!important;
    max-width:94px!important;
  }
  .neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-fixture-cell {
    min-width:112px!important;
  }
  .neo-table-scroll table.neo-table.fdr-matrix-table td.fdr-team .fdr-subline {
    display:block!important;
    white-space:normal!important;
    font-size:10px!important;
    line-height:1.15!important;
  }
}

"""
_FDR_THEME_JS = r"""<script>
(function(){
  const root=document.documentElement;
  function apply(){
    let dark=false;
    try {
      const doc=window.parent.document;
      const app=doc.querySelector('[data-testid="stApp"]') || doc.body;
      const rgb=getComputedStyle(app).backgroundColor.match(/\d+(?:\.\d+)?/g);
      if(rgb && rgb.length>=3){
        const v=rgb.slice(0,3).map(Number);
        dark=(v[0]*.2126+v[1]*.7152+v[2]*.0722)<128;
      }else{
        dark=doc.documentElement.getAttribute('data-theme')==='dark';
      }
    }catch(e){ dark=window.matchMedia('(prefers-color-scheme: dark)').matches; }
    root.setAttribute('data-fdr-theme',dark?'dark':'light');
  }
  apply();
  try { new MutationObserver(apply).observe(window.parent.document.documentElement,
     {attributes:true,subtree:true,attributeFilter:['class','data-theme','style']}); } catch(e) {}
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change',apply);
})();
</script>"""

_FDR_SORT_JS = "<script>\n(() => {\n  const table=document.getElementById('fdr-sortable-table'); if(!table) return;\n  const body=table.tBodies[0], heads=[...table.tHead.rows[0].cells];\n  const original=[...body.rows];\n  const value=(cell,idx)=>{\n    if(idx===0) return NaN;\n    const text=(cell.querySelector('.fdr-measure')||cell).textContent.trim();\n    return Number.parseFloat(text);\n  };\n  heads.forEach((head,idx)=>{\n    head.dataset.label=head.textContent.trim(); head.dataset.state='0';\n    head.setAttribute('tabindex','0'); head.setAttribute('aria-sort','none');\n    function sort(){\n      const state=(Number(head.dataset.state||0)+1)%3;\n      heads.forEach(h=>{h.textContent=h.dataset.label;h.dataset.state='0';h.setAttribute('aria-sort','none');});\n      head.dataset.state=String(state);\n      head.textContent=head.dataset.label+(state===1?' ▼':state===2?' ▲':'');\n      head.setAttribute('aria-sort',state===1?'descending':state===2?'ascending':'none');\n      let sorted=[...original];\n      if(state!==0) sorted.sort((a,b)=>{\n        const av=value(a.cells[idx],idx), bv=value(b.cells[idx],idx);\n        const aOk=Number.isFinite(av), bOk=Number.isFinite(bv);\n        let cmp=(aOk&&bOk)?av-bv:(aOk?-1:bOk?1:a.cells[idx].textContent.trim().localeCompare(b.cells[idx].textContent.trim()));\n        if(cmp===0) cmp=original.indexOf(a)-original.indexOf(b);\n        return state===1?-cmp:cmp;\n      });\n      sorted.forEach(row=>body.appendChild(row));\n    }\n    head.addEventListener('click',sort);\n    head.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();sort();}});\n  });\n})();\n</script>\n"

def render_fdr_page(gameweeks):
    st.markdown('## 📅 Fixture Difficulty & Team Strength')
    st.caption('Same Dynamic FDR and projected xG as player predictions. The pipeline refreshes this matrix automatically.')
    path = ROOT / 'fdr_horizon_matrix.json'
    if not path.exists():
        st.warning('Run python run_pipeline.py to generate the FDR horizon matrix.'); return
    try:
        data = json.loads(path.read_text(encoding='utf-8'))['teams']
    except (OSError, ValueError, KeyError):
        st.error('Invalid FDR horizon data. Rerun the pipeline.'); return
    gws = sorted({f['gw'] for t in data.values() for f in t.get('fixtures', [])})
    if not gws:
        st.info('No future fixtures available.'); return
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        start = st.selectbox('Start GW', gws, key='fdr_start')
    ends = [gw for gw in gws if gw >= start]
    with c2:
        end = st.selectbox('End GW', ends, index=min(4, len(ends) - 1), key='fdr_end')
    with c3:
        mode_label = st.selectbox('Sort teams by', [
            'Relative Dynamic FDR · practical ease first',
            'Attacking threat · highest predicted xG',
            'Defensive strength · fewest predicted xGC',
        ], key='fdr_sort')
    mode = ('fdr' if mode_label.startswith('Relative') else
            'attack' if mode_label.startswith('Attacking') else
            'defense')
    horizon = list(range(start, end + 1))
    rows = []
    for team, rec in data.items():
        fs = [f for f in rec.get('fixtures', []) if start <= f['gw'] <= end]
        if not fs: continue
        goals = _sum(fs, 'predicted_goals_scored')
        conceded = _sum(fs, 'predicted_goals_conceded')
        rows.append(dict(team=team, by_gw={f['gw']: f for f in fs}, avg_fdr=_average(fs, 'dynamic_fdr'),
                         goals=goals, conceded=conceded,
                         xg_per_match=(goals / len(fs)) if goals is not None else None))
    # Strength and relative FDR now come directly from the pipeline JSON.
    # No display-time re-estimation, so the optimizer can use identical data.
    for r in rows:
        record = data[r['team']]
        r['own_fdr_home'] = record.get('own_fdr_home')
        r['own_fdr_away'] = record.get('own_fdr_away')
        r['relative_fdr'] = _average(list(r['by_gw'].values()), 'relative_fdr')
        r['avg_cs'] = _average(list(r['by_gw'].values()), 'clean_sheet_probability')
        r['player_xg'] = record.get('player_xg_signal')
        r['player_xa'] = record.get('player_xa_signal')
    if any('relative_fdr' not in f for r in rows for f in r['by_gw'].values()):
        st.warning('Relative FDR has not been saved in this matrix yet. Run python run_pipeline.py to regenerate it.')
        return
    if mode == 'fdr':
        rows.sort(key=lambda r: (r['relative_fdr'] is None, r['relative_fdr'] if r['relative_fdr'] is not None else 99, r['team']))
    elif mode == 'attack':
        rows.sort(key=lambda r: (r['goals'] is None, -(r['goals'] or 0), r['team']))
    elif mode == 'defense':
        rows.sort(key=lambda r: (r['conceded'] is None, r['conceded'] if r['conceded'] is not None else 99, r['team']))
    if mode == 'fdr':
        st.caption('Practical fixture ease starts with Dynamic FDR and downgrades apparently easy fixtures when the team is weaker than its opponent (using home/away strength). Lower remains easier. This is a comparative fixture rating, not a win probability.')
    elif mode == 'attack':
        st.caption('Sorted by total predicted team goals. GW cells show team xG; background color still represents fixture difficulty.')
    elif mode == 'defense':
        st.caption('Sorted by fewest predicted goals conceded. GW cells show expected goals conceded (xGC) and clean-sheet probability (CS%); cell color still represents fixture difficulty.')
    st.iframe(_interactive_table(rows, horizon, mode), height=525)
    st.caption('Deep green = strong matchup advantage; pale green = slight advantage; grey = balanced; peach/pink/red = progressively harder. Team H/A badges are own strength; REL. FDR is relative ease averaged over the chosen horizon. Original fixture FDR remains in the pipeline JSON.')
    with st.expander(f"Opponent matchup evidence before GW{start}", expanded=False):
        opponent = st.selectbox("Opponent", sorted(data), key="fdr_evidence_opponent")
        venue = st.selectbox("Opponent venue", ["Away", "Home"], key="fdr_evidence_venue")
        home = venue == "Home"
        record = team_record(completed_results(ROOT), opponent, start, home)
        if record["played"]:
            st.write(
                f"**{opponent} {venue.lower()}** · {record['played']} matches · "
                f"{record['ga']:.0f} goals conceded · {record['cs']} clean sheets"
            )
        samples = opponent_position_summary(opponent, start, home, ROOT)
        if samples:
            st.dataframe([
                {"Opposing position": FPL_POSITION_LABELS[pos].capitalize(), "Matches": games,
                 "Goals scored": goals, "xG": round(xg, 2), "xG per match": round(xg / games, 2)}
                for pos, (games, goals, xg) in sorted(samples.items(),
                    key=lambda item: (-item[1][2] / item[1][0], item[0]))
            ], hide_index=True, width="stretch")
            st.caption("Positions use the FPL register. The venue sample covers completed matches with player xG records.")
        else:
            st.info("No completed player-position sample is available for this venue.")
    with st.expander('Team attacking and defensive totals', expanded=False):
        st.iframe(_interactive_table(rows, horizon, mode, summary=True), height=440)
