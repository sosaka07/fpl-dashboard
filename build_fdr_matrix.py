"""Build a reusable, prediction-derived fixture matrix after player forecasting.
No external data fetching; preserves the same model ratings used by player xP.
"""

from utils.common import atomic_write_json as _atomic_write_json, atomic_write_text as _atomic_write_text
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent

def _number(value):
    try: return float(value)
    except (TypeError, ValueError): return None

def _key(gw): return f'GW{gw}'

def build(root=ROOT):
    players = json.loads((root/'fpl_predictions_latest.json').read_text(encoding='utf-8'))
    fixture_file = root/'fpl_fixture_predictions.json'
    fixtures = json.loads(fixture_file.read_text(encoding='utf-8')) if fixture_file.exists() else []
    teams = {}
    # Multiple players share identical fixture-level predictions; one representative per team.
    for p in players:
        name = p.get('team_name')
        if not name: continue
        future = p.get('upcoming_fixtures') or {}
        if not future: continue
        current = teams.get(name)
        # Prefer complete fixture histories, not a particular player's form.
        if current is None or len(future)>len(current.get('upcoming_fixtures') or {}): teams[name]=p
    rows={}
    for name,p in teams.items():
        games=[]
        for label,f in (p.get('upcoming_fixtures') or {}).items():
            try: gw=int(str(label).replace('GW',''))
            except ValueError: continue
            opp=str(f.get('opponent_display') or '').strip()
            venue = 'A' if opp.endswith('(H)') else ('H' if opp.endswith('(A)') else '')
            if venue: opp=opp[:-3].strip()
            d=_number((p.get('dynamic_opponent_fdr_by_gw') or {}).get(label))
            conceded=_number((p.get('projected_opponent_xg_by_gw') or {}).get(label))
            cs=_number((p.get('fixture_cs_prob_by_gw') or {}).get(label))
            games.append({'gw':gw,'opponent':opp,'venue':venue,'dynamic_fdr':round(d,3) if d is not None else None,'predicted_goals_conceded':round(conceded,3) if conceded is not None else None,'clean_sheet_probability':round(cs,2) if cs is not None else None,'predicted_goals_scored':None})
        games.sort(key=lambda x:x['gw'])
        rows[name]={'team':name,'fixtures':games}
    # For each game, the opposing team's expected goals conceded are our expected goals scored.
    # Prefer direct next-GW fixture model output, which is the production fixture authority.
    for team,rec in rows.items():
        for f in rec['fixtures']:
            opposite=rows.get(f['opponent'])
            if opposite:
                inverse=next((x for x in opposite['fixtures'] if x['gw']==f['gw'] and x['opponent']==team),None)
                if inverse: f['predicted_goals_scored']=inverse.get('predicted_goals_conceded')
    for fixture in fixtures:
        if not isinstance(fixture,dict): continue
        gw=fixture.get('event')
        home,away=fixture.get('home_team'),fixture.get('away_team')
        for team,xg,xga in [(home,fixture.get('predicted_home_xg'),fixture.get('predicted_away_xg')),(away,fixture.get('predicted_away_xg'),fixture.get('predicted_home_xg'))]:
            if team not in rows: continue
            f=next((a for a in rows[team]['fixtures'] if a['gw']==gw),None)
            if f:
                v=_number(xg); w=_number(xga)
                if v is not None: f['predicted_goals_scored']=round(v,3)
                if w is not None: f['predicted_goals_conceded']=round(w,3)
    # Team xGI signal from its players, capped at plausible team totals and kept explicitly
    # diagnostic; projected match goals remain the primary attacking-strength measure.
    for name,rec in rows.items():
        group=[p for p in players if p.get('team_name')==name]
        candidates=sorted((_number(p.get('xGI_per_90')) or 0 for p in group),reverse=True)
        rec['attacking_xgi_signal']=round(sum(candidates[:7]),3)
        # Player-level attacking component descriptors: GW9 currently available in
        # model output, separate from the fixture engine's team-goal forecast.
        rec['player_xg_signal']=round(sum(sorted((_number(q.get('predicted_xg')) or 0 for q in group),reverse=True)[:7]),3)
        rec['player_xa_signal']=round(sum(sorted((_number(q.get('predicted_xa')) or 0 for q in group),reverse=True)[:7]),3)
    # The pre-player snapshot is the sole authority for relative fixture
    # difficulty. Never re-derive it from already-relative player FDR, which
    # would compound the adjustment every pipeline run.
    relative_inputs = json.loads((root / 'relative_fdr_inputs.json').read_text(encoding='utf-8'))['teams']
    for club, record in rows.items():
        source = relative_inputs.get(club, {})
        strengths_h = [v['own_strength_input'] for v in source.values() if v.get('venue') == 'H']
        strengths_a = [v['own_strength_input'] for v in source.values() if v.get('venue') == 'A']
        record['own_fdr_home'] = round(mean(strengths_h), 3) if strengths_h else None
        record['own_fdr_away'] = round(mean(strengths_a), 3) if strengths_a else None
        for fixture in record['fixtures']:
            key = f"GW{fixture['gw']}"
            src = source.get(key)
            if src is None:
                raise RuntimeError(f"Missing pre-player FDR: {club} {key}")
            for field in ('dynamic_fdr', 'relative_fdr', 'own_strength_input',
                          'opponent_strength_input', 'symmetric_strength_gap_pct'):
                fixture[field] = src[field]
        values=[v['relative_fdr'] for v in record['fixtures']]
        record['relative_fdr_all_fixtures'] = round(mean(values),3) if values else None

    output={'schema_version':2,'generated_at_utc':datetime.now(timezone.utc).isoformat(),'source':'relative_fdr_inputs.json + fpl_predictions_latest.json + fpl_fixture_predictions.json','note':'FDR and strength inputs copied unchanged from pre-player relative_fdr_inputs.json. Goal forecasts derived from player/fixture engines; no extra Relative FDR penalty is applied here.','teams':rows}
    target=root/'fdr_horizon_matrix.json'
    _atomic_write_text(target, json.dumps(output,ensure_ascii=False,indent=2))
    return target,output

if __name__=='__main__':
    path,data=build();print(f'[OK] Built {path.name}: {len(data["teams"])} teams')
