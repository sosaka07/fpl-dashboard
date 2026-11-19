"""Read-only production audit: solve cached squads and write reports here only."""
from pathlib import Path
import json
import sys
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.shared_team_optimizer import compute_model_optimal_target
from audit_team_output import validate

report={}
for end in (11,15,19):
    print(f'Solving GW11-{end} at GBP100m',flush=True)
    target,error=compute_model_optimal_target(11,end,budget=1000)
    if error:raise RuntimeError(error)
    result=target['result']
    by_id={str(p['id']):p for p in result['squad']}
    weekly={}
    starts=Counter()
    captains=Counter()
    for gw in target['gws']:
        label=f'GW{gw}'
        xi=[by_id[str(pid)] for pid in result['weekly_xi_ids'][label]]
        bench=[p for p in result['squad'] if p not in xi]
        cid=str(result['weekly_captain_ids'][label])
        vice=max((p for p in xi if str(p['id'])!=cid),key=lambda p:p['gw_xp_map'][label])
        validate({**result,'source_gameweek':gw,'starting_xi':xi,'bench':bench,
                  'captain_id':by_id[cid]['id'],'vice_captain_id':vice['id']})
        for p in xi:starts[str(p['id'])]+=1
        captains[cid]+=1
        weekly[label]=dict(xi=[p['web_name'] for p in xi],bench=[p['web_name'] for p in bench],
                           captain=by_id[cid]['web_name'],base_xp=round(sum(p['gw_xp_map'][label] for p in xi),2))
    fields=('id','web_name','team_name','element_type','now_cost','expected_minutes','gw_xp_map','optimizer_gw_xp_map')
    squad=[{**{k:p.get(k) for k in fields},'starts':starts[str(p['id'])],
            'captain_weeks':captains[str(p['id'])]} for p in result['squad']]
    report[f'GW11-{end}']=dict(cost=result['squad_cost'],base_xp=result['total_xp'],
                              captain_adjusted_xp=result['captain_adjusted_total_xp'],
                              method=result['optimization_method'],audit=result.get('optimization_audit'),
                              squad=squad,weekly=weekly)
    print(json.dumps(report[f'GW11-{end}'],ensure_ascii=False),flush=True)
    (ROOT/'review/model_improvement/current_optimal_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
