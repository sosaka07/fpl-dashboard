"""Export requested squads using the unchanged Team-page optimizer and cached forecasts."""
import json
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
from utils.shared_team_optimizer import compute_model_optimal_target
from utils.pipeline_team_authority import build_shared_optimal_squad
from audit_team_output import validate

ROOT = Path(__file__).resolve().parent


# ==============================================================================
# [KEYWORD: OFFLINE_OPTIMAL_HORIZON_EXPORT]
# A horizon means one fixed 15-player squad with a legal weekly XI/captain.
# No transfer budget, hits or future chips are invented. Same solver as the page.
# ==============================================================================
def main():
    output = ROOT/'review/model_improvement'
    output.mkdir(parents=True, exist_ok=True)
    build_shared_optimal_squad()
    reports = {}
    for end in (11,15,19):
        print(f'Solving GW11-{end} from cached predictions...',flush=True)
        target,error = compute_model_optimal_target(11,end)
        if error:
            raise RuntimeError(error)
        result = target['result']
        squad_by_id = {str(p['id']):p for p in result['squad']}
        weekly = {}
        for gw in target['gws']:
            label = f'GW{gw}'
            xi = [squad_by_id[str(pid)] for pid in result['weekly_xi_ids'][label]]
            bench = [p for p in result['squad'] if p not in xi]
            cid = result['weekly_captain_ids'][label]
            vice = max((p for p in xi if str(p['id'])!=str(cid)),
                       key=lambda p:float(p['gw_xp_map'][label]))
            check = {**result,'source_gameweek':gw,'starting_xi':xi,'bench':bench,
                     'captain_id':cid,'vice_captain_id':vice['id']}
            validate(check)
            xp = sum(float(p['gw_xp_map'][label]) for p in xi)
            cap = squad_by_id[str(cid)]
            weekly[label] = {'formation':'-'.join(str(Counter(int(p['element_type']) for p in xi)[pos])
                                                   for pos in (2,3,4)),
                             'starting_xi':[p['web_name'] for p in xi],
                             'bench':[p['web_name'] for p in bench],
                             'captain':cap['web_name'],'vice_captain':vice['web_name'],
                             'base_xi_xp':round(xp,2),
                             'captain_adjusted_xp':round(xp+float(cap['gw_xp_map'][label]),2)}
        compact = [{k:p.get(k) for k in ('id','web_name','team_name','position','element_type','now_cost')}
                   for p in result['squad']]
        report = {'horizon':f'GW11-{end}','generated_at_utc':datetime.now(timezone.utc).isoformat(),
                  'budget_millions':100,'squad_cost':result['squad_cost'],
                  'optimizer_method':result['optimization_method'],
                  'policy':'One fixed squad; weekly XI/captain; no transfers or chips',
                  'predicted_xi_total':result['total_xp'],
                  'predicted_captain_adjusted_total':result['captain_adjusted_total_xp'],
                  'squad':compact,'weekly':weekly,'optimization_audit':result.get('optimization_audit')}
        reports[report['horizon']] = report
        (output/f'optimal_GW11_{end}.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
        print(f"Saved {report['horizon']}: GBP {report['squad_cost']}m, {report['predicted_captain_adjusted_total']} xP",flush=True)
    (output/'optimal_horizons.json').write_text(json.dumps(reports,indent=2,ensure_ascii=False),encoding='utf-8')


if __name__ == '__main__':
    main()
