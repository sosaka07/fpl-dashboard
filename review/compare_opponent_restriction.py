"""In-memory counterfactuals only: production optimizer and saved squads unchanged."""
from pathlib import Path
import hashlib
import json
import sys
import types

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
path=ROOT/'utils/shared_team_optimizer.py'
source=path.read_text(encoding='utf-8')
before=hashlib.sha256(path.read_bytes()).hexdigest()
protected={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.json')}
start=source.index('        # No directly opposing attacker + goalkeeper/defender starting together.')
end=source.index('        ref = players[defensive_indices[0]]',start)
keeper_only='''        # Experiment: retain outfield-defender exclusions, allow GK opposition.
        restricted=[di for di in defensive_indices if int(players[di].get('element_type',0))!=1]
        for ai in attacking_indices:
            coeff=np.zeros(total_vars)
            for di in restricted:
                coeff[starter_offset+gi*n+di]=1.0
            coeff[starter_offset+gi*n+ai]=float(len(restricted))
            add_row(coeff,-np.inf,float(len(restricted)))

'''
report={}
for variant,replacement in [('current',source[start:end]),('allow_goalkeepers',keeper_only),('allow_all_opponents','')]:
    modified=source[:start]+replacement+source[end:]
    module=types.ModuleType('optimizer_counterfactual')
    module.__file__=str(path)
    exec(compile(modified,str(path),'exec'),module.__dict__)
    for last in (11,15,19):
        print(f'{variant}: GW11-{last}',flush=True)
        target,error=module.compute_model_optimal_target(11,last,budget=1000)
        if error:raise RuntimeError(error)
        result=target['result'];by_id={str(p['id']):p for p in result['squad']}
        weekly={}
        for gw in target['gws']:
            label=f'GW{gw}';xi=[by_id[str(pid)] for pid in result['weekly_xi_ids'][label]]
            cap=by_id[str(result['weekly_captain_ids'][label])]
            assert cap in xi and cap['gw_xp_map'][label]>=max(p['gw_xp_map'][label] for p in xi)-1e-8
            weekly[label]={'xi':[p['web_name'] for p in xi],'captain':cap['web_name']}
        report[f'{variant}_{last}']={'cost':result['squad_cost'],'xp':result['captain_adjusted_total_xp'],
                                  'squad':[{k:p[k] for k in ('id','web_name','element_type','team_name','now_cost')} for p in result['squad']],
                                  'weekly':weekly}
        (ROOT/'review/optimizer_policy/opponent_comparison.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
assert before==hashlib.sha256(path.read_bytes()).hexdigest()
assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha for name,sha in protected.items())
print('Production source, forecasts, model files, saved squads and target registry unchanged.',flush=True)
