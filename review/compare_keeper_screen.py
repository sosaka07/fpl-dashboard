"""Read-only ablation of the discovered pre-solver keeper exclusion."""
from pathlib import Path
import hashlib,json,sys,types
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
path=ROOT/'utils/shared_team_optimizer.py';source=path.read_text(encoding='utf-8')
protected={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in [path,*ROOT.glob('*.json')]}
screen_start=source.index("        if (\n            str(p.get('id')).strip() in keeper_slot_blocked_ids")
screen_end=source.index('        # For a complete imported/user-owned 15-man squad',screen_start)
unblocked=source[:screen_start]+source[screen_end:]
op_start=unblocked.index('        # No directly opposing attacker + goalkeeper/defender starting together.')
op_end=unblocked.index('        ref = players[defensive_indices[0]]',op_start)
report=json.loads((ROOT/'review/optimizer_policy/opponent_comparison.json').read_text(encoding='utf-8'))
for variant,code in [('no_keeper_screen',unblocked),('allow_all_no_keeper_screen',unblocked[:op_start]+unblocked[op_end:])]:
 module=types.ModuleType('keeper_counterfactual');module.__file__=str(path)
 exec(compile(code,str(path),'exec'),module.__dict__)
 for end in (15,19):
  print(variant,end,flush=True)
  target,error=module.compute_model_optimal_target(11,end,budget=1000)
  if error:raise RuntimeError(error)
  r=target['result']
  report[f'{variant}_{end}']={'cost':r['squad_cost'],'xp':r['captain_adjusted_total_xp'],
                           'squad':[{k:p[k] for k in ('id','web_name','element_type','team_name','now_cost')} for p in r['squad']]}
  (ROOT/'review/optimizer_policy/opponent_comparison.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
assert all(hashlib.sha256(p.read_bytes()).hexdigest()==sha for p,sha in protected.items())
print('Production files unchanged.',flush=True)
