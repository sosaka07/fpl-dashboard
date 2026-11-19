"""Compare user-style squads using the unchanged cached-data optimizer."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.shared_team_optimizer import load_all_players,solve_joint_squad_and_xi

raw=json.loads((ROOT/'fpl_predictions_latest.json').read_text(encoding='utf-8'))
names={p['web_name']:str(p['id']) for p in raw}
filler=names['Dubravka']
popular=['Raya','Gabriel','Konsa','De Cuyper','Tavernier','Rogers','McGinn','Groß','Haaland','Isak','Dubravka']
report={}
for end in (11,15,19):
    gws=list(range(11,end+1))
    players=load_all_players(raw,gws)
    for label,locks in [('cheap_backup',[filler]),('popular_core',[names[n] for n in popular])]:
        print(f'Solving GW11-{end} {label}',flush=True)
        result,error=solve_joint_squad_and_xi(players,gws,locked_player_ids=locks,budget=1000)
        if error:raise RuntimeError(error)
        weekly={f'GW{gw}':dict(xi=[p['web_name'] for p in result['squad'] if p['id'] in result['weekly_xi_ids'][f'GW{gw}']],
                                   captain=next(p['web_name'] for p in result['squad'] if str(p['id'])==str(result['weekly_captain_ids'][f'GW{gw}']))) for gw in gws}
        report[f'GW11-{end}_{label}']=dict(cost=result['squad_cost'],base_xp=result['total_xp'],
                                         captain_adjusted_xp=result['captain_adjusted_total_xp'],
                                         squad=[{k:p.get(k) for k in ('id','web_name','team_name','element_type','now_cost')} for p in result['squad']],
                                         weekly=weekly,audit=result.get('optimization_audit'))
        print(json.dumps(report[f'GW11-{end}_{label}'],ensure_ascii=False),flush=True)
        (ROOT/'review/model_improvement/optimal_alternatives.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
