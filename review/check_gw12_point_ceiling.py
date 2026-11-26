"""Read-only independent upper bound on legal GW12 XI+captain expected points."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import lil_matrix


def main():
    raw=json.loads(Path('fpl_predictions_latest.json').read_text(encoding='utf8'))
    gw=int(raw[0]['next_gameweek'])
    players=[p for p in raw if int(p.get('element_type',0)) in (1,2,3,4) and float(p.get('now_cost',0))>0]
    n=len(players); xp=np.array([float((p.get('predicted_xp_by_gw') or {}).get(f'GW{gw}',0) or 0) for p in players])
    rows=[];lower=[];upper=[]
    def add(values,lb,ub):rows.append(values);lower.append(lb);upper.append(ub)
    add({i:1 for i in range(n)},15,15)
    for pos,count in ((1,2),(2,5),(3,5),(4,3)):
        add({i:1 for i,p in enumerate(players) if int(p['element_type'])==pos},count,count)
    for team in {p['team_name'] for p in players}:
        add({i:1 for i,p in enumerate(players) if p['team_name']==team},0,3)
    add({i:float(p['now_cost']) for i,p in enumerate(players)},0,1000)
    add({n+i:1 for i in range(n)},11,11)
    for pos,lb,ub in ((1,1,1),(2,3,5),(3,3,5),(4,1,3)):
        add({n+i:1 for i,p in enumerate(players) if int(p['element_type'])==pos},lb,ub)
    add({2*n+i:1 for i in range(n)},1,1)
    for i in range(n):
        add({n+i:1,i:-1},-np.inf,0)
        add({2*n+i:1,n+i:-1},-np.inf,0)
    a=lil_matrix((len(rows),3*n))
    for ri,row in enumerate(rows):
        for col,v in row.items():a[ri,col]=v
    score=np.r_[np.zeros(n),xp,xp]
    result=milp(-score,integrality=np.ones(3*n),bounds=Bounds(0,1),
                constraints=LinearConstraint(a.tocsr(),lower,upper),options={'mip_rel_gap':1e-8})
    if not result.success:raise ValueError(result.message)
    live=json.loads(Path('fpl_optimal_team.json').read_text(encoding='utf8'))
    xi=[p for i,p in enumerate(players) if result.x[n+i]>.5]
    report={'gw':gw,'reference_xp':round(float(score@result.x),4),
            'published_xp':live['captain_adjusted_total_xp'],
            'reference_xi':[(p['web_name'],p['team_name'],p['predicted_xp_by_gw'].get(f'GW{gw}')) for p in xi],
            'reference_captain':next(p['web_name'] for i,p in enumerate(players) if result.x[2*n+i]>.5),
            'reference_cost':round(sum(p['now_cost']/10 for i,p in enumerate(players) if result.x[i]>.5),1),
            'note':'Legal raw-xP ceiling; no role/form/correlation preferences or bench-insurance objective. Comparison only.'}
    Path('review/gw12_point_ceiling.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
