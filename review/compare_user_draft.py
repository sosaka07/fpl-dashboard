"""Compare the supplied draft and package swaps without changing owned squads."""
from pathlib import Path
import itertools,json,sys
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.shared_team_optimizer import load_all_players,solve_joint_squad_and_xi
raw=json.loads((ROOT/'fpl_predictions_latest.json').read_text(encoding='utf-8'))
players={p['web_name']:p for p in raw}
draft=['Raya','Verbruggen','De Cuyper','Calafiori','Konsa','Van Hecke','Muharemović',
       'Tavernier','Groß','Rogers','McGinn','Rudoni','Haaland','Isak','Evanilson']
models=json.loads((ROOT/'review/model_improvement/current_optimal_audit.json').read_text(encoding='utf-8'))
def swaps(names,mapping):return [mapping.get(n,n) for n in names]
packages={'your_draft':draft,
          'gabriel_barry':swaps(draft,{'Konsa':'Gabriel','Isak':'Barry'}),
          'gabriel_keep_isak':swaps(draft,{'Konsa':'Gabriel','Rogers':'E.Le Fée','Verbruggen':'Dubravka'}),
          'gabriel_jackson':swaps(draft,{'Calafiori':'Gabriel','Isak':'N.Jackson'})}
def score(names,end):
    squad=[players[n] for n in names]
    counts=Counter(p['element_type'] for p in squad)
    assert counts=={1:2,2:5,3:5,4:3} and max(Counter(p['team_name'] for p in squad).values())<=3
    total=0;weeks={};starts=Counter()
    for gw in range(11,end+1):
        key=f'GW{gw}';best=None
        for xi in itertools.combinations(squad,11):
            n=Counter(p['element_type'] for p in xi)
            if n[1]!=1 or not 3<=n[2]<=5 or not 2<=n[3]<=5 or not 1<=n[4]<=3:continue
            cap=max(xi,key=lambda p:p['predicted_xp_by_gw'][key])
            value=sum(p['predicted_xp_by_gw'][key] for p in xi)+cap['predicted_xp_by_gw'][key]
            if best is None or value>best[0]:best=(value,xi,cap)
        value,xi,cap=best;total+=value
        starts.update(p['web_name'] for p in xi)
        weeks[key]={'xi':[p['web_name'] for p in xi],'captain':cap['web_name'],'xp':round(value,2)}
    return {'cost':round(sum(p['now_cost'] for p in squad)/10,1),'xp':round(total,2),
            'names':names,'weekly':weeks,'starts':dict(starts)}
report={'fixed_squads':{},'model_alternatives':{},
        'comparison_basis':'Best legal weekly XI (2+ MID) and highest xP captain; no transfers/chips. Same scoring for every fixed squad.'}
for end in (11,15,19):
    for label,names in {**packages,'model':[p['web_name'] for p in models[f'GW11-{end}']['squad']]}.items():
        report['fixed_squads'][f'{label}_{end}']=score(names,end)
    print(f'Fixed squads evaluated through {end}',flush=True)
    if end==11:continue
    for label,locks in [('no_manzambi',[]),('no_manzambi_jackson_trio',['Haaland','Evanilson','N.Jackson']),
                        ('no_manzambi_isak',['Haaland','Isak'])]:
        print(f'Solving {end}: {label}',flush=True)
        pool=load_all_players([p for p in raw if p['web_name']!='Manzambi'],list(range(11,end+1)))
        result,error=solve_joint_squad_and_xi(pool,list(range(11,end+1)),
                         locked_player_ids=[players[n]['id'] for n in locks],budget=1000)
        if error:raise RuntimeError(error)
        report['model_alternatives'][f'{label}_{end}']={
            'cost':result['squad_cost'],'xp':result['captain_adjusted_total_xp'],
            'names':[p['web_name'] for p in result['squad']]}
        (ROOT/'review/optimizer_policy/user_draft_comparison.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
(ROOT/'review/optimizer_policy/user_draft_comparison.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
