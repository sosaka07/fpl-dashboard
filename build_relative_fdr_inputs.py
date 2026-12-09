"""Pre-player Relative FDR inputs. Uses prediction-safe Dynamic FDR and official fixtures.
No player forecast dependency. Runs before generate_predictions.py.
"""

from utils.common import atomic_write_json as _atomic_write_json, atomic_write_text as _atomic_write_text
import json
from pathlib import Path
from datetime import datetime, timezone
from statistics import mean
from dynamic_fdr import effective_fdr, load_dynamic_team_ratings

ROOT = Path(__file__).resolve().parent

def _parse(text):
    text = str(text or '').strip()
    venue = 'H' if text.endswith('(H)') else 'A' if text.endswith('(A)') else None
    return text[:-3].strip() if venue else text, venue

def build(root=ROOT):
    features=json.loads((root/'fpl_features.json').read_text(encoding='utf-8'))
    ratings=load_dynamic_team_ratings()
    games={}
    for player in features:
        club=player.get('team_name')
        if not club: continue
        for label,fix in (player.get('upcoming_fixtures') or {}).items():
            try: gw=int(str(label).upper().replace('GW',''))
            except ValueError: continue
            opponent,opp_venue=_parse(fix.get('opponent_display'))
            _,team_venue=_parse(fix.get('team_display'))
            if not opponent or not team_venue: continue
            official=fix.get('team_fdr',fix.get('fdr',3))
            opponent_official=fix.get('opponent_fdr',3)
            own=float(effective_fdr(opponent_official, club, ratings, use_live=False,venue=team_venue)[0])
            opp=float(effective_fdr(official, opponent, ratings, use_live=False,venue=opp_venue)[0])
            # Opponent difficulty is the starting point; apply a penalty only for
            # an own-strength disadvantage, exactly once in the FDR component.
            relative=max(1.,min(5.,opp+1.15*max(0.,opp-own)))
            games.setdefault(club,{})[f'GW{gw}']={
                'gw':gw,'opponent':opponent,'venue':team_venue,
                'dynamic_fdr':round(opp,3),'own_strength_input':round(own,3),
                'opponent_strength_input':round(opp,3),'relative_fdr':round(relative,3),
                'symmetric_strength_gap_pct':round(200*(own-opp)/(own+opp),2),
            }
    output={'schema_version':1,'generated_at_utc':datetime.now(timezone.utc).isoformat(),
        'source':'fpl_features.json + dynamic_team_ratings.json (prediction-safe)',
        'note':'Relative FDR substitutes for opponent difficulty in player FDR-sensitive components; not an additional xP multiplier. Match goal and CS forecast inputs remain unchanged.',
        'teams':games}
    target=root/'relative_fdr_inputs.json'
    _atomic_write_text(target, json.dumps(output,indent=2,ensure_ascii=False))
    print(f'[OK] {target.name}: {len(games)} clubs, {sum(map(len,games.values()))} GW records')
    return target, output

if __name__=='__main__':build()
