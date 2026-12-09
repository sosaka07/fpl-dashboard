"""Automatic, leakage-safe diagnostic of recency weighting for team attack/defence.

Runs in the weekly pipeline before Dynamic FDR; selects a recency decay only
when a conservative later-GW holdout gate passes, otherwise retains equal weights.
"""
from __future__ import annotations

from utils.common import atomic_write_text as _atomic_write_text
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "fixture_prediction_history.json"
OUTPUT = ROOT / "recent_form_validation.json"


def main():
    history = json.loads(INPUT.read_text(encoding="utf-8"))
    rows = []
    for gw, matches in history.items():
        if not str(gw).isdigit() or not isinstance(matches, dict):
            continue
        for match in matches.values():
            actual = match.get("actual") or {}
            hg, ag = actual.get("home_goals"), actual.get("away_goals")
            if isinstance(hg, (int,float)) and not isinstance(hg,bool) and isinstance(ag,(int,float)) and not isinstance(ag,bool):
                home, away = str(match.get("home_team") or "").strip().casefold(), str(match.get("away_team") or "").strip().casefold()
                if home and away and home != away:
                    rows.append((int(gw), home, away, float(hg), float(ag)))
    rows.sort(key=lambda r:r[0])
    report={"updated_utc":datetime.now(timezone.utc).isoformat(), "source":INPUT.name,
            "scope":"diagnostic only — simplified goal-rate model, not production Dynamic FDR",
            "completed_fixtures":len(rows), "candidates":[], "recommendation":"retain_production_weights"}
    for decay in (1.0, 0.92, 0.82, 0.70):
        abs_errors=[]; correct=0; tested=0
        for gw,home,away,hg,ag in rows:
            prior=[r for r in rows if r[0]<gw]
            if gw<5 or len(prior)<10:
                continue
            def estimate(team, attack):
                total=5.0*1.4; weight_sum=5.0
                for old_g, h, a, x, y in prior:
                    if team!=h and team!=a: continue
                    w=decay**(gw-old_g-1)
                    val=(x if team==h else y) if attack else (y if team==h else x)
                    total+=w*val;weight_sum+=w
                return total/weight_sum
            home_l=max(.2,min(3.8,estimate(home,True)*estimate(away,False)/1.4))
            away_l=max(.2,min(3.8,estimate(away,True)*estimate(home,False)/1.4))
            abs_errors.extend((abs(home_l-hg),abs(away_l-ag)))
            correct += int((home_l>away_l)-(home_l<away_l)==(hg>ag)-(hg<ag))
            tested+=1
        report['candidates'].append({'decay':decay, 'tested_fixtures':tested,
                 'goal_mae':round(sum(abs_errors)/len(abs_errors),5) if abs_errors else None,
                 'outcome_direction_accuracy':round(correct/tested,5) if tested else None})
    # Select a live candidate only on a later, chronological holdout, with
    # enough distinct gameweeks and a material margin to avoid reacting to noise.
    # The diagnostic prediction is intentionally simplistic; a stringent gate
    # ensures that questionable evidence can never force production changes.
    holdout_gws = sorted({r[0] for r in rows if r[0] >= 5})
    holdout_gws = holdout_gws[-max(2, len(holdout_gws)//3):]
    def measure(decay, selected_gws):
        errors = []; winners = []
        for gw, home, away, hg, ag in rows:
            if gw not in selected_gws: continue
            prior = [r for r in rows if r[0] < gw]
            if len(prior) < 10: continue
            def estimate(team, attacking):
                total, n = 5.0*1.4, 5.0
                for oldgw, h, a, gh, ga in prior:
                    if team != h and team != a: continue
                    w = decay ** (gw-oldgw-1)
                    x = (gh if team==h else ga) if attacking else (ga if team==h else gh)
                    total += w*x; n += w
                return total/n
            expected_h = max(.2,min(3.8,estimate(home,True)*estimate(away,False)/1.4))
            expected_a = max(.2,min(3.8,estimate(away,True)*estimate(home,False)/1.4))
            errors.extend((abs(expected_h-hg),abs(expected_a-ag)))
            winners.append(int((expected_h>expected_a)-(expected_h<expected_a) == (hg>ag)-(hg<ag)))
        return (sum(errors)/len(errors), sum(winners)/len(winners), len(winners)) if winners else (None,None,0)
    baseline = measure(1.0,holdout_gws)
    selected = 1.0
    candidate_tests = []
    for decay in (0.92, 0.82, 0.70):
        result = measure(decay,holdout_gws)
        candidate_tests.append({"decay":decay,"goal_mae":result[0],"winner_accuracy":result[1],"n":result[2]})
        if (baseline[2] >= 30 and len(holdout_gws)>=3 and result[2]==baseline[2]
            and result[0] is not None and result[0] <= baseline[0]-0.035
            and result[1] >= baseline[1]-0.01
            and (selected==1.0 or result[0] < measure(selected,holdout_gws)[0])):
            selected=decay
    report['holdout']={"gameweeks":holdout_gws,"baseline_goal_mae":baseline[0],
        "baseline_winner_accuracy":baseline[1],"fixtures":baseline[2],"candidates":candidate_tests}
    report['production_component_decay'] = selected
    report['production_gate'] = 'enabled only after >=30 holdout fixtures in >=3 GWs, >0.035 goal MAE gain, no material winner-accuracy loss'
    report['recommendation'] = ('validated_recency_weighting' if selected<1.0 else 'retain_production_weights')
    _atomic_write_text(OUTPUT, json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print('Recent-form walk-forward audit: ', ', '.join(f"{c['decay']}: MAE={c['goal_mae']}" for c in report['candidates']))
    print('Selected production component decay:', selected)

if __name__=='__main__':
    main()
