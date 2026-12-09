"""Causally validated scoreline selection and weekly fixture diagnostics.

Responsibility: select between the EXISTING scoreline selector and the already
implemented conditional-Poisson alternative, using immutable final pre-kickoff
snapshots. Validate on chronological development and holdout weeks.

Inputs: prediction_snapshots/GWxx/final_pre_match_GWxx.json,
fixture_prediction_history.json, optional fpl_fixture_predictions.json.
Dependencies: Python standard library only; predict_fixtures imports
`poisson_conditional` from this module, so its API/signature is locked.
Effects: overwrites only scoreline_selection_validation.json and creates
scoreline_model_report.json and scoreline_comparison.csv. It never rewrites
snapshots, historical predictions, live fixture xG, player xP or team selections.

Design safeguards: reject post-kickoff and undated predictions, unfinished games,
malformed exact scores, and absent matches. The last two completed GWs are used
as a holdout. No new parameter is fitted on those weeks. On failure, disable the
alternative and leave the existing fixture model as the active selector.
"""
from __future__ import annotations

from utils.common import atomic_write_text as _atomic_write_text

import csv
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HISTORY = ROOT / "fixture_prediction_history.json"
SNAPSHOTS = ROOT / "prediction_snapshots"
OUTPUT = ROOT / "scoreline_selection_validation.json"
REPORT = ROOT / "scoreline_model_report.json"
ROWS = ROOT / "scoreline_comparison.csv"
FUTURE = ROOT / "fpl_fixture_predictions.json"


def _score_pair(value):
    """Parse non-negative scoreline pairs; reject malformed input without guessing."""
    try:
        parts = str(value).split("-")
        if len(parts) != 2:
            return None
        pair = tuple(int(x) for x in parts)
        return pair if min(pair) >= 0 else None
    except (TypeError, ValueError):
        return None


def _utc_timestamp(value):
    """Parse timezone-qualified snapshot/kickoff timestamps for causal checks."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else None
    except (TypeError, ValueError):
        return None


def poisson_ranked(lam_h, lam_a, outcome, limit=3):
    """Rank exact scores by independent Poisson mass within the chosen H/D/A family.

    This deliberately preserves the existing separately calibrated outcome; no
    winner/draw is changed. No parameters are fitted to the evaluation sample.
    """
    try:
        lam_h, lam_a = float(lam_h), float(lam_a)
    except (ValueError, TypeError):
        return []
    if not (math.isfinite(lam_h) and math.isfinite(lam_a)
            and 0.05 <= lam_h <= 6 and 0.05 <= lam_a <= 6
            and outcome in ("home", "away", "draw")):
        return []
    scores = []
    for h in range(7):
        for a in range(7):
            family = "home" if h > a else "away" if a > h else "draw"
            if family != outcome:
                continue
            probability = (math.exp(-lam_h - lam_a)
                           * lam_h ** h / math.factorial(h)
                           * lam_a ** a / math.factorial(a))
            scores.append((probability, h, a))
    scores.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [f"{h}-{a}" for _, h, a in scores[:limit]]


def poisson_conditional(lam_h, lam_a, outcome):
    """Backward-compatible predictor API: best score within chosen outcome."""
    ranked = poisson_ranked(lam_h, lam_a, outcome, 1)
    return ranked[0] if ranked else None


def read_completed_pre_match_records():
    """Join official completed results with final snapshots saved before kickoff.

    The historical mutable 'prediction' field is intentionally never used.
    Returned dictionaries have pre-match inputs only and official final scores.
    """
    if not HISTORY.exists():
        return [], {"history_missing": 1}
    history = json.loads(HISTORY.read_text(encoding="utf-8"))
    skips = Counter()
    rows = []
    for gw_text, official_entries in history.items():
        try:
            gw = int(gw_text)
        except (TypeError, ValueError):
            continue
        archive = SNAPSHOTS / f"GW{gw:02d}" / f"final_pre_match_GW{gw}.json"
        if not archive.exists():
            skips["missing_snapshot"] += 1
            continue
        saved = json.loads(archive.read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or saved.get("gameweek") != gw:
            skips["invalid_snapshot"] += 1
            continue
        official_by_pair = {}
        for item in official_entries.values():
            if not isinstance(item, dict):
                continue
            key = (str(item.get("home_team", "")).strip().casefold(),
                   str(item.get("away_team", "")).strip().casefold())
            official_by_pair[key] = item.get("actual") or {}
        seen_pairs = set()
        for pred in saved.get("predictions", []):
            if not isinstance(pred, dict):
                continue
            pair = (str(pred.get("home_team", "")).strip().casefold(),
                    str(pred.get("away_team", "")).strip().casefold())
            if pair in seen_pairs:
                skips["duplicate_fixture"] += 1
                continue
            seen_pairs.add(pair)
            actual = official_by_pair.get(pair)
            if actual is None:
                skips["no_match"] += 1
                continue
            if actual.get("finished") is not True:
                skips["not_completed"] += 1
                continue
            ts = _utc_timestamp(pred.get("saved_at_utc"))
            kickoff = _utc_timestamp(actual.get("kickoff_time"))
            if ts is None or kickoff is None:
                skips["missing_time"] += 1
                continue
            if ts >= kickoff:
                skips["post_kickoff"] += 1
                continue
            original = _score_pair(pred.get("final_predicted_score"))
            try:
                goal_pair = (int(actual.get("home_goals")), int(actual.get("away_goals")))
                lh, la = float(pred["predicted_home_xg"]), float(pred["predicted_away_xg"])
            except (ValueError, TypeError, KeyError):
                skips["invalid_score"] += 1
                continue
            if original is None or min(goal_pair) < 0:
                skips["invalid_score"] += 1
                continue
            outcome = "home" if original[0] > original[1] else ("away" if original[0] < original[1] else "draw")
            ranked = poisson_ranked(lh, la, outcome, 3)
            if not ranked:
                skips["invalid_lambdas"] += 1
                continue
            alternate = _score_pair(ranked[0])
            rows.append({
                "gameweek": gw,
                "home_team": pred.get("home_team"),
                "away_team": pred.get("away_team"),
                "original": f"{original[0]}-{original[1]}",
                "alternative": ranked[0],
                "top_three": ranked,
                "actual": f"{goal_pair[0]}-{goal_pair[1]}",
                "xg_home": lh, "xg_away": la,
                "original_exact": int(original == goal_pair),
                "alternate_exact": int(alternate == goal_pair),
                "alternative_top3_exact": int(f"{goal_pair[0]}-{goal_pair[1]}" in ranked),
                "original_goals_abs": abs(original[0]-goal_pair[0])+abs(original[1]-goal_pair[1]),
                "alternate_goals_abs": abs(alternate[0]-goal_pair[0])+abs(alternate[1]-goal_pair[1]),
                "home_xg_abs_error": abs(lh-goal_pair[0]),
                "away_xg_abs_error": abs(la-goal_pair[1]),
                "home_xg_bias": lh-goal_pair[0],
                "away_xg_bias": la-goal_pair[1],
            })
    return sorted(rows, key=lambda x: (x["gameweek"],x["home_team"],x["away_team"])), dict(skips)


def summarize(records):
    """Summarize exact hits, goal MAE, xG bias and conditional top-three coverage."""
    n = len(records)
    if not n:
        return {"n": 0, "saved_hits": 0, "alternate_hits": 0,
                "saved_goals_mae": None, "alternate_goals_mae": None}
    total = lambda key: sum(row[key] for row in records)
    out = {
        "n": n,
        "saved_hits": total("original_exact"),
        "alternate_hits": total("alternate_exact"),
        "saved_exact_accuracy": round(total("original_exact")/n, 4),
        "alternate_exact_accuracy": round(total("alternate_exact")/n, 4),
        "saved_goals_mae": round(total("original_goals_abs")/(2*n), 4),
        "alternate_goals_mae": round(total("alternate_goals_abs")/(2*n), 4),
        "alternate_top3_hits": total("alternative_top3_exact"),
        "alternate_top3_rate": round(total("alternative_top3_exact")/n, 4),
        "predicted_home_xg_bias": round(total("home_xg_bias")/n, 4),
        "predicted_away_xg_bias": round(total("away_xg_bias")/n, 4),
        "home_xg_mae": round(total("home_xg_abs_error")/n, 4),
        "away_xg_mae": round(total("away_xg_abs_error")/n, 4),
        "original_score_modes": Counter(x["original"] for x in records).most_common(5),
        "alternate_score_modes": Counter(x["alternative"] for x in records).most_common(5),
    }
    return out


def preview_upcoming():
    """Score-only what-if against the existing, already-generated fixture file.

    This does NOT regenerate xG or write back predictions; it is an auditable
    preview of scorelines that the active selector would choose after rerun.
    """
    if not FUTURE.exists():
        return []
    data = json.loads(FUTURE.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        return []
    result=[]
    for p in data:
        original = _score_pair(p.get("final_predicted_score"))
        if original is None:
            continue
        outcome = "home" if original[0] > original[1] else ("away" if original[0] < original[1] else "draw")
        ranked = poisson_ranked(p.get("predicted_home_xg"),p.get("predicted_away_xg"),outcome,3)
        if not ranked:
            continue
        result.append({"gameweek":p.get("event"),"home_team":p.get("home_team"),"away_team":p.get("away_team"),"saved_score":p.get("final_predicted_score"),"proposed_score":ranked[0],"top_three_same_outcome":ranked,
                       "home_xg":p.get("predicted_home_xg"),"away_xg":p.get("predicted_away_xg")})
    return result


def main():
    """Write adoption gate and transparent diagnostics; no other project edits."""
    records, skipped = read_completed_pre_match_records()
    weeks = sorted(set(row["gameweek"] for row in records))
    development_weeks, holdout_weeks = weeks[:-2], weeks[-2:]
    dev_rows = [row for row in records if row["gameweek"] in development_weeks]
    test_rows = [row for row in records if row["gameweek"] in holdout_weeks]
    dev, holdout, overall = summarize(dev_rows), summarize(test_rows), summarize(records)

    def better(segment):
        return (segment["n"] > 0 and segment["alternate_hits"] >= segment["saved_hits"]
                and segment["alternate_goals_mae"] <= segment["saved_goals_mae"] - 0.015)
    accepted = (len(dev_rows) >= 40 and len(test_rows) >= 20 and better(dev) and better(holdout))
    payload = {
        "version":3, "source":"final_pre_match_snapshots_strictly_before_kickoff",
        "mode":"conditional_poisson" if accepted else "existing", "active":accepted,
        "completed_gameweeks":weeks,
        "development_weeks":development_weeks,
        "holdout_weeks":holdout_weeks,
        "development":dev,
        "holdout":holdout,
        "skipped":skipped,
        "reason":"Passed development and chronological holdout tests" if accepted else "Failed minimum sample or validation criteria; existing selector retained"
    }
    _atomic_write_text(OUTPUT, json.dumps(payload, indent=2)+"\n")
    report={"version":1,"purpose":"scoreline-only diagnostic; no fixture or player xG model refit",
            "causality":"immutable snapshots saved strictly before official kickoff",
            "selection_gate_active":accepted,"development":dev,"holdout":holdout,
            "overall":overall,"weekly":{str(gw):summarize([r for r in records if r["gameweek"]==gw]) for gw in weeks},
            "future_scoreline_preview":preview_upcoming(),"skipped":skipped,
            "note":"GW10 preview reuses saved xG and outcome; recomputing pipeline may change its underlying inputs. Top-three are conditional on chosen outcome, not probabilities of the entire match."}
    _atomic_write_text(REPORT, json.dumps(report,indent=2)+"\n")
    with ROWS.open("w",newline="",encoding="utf-8") as f:
        fields=["gameweek","home_team","away_team","original","alternative","actual","original_exact","alternate_exact","alternative_top3_exact","original_goals_abs","alternate_goals_abs","xg_home","xg_away"]
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(records)
    print("[Scoreline] mode=%s | dev %s/%s vs %s/%s | holdout %s/%s vs %s/%s | all %s/%s vs %s/%s" % (
        payload['mode'],dev['saved_hits'],dev['n'],dev['alternate_hits'],dev['n'],holdout['saved_hits'],holdout['n'],holdout['alternate_hits'],holdout['n'],overall['saved_hits'],overall['n'],overall['alternate_hits'],overall['n']))
    return payload


if __name__ == '__main__':
    main()
