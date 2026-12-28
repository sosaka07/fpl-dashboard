"""Offline home/away forecast audit and walk-forward replay.

Writes only the requested research report. It is separate from the live pipeline.
"""

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path

import numpy as np

import dynamic_fdr as fdr
from models.fixture_score_calibration import chance_history
from models.fixture_strength import hda, load_matches, score_grid, summarize
from utils.prediction_archive import select_fixture_snapshot, utc_time


def read_json(root, filename):
    return json.loads((root / filename).read_text(encoding="utf-8"))


def teams(row, fields=("home_team", "away_team")):
    return tuple(fdr.normalize_team_name(row[field]) for field in fields)


def predicted_goals(snapshot):
    try:
        score = [int(value) for value in snapshot["final_predicted_score"].split("-")]
        return score if len(score) == 2 and min(score) >= 0 else [None, None]
    except (AttributeError, KeyError, ValueError):
        return [None, None]


def difference(actual, expected):
    return round(actual - expected, 6) if actual is not None and expected is not None else None


def audit_records(matches, chances, history):
    archived = {(int(gw), *teams(record)): record for gw, fixtures in history.items()
                if str(gw).isdigit() for record in fixtures.values()}
    chance_index = {(m["gw"], m["home"], m["away"]): m for m in chances if m["has_xg"]}
    audit = []
    for match in matches:
        key = (match["gw"], *teams(match, ("home", "away")))
        result = {"kickoff_time": match["date"]}
        prediction, _ = select_fixture_snapshot(archived.get(key, {}), result)
        forecast = prediction or {}
        goals = [match["hg"], match["ag"]]
        observed = chance_index.get(key, {})
        actual_xg = [observed.get("hg"), observed.get("ag")]
        forecast_xg = [fdr.safe_float(forecast.get(f"predicted_{side}_xg"))
                       for side in ("home", "away")]
        scores = predicted_goals(forecast)
        for i, venue in enumerate(("home", "away")):
            j = 1 - i
            audit.append(dict(
                gameweek=key[0], kickoff=match["date"], team=key[i+1], opponent=key[j+1],
                venue=venue, forecast_saved_at=forecast.get("saved_at_utc"),
                predicted_xg=forecast_xg[i], predicted_xgc=forecast_xg[j],
                actual_xg=actual_xg[i], actual_xgc=actual_xg[j],
                predicted_gf=scores[i], predicted_ga=scores[j], actual_gf=goals[i], actual_ga=goals[j],
                xg_error=difference(actual_xg[i], forecast_xg[i]),
                xgc_error=difference(actual_xg[j], forecast_xg[j]),
                gf_error=difference(goals[i], scores[i]), ga_error=difference(goals[j], scores[j]),
                finishing_error=difference(goals[i], actual_xg[i]),
                opponent_finishing_error=difference(goals[j], actual_xg[j]),
            ))
    return audit, archived


def venue_residual(audit, team, venue, gameweek, cutoff, finishing_share):
    eligible = [r for r in audit if r["team"] == team and r["venue"] == venue
                and r["gameweek"] < gameweek and r["xg_error"] is not None and r["xgc_error"] is not None
                and utc_time(r["kickoff"]) + timedelta(hours=3) <= cutoff]
    eligible.sort(key=lambda r: utc_time(r["kickoff"]), reverse=True)
    weights = [0.5 ** (i / 5) for i in range(len(eligible))]
    denominator = 6 + sum(weights)
    return tuple(sum(weight * (row[error] + finishing_share * row[finishing])
                     for weight, row in zip(weights, eligible)) / denominator
                 for error, finishing in (("xg_error", "finishing_error"),
                                          ("xgc_error", "opponent_finishing_error")))


def starting_grid(prediction):
    grid = prediction.get("fixture_joint_score_grid")
    if grid is not None:
        return np.array(grid, dtype=float), False
    xg = [prediction.get("predicted_home_xg"), prediction.get("predicted_away_xg")]
    pr = [prediction.get(key) for key in ("home_win_prob", "draw_prob", "away_win_prob")]
    if any(fdr.safe_float(x) is None or float(x) <= 0 for x in xg + pr):
        return None, False
    grid = score_grid(*map(float, xg))
    h, a = np.indices(grid.shape)
    buckets = 1 - np.sign(h - a)
    target = np.array(pr, dtype=float)
    return grid * (target / target.sum() / hda(grid))[buckets], True


def corrected_grid(grid, home_residual, away_residual):
    h, a = np.indices(grid.shape)
    means = np.array([(grid * h).sum(), (grid * a).sum()])
    attack = np.array([home_residual[0], away_residual[0]])
    opposition_defence = np.array([away_residual[1], home_residual[1]])
    change = np.clip((attack + opposition_defence) / 2, -.35, .35)
    factors = np.clip(1 + change / means, .75, 1.25)
    candidate = grid * factors[0] ** h * factors[1] ** a
    return candidate / candidate.sum()


def forecast_fields(grid, prediction, *, preserve_score=False):
    stats = summarize(grid, score_selection=prediction.get("fixture_score_selection", "outcome_conditioned"),
                      chance_context=prediction.get("fixture_chance_context"))
    score = predicted_goals(prediction) if preserve_score else stats["score"]
    return dict(score=score, xg=[stats["home_xg"], stats["away_xg"]],
                hda=stats["probs"], clean_sheets=[stats["home_cs"], stats["away_cs"]],
                over_2_5=float(sum(p for i, row in enumerate(grid) for j, p in enumerate(row) if i+j >= 3)),
                exact_probability=float(grid[tuple(score)]))


def walk_forward_fdr(root, history, audit, target_gw):
    # Both arms share the same official priors and production rating updates.
    features = read_json(root, "fpl_features.json")
    priors, _ = fdr.build_official_priors(features)
    official = fdr.build_official_venue_strengths(features)
    historical = fdr.build_historical_venue_priors(set(priors))
    rows, _ = fdr.completed_history_rows(history, local_only=True)
    rows = [r for r in rows if r["gw"] < target_gw and utc_time(r["kickoff_time"])]
    ratings = dict(priors)
    counts, residuals, venue_counts = {}, {}, {}
    observed = []
    for gw in sorted({r["gw"] for r in rows}):
        group = [r for r in rows if r["gw"] == gw]
        first_kickoff = min(utc_time(r["kickoff_time"]) for r in group)
        prior_results = [r for r in rows if r["gw"] < gw
                         and utc_time(r["kickoff_time"]) + timedelta(hours=3) <= first_kickoff]
        venue_active = fdr.validate_venue_layer(prior_results, priors, official, historical)["active"]
        for r in group:
            cutoff = utc_time(r["kickoff_time"])
            names = teams(r)
            strengths = []
            for name, side in zip(names, ("home", "away")):
                prior = priors.get(name, fdr.NEUTRAL_RATING)
                venue_prior = official.get(name, {}).get(side, prior)
                weight = fdr.dynamic_authority(counts.get(name, 0))
                model = ratings.get(name, prior)
                if venue_active:
                    model += historical.get(name, {}).get(side, 0)
                    model += fdr.venue_authority(venue_counts.get(name, {}).get(side, 0)) * residuals.get(name, {}).get(side, 0)
                strengths.append((1 - weight) * venue_prior + weight * model)
            actual = (1 + np.sign(r["home_goals"] - r["away_goals"])) / 2
            scores = []
            for share in (0, .25):
                shifts = [fdr_shift(venue_residual(audit, name, side, gw, cutoff, share))
                          for name, side in zip(names, ("home", "away"))]
                scores.append(fdr.rating_expected_home_result(*(np.array(strengths) + shifts)))
            observed.append([gw, actual, fdr.rating_expected_home_result(*strengths), *scores])
        for r in group:
            fdr.apply_result(ratings, counts, r, venue_residuals=residuals, venue_matches=venue_counts)
    return np.array(observed)


def fdr_shift(residual):
    return float(np.clip(.25 * (residual[0] - residual[1]), -.15, .15))


def metrics(records, start):
    report = {}
    for name, rows in records.items():
        rows = [r for r in rows if r[0] >= start]
        if not rows:
            continue
        counts = np.array([r[1:] for r in rows])
        exact, outcome, clean_hits, clean_calls = counts[:, :4].sum(axis=0).astype(int).tolist()
        xg_error, score_loss, outcome_loss = counts[:, 4:].mean(axis=0).tolist()
        report[name] = dict(fixtures=len(rows), exact=exact, scoreline_outcomes=outcome,
                            clean_sheet_hits=clean_hits, clean_sheet_calls=clean_calls,
                            xg_mae=xg_error, score_log_loss=score_loss, outcome_log_loss=outcome_loss)
    return report


def summarize_venues(audit):
    fields = ("xg_error", "xgc_error", "gf_error", "ga_error", "finishing_error",
              "opponent_finishing_error")
    summaries = []
    for team, venue in sorted({(r["team"], r["venue"]) for r in audit}):
        rows = [r for r in audit if r["team"] == team and r["venue"] == venue]
        errors = {}
        for field in fields:
            values = [r[field] for r in rows if r[field] is not None]
            errors[field] = dict(fixtures=len(values), average=round(sum(values) / len(values), 4)
                                 if values else None)
        summaries.append(dict(team=team, venue=venue, fixtures=len(rows), average_errors=errors))
    return summaries


def evaluate(root, cutoff):
    current = read_json(root, "fpl_fixture_predictions.json")
    target_gw = int(current[0]["event"])
    matches = [m for m in load_matches(root, before_gw=target_gw) if m["season"]
               and utc_time(m["date"]) + timedelta(hours=3) <= cutoff]
    history = read_json(root, "fixture_prediction_history.json")
    audit, archive = audit_records(matches, chance_history(root, matches), history)
    arms = {"published": [], "same_selector": [], "xg_error": [], "xg_and_conversion": []}
    paired_grids = 0
    for match in matches:
        gw, home, away = match["gw"], match["home"], match["away"]
        snapshot, _ = select_fixture_snapshot(archive.get((gw, home, away), {}), {"kickoff_time": match["date"]})
        if not snapshot or None in predicted_goals(snapshot):
            continue
        base, reconstructed = starting_grid(snapshot)
        if base is None:
            continue
        a = next(r for r in audit if r["gameweek"] == gw and r["team"] == home and r["opponent"] == away)
        if a["actual_xg"] is None or a["actual_xgc"] is None:
            continue
        paired_grids += int(not reconstructed)
        timestamp = utc_time(snapshot["saved_at_utc"])
        actual = np.array([match["hg"], match["ag"]])
        actual_xg = np.array([a["actual_xg"], a["actual_xgc"]])
        for name in arms:
            grid = base
            if name in ("xg_error", "xg_and_conversion"):
                share = .25 if name == "xg_and_conversion" else 0
                grid = corrected_grid(base, venue_residual(audit, home, "home", gw, timestamp, share),
                                      venue_residual(audit, away, "away", gw, timestamp, share))
            stats = forecast_fields(grid, snapshot, preserve_score=name == "published")
            score = np.array(stats["score"])
            actual_outcome = int(1 - np.sign(actual[0] - actual[1]))
            arms[name].append((gw, np.all(score == actual), np.sign(score[0]-score[1]) == 1-actual_outcome,
                               np.sum((score == 0) & (actual == 0)), np.sum(score == 0),
                               np.abs(stats["xg"]-actual_xg).mean(), -math.log(max(1e-15, grid[tuple(actual)])),
                               -math.log(max(1e-15, stats["hda"][actual_outcome]))))
    fdr_results = walk_forward_fdr(root, history, audit, target_gw)
    fdr_payload = read_json(root, "dynamic_team_ratings.json")
    official = fdr.build_official_venue_strengths(read_json(root, "fpl_features.json"))
    preview = []
    for row in current:
        base, _ = starting_grid(row)
        home, away = teams(row)
        published_fdr = [
            fdr.effective_fdr(official.get(name, {}).get(side, fdr.NEUTRAL_RATING),
                              name, fdr_payload, venue=side)[0]
            for name, side in ((home, "home"), (away, "away"))
        ] if fdr_payload.get("target_gameweek") == target_gw else None
        variants = {}
        for name, share in (("xg_error", 0), ("xg_and_conversion", .25)):
            hr = venue_residual(audit, home, "home", target_gw, cutoff, share)
            ar = venue_residual(audit, away, "away", target_gw, cutoff, share)
            shifts = [fdr_shift(hr), fdr_shift(ar)]
            changed_fdr = [
                fdr.clamp(rating + shift, fdr.RATING_MIN, fdr.RATING_MAX)
                for rating, shift in zip(published_fdr, shifts)
            ] if published_fdr is not None else None
            variants[name] = dict(**forecast_fields(corrected_grid(base, hr, ar), row),
                                  fdr=changed_fdr, fdr_change=shifts, venue_residuals=[hr, ar])
        preview.append(dict(home=row["home_team"], away=row["away_team"],
                            published=dict(**forecast_fields(base, row, preserve_score=True),
                                           fdr=published_fdr), **variants))
    return dict(gameweek=target_gw, cutoff=cutoff.isoformat(), tracked_team_fixtures=len(audit),
                error_sign="actual minus predicted, or actual goals minus actual xG for conversion",
                fdr_metric="mean squared error of expected home result (win=1, draw=.5, loss=0)",
                paired_archived_grids=paired_grids, fixture_replay=metrics(arms, 1),
                fixture_replay_gw11_on=metrics(arms, 11),
                fdr_replay={
                    label: dict(fixtures=len(sample), **dict(zip(
                        ("baseline", "xg_error", "xg_and_conversion"),
                        ((sample[:, 2:]-sample[:, 1:2])**2).mean(axis=0).tolist())))
                    for label, sample in (("all", fdr_results), ("gw11_on", fdr_results[fdr_results[:, 0] >= 11]))
                    if len(sample)
                },
                preview=preview, venue_summary=summarize_venues(audit), audit=audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cutoff", type=utc_time, default=datetime.now(timezone.utc))
    args = parser.parse_args()
    if args.cutoff is None:
        parser.error("--cutoff requires an ISO timestamp with a timezone")
    report = evaluate(args.root, args.cutoff)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("audit", "preview", "venue_summary")}, indent=2))


if __name__ == "__main__":
    main()
