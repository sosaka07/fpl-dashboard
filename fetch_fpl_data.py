"""Fetch and normalize the raw FPL/API inputs used by the 2026/27 predictor.

Responsibilities:
- collect current FPL player/team/fixture data;
- maintain current-season history used by later model stages;
- preserve stable IDs and fields needed by prediction/history modules.

This file is data ingestion only. Prediction weights and xP formulas do not
belong here."""

from utils.common import atomic_write_json as _atomic_write_json, atomic_write_text as _atomic_write_text

import json
import os
import pandas as pd
import requests
import sys
import time
from difflib import SequenceMatcher


def completed_fixture_ids(fixtures):
    """Gate individual matches, including separate legs of a double gameweek."""
    return {int(f['id']) for f in fixtures if isinstance(f, dict) and f.get('id')
            and (f.get('finished') or f.get('finished_provisional'))}


def completed_player_matches(history, finished_ids):
    # FPL publishes placeholder rows as soon as the deadline passes. A real
    # unused substitute is still an observation once the match is complete.
    return (row for row in history if int(row.get('fixture') or 0) in finished_ids)

# ==============================================================================
# [KEYWORD: FPL_NETWORK_SETTINGS]
#
# Centralised request settings for the official FPL API.
#
# WHY:
# - element-summary is called many times;
# - transient FPL/API/network slowness should not abort the full weekly refresh;
# - a persistent Session reuses TCP/TLS connections and is noticeably faster;
# - exponential backoff avoids hammering the API when it is briefly slow.
#
# These settings change FETCH RELIABILITY only. They do not change model logic.
# ==============================================================================
FPL_CONNECT_TIMEOUT = 10
FPL_READ_TIMEOUT = 30
FPL_MAX_RETRIES = 3
FPL_BACKOFF_SECONDS = 1.25
FPL_REQUEST_PAUSE_SECONDS = 0.04


def request_json(session, url, label="FPL API"):
    """
    GET JSON from the FPL API with retry + exponential backoff.

    Returns:
        dict/list JSON on success
        None on repeated failure

    We deliberately fail one request softly so one slow player endpoint does
    not destroy the entire refresh.
    """
    last_error = None

    for attempt in range(1, FPL_MAX_RETRIES + 1):
        try:
            response = session.get(
                url,
                timeout=(FPL_CONNECT_TIMEOUT, FPL_READ_TIMEOUT),
            )
            response.raise_for_status()
            return response.json()

        except (requests.RequestException, ValueError) as exc:
            last_error = exc

            if attempt < FPL_MAX_RETRIES:
                wait_seconds = FPL_BACKOFF_SECONDS * (2 ** (attempt - 1))
                print(
                    f"\n⚠️ {label} request failed "
                    f"(attempt {attempt}/{FPL_MAX_RETRIES}): {exc}"
                )
                print(f"   Retrying in {wait_seconds:.1f}s...")
                time.sleep(wait_seconds)

    print(
        f"\n⚠️ {label} request failed after "
        f"{FPL_MAX_RETRIES} attempts: {last_error}"
    )
    return None


def print_progress_bar(current, total, label="", start_time=None, width=32):
    """Terminal progress bar with percentage, player count and ETA."""
    total = max(int(total or 0), 1)
    current = min(max(int(current or 0), 0), total)
    ratio = current / total

    filled = int(round(width * ratio))
    bar = "█" * filled + "░" * (width - filled)

    timing = ""
    if start_time is not None and current > 0:
        elapsed = max(0.0, time.time() - start_time)
        rate = current / elapsed if elapsed > 0 else 0.0
        remaining = (total - current) / rate if rate > 0 else 0.0

        if remaining >= 60:
            eta_text = f"{int(remaining // 60)}m {int(remaining % 60):02d}s"
        else:
            eta_text = f"{int(remaining)}s"

        timing = f" | ETA {eta_text}"

    safe_label = str(label or "")[:26]
    line = f"\r[{bar}] {ratio * 100:6.2f}% ({current}/{total}){timing}"
    if safe_label:
        line += f" | {safe_label}"

    sys.stdout.write(line.ljust(105))
    sys.stdout.flush()

    if current >= total:
        sys.stdout.write("\n")
        sys.stdout.flush()


def fetch_fpl_data(output_file="fpl_features.json"):
    """
    Fetches live FPL player metrics.
    - Stores immediate upcoming fixture at top-level for single-GW views (predictions.py).
    - Stores 'upcoming_fixtures' dictionary mapping all future GWs for multi-week models (1_team.py).
    """
    print("--- Fetching Live Data from Official FPL API ---")

    # Reuse one HTTP connection pool for the whole run.
    session = requests.Session()
    session.headers.update({
        "User-Agent": "FPL-Predictor/1.0",
        "Accept": "application/json",
    })

    bootstrap_url = "https://fantasy.premierleague.com/api/bootstrap-static/"
    all_fixtures_url = "https://fantasy.premierleague.com/api/fixtures/"
    fixture_history_file = "fixture_prediction_history.json"
    
    # 1. Load existing local cache to preserve historical data if it exists
    existing_history_map = {}

    # Persistent current-season actual FPL scores used by pages/3_History.py.
    # element-summary/history contains one row per completed/started Gameweek.
    actual_history_file = "fpl_actual_history_26_27.json"
    actual_history = {}

    # Official /event/{GW}/live cache.  This preserves the FPL point-component
    # breakdown (``explain``) and the complete per-player live stats without
    # contaminating the completed-GW actual-history file while a Gameweek is
    # still in progress.  Completed Gameweeks are merged into actual_history
    # after the live payload is fetched.
    live_event_history_file = "fpl_live_event_history_26_27.json"
    live_event_history = {}
    if os.path.exists(live_event_history_file):
        try:
            with open(live_event_history_file, "r", encoding="utf-8") as f:
                loaded_live = json.load(f)
            if isinstance(loaded_live, dict):
                live_event_history = loaded_live
        except Exception as live_err:
            print(f"⚠️ Could not load {live_event_history_file}: {live_err}")

    if os.path.exists(actual_history_file):
        try:
            with open(actual_history_file, "r", encoding="utf-8") as f:
                loaded_actual = json.load(f)
            if isinstance(loaded_actual, dict):
                actual_history = loaded_actual
        except Exception as actual_err:
            print(f"⚠️ Could not load {actual_history_file}: {actual_err}")

    if os.path.exists(output_file):
        try:
            print(f"📂 Found existing {output_file}. Loading local historical cache...")
            with open(output_file, "r") as f:
                old_data = json.load(f)
                for item in old_data:
                    key = (item.get("web_name"), item.get("team_name"))
                    if "history_past" in item and item["history_past"]:
                        existing_history_map[key] = item["history_past"]
        except Exception as cache_err:
            print(f"⚠️ Could not load local history cache: {cache_err}. Will re-fetch if needed.")

    try:
        data = request_json(
            session,
            bootstrap_url,
            label="bootstrap-static",
        )
        if not isinstance(data, dict):
            raise requests.RequestException(
                "Could not load bootstrap-static after retries."
            )
        
        elements = data.get("elements", [])
        teams = {t["id"]: t["name"] for t in data.get("teams", [])}
        element_types = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
        elements_by_id = {
            int(p.get("id")): p
            for p in elements
            if p.get("id") is not None
        }

        # Fields from /event/{GW}/live that are directly useful for actual
        # performance history, component calibration, DefCon and xGC work.
        # The full ``stats`` payload is also preserved in the live cache so a
        # newly-added FPL field is not silently lost.
        live_stat_fields = (
            "minutes",
            "starts",
            "total_points",
            "goals_scored",
            "assists",
            "clean_sheets",
            "goals_conceded",
            "own_goals",
            "penalties_saved",
            "penalties_missed",
            "yellow_cards",
            "red_cards",
            "saves",
            "bonus",
            "bps",
            "clearances_blocks_interceptions",
            "tackles",
            "recoveries",
            "defensive_contribution",
            "expected_goals",
            "expected_assists",
            "expected_goal_involvements",
            "expected_goals_conceded",
            "influence",
            "creativity",
            "threat",
            "ict_index",
            "in_dreamteam",
        )

        def _json_number(value, default=0.0):
            try:
                if value is None or value == "":
                    return default
                return float(value)
            except (TypeError, ValueError):
                return default

        def _event_completion_map(fixtures):
            """Return {gw: bool} using the authoritative full fixture list."""
            grouped = {}
            for fixture in fixtures or []:
                if not isinstance(fixture, dict):
                    continue
                gw = fixture.get("event")
                if not gw:
                    continue
                grouped.setdefault(int(gw), []).append(fixture)

            completion = {}
            for gw, gw_fixtures in grouped.items():
                completion[gw] = bool(gw_fixtures) and all(
                    bool(f.get("finished", False))
                    or bool(f.get("finished_provisional", False))
                    for f in gw_fixtures
                )
            return completion

        def _fixture_context_by_team(fixtures):
            """Map (gw, team_id) to opponent/home-away context."""
            context = {}
            for fixture in fixtures or []:
                if not isinstance(fixture, dict):
                    continue
                gw = fixture.get("event")
                h_id = fixture.get("team_h")
                a_id = fixture.get("team_a")
                if not gw or h_id is None or a_id is None:
                    continue
                context[(int(gw), int(h_id))] = {
                    "fixture_id": fixture.get("id"),
                    "opponent_team": int(a_id),
                    "was_home": True,
                }
                context[(int(gw), int(a_id))] = {
                    "fixture_id": fixture.get("id"),
                    "opponent_team": int(h_id),
                    "was_home": False,
                }
            return context

        def fetch_live_event_actuals(all_fix):
            """
            Fetch official /event/{GW}/live payloads with a cache-aware policy.

            - Backfill each completed GW once.
            - Refresh the current GW every run so live points stay current.
            - Refresh the latest completed GW every run because bonus/data checks
              can settle shortly after the final whistle.
            - Preserve ``explain`` exactly as returned by FPL.
            - Merge only COMPLETED GWs into fpl_actual_history_26_27.json.
              In-progress stats remain in the live cache and therefore cannot
              leak partial-match data into the prediction/calibration history.
            """
            completion = _event_completion_map(all_fix)
            fixture_context = _fixture_context_by_team(all_fix)

            event_rows = [
                e for e in data.get("events", [])
                if isinstance(e, dict) and e.get("id") is not None
            ]
            current_ids = {
                int(e["id"]) for e in event_rows if e.get("is_current")
            }
            completed_ids = {
                int(e["id"])
                for e in event_rows
                if bool(e.get("finished", False))
                or completion.get(int(e["id"]), False)
            }
            latest_completed = max(completed_ids) if completed_ids else None

            target_ids = sorted(completed_ids | current_ids)
            fetched = 0
            reused = 0
            merged_completed_rows = 0

            for gw in target_ids:
                gw_key = str(int(gw))
                cached = live_event_history.get(gw_key)
                force_refresh = gw in current_ids or gw == latest_completed

                if isinstance(cached, dict) and cached and not force_refresh:
                    reused += 1
                    gw_payload = cached
                else:
                    live_url = (
                        "https://fantasy.premierleague.com/api/"
                        f"event/{int(gw)}/live/"
                    )
                    raw = request_json(
                        session,
                        live_url,
                        label=f"event {int(gw)} live",
                    )
                    if not isinstance(raw, dict):
                        continue

                    gw_payload = {}
                    for live_player in raw.get("elements", []) or []:
                        if not isinstance(live_player, dict):
                            continue
                        player_id = live_player.get("id")
                        if player_id is None:
                            continue
                        try:
                            player_id = int(player_id)
                        except (TypeError, ValueError):
                            continue

                        p = elements_by_id.get(player_id, {})
                        stats = live_player.get("stats") or {}
                        if not isinstance(stats, dict):
                            stats = {}
                        explain = live_player.get("explain") or []
                        if not isinstance(explain, list):
                            explain = []

                        team_id = p.get("team")
                        team_context = fixture_context.get(
                            (int(gw), int(team_id))
                        ) if team_id is not None else None

                        gw_payload[str(player_id)] = {
                            "id": player_id,
                            "web_name": p.get("web_name", "Unknown"),
                            "team_id": team_id,
                            "team_name": teams.get(team_id, "UNKNOWN"),
                            "element_type": p.get("element_type"),
                            "position": element_types.get(
                                p.get("element_type"), "UNK"
                            ),
                            "gw": int(gw),
                            "event_complete": bool(
                                completion.get(int(gw), False)
                            ),
                            "fixture_id": (team_context or {}).get(
                                "fixture_id"
                            ),
                            "opponent_team": (team_context or {}).get(
                                "opponent_team"
                            ),
                            "was_home": (team_context or {}).get("was_home"),
                            # Preserve every official live stat, not only the
                            # subset currently consumed by our model.
                            "stats": stats,
                            # Official FPL point-component breakdown.
                            "explain": explain,
                        }

                    live_event_history[gw_key] = gw_payload
                    fetched += 1

                # Completed live data is safe to merge into the persistent
                # actual-history layer used by diagnostics/model learning.
                if not completion.get(int(gw), False):
                    continue

                actual_bucket = actual_history.setdefault(gw_key, {})
                for pid_key, live_row in (gw_payload or {}).items():
                    if not isinstance(live_row, dict):
                        continue
                    stats = live_row.get("stats") or {}
                    if not isinstance(stats, dict):
                        stats = {}

                    existing = actual_bucket.get(pid_key)
                    if not isinstance(existing, dict):
                        existing = {
                            "id": live_row.get("id"),
                            "web_name": live_row.get("web_name", "Unknown"),
                            "team_id": live_row.get("team_id"),
                            "team_name": live_row.get("team_name", "UNKNOWN"),
                            "element_type": live_row.get("element_type"),
                            "position": live_row.get("position", "UNK"),
                            "gw": int(gw),
                        }

                    # Keep historical identity/context already supplied by
                    # element-summary where available, while replacing the
                    # performance fields with official event-live actuals.
                    for field in live_stat_fields:
                        if field not in stats:
                            continue
                        value = stats.get(field)
                        if field.startswith("expected_") or field in {
                            "influence", "creativity", "threat", "ict_index"
                        }:
                            value = _json_number(value, 0.0)
                        existing[field] = value

                    if existing.get("opponent_team") is None:
                        existing["opponent_team"] = live_row.get(
                            "opponent_team"
                        )
                    if existing.get("was_home") is None:
                        existing["was_home"] = live_row.get("was_home")

                    existing["explain"] = live_row.get("explain", [])
                    existing["live_fixture_id"] = live_row.get("fixture_id")
                    existing["live_actual_source"] = "event_live"
                    actual_bucket[pid_key] = existing
                    merged_completed_rows += 1

            try:
                _atomic_write_json(live_event_history_file, live_event_history, indent=2, ensure_ascii=False)
            except Exception as live_write_err:
                print(
                    f"⚠️ Could not save {live_event_history_file}: "
                    f"{live_write_err}"
                )

            return fetched, reused, merged_completed_rows

        def reapply_completed_live_actuals(all_fix):
            """Re-merge cached completed event-live rows after element-summary work.

            The player loop rebuilds per-GW rows from element-summary.  Reapplying
            completed event-live data here guarantees that the official stats and
            ``explain`` point-component breakdown remain authoritative in
            fpl_actual_history_26_27.json instead of being overwritten later in
            the same fetch run.
            """
            completion = _event_completion_map(all_fix)
            merged = 0

            for gw_key, gw_payload in (
                live_event_history.items()
                if isinstance(live_event_history, dict)
                else []
            ):
                try:
                    gw = int(gw_key)
                except (TypeError, ValueError):
                    continue

                if not completion.get(gw, False) or not isinstance(gw_payload, dict):
                    continue

                actual_bucket = actual_history.setdefault(str(gw), {})
                for pid_key, live_row in gw_payload.items():
                    if not isinstance(live_row, dict):
                        continue

                    stats = live_row.get("stats") or {}
                    if not isinstance(stats, dict):
                        stats = {}

                    existing = actual_bucket.get(str(pid_key))
                    if not isinstance(existing, dict):
                        existing = {
                            "id": live_row.get("id"),
                            "web_name": live_row.get("web_name", "Unknown"),
                            "team_id": live_row.get("team_id"),
                            "team_name": live_row.get("team_name", "UNKNOWN"),
                            "element_type": live_row.get("element_type"),
                            "position": live_row.get("position", "UNK"),
                            "gw": gw,
                        }

                    for field in live_stat_fields:
                        if field not in stats:
                            continue
                        value = stats.get(field)
                        if field.startswith("expected_") or field in {
                            "influence", "creativity", "threat", "ict_index"
                        }:
                            value = _json_number(value, 0.0)
                        existing[field] = value

                    if existing.get("opponent_team") is None:
                        existing["opponent_team"] = live_row.get("opponent_team")
                    if existing.get("was_home") is None:
                        existing["was_home"] = live_row.get("was_home")

                    existing["explain"] = live_row.get("explain", [])
                    existing["live_fixture_id"] = live_row.get("fixture_id")
                    existing["live_actual_source"] = "event_live"
                    actual_bucket[str(pid_key)] = existing
                    merged += 1

            return merged

        def history_team_key(name):
            return " ".join(
                str(name or "")
                .lower()
                .replace("&", "and")
                .replace(".", "")
                .replace("'", "")
                .replace("’", "")
                .replace("-", " ")
                .replace(" fc", "")
                .split()
            )

        def team_name_similarity(a, b):
            """
            Generic name matcher for history joins.

            Handles harmless naming differences such as:
              Coventry vs Coventry City
              Nott'm Forest vs Nottingham Forest
              Manchester United vs Man Utd

            No fixture-specific override is used.
            """
            a_norm = history_team_key(a)
            b_norm = history_team_key(b)

            if not a_norm or not b_norm:
                return 0.0
            if a_norm == b_norm:
                return 1.0
            if a_norm in b_norm or b_norm in a_norm:
                return 0.92

            return SequenceMatcher(None, a_norm, b_norm).ratio()

        def find_existing_fixture_record(gw_store, home_name, away_name):
            """
            Match an official FPL result to an already archived prediction even
            when the API/team display names differ slightly.
            """
            direct_key = (
                f"{history_team_key(home_name)}__"
                f"{history_team_key(away_name)}"
            )
            if direct_key in gw_store:
                return direct_key, gw_store[direct_key]

            best_key = None
            best_record = None
            best_score = 0.0

            for candidate_key, candidate in gw_store.items():
                if not isinstance(candidate, dict):
                    continue

                cand_home = candidate.get("home_team")
                cand_away = candidate.get("away_team")

                home_score = team_name_similarity(home_name, cand_home)
                away_score = team_name_similarity(away_name, cand_away)
                pair_score = (home_score + away_score) / 2.0

                # Require both sides to be reasonably similar so unrelated
                # fixtures in the same GW cannot be paired accidentally.
                if (
                    home_score >= 0.72
                    and away_score >= 0.72
                    and pair_score > best_score
                ):
                    best_key = candidate_key
                    best_record = candidate
                    best_score = pair_score

            if best_record is not None:
                return best_key, best_record

            return direct_key, None

        def archive_actual_fixture_results(all_fix=None):
            """
            Read official FPL fixture results and attach them to the same
            fixture_prediction_history.json entries used by predict_fixtures.py.

            ``all_fix`` may be supplied by the main fixture fetch so the full
            /fixtures/ payload is requested only once per pipeline run.
            """
            history = {}
            if os.path.exists(fixture_history_file):
                try:
                    with open(fixture_history_file, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                    if isinstance(loaded, dict):
                        history = loaded
                except Exception as hist_err:
                    print(
                        f"⚠️ Could not load {fixture_history_file}: {hist_err}"
                    )

            if all_fix is None:
                try:
                    all_fix = request_json(
                        session,
                        all_fixtures_url,
                        label="all fixtures",
                    )
                    if not isinstance(all_fix, list):
                        raise requests.RequestException(
                            "Could not load completed fixtures after retries."
                        )
                except Exception as result_err:
                    print(f"⚠️ Could not fetch completed fixture results: {result_err}")
                    return 0

            updated = 0

            for fixture in all_fix:
                gw_id = fixture.get("event")
                h_score = fixture.get("team_h_score")
                a_score = fixture.get("team_a_score")
                finished = bool(fixture.get("finished"))

                if (
                    not gw_id
                    or not finished
                    or h_score is None
                    or a_score is None
                ):
                    continue

                home_name = teams.get(fixture.get("team_h"), "UNKNOWN")
                away_name = teams.get(fixture.get("team_a"), "UNKNOWN")
                gw_store = history.setdefault(str(int(gw_id)), {})

                fixture_key, record = find_existing_fixture_record(
                    gw_store,
                    home_name,
                    away_name,
                )

                if record is None:
                    record = {
                        "home_team": home_name,
                        "away_team": away_name,
                    }
                    gw_store[fixture_key] = record
                else:
                    # Preserve the prediction's original display names, but
                    # record the official API names alongside them when they differ.
                    if history_team_key(record.get("home_team")) != history_team_key(home_name):
                        record["official_home_team"] = home_name
                    if history_team_key(record.get("away_team")) != history_team_key(away_name):
                        record["official_away_team"] = away_name

                actual = {
                    "fixture_id": fixture.get("id"),
                    "event": int(gw_id),
                    "home_team": home_name,
                    "away_team": away_name,
                    "home_goals": int(h_score),
                    "away_goals": int(a_score),
                    "score": f"{int(h_score)}-{int(a_score)}",
                    "finished": finished,
                    "finished_provisional": bool(
                        fixture.get("finished_provisional", False)
                    ),
                    "kickoff_time": fixture.get("kickoff_time"),
                    "minutes": fixture.get("minutes"),
                    "started": bool(fixture.get("started", False)),
                }

                if record.get("actual") != actual:
                    record["actual"] = actual
                    updated += 1

            try:
                _atomic_write_json(fixture_history_file, history, indent=2, ensure_ascii=False)
            except Exception as write_err:
                print(
                    f"⚠️ Could not save fixture result history: {write_err}"
                )
                return 0

            return updated

        # Identify next immediate Gameweek ID
        next_gw = next((event["id"] for event in data.get("events", []) if event.get("is_next")), 1)

        # 2. Fetch the authoritative full fixture list once, then split it
        # locally into completed/current and future fixtures.  The old code
        # tried to count completed team games from /fixtures/?future=1, which
        # contains the remaining schedule rather than completed opportunities.
        all_fixtures_by_gw = {}
        all_fixtures_data = []
        try:
            all_fixtures_data = request_json(
                session,
                all_fixtures_url,
                label="all fixtures",
            )
            if not isinstance(all_fixtures_data, list):
                raise requests.RequestException(
                    "Could not load fixture list after retries."
                )

            completed_games_by_team_id = {}
            for fixture in all_fixtures_data:
                if not isinstance(fixture, dict):
                    continue

                completed = (
                    bool(fixture.get("finished", False))
                    or bool(fixture.get("finished_provisional", False))
                )
                if completed:
                    h_id = fixture.get("team_h")
                    a_id = fixture.get("team_a")
                    if h_id is not None:
                        completed_games_by_team_id[h_id] = (
                            completed_games_by_team_id.get(h_id, 0) + 1
                        )
                    if a_id is not None:
                        completed_games_by_team_id[a_id] = (
                            completed_games_by_team_id.get(a_id, 0) + 1
                        )

            # Future fixture map: ignore completed fixtures but retain any
            # scheduled/current future Gameweek rows from the same payload.
            fixtures_data = [
                f for f in all_fixtures_data
                if isinstance(f, dict)
                and not bool(f.get("finished", False))
                and not bool(f.get("finished_provisional", False))
            ]

            for f in fixtures_data:
                gw_id = f.get("event")
                if not gw_id:
                    continue

                if gw_id not in all_fixtures_by_gw:
                    all_fixtures_by_gw[gw_id] = {}

                h_team_id = f.get("team_h")
                a_team_id = f.get("team_a")

                h_team_name = f"{teams.get(h_team_id, 'UNKNOWN')} (H)"
                a_team_name = f"{teams.get(a_team_id, 'UNKNOWN')} (A)"

                all_fixtures_by_gw[gw_id][h_team_id] = {
                    "team_display": h_team_name,
                    "opponent_display": a_team_name,
                    "team_fdr": f.get("team_h_difficulty", 3),
                    "opponent_fdr": f.get("team_a_difficulty", 3)
                }

                all_fixtures_by_gw[gw_id][a_team_id] = {
                    "team_display": a_team_name,
                    "opponent_display": h_team_name,
                    "team_fdr": f.get("team_a_difficulty", 3),
                    "opponent_fdr": f.get("team_h_difficulty", 3)
                }
        except Exception as fix_err:
            all_fixtures_data = []
            completed_games_by_team_id = {}
            print(f"⚠️ Could not fetch fixtures: {fix_err}. Defaulting FDR values.")

        finished_ids = completed_fixture_ids(all_fixtures_data)
        if not finished_ids and next_gw > 1:
            raise RuntimeError("No completed fixture IDs available. Keeping previous player data.")

        updated_fixture_results = archive_actual_fixture_results(
            all_fixtures_data if all_fixtures_data else None
        )

        live_gws_fetched = 0
        live_gws_reused = 0
        live_rows_merged = 0
        if all_fixtures_data:
            (
                live_gws_fetched,
                live_gws_reused,
                live_rows_merged,
            ) = fetch_live_event_actuals(all_fixtures_data)
            print(
                "✅ Event-live actuals: "
                f"fetched {live_gws_fetched} GW(s) | "
                f"reused {live_gws_reused} cached GW(s) | "
                f"merged {live_rows_merged} completed player rows"
            )


        def fill_zero_minute_actual_rows_for_completed_teams():
            """
            element-summary/history may omit players who got 0 minutes.

            History/calibration still need those players as genuine zero-point
            outcomes once their club's fixture is complete. Fill only missing
            player/GW rows for teams with an official completed result; never
            overwrite a real element-summary row.
            """
            try:
                with open(fixture_history_file, "r", encoding="utf-8") as f:
                    fixture_hist = json.load(f)
            except Exception:
                return 0

            completed_team_gws = set()
            for gw_key, records in (fixture_hist or {}).items():
                if not str(gw_key).isdigit() or not isinstance(records, dict):
                    continue
                for record in records.values():
                    if not isinstance(record, dict):
                        continue
                    actual = record.get("actual") or {}
                    if not isinstance(actual, dict):
                        continue
                    if actual.get("home_goals") is None or actual.get("away_goals") is None:
                        continue
                    completed = (
                        bool(actual.get("finished", False))
                        or bool(actual.get("finished_provisional", False))
                        or (
                            bool(actual.get("started", False))
                            and safe_float(actual.get("minutes"), 0.0) >= 90.0
                        )
                    )
                    if not completed:
                        continue
                    gw = int(gw_key)
                    completed_team_gws.add((gw, str(actual.get("home_team", ""))))
                    completed_team_gws.add((gw, str(actual.get("away_team", ""))))

            # Pre-deadline player snapshots preserve the GW price and are a
            # better source for zero-minute players than today's bootstrap price.
            prediction_prices = {}
            try:
                with open("player_prediction_history.json", "r", encoding="utf-8") as f:
                    pp_history = json.load(f)
                for gw_key, container in (pp_history or {}).items():
                    if not str(gw_key).isdigit() or not isinstance(container, dict):
                        continue
                    snap = container.get("canonical") or container.get("latest") or {}
                    players_block = snap.get("players", {}) or {}
                    iterable = (
                        players_block.values()
                        if isinstance(players_block, dict)
                        else players_block
                    )
                    for item in iterable:
                        if not isinstance(item, dict) or item.get("id") is None:
                            continue
                        price = item.get("now_cost")
                        if price is not None:
                            prediction_prices[(int(gw_key), str(item.get("id")))] = int(price)
            except Exception:
                prediction_prices = {}

            added = 0
            for p in elements:
                player_id = p.get("id")
                team_id = p.get("team")
                team_name = teams.get(team_id, "UNKNOWN")
                position_id = p.get("element_type")

                for gw, completed_team in completed_team_gws:
                    if team_name != completed_team:
                        continue

                    gw_bucket = actual_history.setdefault(str(gw), {})
                    pid_key = str(player_id)
                    if pid_key in gw_bucket:
                        continue

                    gw_bucket[pid_key] = {
                        "id": player_id,
                        "web_name": p.get("web_name", "Unknown"),
                        "team_id": team_id,
                        "team_name": team_name,
                        "element_type": position_id,
                        "position": element_types.get(position_id, "UNK"),
                        "gw": gw,
                        "total_points": 0,
                        "minutes": 0,
                        "starts": 0,
                        "value": int(
                            prediction_prices.get(
                                (gw, pid_key),
                                p.get("now_cost", 50),
                            )
                            or 50
                        ),
                        "goals_scored": 0,
                        "assists": 0,
                        "expected_goals": 0.0,
                        "expected_assists": 0.0,
                        "expected_goal_involvements": 0.0,
                        "clean_sheets": 0,
                        "goals_conceded": 0,
                        "bonus": 0,
                        "bps": 0,
                        "yellow_cards": 0,
                        "red_cards": 0,
                        "saves": 0,
                        "source": "completed_fixture_zero_minute_fill",
                    }
                    added += 1

            return added
        if updated_fixture_results:
            print(
                f"✅ Archived/updated {updated_fixture_results} completed "
                f"fixture results in {fixture_history_file}"
            )

        def safe_float(val, default=0.0):
            try:
                return float(val) if val is not None else default
            except (ValueError, TypeError):
                return default

        parsed_players = []
        fetched_history_count = 0
        reused_history_count = 0
        summary_requested_count = 0
        summary_skipped_count = 0

        total_players = len(elements)
        progress_start = time.time()

        print(
            f"Processing {total_players} player records, match logs, "
            "and defensive contributions..."
        )
        print_progress_bar(
            0,
            total_players,
            label="Starting",
            start_time=progress_start,
        )

        for player_index, p in enumerate(elements, start=1):
            player_id = p.get("id")
            team_id = p.get("team")
            position_id = p.get("element_type")
            web_name = p.get("web_name", "Unknown")
            team_name = teams.get(team_id, "UNKNOWN")

            # A. Extract Next Immediate Fixture (for predictions.py)
            next_fix_info = all_fixtures_by_gw.get(next_gw, {}).get(team_id, {
                "team_display": team_name,
                "opponent_display": "TBD",
                "team_fdr": 3,
                "opponent_fdr": 3
            })

            # B. Extract Multi-Gameweek Schedule (for Team/Transfers/player model).
            #
            # `next_gw` comes from the official FPL bootstrap `is_next` flag. Once
            # a Gameweek deadline has passed, FPL advances `is_next` even though
            # that Gameweek's fixtures may still be unfinished. Do NOT keep the
            # deadline-passed GW in the future planning map; otherwise the player
            # model, Team and Transfers can remain stuck on the closed GW until
            # every match is finished.
            player_upcoming_fixtures = {}
            for gw_id, team_map in all_fixtures_by_gw.items():
                try:
                    gw_num = int(gw_id)
                except (TypeError, ValueError):
                    continue
                if gw_num < int(next_gw):
                    continue
                if team_id in team_map:
                    player_upcoming_fixtures[f"GW{gw_num}"] = team_map[team_id]

            # C. Past History Cache logic
            cache_key = (web_name, team_name)
            if cache_key in existing_history_map:
                history_past = existing_history_map[cache_key]
                reused_history_count += 1
            else:
                history_past = []

            summary_url = f"https://fantasy.premierleague.com/api/element-summary/{player_id}/"
            match_tackles = 0
            match_cbi = 0
            match_recoveries = 0
            match_saves = 0
            match_official_defcon = 0.0
            match_official_defcon_seen = False

            # [KEYWORD: CURRENT_SEASON_HISTORY]
            # Full current-season per-GW history consumed by generate_predictions.py.
            # Keep zero-minute rows too: a completed fixture in which a player did
            # not appear is valuable role/selection evidence.
            current_season_history = []

            # ------------------------------------------------------------------
            # [KEYWORD: CONDITIONAL_ELEMENT_SUMMARY_FETCH]
            #
            # Do NOT request element-summary for all 600+ players every run.
            #
            # We need it when:
            #   1. the player's frozen historical archive is not cached yet; OR
            #   2. the player has current-season minutes, because current match
            #      history/DefCon/xG/xA must be refreshed.
            #
            # Players with 0 current-season minutes AND cached past history do
            # not need a network request. Their bootstrap data is still refreshed.
            # ------------------------------------------------------------------
            minutes_played = p.get("minutes", 0)
            starts_count = p.get("starts", 0)

            need_history_fetch = cache_key not in existing_history_map
            need_current_match_history = safe_float(minutes_played, 0.0) > 0.0
            need_summary_fetch = need_history_fetch or need_current_match_history

            if need_summary_fetch:
                summary_requested_count += 1
            else:
                summary_skipped_count += 1

            summary_data = None

            if need_summary_fetch:
                summary_data = request_json(
                    session,
                    summary_url,
                    label=f"element-summary {web_name}",
                )

                # Small pacing delay keeps the endpoint happier without making
                # the weekly refresh unnecessarily slow.
                time.sleep(FPL_REQUEST_PAUSE_SECONDS)

            if isinstance(summary_data, dict):
                if cache_key not in existing_history_map:
                    raw_history = summary_data.get("history_past", [])
                    for season in raw_history:
                        history_past.append({
                            "season_name": season.get("season_name"),
                            "total_points": season.get("total_points"),
                            "starts": season.get("starts"),
                            "minutes": season.get("minutes"),
                            "goals_scored": season.get("goals_scored"),
                            "assists": season.get("assists"),
                            "expected_goals": safe_float(season.get("expected_goals")),
                            "expected_assists": safe_float(season.get("expected_assists")),
                            "clean_sheets": season.get("clean_sheets")
                        })
                    fetched_history_count += 1

                fixture_history = summary_data.get("history", [])

                for match in completed_player_matches(fixture_history, finished_ids):
                    # Store the fields used by the live role/rate engine.
                    current_season_history.append({
                        "round": match.get("round"),
                        "minutes": int(match.get("minutes", 0) or 0),
                        "starts": int(match.get("starts", 0) or 0),
                        "total_points": int(match.get("total_points", 0) or 0),

                        # Actual attacking returns matter because they explain
                        # HOW the FPL points were earned. Keep them separate
                        # from xG/xA so the prediction model can use both:
                        #   process  -> expected_goals / expected_assists
                        #   outcome  -> goals_scored / assists
                        "goals_scored": int(match.get("goals_scored", 0) or 0),
                        "assists": int(match.get("assists", 0) or 0),

                        "expected_goals": safe_float(match.get("expected_goals", 0.0)),
                        "expected_assists": safe_float(match.get("expected_assists", 0.0)),
                        "expected_goals_conceded": safe_float(
                            match.get("expected_goals_conceded", 0.0)
                        ),
                        "bps": int(match.get("bps", 0) or 0),
                        "bonus": int(match.get("bonus", 0) or 0),
                        "yellow_cards": int(match.get("yellow_cards", 0) or 0),
                        "red_cards": int(match.get("red_cards", 0) or 0),
                        "saves": int(match.get("saves", 0) or 0),

                        # Step 8: preserve official per-match defensive
                        # contribution components for recent xDC learning.
                        "tackles": int(match.get("tackles", 0) or 0),
                        "clearances_blocks_interceptions": int(
                            match.get("clearances_blocks_interceptions", 0) or 0
                        ),
                        "recoveries": int(match.get("recoveries", 0) or 0),
                        "defensive_contribution": (
                            safe_float(match.get("defensive_contribution"))
                            if match.get("defensive_contribution") is not None
                            else None
                        ),

                        "opponent_team": match.get("opponent_team"),
                        "was_home": bool(match.get("was_home", False)),
                    })

                    match_tackles += safe_float(match.get("tackles", 0))
                    match_cbi += safe_float(match.get("clearances_blocks_interceptions", 0))
                    match_recoveries += safe_float(match.get("recoveries", 0))
                    match_saves += safe_float(match.get("saves", 0))
                    if match.get("defensive_contribution") is not None:
                        match_official_defcon += safe_float(
                            match.get("defensive_contribution", 0)
                        )
                        match_official_defcon_seen = True

                    gw_round = match.get("round")
                    if gw_round:
                        gw_bucket = actual_history.setdefault(str(int(gw_round)), {})
                        gw_bucket[str(player_id)] = {
                            "id": player_id,
                            "web_name": web_name,
                            "team_id": team_id,
                            "team_name": team_name,
                            "element_type": position_id,
                            "position": element_types.get(position_id, "UNK"),
                            "gw": int(gw_round),
                            "total_points": int(match.get("total_points", 0) or 0),
                            "minutes": int(match.get("minutes", 0) or 0),
                            "starts": int(match.get("starts", 0) or 0),
                            "value": int(match.get("value", p.get("now_cost", 50)) or 50),
                            "goals_scored": int(match.get("goals_scored", 0) or 0),
                            "assists": int(match.get("assists", 0) or 0),
                            "clean_sheets": int(match.get("clean_sheets", 0) or 0),
                            "goals_conceded": int(match.get("goals_conceded", 0) or 0),
                            "bonus": int(match.get("bonus", 0) or 0),
                            "bps": int(match.get("bps", 0) or 0),
                            "defensive_contribution": (
                                safe_float(match.get("defensive_contribution"))
                                if match.get("defensive_contribution") is not None
                                else None
                            ),
                            "expected_goals": safe_float(match.get("expected_goals", 0.0)),
                            "expected_assists": safe_float(match.get("expected_assists", 0.0)),
                            "expected_goals_conceded": safe_float(
                                match.get("expected_goals_conceded", 0.0)
                            ),
                            "opponent_team": match.get("opponent_team"),
                            "was_home": bool(match.get("was_home", False)),
                        }

            elif need_summary_fetch:
                # Preserve the player's existing cached information and continue.
                # A failed endpoint must never wipe the whole refresh.
                print(
                    f"\n⚠️ Continuing without refreshed element-summary for {web_name}."
                )

            minutes_played = p.get("minutes", 0)
            starts_count = p.get("starts", 0)
            
            tackles = match_tackles if match_tackles > 0 else safe_float(p.get("tackles", 0))
            cbi = match_cbi if match_cbi > 0 else safe_float(p.get("clearances_blocks_interceptions", 0))
            recoveries = match_recoveries if match_recoveries > 0 else safe_float(p.get("recoveries", 0))
            saves = match_saves if match_saves > 0 else safe_float(p.get("saves", 0))

            points_per_match = safe_float(p.get("points_per_game", 0.0))

            # Official FPL defensive_contribution is the primary source.
            bootstrap_official_dc = p.get("defensive_contribution")
            if bootstrap_official_dc is not None:
                defcon = safe_float(bootstrap_official_dc)
                defcon_source = "official_bootstrap"
            elif match_official_defcon_seen:
                defcon = match_official_defcon
                defcon_source = "official_element_summary"
            else:
                if position_id == 1:
                    defcon = 0.0
                elif position_id in [3, 4]:
                    defcon = cbi + tackles + recoveries
                else:
                    defcon = cbi + tackles
                defcon_source = "component_fallback"

                if defcon == 0 and position_id != 1:
                    influence = safe_float(p.get("influence", 0.0))
                    defcon = influence * 0.15
                    defcon_source = "influence_fallback"

            official_dc_per_90 = p.get("defensive_contribution_per_90")
            if official_dc_per_90 is not None:
                official_dc_per_90 = safe_float(official_dc_per_90)

            parsed_players.append({
                # [KEYWORD: STABLE_FPL_PLAYER_ID]
                # Official bootstrap identity. Keep this all the way through
                # feature engineering -> predictions -> history/calibration.
                "id": player_id,
                "element": player_id,  # compatibility alias used by some FPL code
                "element_type": position_id,

                "web_name": web_name,
                "team_name": team_name,
                # Direct immediate fields for predictions.py
                "team_display": next_fix_info["team_display"],
                "opponent_team": next_fix_info["opponent_display"],
                "fdr": next_fix_info["opponent_fdr"],
                "team_fdr": next_fix_info["team_fdr"],
                # Official actionable Gameweek. This advances at the deadline,
                # not only after all matches in the previous GW have finished.
                "next_gameweek": int(next_gw),
                # Multi-Gameweek fixture map for 1_team.py predictions engine
                "upcoming_fixtures": player_upcoming_fixtures,
                
                "position": element_types.get(position_id, "UNK"),
                "now_cost": p.get("now_cost", 50),
                "now_cost_m": round(p.get("now_cost", 50) / 10.0, 1),
                "total_points": p.get("total_points", 0),
                "event_points": p.get("event_points", 0),
                "points_per_match": points_per_match,

                # Current-season actual attacking returns.
                "goals_scored": int(p.get("goals_scored", 0) or 0),
                "assists": int(p.get("assists", 0) or 0),

                # Current-season expected attacking totals as well as the
                # existing per-90 versions. Keeping both makes downstream
                # auditing/calibration much easier.
                "expected_goals": safe_float(p.get("expected_goals", 0.0)),
                "expected_assists": safe_float(p.get("expected_assists", 0.0)),

                "clean_sheets": p.get("clean_sheets", 0),
                "saves": int(saves),
                "form": safe_float(p.get("form")),
                "ict_index": safe_float(p.get("ict_index")),
                "selected_by_percent": safe_float(p.get("selected_by_percent")),

                # Official FPL transfer-market activity. These are used by the
                # Transfers market board as manager-behaviour signals only;
                # they do not alter the football prediction model.
                "transfers_in_event": int(p.get("transfers_in_event", 0) or 0),
                "transfers_out_event": int(p.get("transfers_out_event", 0) or 0),
                "transfers_in": int(p.get("transfers_in", 0) or 0),
                "transfers_out": int(p.get("transfers_out", 0) or 0),

                # ----------------------------------------------------------
                # OFFICIAL FPL AVAILABILITY / INJURY FLAGS
                # ----------------------------------------------------------
                # These fields come directly from bootstrap-static and must
                # survive fetch -> features -> predictions -> app.
                #
                # Common status values:
                #   a = available
                #   d = doubtful
                #   i = injured
                #   s = suspended
                #   u = unavailable / left league
                #   n = not available
                "status": p.get("status", "a"),
                "chance_of_playing_this_round": p.get(
                    "chance_of_playing_this_round"
                ),
                "chance_of_playing_next_round": p.get(
                    "chance_of_playing_next_round"
                ),
                "news": p.get("news", "") or "",
                "news_added": p.get("news_added"),

                "expected_goal_involvements": safe_float(p.get("expected_goal_involvements")),
                "xGI_per_90": safe_float(p.get("expected_goal_involvements_per_90")),
                "expected_goals_per_90": safe_float(p.get("expected_goals_per_90", 0.15)),
                "expected_assists_per_90": safe_float(p.get("expected_assists_per_90", 0.10)),
                "tackles": int(tackles),
                "clearances_blocks_interceptions": int(cbi),
                "total_cbi": int(cbi),
                "recoveries": int(recoveries),
                "defcon": int(round(defcon)),
                "defensive_contribution": int(round(defcon)),
                "defensive_contribution_per_90": official_dc_per_90,
                "defcon_source": defcon_source,
                "minutes": minutes_played,
                "starts": starts_count,

                # Current-season per-GW evidence used by live role/minute learning.
                "current_season_history": current_season_history,

                # Number of official completed league fixtures for this team.
                # Critical for players with zero minutes, whose element-summary
                # history can otherwise be completely empty.
                "current_season_team_games": int(
                    completed_games_by_team_id.get(team_id, 0)
                ),

                "history_past": history_past
            })

            print_progress_bar(
                player_index,
                total_players,
                label=web_name,
                start_time=progress_start,
            )

        # element-summary writes happen after the first event-live merge.
        # Reapply completed live rows now so official stats + explain survive.
        live_rows_reapplied = (
            reapply_completed_live_actuals(all_fixtures_data)
            if all_fixtures_data
            else 0
        )
        if live_rows_reapplied:
            print(
                "✅ Reapplied official event-live actuals after player processing: "
                f"{live_rows_reapplied} rows"
            )

        zero_actual_rows_added = fill_zero_minute_actual_rows_for_completed_teams()
        if zero_actual_rows_added:
            print(
                f"✅ Added {zero_actual_rows_added} zero-minute completed-GW rows "
                "to actual history."
            )

        df = pd.DataFrame(parsed_players)
        df['value_xGI'] = (df['xGI_per_90'] / df['now_cost_m']).round(4)
        
        if output_file:
            _atomic_write_text(output_file, df.to_json(orient="records", indent=4))

            _atomic_write_json(actual_history_file, actual_history, indent=2, ensure_ascii=False)

            # fetch_live_event_actuals normally writes this immediately after
            # retrieval.  Write once more at the end so any future in-process
            # enrichment remains durable even if no live request was required.
            _atomic_write_json(live_event_history_file, live_event_history, indent=2, ensure_ascii=False)

            total_elapsed = time.time() - progress_start
            if total_elapsed >= 60:
                elapsed_text = (
                    f"{int(total_elapsed // 60)}m "
                    f"{int(total_elapsed % 60):02d}s"
                )
            else:
                elapsed_text = f"{total_elapsed:.1f}s"

            print(f"✅ Player processing complete in {elapsed_text}")
            print(f"✅ Reused history for {reused_history_count} players | Fetched new history for {fetched_history_count} players.")
            print(
                f"✅ element-summary requests: {summary_requested_count} | "
                f"Skipped unnecessary requests: {summary_skipped_count}"
            )
            print(f"✅ Saved live features to {output_file}")
            print(f"✅ Saved current-season actual GW history to {actual_history_file}")
            print(
                "✅ Saved official event-live stats + points breakdown to "
                f"{live_event_history_file}"
            )
            
        return df

    except requests.RequestException as e:
        print(f"❌ Error fetching from FPL API: {e}")
        return pd.DataFrame()

if __name__ == "__main__":
    fetch_fpl_data()
