"""One-command weekly runner for the FPL predictor.

Default order:
1. fetch_fpl_data.py
2. update_model_calibration.py
3. generate_features.py
4. odds_calibration.py
5. dynamic_fdr.py
6. update_fixture_calibration.py
7. predict_fixtures.py
8. audit_fixture_model.py
9. archive_fixture_snapshots.py
10. generate_predictions.py
11. gen_team.py
12. archive current Team-model snapshot
13. Streamlit app

Run with no command-line flags to open an interactive menu.

Available command-line flags:
- --skip-odds       Reuse existing market_odds.json instead of refreshing live odds.
- --skip-fpl        Reuse cached FPL inputs/results throughout the pipeline.
- --no-app          Run the model pipeline without launching Streamlit.

Flags can still be combined directly from PowerShell, for example:
    python run_pipeline.py --skip-odds --no-app

Required model/data failures stop the pipeline. Optional odds refresh failures may
reuse an existing valid cache."""


from __future__ import annotations

from utils.common import atomic_write_json as _atomic_write_json, atomic_write_text as _atomic_write_text

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
import sys
import time
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parent


# =============================================================================
# PIPELINE CONFIGURATION
# =============================================================================

REQUIRED_FILES = [
    "fetch_fpl_data.py",
    "update_model_calibration.py",
    "generate_features.py",
    "dynamic_fdr.py",
    "validate_recent_form.py",
    "predict_fixtures.py",
    "update_fixture_calibration.py",
    "audit_fixture_model.py",
    "archive_fixture_snapshots.py",
    "generate_predictions.py",
    "build_relative_fdr_inputs.py",
    "build_fdr_matrix.py",
    "gen_team.py",
    "predictions.py",
]

ODDS_SCRIPT = "odds_calibration.py"
AUDIT_SCRIPT = "audit_fixture_model.py"
ARCHIVE_SCRIPT = "archive_fixture_snapshots.py"
MARKET_ODDS_FILE = "market_odds.json"

FEATURES_FILE = "fpl_features.json"
PLAYER_CALIBRATION_FILE = "model_calibration.json"
DYNAMIC_FDR_FILE = "dynamic_team_ratings.json"
FIXTURE_PREDICTIONS_FILE = "fpl_fixture_predictions.json"
FIXTURE_CALIBRATION_FILE = "fixture_model_calibration.json"
PLAYER_PREDICTIONS_FILE = "fpl_predictions_latest.json"
OPTIMAL_TEAM_FILE = "fpl_optimal_team.json"
TEAM_HISTORY_FILE = "fpl_prediction_history.json"


# =============================================================================
# TERMINAL HELPERS
# =============================================================================

def divider(char: str = "=", width: int = 78) -> None:
    print(char * width, flush=True)


def heading(text: str) -> None:
    print()
    divider("=")
    print(text, flush=True)
    divider("=")


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds = divmod(seconds, 60)
    return f"{int(minutes)}m {seconds:.1f}s"


def ensure_required_files(files: Iterable[str]) -> None:
    missing = [name for name in files if not (ROOT / name).exists()]
    if missing:
        divider()
        print("PIPELINE CANNOT START — missing required files:", flush=True)
        for name in missing:
            print(f"  - {name}", flush=True)
        divider()
        raise SystemExit(1)



# =============================================================================
# OUTPUT VALIDATION
# =============================================================================

def file_signature(file_name: str):
    """
    Return a lightweight signature for freshness checks.

    We use modification time + size only. The model files themselves are not
    changed or interpreted by this helper beyond normal JSON validation.
    """
    path = ROOT / file_name

    if not path.exists():
        return None

    stat = path.stat()
    return (stat.st_mtime_ns, stat.st_size)


def validate_json_output(
    file_name: str,
    label: str,
    *,
    expected_type=None,
    min_items: int = 0,
    required_keys: Iterable[str] = (),
    previous_signature=None,
    require_changed: bool = False,
) -> None:
    """
    Validate that a pipeline stage left behind a usable JSON output.

    This catches cases where a script exits with code 0 but:
    - does not create its expected output;
    - leaves invalid/empty JSON;
    - fails to refresh a file that should have been regenerated.

    It does not modify any model data.
    """
    path = ROOT / file_name

    if not path.exists():
        raise RuntimeError(
            f"{label}: expected output {file_name} was not created."
        )

    if path.stat().st_size <= 2:
        raise RuntimeError(
            f"{label}: {file_name} is empty or too small to be valid."
        )

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        raise RuntimeError(
            f"{label}: {file_name} is not valid JSON: {exc}"
        ) from exc

    if expected_type is not None and not isinstance(data, expected_type):
        raise RuntimeError(
            f"{label}: {file_name} has the wrong JSON structure. "
            f"Expected {expected_type.__name__}, got {type(data).__name__}."
        )

    if min_items > 0:
        try:
            item_count = len(data)
        except TypeError:
            item_count = 0

        if item_count < min_items:
            raise RuntimeError(
                f"{label}: {file_name} contains only {item_count} item(s); "
                f"expected at least {min_items}."
            )

    if required_keys:
        if not isinstance(data, dict):
            raise RuntimeError(
                f"{label}: required-key validation needs a JSON object."
            )

        missing = [key for key in required_keys if key not in data]
        if missing:
            raise RuntimeError(
                f"{label}: {file_name} is missing required key(s): "
                + ", ".join(missing)
            )

    if require_changed:
        current_signature = file_signature(file_name)

        if previous_signature is not None and current_signature == previous_signature:
            raise RuntimeError(
                f"{label}: {file_name} was not refreshed by this pipeline step. "
                "The script exited successfully, but its expected output did not change."
            )

    print(
        f"[VALIDATED] {label}: {file_name}",
        flush=True,
    )



# =============================================================================
# TEAM-MODEL HISTORY SNAPSHOT
# =============================================================================

def infer_current_prediction_gw() -> int:
    """
    Resolve the Gameweek represented by the freshly generated player/team files.

    Priority:
    1. fpl_predictions_latest.json explicit/current GW fields or GW maps.
    2. fpl_features.json upcoming fixture keys.
    """
    pred_path = ROOT / PLAYER_PREDICTIONS_FILE
    if pred_path.exists():
        try:
            with pred_path.open("r", encoding="utf-8") as f:
                rows = json.load(f)
            if isinstance(rows, list):
                explicit = []
                mapped = []
                for row in rows:
                    if not isinstance(row, dict):
                        continue

                    for key in (
                        "prediction_gameweek",
                        "gameweek",
                        "event",
                        "next_gameweek",
                    ):
                        value = row.get(key)
                        try:
                            value = int(value)
                        except (TypeError, ValueError):
                            continue
                        if value > 0:
                            explicit.append(value)

                    for map_key in (
                        "gw_predictions",
                        "gw_xp_map",
                        "optimizer_gw_xp_map",
                    ):
                        gw_map = row.get(map_key)
                        if not isinstance(gw_map, dict):
                            continue
                        for key in gw_map:
                            key_text = str(key).strip().upper()
                            if key_text.startswith("GW"):
                                key_text = key_text[2:]
                            try:
                                value = int(key_text)
                            except (TypeError, ValueError):
                                continue
                            if value > 0:
                                mapped.append(value)

                if explicit:
                    return min(explicit)
                if mapped:
                    return min(mapped)
        except Exception:
            pass

    feature_path = ROOT / FEATURES_FILE
    if feature_path.exists():
        try:
            with feature_path.open("r", encoding="utf-8") as f:
                rows = json.load(f)
            future = []
            if isinstance(rows, list):
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    fixture_map = row.get("upcoming_fixtures")
                    if not isinstance(fixture_map, dict):
                        continue
                    for key in fixture_map:
                        key_text = str(key).strip().upper()
                        if key_text.startswith("GW"):
                            key_text = key_text[2:]
                        try:
                            value = int(key_text)
                        except (TypeError, ValueError):
                            continue
                        if value > 0:
                            future.append(value)
            if future:
                return min(future)
        except Exception:
            pass

    raise RuntimeError(
        "Could not infer the current prediction Gameweek for Team history."
    )


def _player_snapshot_xp(player: dict, gw: int) -> float:
    """Best available raw/display xP for one player in the generated team."""
    for key in ("predicted_xp", "predicted_points", "xp"):
        value = player.get(key)
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            pass

    for map_key in ("gw_predictions", "gw_xp_map"):
        mapping = player.get(map_key)
        if not isinstance(mapping, dict):
            continue
        for key in (f"GW{gw}", str(gw), gw):
            if key in mapping:
                value = mapping[key]
                if isinstance(value, dict):
                    value = value.get("predicted_xp", value.get("xp"))
                try:
                    return max(0.0, float(value))
                except (TypeError, ValueError):
                    pass

    return 0.0


def archive_pipeline_team_snapshot(*, write_immutable_snapshot=True) -> str:
    """
    Persist the Team-model result produced by THIS pipeline run.

    Contract:
    - `latest` tracks the newest Team result for the CURRENT prediction GW.
    - `canonical` is the permanent History/audit snapshot for a completed GW.
    - When the prediction GW advances, the previous GW's final `latest`
      snapshot is copied to `canonical` and marked frozen BEFORE the new GW
      snapshot is written.
    - A frozen canonical snapshot is never overwritten by later pipeline runs.

    This deliberately archives fpl_optimal_team.json immediately after
    gen_team.py, so "Run all" really does refresh the live History source while
    preserving the exact final pre-rollover Team for completed Gameweeks.
    """
    gw = infer_current_prediction_gw()

    team_path = ROOT / OPTIMAL_TEAM_FILE
    with team_path.open("r", encoding="utf-8") as f:
        team = json.load(f)

    if not isinstance(team, dict):
        raise RuntimeError(f"{OPTIMAL_TEAM_FILE} is not a JSON object.")

    xi = team.get("starting_xi") or []
    bench = team.get("bench") or []
    if len(xi) != 11 or len(bench) != 4:
        raise RuntimeError(
            f"{OPTIMAL_TEAM_FILE} must contain 11 starters and 4 bench players."
        )

    def compact_player(player):
        if not isinstance(player, dict):
            return {}
        element_type = player.get("element_type")
        pos_map = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
        try:
            et = int(element_type)
        except (TypeError, ValueError):
            et = element_type

        return {
            "id": player.get("id", player.get("element")),
            "web_name": player.get("web_name"),
            "team_name": player.get("team_name"),
            "team_id": player.get("team_id", player.get("team_name")),
            "element_type": et,
            "position": player.get("position") or pos_map.get(et, "MID"),
            "now_cost": player.get("now_cost"),
            "predicted_xp": round(_player_snapshot_xp(player, gw), 3),
        }

    xi_compact = [compact_player(p) for p in xi]
    bench_compact = [compact_player(p) for p in bench]
    squad_compact = xi_compact + bench_compact

    requested_captain_id = team.get("captain_id")
    captain = next(
        (
            p for p in xi_compact
            if str(p.get("id")) == str(requested_captain_id)
        ),
        None,
    )
    if captain is None:
        captain = max(
            xi_compact,
            key=lambda p: float(p.get("predicted_xp", 0.0) or 0.0),
        )
    captain_xp = float(captain.get("predicted_xp", 0.0) or 0.0)

    requested_vice_id = team.get("vice_captain_id")
    vice_captain = next(
        (
            p for p in xi_compact
            if str(p.get("id")) == str(requested_vice_id)
        ),
        None,
    )
    if vice_captain is None:
        ordered_xi = sorted(
            xi_compact,
            key=lambda p: float(p.get("predicted_xp", 0.0) or 0.0),
            reverse=True,
        )
        vice_captain = next(
            (p for p in ordered_xi if str(p.get("id")) != str(captain.get("id"))),
            None,
        )
    base_xi_xp = round(
        sum(float(p.get("predicted_xp", 0.0) or 0.0) for p in xi_compact),
        3,
    )

    snapshot = {
        "gw": int(gw),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": team.get("optimization_method", "gen_team_pipeline"),
        "formation": team.get("formation", ""),
        "squad_cost": team.get("squad_cost", 0.0),
        "base_xi_xp": base_xi_xp,
        "captain_id": captain.get("id"),
        "captain_name": captain.get("web_name"),
        "captain_xp": round(captain_xp, 3),
        "vice_captain_id": vice_captain.get("id") if vice_captain else None,
        "vice_captain_name": vice_captain.get("web_name") if vice_captain else None,
        "captain_adjusted_xp": round(base_xi_xp + captain_xp, 3),
        "starting_xi": xi_compact,
        "bench": bench_compact,
        "squad": squad_compact,
        "source": "run_pipeline.py -> gen_team.py",
    }

    # ======================================================================
    # [KEYWORD: IMMUTABLE_PIPELINE_TEAM_IDENTITY]
    # The exact pipeline XI/captain/forecast is reviewable independently of
    # mutable page aliases. This identifies generation, not proof of UI viewing.
    # ======================================================================
    from hashlib import sha256
    identity = {k: snapshot[k] for k in (
        "gw", "model_version", "starting_xi", "bench", "captain_id", "vice_captain_id")}
    snapshot["snapshot_id"] = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    snapshot["snapshot_role"] = "pipeline_generated_team"
    archive_dir = ROOT / "team_prediction_snapshots" / f"GW{gw:02d}"
    archive_file = archive_dir / (snapshot["snapshot_id"] + ".json")
    if write_immutable_snapshot:
        archive_dir.mkdir(parents=True, exist_ok=True)
        if not archive_file.exists():
            _atomic_write_text(archive_file, json.dumps(snapshot, indent=2, ensure_ascii=False))
    else:
        snapshot['snapshot_role']='live_refresh_without_standalone_archive'

    history_path = ROOT / TEAM_HISTORY_FILE
    history = {}
    if history_path.exists():
        try:
            with history_path.open("r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                history = loaded
        except Exception:
            history = {}

    # Freeze every earlier Gameweek the first time the model has rolled on to
    # a later prediction GW.  The last `latest` snapshot is the Team that was
    # actually being shown immediately before rollover.  History must keep
    # that exact XI/captain permanently rather than letting a later pipeline
    # run rewrite the completed Gameweek.
    rollover_frozen = []
    prior_candidates = []
    for prior_key, prior_store in history.items():
        try:
            prior_gw = int(prior_key)
        except (TypeError, ValueError):
            continue
        if prior_gw < int(gw) and isinstance(prior_store, dict):
            prior_candidates.append((prior_gw, prior_store))

    # Freeze only the most recent archived GW below the newly generated GW.
    # Older historical GWs may deliberately preserve earlier audit/recovery
    # choices and must never be rewritten as a side effect of this fix.
    if prior_candidates:
        prior_gw, prior_store = max(prior_candidates, key=lambda item: item[0])
        if prior_store.get("frozen") is not True:
            # Prefer the exact model XI visibly displayed in Team before the deadline.
            # This is captured separately from pipeline/gen_team optimizer output.
            displayed = prior_store.get("displayed_final")
            prior_latest = (displayed if isinstance(displayed, dict)
                            else prior_store.get("latest"))
            if isinstance(prior_latest, dict):
                prior_store["canonical"] = prior_latest
                prior_store["frozen"] = True
                prior_store["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
                prior_store["freeze_source"] = (
                    f"automatic rollover freeze when prediction advanced to GW{int(gw)}"
                )
                rollover_frozen.append(prior_gw)

    gw_store = history.setdefault(str(gw), {})

    previous_latest = gw_store.get("latest")
    if isinstance(previous_latest, dict):
        old_signature = (
            [str(p.get("id")) for p in previous_latest.get("starting_xi", [])],
            str(previous_latest.get("captain_id")),
            round(float(previous_latest.get("captain_adjusted_xp", 0.0) or 0.0), 3),
        )
        new_signature = (
            [str(p.get("id")) for p in snapshot.get("starting_xi", [])],
            str(snapshot.get("captain_id")),
            round(float(snapshot.get("captain_adjusted_xp", 0.0) or 0.0), 3),
        )
        if old_signature != new_signature:
            gw_store.setdefault("reruns", []).append(previous_latest)

    # While this GW is live/upcoming, only `latest` moves.  `canonical` is
    # initialized for audit continuity, but it is finalized from `latest` only
    # when a later prediction GW is first archived (rollover block above).
    # Never unfreeze or overwrite a canonical snapshot once frozen.
    gw_store["latest"] = snapshot
    if "canonical" not in gw_store:
        gw_store["canonical"] = snapshot
    gw_store["run_count"] = int(gw_store.get("run_count", 0) or 0) + 1

    _atomic_write_json(history_path, history, indent=2, ensure_ascii=False)

    if rollover_frozen:
        frozen_label = ", ".join(f"GW{x}" for x in sorted(rollover_frozen))
        return f"GW{gw} Team history refreshed (latest); frozen {frozen_label} canonical."
    return f"GW{gw} Team history refreshed (latest; canonical preserved)."


# =============================================================================
# PROCESS RUNNER
# =============================================================================

def run_step(
    number: int,
    total: int,
    label: str,
    command: list[str],
    *,
    required: bool = True,
) -> bool:
    """
    Run one pipeline step while streaming its output directly to the terminal.

    Returns True on success and False on failure.

    Required failures stop the pipeline immediately.
    Optional failures are reported and may be handled by the caller.
    """
    print()
    divider("-")
    print(f"[{number}/{total}] {label}", flush=True)
    print("Command:", " ".join(command), flush=True)
    divider("-")

    started = time.perf_counter()

    try:
        # Windows pipe output otherwise falls back to cp1252 in child Python
        # processes, even when the parent was launched with -X utf8.
        child_env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
        result = subprocess.run(
            command,
            cwd=ROOT,
            check=False,
            env=child_env,
        )
        return_code = result.returncode
    except KeyboardInterrupt:
        print("\n[Pipeline] Interrupted by user.", flush=True)
        raise SystemExit(130)
    except Exception as exc:
        elapsed = time.perf_counter() - started
        print(
            f"[FAILED] {label} after {format_duration(elapsed)}: {exc}",
            flush=True,
        )
        if required:
            raise SystemExit(1)
        return False

    elapsed = time.perf_counter() - started

    if return_code == 0:
        print(
            f"[OK] {label} completed in {format_duration(elapsed)}",
            flush=True,
        )
        return True

    print(
        f"[FAILED] {label} exited with code {return_code} "
        f"after {format_duration(elapsed)}",
        flush=True,
    )

    if required:
        print("[Pipeline] Stopping because this is a required step.", flush=True)
        raise SystemExit(return_code or 1)

    return False


def validate_or_stop(*args, **kwargs) -> None:
    """Run an output check and stop the pipeline clearly if it fails."""
    try:
        validate_json_output(*args, **kwargs)
    except Exception as exc:
        divider()
        print(f"[OUTPUT VALIDATION FAILED] {exc}", flush=True)
        divider()
        raise SystemExit(1)


# =============================================================================
# ARGUMENTS
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the FPL Predictor weekly workflow in the correct order."
    )

    parser.add_argument(
        "--skip-odds",
        action="store_true",
        help=(
            "Do not call odds_calibration.py. Reuse the existing market_odds.json."
        ),
    )

    parser.add_argument(
        "--skip-fpl",action="store_true",
        help="Skip all FPL API requests; use existing local features and actual results.",
    )
    parser.add_argument(
        "--no-app",
        action="store_true",
        help="Finish after gen_team.py instead of launching Streamlit.",
    )

    return parser.parse_args()


def interactive_menu(args: argparse.Namespace) -> argparse.Namespace:
    """
    Show a simple launcher menu when run_pipeline.py is started without flags.

    Direct CLI usage remains fully supported. The menu only appears when the
    user runs:
        python run_pipeline.py
    """

    # If any explicit CLI argument was supplied, respect it and skip the menu.
    if len(sys.argv) > 1:
        return args

    while True:
        print()
        divider("=")
        print("FPL PREDICTOR — PIPELINE MENU", flush=True)
        divider("=")
        print("1. Run all")
        print("2. Run all without live odds        (--skip-odds)")
        print("3. Run all without Streamlit        (--no-app)")
        print("4. Run without live odds or app     (--skip-odds --no-app)")
        print("5. Show command-line help")
        print("6. Test with cached FPL + odds, no app (--skip-fpl --skip-odds --no-app)")
        print("0. Exit")
        print()
        print("Tip: you can still type any --flag combination directly in PowerShell.")
        print()

        try:
            choice = input("Select an option [0-6]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nPipeline cancelled.")
            raise SystemExit(0)

        presets = {
            "1": (False, False, False),
            "2": (True,  False, False),
            "3": (False, True, False),
            "4": (True,  True, False),
            "6": (True, True, True),
        }

        if choice == "0":
            print("Pipeline cancelled.")
            raise SystemExit(0)

        if choice == "5":
            print()
            divider("-")
            print("COMMAND-LINE OPTIONS")
            divider("-")
            print("python run_pipeline.py")
            print("    Open this interactive menu.")
            print()
            print("python run_pipeline.py --skip-odds")
            print("    Reuse existing market_odds.json; do not refresh live odds.")
            print()
            print("python run_pipeline.py --no-app")
            print("    Run all model steps and stop before launching Streamlit.")
            print()
            print("Flags can be combined, e.g.:")
            print("python run_pipeline.py --skip-odds --no-app")
            print("python run_pipeline.py --skip-fpl --skip-odds --no-app")
            print("    Recompute from local FPL data; no FPL or odds requests.")
            print()
            input("Press Enter to return to the menu...")
            continue

        if choice not in presets:
            print("Invalid selection. Choose a number from 0 to 6.")
            continue

        skip_odds, no_app, skip_fpl = presets[choice]
        args.skip_fpl = skip_fpl
        args.skip_odds = skip_odds
        args.no_app = no_app

        print()
        divider("-")
        print("SELECTED PIPELINE MODE")
        divider("-")
        print(f"Live odds refresh : {'NO — use cache' if args.skip_odds else 'YES'}")
        print(f"FPL API refresh   : {'NO — use cache' if args.skip_fpl else 'YES'}")
        print(f"Launch Streamlit  : {'NO' if args.no_app else 'YES'}")
        divider("-")
        return args


def validate_streamlit_deprecations() -> None:
    """Fail fast if deprecated Streamlit APIs are reintroduced in UI files.

    This is a presentation-layer safeguard only. It does not inspect or mutate
    model outputs, calibration files, prediction weights, or archived history.
    """
    ui_files = [
        ROOT / "predictions.py",
        ROOT / "pages" / "1_Team.py",
        ROOT / "pages" / "2_Transfers.py",
        ROOT / "pages" / "3_History.py",
    ]
    # Only block APIs that are actually incompatible with the current app.
    #
    # `streamlit.components.v1` / `components.html()` are intentionally used
    # by FP2 for the Team screenshot bridge and the Transfers live-theme bridge.
    # Treating those intentional components as deprecated made the pipeline
    # reject its own valid UI before Streamlit could launch.
    deprecated_tokens = (
        "use_container_width=",
    )

    problems = []
    for path in ui_files:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for token in deprecated_tokens:
            if token in text:
                problems.append(f"{path.relative_to(ROOT)}: {token}")

    if problems:
        divider()
        print("STREAMLIT COMPATIBILITY CHECK FAILED:", flush=True)
        for problem in problems:
            print(f"  - {problem}", flush=True)
        print("Replace deprecated UI APIs before launching Streamlit.", flush=True)
        divider()
        raise SystemExit(1)



# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main() -> None:
    args = parse_args()
    args = interactive_menu(args)

    ensure_required_files(REQUIRED_FILES)

    # UI compatibility is checked only when the dashboard will actually launch.
    if not args.no_app:
        validate_streamlit_deprecations()

    if not args.skip_odds and not (ROOT / ODDS_SCRIPT).exists():
        print(
            f"[Warning] {ODDS_SCRIPT} is missing. "
            f"Will reuse {MARKET_ODDS_FILE} if available.",
            flush=True,
        )
        args.skip_odds = True

    if args.skip_odds and not (ROOT / MARKET_ODDS_FILE).exists():
        print(
            f"[ERROR] --skip-odds was requested, but {MARKET_ODDS_FILE} "
            "does not exist.",
            flush=True,
        )
        raise SystemExit(1)

    python = sys.executable

    # Streamlit is intentionally last because it keeps running until stopped.
    total_steps = 15 if args.no_app else 16

    heading("FPL PREDICTOR — WEEKLY PIPELINE")
    print(f"Project folder : {ROOT}", flush=True)
    print(f"Python         : {python}", flush=True)
    print(f"FPL data       : {'CACHED — no FPL requests' if args.skip_fpl else 'LIVE'}",flush=True)
    print(
        f"Odds refresh   : {'SKIPPED — cached market_odds.json' if args.skip_odds else 'YES'}",
        flush=True,
    )
    print(
        f"Launch app     : {'NO' if args.no_app else 'YES'}",
        flush=True,
    )
    print(
        "\nCausal order: actuals → player calibration → features → market → "
        "dynamic FDR → fixture calibration → fixture prediction → "
        "structural audit → fixture snapshot archive → player prediction → team → "
        "Team-history snapshot",
        flush=True,
    )

    pipeline_started = time.perf_counter()
    step = 1

    # -------------------------------------------------------------------------
    # 1. OFFICIAL FPL DATA + ACTUAL RESULTS
    # -------------------------------------------------------------------------
    before_features = file_signature(FEATURES_FILE)
    # [KEYWORD: CACHED_FPL_PIPELINE] Explicit local mode applies to every FPL
    # consumer, not only the first fetch. Validate caches; never silently fetch.
    if args.skip_fpl:
        ensure_required_files((FEATURES_FILE,'fpl_actual_history_26_27.json','fixture_prediction_history.json'))
        print(f'[{step}/{total_steps}] FPL fetch SKIPPED — using cached features/results. New results, injuries and prices are not fetched.',flush=True)
    else:
        run_step(step,total_steps,"Fetch official FPL data and archive completed results",
                 [python,"fetch_fpl_data.py"])
    validate_or_stop(
        FEATURES_FILE,
        "Official FPL data",
        expected_type=list,
        min_items=1,
        previous_signature=before_features,
        require_changed=not args.skip_fpl,
    )
    step += 1

    # -------------------------------------------------------------------------
    # 2. PLAYER MODEL CALIBRATION
    # -------------------------------------------------------------------------
    # This runs BEFORE generating the next prediction snapshot.
    # Only already-completed prior GWs should be eligible.
    from utils.local_model_inputs import reconcile_completed_fixture_results
    reconciled = reconcile_completed_fixture_results(ROOT)
    print(f'[Results handoff] Reconciled {reconciled} completed cached fixtures before calibration.', flush=True)
    before_player_calibration = file_signature(PLAYER_CALIBRATION_FILE)
    run_step(
        step,
        total_steps,
        "Update player-model calibration",
        [python, "update_model_calibration.py"],
    )
    validate_or_stop(
        PLAYER_CALIBRATION_FILE,
        "Player-model calibration",
        expected_type=dict,
        required_keys=("per_gameweek", "season_to_date"),
        previous_signature=before_player_calibration,
        require_changed=True,
    )
    step += 1

    # -------------------------------------------------------------------------
    # 3. FEATURE GENERATION
    # -------------------------------------------------------------------------
    before_features = file_signature(FEATURES_FILE)
    run_step(
        step,
        total_steps,
        "Generate current player features",
        [python, "generate_features.py"],
    )
    validate_or_stop(
        FEATURES_FILE,
        "Feature generation",
        expected_type=list,
        min_items=1,
        previous_signature=before_features,
        require_changed=True,
    )
    step += 1

    # -------------------------------------------------------------------------
    # 4. MARKET ODDS
    # -------------------------------------------------------------------------
    if args.skip_odds:
        print()
        divider("-")
        print(
            f"[{step}/{total_steps}] Market odds refresh — SKIPPED",
            flush=True,
        )
        print(
            f"Using existing {MARKET_ODDS_FILE}.",
            flush=True,
        )
        divider("-")
    else:
        odds_ok = run_step(
            step,
            total_steps,
            "Refresh bookmaker consensus / market calibration",
            [python, ODDS_SCRIPT],
            required=False,
        )

        if not odds_ok:
            if (ROOT / MARKET_ODDS_FILE).exists():
                print(
                    f"[Pipeline] Odds refresh failed, but {MARKET_ODDS_FILE} "
                    "already exists. Continuing with cached market data.",
                    flush=True,
                )
            else:
                print(
                    f"[Pipeline] Odds refresh failed and {MARKET_ODDS_FILE} "
                    "does not exist. Cannot safely continue.",
                    flush=True,
                )
                raise SystemExit(1)

    validate_or_stop(
        MARKET_ODDS_FILE,
        "Market odds",
        min_items=1,
    )

    step += 1

    # Choose validated recent-form weighting BEFORE building Dynamic FDR.
    # Missing or weak evidence always results in the neutral equal-weight model.
    run_step(
        step,
        total_steps,
        "Validate recent form / select safe Dynamic FDR weighting",
        [python, "validate_recent_form.py"],
    )
    validate_or_stop(
        "recent_form_validation.json",
        "Recent-form validation",
        expected_type=dict,
        required_keys=("production_component_decay", "holdout"),
    )
    step += 1

    # -------------------------------------------------------------------------
    # 5. DYNAMIC TEAM FDR / STRENGTH
    # -------------------------------------------------------------------------
    # Rebuild prediction-safe team-strength ratings from completed prior-GW
    # results. dynamic_fdr.py prints the full rating table to the terminal, so
    # every weekly pipeline run makes the update visible and auditable.
    before_dynamic_fdr = file_signature(DYNAMIC_FDR_FILE)
    run_step(
        step,
        total_steps,
        "Update Dynamic FDR / team-strength ratings",
        [python, "dynamic_fdr.py"]+(['--local-only'] if args.skip_fpl else []),
    )
    validate_or_stop(
        DYNAMIC_FDR_FILE,
        "Dynamic FDR",
        expected_type=dict,
        required_keys=("target_gameweek", "teams"),
        previous_signature=before_dynamic_fdr,
        require_changed=True,
    )
    step += 1

    # -------------------------------------------------------------------------
    # 6. FIXTURE MODEL CALIBRATION / PROGRESSIVE LEARNING
    # -------------------------------------------------------------------------
    reconciled = reconcile_completed_fixture_results(ROOT)
    print(f'[Results handoff] Reconciled {reconciled} newly completed fixtures after Dynamic FDR.', flush=True)
    if reconciled:
        # A fixture can finish between the initial fetch and Dynamic FDR.
        # Refresh player/captain learning as well before publishing forecasts.
        run_step(step, total_steps, 'Refresh player calibration after new completed results',
                 [python, 'update_model_calibration.py'])
        validate_or_stop(PLAYER_CALIBRATION_FILE, 'Refreshed player-model calibration',
                         expected_type=dict, required_keys=('per_gameweek','season_to_date'))
    # Diagnostic evaluation of archived historical predictions against official
    # completed scores. It must not alter the current fixture prediction.
    before_fixture_calibration = file_signature(FIXTURE_CALIBRATION_FILE)
    run_step(
        step,
        total_steps,
        "Update fixture-model calibration / learning",
        [python, "update_fixture_calibration.py"]+(['--local-only'] if args.skip_fpl else []),
    )
    validate_or_stop(
        FIXTURE_CALIBRATION_FILE,
        "Fixture-model calibration",
        expected_type=dict,
        required_keys=("season_to_date", "per_gameweek", "readiness"),
        previous_signature=before_fixture_calibration,
        require_changed=True,
    )
    step += 1

    # Scoreline candidate gate runs after historical calibration, before the
    # upcoming fixtures. A failed gate leaves the existing model unchanged.
    # [KEYWORD: AUTOMATIC_CAUSAL_FIXTURE_LEARNING] Reconstruct the finite
    # candidate policy in memory; save only into existing policy/calibration.
    run_step(
        step,
        total_steps,
        "Learn fixture recipe from chronological prior Gameweeks",
        [python, "train_fixture_strength.py", "--update-dynamic"],
    )
    run_step(
        step,
        total_steps,
        "Validate scoreline selector on chronological holdout",
        [python, "validate_scoreline_calibration.py"],
    )
    validate_or_stop(
        "scoreline_selection_validation.json",
        "Scoreline selector learning",
        expected_type=dict,
        required_keys=("active", "mode", "holdout"),
    )

    # -------------------------------------------------------------------------
    # 7. FIXTURE MODEL
    # -------------------------------------------------------------------------
    # This includes:
    # - historical baseline
    # - FDR/player xG/defence/H2H
    # - live 26/27 team form
    # - market xG / 1X2 / totals / spreads
    before_fixture_predictions = file_signature(FIXTURE_PREDICTIONS_FILE)
    run_step(
        step,
        total_steps,
        "Generate next-GW fixture predictions",
        [python, "predict_fixtures.py"]+(['--local-only'] if args.skip_fpl else []),
    )
    validate_or_stop(
        FIXTURE_PREDICTIONS_FILE,
        "Fixture predictions",
        expected_type=list,
        min_items=1,
        previous_signature=before_fixture_predictions,
        require_changed=True,
    )
    step += 1

    # -------------------------------------------------------------------------
    # 8. FIXTURE STRUCTURAL AUDIT
    # -------------------------------------------------------------------------
    # This is a hard gate. If the fixture output contains a structural mismatch
    # (probability sums, H/D/A/headline disagreement, market-gating mismatch,
    # FDR alias mismatch, defence-factor issue, confidence semantics, etc.),
    # the pipeline stops before the snapshot can be archived or consumed by
    # player predictions.
    run_step(
        step,
        total_steps,
        "Audit fixture-model structural integrity",
        [python, AUDIT_SCRIPT, "--show-info"],
    )
    step += 1

    # -------------------------------------------------------------------------
    # 9. PERMANENT PRE-MATCH SNAPSHOT ARCHIVE
    # -------------------------------------------------------------------------
    # Every successful audited run is timestamped. Completed historical GWs are
    # backfilled automatically by archive_fixture_snapshots.py. No manual freeze
    # is required; Gameweek rollover naturally preserves earlier GW history.
    run_step(
        step,
        total_steps,
        "Archive fixture predictions",
        [python, ARCHIVE_SCRIPT],
    )
    step += 1

    # Pre-player Relative FDR: constructed solely from current completed-form
    # dynamic ratings and future official fixtures, without prediction outputs.
    run_step(step, total_steps, "Build prediction-safe Relative FDR inputs", [python, "build_relative_fdr_inputs.py"])
    validate_or_stop("relative_fdr_inputs.json", "Pre-player Relative FDR", expected_type=dict, required_keys=("teams",))
    step += 1

    # -------------------------------------------------------------------------
    # 10. PLAYER PREDICTIONS
    # -------------------------------------------------------------------------
    # Consumes:
    # - current player data/features
    # - fixture xG / clean-sheet probabilities
    # - bounded player calibration when evidence gate is reached
    before_player_predictions = file_signature(PLAYER_PREDICTIONS_FILE)
    run_step(
        step,
        total_steps,
        "Generate player xP / xG / xA / xDC predictions",
        [python, "generate_predictions.py"],
    )
    validate_or_stop(
        PLAYER_PREDICTIONS_FILE,
        "Player predictions",
        expected_type=list,
        min_items=1,
        previous_signature=before_player_predictions,
        require_changed=True,
    )
    step += 1

    # Reusable fixture-horizon matrix: exact future FDR/goal inputs from player model.
    run_step(step, total_steps, "Build transfer FDR horizon matrix", [python, "build_fdr_matrix.py"])
    validate_or_stop(ROOT / "fdr_horizon_matrix.json", "FDR horizon matrix", expected_type=dict, required_keys=("teams",))
    step += 1

    # -------------------------------------------------------------------------
    # 11. OPTIMAL TEAM
    # -------------------------------------------------------------------------
    before_optimal_team = file_signature(OPTIMAL_TEAM_FILE)
    run_step(
        step,
        total_steps,
        "Generate optimal FPL team",
        [python, "gen_team.py"],
    )
    validate_or_stop(
        OPTIMAL_TEAM_FILE,
        "Optimal team",
        expected_type=dict,
        required_keys=("formation", "starting_xi", "bench"),
        previous_signature=before_optimal_team,
        require_changed=True,
    )
    step += 1

    # Check the exact pipeline-selected XI before preserving it in History.
    run_step(
        step,
        total_steps,
        "Validate selected XI, budget, captain and squad legality",
        [python, "audit_team_output.py"],
    )

    run_step(
        step,
        total_steps,
        "Regression-check latest fixture probabilities and Free Hit team",
        [python, "regression_pipeline_contracts.py"],
    )

    # -------------------------------------------------------------------------
    # 12. TEAM-MODEL HISTORY SNAPSHOT
    # -------------------------------------------------------------------------
    # Keep History synchronized with the team produced by THIS pipeline run.
    # Team history is keyed by the current prediction GW: reruns update that GW,
    # and API/Gameweek rollover naturally preserves all earlier GWs.
    print()
    divider("-")
    print(f"[{step}/{total_steps}] Archive Team-model History snapshot", flush=True)
    divider("-")
    try:
        history_message = archive_pipeline_team_snapshot()
        print(f"[OK] {history_message}", flush=True)
        current_history_gw = infer_current_prediction_gw()
        print(
            f"[HISTORY] Updated GW{current_history_gw} only. "
            "Previous Gameweeks preserved.",
            flush=True,
        )
    except Exception as exc:
        print(
            f"[FAILED] Team-model History snapshot could not be archived: {exc}",
            flush=True,
        )
        print(
            "[Pipeline] Stopping: History must not silently diverge from the "
            "team generated by this run.",
            flush=True,
        )
        raise SystemExit(1)

    validate_or_stop(
        TEAM_HISTORY_FILE,
        "Team-model prediction history",
        expected_type=dict,
        required_keys=(str(infer_current_prediction_gw()),),
    )

    step += 1

    elapsed = time.perf_counter() - pipeline_started

    heading("MODEL PIPELINE COMPLETE")
    print(f"Elapsed: {format_duration(elapsed)}", flush=True)
    print(
        "Core outputs are refreshed, fixture integrity passed, and the "
        "current fixture run and Team-model History snapshot have been archived.",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 13. STREAMLIT
    # -------------------------------------------------------------------------
    if not args.no_app:
        print()
        divider("-")
        print(f"[{step}/{total_steps}] Launch Streamlit dashboard", flush=True)
        print("Press Ctrl+C to stop the dashboard.", flush=True)
        divider("-")

        try:
            subprocess.run(
                [
                    python,
                    "-m",
                    "streamlit",
                    "run",
                    "predictions.py",
                ],
                cwd=ROOT,
                check=False,
            )
        except KeyboardInterrupt:
            print("\n[Pipeline] Dashboard stopped.", flush=True)


if __name__ == "__main__":
    main()
