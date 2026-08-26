"""
FPL PREDICTOR — ONE-COMMAND WEEKLY PIPELINE
===========================================

Default usage
-------------
    python run_pipeline.py

This runs the normal weekly workflow in the correct order:

    1. fetch_fpl_data.py
    2. update_model_calibration.py
    3. generate_features.py
    4. odds_calibration.py
    5. predict_fixtures.py
    6. update_fixture_calibration.py
    7. generate_predictions.py
    8. gen_team.py
    9. streamlit run app.py

Useful options
--------------
Skip the paid Odds API refresh and reuse the existing market_odds.json:
    python run_pipeline.py --skip-odds

Run the data/model pipeline without starting Streamlit:
    python run_pipeline.py --no-app

Do both:
    python run_pipeline.py --skip-odds --no-app

Continue after a non-critical optional step fails:
    Built in for odds calibration when an existing market_odds.json is present.

Design rules
------------
- Stops immediately if a REQUIRED model/data step fails.
- Does not silently overwrite model logic.
- Does not change prediction/calibration hyperparameters.
- Keeps the player calibration BEFORE prediction generation, so only completed
  prior Gameweeks can influence future predictions.
- Keeps fixture prediction BEFORE player prediction generation because player xP
  consumes fixture xG / clean-sheet context.
- Fixture calibration evaluates historical completed matches only.
"""

from __future__ import annotations

import argparse
import os
import subprocess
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
    "predict_fixtures.py",
    "update_fixture_calibration.py",
    "generate_predictions.py",
    "gen_team.py",
    "app.py",
]

ODDS_SCRIPT = "odds_calibration.py"
MARKET_ODDS_FILE = "market_odds.json"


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
        result = subprocess.run(
            command,
            cwd=ROOT,
            check=False,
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
        "--no-app",
        action="store_true",
        help="Finish after gen_team.py instead of launching Streamlit.",
    )

    return parser.parse_args()


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main() -> None:
    args = parse_args()

    ensure_required_files(REQUIRED_FILES)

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
    total_steps = 8 if args.no_app else 9

    heading("FPL PREDICTOR — WEEKLY PIPELINE")
    print(f"Project folder : {ROOT}", flush=True)
    print(f"Python         : {python}", flush=True)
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
        "fixture prediction → fixture audit → player prediction → team",
        flush=True,
    )

    pipeline_started = time.perf_counter()
    step = 1

    # -------------------------------------------------------------------------
    # 1. OFFICIAL FPL DATA + ACTUAL RESULTS
    # -------------------------------------------------------------------------
    run_step(
        step,
        total_steps,
        "Fetch official FPL data and archive completed results",
        [python, "fetch_fpl_data.py"],
    )
    step += 1

    # -------------------------------------------------------------------------
    # 2. PLAYER MODEL CALIBRATION
    # -------------------------------------------------------------------------
    # This runs BEFORE generating the next prediction snapshot.
    # Only already-completed prior GWs should be eligible.
    run_step(
        step,
        total_steps,
        "Update player-model calibration",
        [python, "update_model_calibration.py"],
    )
    step += 1

    # -------------------------------------------------------------------------
    # 3. FEATURE GENERATION
    # -------------------------------------------------------------------------
    run_step(
        step,
        total_steps,
        "Generate current player features",
        [python, "generate_features.py"],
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

    step += 1

    # -------------------------------------------------------------------------
    # 5. FIXTURE MODEL
    # -------------------------------------------------------------------------
    # This includes:
    # - historical baseline
    # - FDR/player xG/defence/H2H
    # - live 26/27 team form
    # - market xG / 1X2 / totals / spreads
    run_step(
        step,
        total_steps,
        "Generate next-GW fixture predictions",
        [python, "predict_fixtures.py"],
    )
    step += 1

    # -------------------------------------------------------------------------
    # 6. FIXTURE MODEL CALIBRATION / AUDIT
    # -------------------------------------------------------------------------
    # Diagnostic evaluation of archived historical predictions against official
    # completed scores. It must not alter the current fixture prediction.
    run_step(
        step,
        total_steps,
        "Update fixture-model calibration audit",
        [python, "update_fixture_calibration.py"],
    )
    step += 1

    # -------------------------------------------------------------------------
    # 7. PLAYER PREDICTIONS
    # -------------------------------------------------------------------------
    # Consumes:
    # - current player data/features
    # - fixture xG / clean-sheet probabilities
    # - bounded player calibration when evidence gate is reached
    run_step(
        step,
        total_steps,
        "Generate player xP / xG / xA / xDC predictions",
        [python, "generate_predictions.py"],
    )
    step += 1

    # -------------------------------------------------------------------------
    # 8. OPTIMAL TEAM
    # -------------------------------------------------------------------------
    run_step(
        step,
        total_steps,
        "Generate optimal FPL team",
        [python, "gen_team.py"],
    )
    step += 1

    elapsed = time.perf_counter() - pipeline_started

    heading("MODEL PIPELINE COMPLETE")
    print(f"Elapsed: {format_duration(elapsed)}", flush=True)
    print("Core outputs are now refreshed.", flush=True)

    # -------------------------------------------------------------------------
    # 9. STREAMLIT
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
                    "app.py",
                ],
                cwd=ROOT,
                check=False,
            )
        except KeyboardInterrupt:
            print("\n[Pipeline] Dashboard stopped.", flush=True)


if __name__ == "__main__":
    main()
