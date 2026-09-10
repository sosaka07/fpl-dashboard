#!/usr/bin/env python3
"""
archive_fixture_snapshots.py

Permanent fixture-prediction snapshot archive.

What it does
------------
1) Backfills COMPLETED gameweeks from fixture_prediction_history.json.
   For each completed fixture it uses the latest archived prediction, matching
   the History page's "final archived pre-match prediction" behaviour.

2) Archives the CURRENT live fpl_fixture_predictions.json into:
      prediction_snapshots/GWXX/runs/GWXX_<timestamp>.json
      prediction_snapshots/GWXX/latest_pre_kickoff_GWXX.json

3) With --freeze-current, creates:
      prediction_snapshots/GWXX/final_pre_match_GWXX.json
   exactly once. It will NOT overwrite that file unless --force is supplied.

This script does not alter fixture_prediction_history.json or prediction logic.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_HISTORY = "fixture_prediction_history.json"
DEFAULT_LIVE = "fpl_fixture_predictions.json"
DEFAULT_OUT = "prediction_snapshots"


def load_json(path: Path, default):
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path: Path, data: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def migrate_legacy_snapshot_names(out_root: Path):
    """
    Rename files created by the first archive-script version so every filename
    visibly carries its Gameweek. No prediction contents are changed.
    """
    if not out_root.exists():
        return

    for gw_dir in sorted(out_root.glob("GW*")):
        if not gw_dir.is_dir():
            continue
        digits = "".join(ch for ch in gw_dir.name if ch.isdigit())
        if not digits:
            continue
        gw = int(digits)

        rename_pairs = [
            (
                gw_dir / "final_pre_match.json",
                gw_dir / f"final_pre_match_GW{gw}.json",
            ),
            (
                gw_dir / "latest_pre_kickoff.json",
                gw_dir / f"latest_pre_kickoff_GW{gw}.json",
            ),
        ]
        for old, new in rename_pairs:
            if old.exists() and not new.exists():
                old.rename(new)
                print(f"[RENAMED] {old} -> {new}")

        runs_dir = gw_dir / "runs"
        if runs_dir.exists():
            for old in sorted(runs_dir.glob("*.json")):
                if old.name.startswith(f"GW{gw}_"):
                    continue
                new = old.with_name(f"GW{gw}_{old.name}")
                if not new.exists():
                    old.rename(new)
                    print(f"[RENAMED] {old} -> {new}")


def team_key(name: Any) -> str:
    return " ".join(
        str(name or "")
        .lower()
        .replace("&", "and")
        .replace(".", "")
        .replace("-", " ")
        .split()
    )


def latest_archived_prediction(record: dict) -> dict:
    """
    Match pages/3_History.py:
    use last rerun if available, otherwise canonical prediction.
    """
    reruns = record.get("prediction_reruns") or []
    if isinstance(reruns, list):
        for item in reversed(reruns):
            if isinstance(item, dict):
                return item
    pred = record.get("prediction") or {}
    return pred if isinstance(pred, dict) else {}


def fixture_has_actual(record: dict) -> bool:
    actual = record.get("actual")
    if not isinstance(actual, dict):
        return False

    # Historical files may use slightly different actual-score keys.
    home_candidates = (
        actual.get("home_score"),
        actual.get("team_h_score"),
        actual.get("home_goals"),
        actual.get("actual_home_goals"),
    )
    away_candidates = (
        actual.get("away_score"),
        actual.get("team_a_score"),
        actual.get("away_goals"),
        actual.get("actual_away_goals"),
    )
    return any(v is not None for v in home_candidates) and any(
        v is not None for v in away_candidates
    )


def gameweek_complete(records: dict) -> bool:
    if not isinstance(records, dict) or not records:
        return False
    valid = [r for r in records.values() if isinstance(r, dict)]
    return bool(valid) and all(fixture_has_actual(r) for r in valid)


def normalise_live_rows(raw: Any) -> list[dict]:
    if isinstance(raw, dict):
        raw = raw.get("predictions", raw.get("fixtures", []))
    if not isinstance(raw, list):
        return []
    return [r for r in raw if isinstance(r, dict)]


def snapshot_payload(
    gw: int,
    rows: list[dict],
    *,
    snapshot_type: str,
    provenance: str,
    source_file: str,
    source_saved_times: list[str] | None = None,
) -> dict:
    now = datetime.now(timezone.utc).isoformat()

    clean_rows = []
    for row in rows:
        clean_rows.append(dict(row))

    return {
        "snapshot_schema": "fixture_pre_match_archive_v1",
        "gameweek": int(gw),
        "snapshot_type": snapshot_type,
        "created_at_utc": now,
        "provenance": provenance,
        "source_file": source_file,
        "fixture_count": len(clean_rows),
        "source_prediction_saved_at_utc": source_saved_times or [],
        "immutable_intent": snapshot_type in {
            "completed_gw_final_pre_match",
            "current_gw_final_pre_match",
        },
        "predictions": clean_rows,
    }


def backfill_completed(history: dict, out_root: Path, history_name: str) -> tuple[int, list[int]]:
    written = 0
    gws = []

    for gw_key in sorted(history.keys(), key=lambda x: int(x) if str(x).isdigit() else 9999):
        if not str(gw_key).isdigit():
            continue
        gw = int(gw_key)
        records = history.get(gw_key) or {}
        if not gameweek_complete(records):
            continue

        gw_dir = out_root / f"GW{gw:02d}"
        final_path = gw_dir / f"final_pre_match_GW{gw}.json"

        # Never rewrite historical frozen snapshots.
        if final_path.exists():
            continue

        rows = []
        saved_times = []
        for fixture_key, record in records.items():
            if not isinstance(record, dict):
                continue
            pred = latest_archived_prediction(record)
            if not pred:
                continue
            row = dict(pred)

            # Preserve fixture identity even if an old prediction snapshot did
            # not contain every identifying field.
            row.setdefault("event", gw)
            row.setdefault("home_team", record.get("home_team"))
            row.setdefault("away_team", record.get("away_team"))
            row["_archive_fixture_key"] = fixture_key

            ts = row.get("saved_at_utc")
            if ts:
                saved_times.append(str(ts))
            rows.append(row)

        payload = snapshot_payload(
            gw,
            rows,
            snapshot_type="completed_gw_final_pre_match",
            provenance=(
                "Backfilled from fixture_prediction_history.json using the "
                "latest archived prediction per fixture, matching History page behaviour."
            ),
            source_file=history_name,
            source_saved_times=sorted(set(saved_times)),
        )
        save_json(final_path, payload)
        written += 1
        gws.append(gw)

    return written, gws


def archive_current(
    live_rows: list[dict],
    out_root: Path,
    live_name: str,
    *,
    freeze_current: bool,
    force: bool,
) -> tuple[int | None, Path | None, Path | None]:
    if not live_rows:
        return None, None, None

    events = sorted({
        int(r["event"]) for r in live_rows
        if r.get("event") is not None
    })
    if len(events) != 1:
        raise ValueError(
            f"Live prediction file must contain exactly one Gameweek; found {events}"
        )

    gw = events[0]
    gw_dir = out_root / f"GW{gw:02d}"
    runs_dir = gw_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_path = runs_dir / f"GW{gw}_{stamp}.json"

    payload = snapshot_payload(
        gw,
        live_rows,
        snapshot_type="current_gw_pre_kickoff_run",
        provenance="Direct copy of the current fpl_fixture_predictions.json run.",
        source_file=live_name,
        source_saved_times=[
            str(r.get("saved_at_utc"))
            for r in live_rows
            if r.get("saved_at_utc")
        ],
    )

    # Timestamped run = permanent evidence trail.
    save_json(run_path, payload)

    # latest_pre_kickoff is intentionally refreshable before the GW is frozen.
    latest_path = gw_dir / f"latest_pre_kickoff_GW{gw}.json"
    save_json(latest_path, payload)

    final_path = gw_dir / f"final_pre_match_GW{gw}.json"
    if freeze_current:
        if final_path.exists() and not force:
            print(
                f"[PROTECTED] {final_path} already exists. "
                "It was NOT overwritten. Use --force only if you deliberately "
                "want to replace a frozen snapshot."
            )
        else:
            frozen = dict(payload)
            frozen["snapshot_type"] = "current_gw_final_pre_match"
            frozen["immutable_intent"] = True
            frozen["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
            save_json(final_path, frozen)
            print(f"[FROZEN] {final_path}")

    return gw, run_path, latest_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create permanent pre-match fixture prediction snapshots."
    )
    parser.add_argument("--history", default=DEFAULT_HISTORY)
    parser.add_argument("--live", default=DEFAULT_LIVE)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument(
        "--freeze-current",
        action="store_true",
        help="Create immutable final_pre_match.json for the current GW.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow replacement of an existing current-GW final_pre_match.json.",
    )
    parser.add_argument(
        "--backfill-only",
        action="store_true",
        help="Only backfill completed historical Gameweeks.",
    )
    args = parser.parse_args()

    history_path = Path(args.history)
    live_path = Path(args.live)
    out_root = Path(args.out)

    history = load_json(history_path, {})
    if not isinstance(history, dict):
        print(f"[ERROR] Invalid history file: {history_path}")
        return 2

    # Upgrade any files produced by the first archive-script version.
    migrate_legacy_snapshot_names(out_root)

    written, gws = backfill_completed(history, out_root, str(history_path))
    if written:
        print(
            f"[BACKFILL] Created {written} immutable historical snapshot(s): "
            + ", ".join(f"GW{gw}" for gw in gws)
        )
    else:
        completed = [
            int(k) for k, v in history.items()
            if str(k).isdigit() and gameweek_complete(v)
        ]
        if completed:
            print(
                "[BACKFILL] Historical completed snapshots already exist for: "
                + ", ".join(f"GW{gw}" for gw in sorted(completed))
            )
        else:
            print("[BACKFILL] No completed Gameweeks found in fixture history.")

    if args.backfill_only:
        return 0

    live_rows = normalise_live_rows(load_json(live_path, []))
    if not live_rows:
        print(f"[ERROR] No live fixture predictions found in {live_path}")
        return 2

    try:
        gw, run_path, latest_path = archive_current(
            live_rows,
            out_root,
            str(live_path),
            freeze_current=args.freeze_current,
            force=args.force,
        )
    except Exception as exc:
        print(f"[ERROR] Could not archive current predictions: {exc}")
        return 2

    print(f"[ARCHIVED] GW{gw} timestamped run: {run_path}")
    print(f"[LATEST]   GW{gw} latest pre-kickoff copy: {latest_path}")

    if not args.freeze_current:
        final_path = out_root / f"GW{gw:02d}" / f"final_pre_match_GW{gw}.json"
        if final_path.exists():
            print(f"[FROZEN]   Existing immutable final: {final_path}")
        else:
            print(
                "[NOT FROZEN] Current GW final_pre_match.json has not been created yet.\n"
                "Run with --freeze-current after your final audited pre-deadline prediction."
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
