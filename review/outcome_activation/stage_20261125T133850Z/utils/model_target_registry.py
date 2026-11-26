"""Shared registry for deterministic model-optimal Team targets.

The model-optimal 15 for a given prediction snapshot + horizon is not user-owned
squad data; it is a deterministic model output.  Persisting this tiny registry on
disk lets separate Streamlit browser tabs/sessions (Team and Transfers) consume the
same destination squad instead of relying only on per-tab ``st.session_state``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Optional, Set
from utils.shared_team_optimizer import OPTIMIZER_POLICY_VERSION

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_REGISTRY_PATH = _PROJECT_ROOT / ".model_optimal_targets.json"
_PREDICTION_PATH = _PROJECT_ROOT / "fpl_predictions_latest.json"


def _prediction_signature(prediction_path: Path = _PREDICTION_PATH):
    try:
        stat = prediction_path.stat()
    except OSError:
        return None
    return {
        "mtime_ns": int(stat.st_mtime_ns),
        "size": int(stat.st_size),
        "optimizer_policy": OPTIMIZER_POLICY_VERSION,
    }


def _read_registry():
    try:
        payload = json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {"version": 1, "targets": {}}
    if not isinstance(payload, dict):
        return {"version": 1, "targets": {}}
    targets = payload.get("targets")
    if not isinstance(targets, dict):
        targets = {}
    return {"version": 1, "targets": targets}


def save_model_optimal_target(start_gw: int, end_gw: int, player_ids: Iterable) -> bool:
    """Persist a deterministic 15-player model target for cross-tab consistency."""
    ids = [str(x) for x in player_ids if x is not None]
    if len(ids) != 15 or len(set(ids)) != 15:
        return False

    signature = _prediction_signature()
    if signature is None:
        return False

    payload = _read_registry()
    key = f"{int(start_gw)}_{int(end_gw)}"
    payload["targets"][key] = {
        "player_ids": ids,
        "prediction_signature": signature,
    }

    # Atomic replace so a second Streamlit tab never reads a half-written JSON.
    tmp = _REGISTRY_PATH.with_suffix(f".tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, _REGISTRY_PATH)
        return True
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def load_model_optimal_target(start_gw: int, end_gw: int) -> Optional[Set[str]]:
    """Load the target only when it matches the current prediction snapshot."""
    signature = _prediction_signature()
    if signature is None:
        return None

    payload = _read_registry()
    key = f"{int(start_gw)}_{int(end_gw)}"
    record = payload.get("targets", {}).get(key)
    if not isinstance(record, dict):
        return None
    if record.get("prediction_signature") != signature:
        return None

    ids = [str(x) for x in (record.get("player_ids", []) or []) if x is not None]
    if len(ids) != 15 or len(set(ids)) != 15:
        return None
    return set(ids)
