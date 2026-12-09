"""Shared Python helpers, including safe publication of local data.

Only helpers verified to be behaviorally equivalent across callers belong here.
No model weights, prediction logic, Streamlit state or API calls should be added."""
import json
import os
import tempfile
import time
from pathlib import Path


def atomic_write_text(path,text):
    # [KEYWORD: WINDOWS_SAFE_DATA_PUBLICATION] Never open a live data file in
    # truncate mode. Readers see either complete old or complete new content.
    destination=Path(path).resolve()
    fd,name=tempfile.mkstemp(prefix='.'+destination.name+'.',suffix='.tmp',dir=destination.parent)
    staged=Path(name)
    try:
        with os.fdopen(fd,'w',encoding='utf8',newline='\n') as stream:
            stream.write(text);stream.flush();os.fsync(stream.fileno())
        for attempt in range(6):
            try:
                os.replace(staged,destination)
                break
            except OSError as exc:
                if attempt==5 or not (exc.errno in (13,22) or getattr(exc,'winerror',None) in (5,32,33)):
                    raise
                time.sleep(min(.1*2**attempt,1.))
    finally:
        staged.unlink(missing_ok=True)


def atomic_write_json(path,value,**kwargs):
    # Serialization must finish before creating/replacing any destination.
    atomic_write_text(path,json.dumps(value,**kwargs))



def safe_float(value, default=None):
    """Convert a finite numeric value to float, otherwise return `default`."""
    import math

    try:
        if value is None:
            return default
        value = float(value)
        if not math.isfinite(value):
            return default
        return value
    except (TypeError, ValueError):
        return default


def normalize_position(p):
    """Normalize FPL position fields to element_type IDs 1..4."""
    pos = (
        p.get("element_type")
        or p.get("position")
        or p.get("pos")
        or p.get("element_type_name")
    )
    try:
        val = int(pos)
        if val in [1, 2, 3, 4]:
            return val
    except (ValueError, TypeError):
        pass

    pos_str = str(pos).upper().strip()
    mapping = {
        "GKP": 1,
        "GK": 1,
        "GOALKEEPER": 1,
        "DEF": 2,
        "DEFENDER": 2,
        "MID": 3,
        "MIDFIELDER": 3,
        "FWD": 4,
        "FORWARD": 4,
        "ATTACKER": 4,
    }
    return mapping.get(pos_str, None)


def extract_cost(p):
    """Return player cost in FPL tenths, preserving the existing fallback rules."""
    cost = p.get("now_cost") or p.get("cost") or p.get("price") or 0
    try:
        val = float(cost)
        if val > 20:
            return int(round(val))
        return int(round(val * 10))
    except (ValueError, TypeError):
        return 50
