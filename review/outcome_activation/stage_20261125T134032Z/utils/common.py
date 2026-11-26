"""Shared pure-Python helpers.

Only helpers verified to be behaviorally equivalent across callers belong here.
No model weights, prediction logic, Streamlit state or API calls should be added."""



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
