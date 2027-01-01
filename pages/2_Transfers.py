"""Streamlit Transfer Planner.

Ranks legal same-position replacements and multi-Gameweek transfer routes using
the existing prediction outputs, bank/free-transfer state and hit-aware route
logic. Transfer strategy is intentionally separate from the player prediction
model."""

# TRANSFER_PLANNER_THEMED_V2
import os
import json
import math
import html
import re
import textwrap
import unicodedata
from collections import Counter

import requests
from utils.transfer_prices import load_prices, selling_price

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from utils.ui import load_css, render_neo_table, render_mobile_bottom_dock, render_page_logo
from utils.model_target_registry import load_model_optimal_target, save_model_optimal_target
from utils.shared_team_optimizer import compute_model_optimal_target, OPTIMIZER_POLICY_VERSION, reuse_weekly_lineup_signals
from utils.chip_transfer_plan import (
    CURRENT_GW_PROTECTION_TOLERANCE, build_chip_transfer_plan,
    owned_transfer_evidence, owned_repair_package,
)


st.set_page_config(
    page_title="FPL Transfer Planner",
    page_icon="🔁",
    layout="wide",
)


# ==============================================================================
# SHARED APP THEME / NAVIGATION
# ==============================================================================
load_css(
    "style.css",
    missing_warning=(
        "⚠️ External stylesheet '{file_name}' not found. "
        "Using Streamlit defaults."
    ),
)

render_mobile_bottom_dock("transfers")


# Page-specific Transfer Planner styling lives outside the Python logic.
load_css(
    "styles/transfers.css",
    missing_warning=(
        "⚠️ External stylesheet '{file_name}' not found. "
        "Using Streamlit defaults."
    ),
)

# Render after all Transfer-page stylesheets are loaded.
# This prevents later CSS injection from collapsing/cropping the logo container.
render_page_logo()


# Mobile-only layout refinements. Desktop remains unchanged.
st.markdown(
    """
<style>
@media (max-width: 640px) {
    .st-key-player_comparison_expander,
    .st-key-player_comparison_expander > div,
    .st-key-player_comparison_expander [data-testid="stExpanderDetails"] {
        padding-bottom: 5.25rem !important;
    }
    /* Keep the page comfortably inside the phone viewport. */
    div[data-testid="stMainBlockContainer"] {
        padding-left: 0.65rem !important;
        padding-right: 0.65rem !important;
    }

    /* Metric rows become a compact 2x2 grid instead of four narrow cards. */
    div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) {
        flex-wrap: wrap !important;
        gap: 0.45rem !important;
    }
    div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"])
    > div[data-testid="stColumn"] {
        flex: 1 1 calc(50% - 0.3rem) !important;
        width: calc(50% - 0.3rem) !important;
        min-width: calc(50% - 0.3rem) !important;
    }
    div[data-testid="stMetric"] {
        padding: 0.45rem 0.55rem !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.70rem !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.05rem !important;
    }

    /* Four position selectors become two columns per row on phones. */
    .st-key-transfer_squad_position_grid div[data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 0.45rem !important;
    }
    .st-key-transfer_squad_position_grid div[data-testid="stHorizontalBlock"]
    > div[data-testid="stColumn"] {
        flex: 1 1 calc(50% - 0.3rem) !important;
        width: calc(50% - 0.3rem) !important;
        min-width: calc(50% - 0.3rem) !important;
    }

    /* Keep controls compact and prevent long select labels from widening the page. */
    div[data-baseweb="select"] > div,
    div[data-testid="stSelectbox"] > div,
    div[data-testid="stMultiSelect"] > div {
        min-width: 0 !important;
        max-width: 100% !important;
    }

    /* Tabs remain one row and can be swiped if the browser is exceptionally narrow. */
    div[data-baseweb="tab-list"] {
        overflow-x: auto !important;
        scrollbar-width: none;
        white-space: nowrap;
    }
    div[data-baseweb="tab-list"]::-webkit-scrollbar { display: none; }
}
</style>
""",
    unsafe_allow_html=True,
)


# Mobile/desktop table shells are rendered separately so phone layouts do not
# inherit a fixed-height iframe. This CSS is loaded before any tables are drawn,
# preventing the desktop table from flashing on phones during page refresh.
st.markdown(
    r"""
<style>
/* Mobile now uses the same sortable TABLE renderer as desktop.
   The old phone card renderer remains in the file for safety, but is hidden. */
[class*="st-key-transfer_mobile_table_"] { display: none !important; }

@media (max-width: 640px) {
    [class*="st-key-transfer_desktop_table_"] {
        display: block !important;
        width: 100% !important;
        min-width: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    [class*="st-key-transfer_mobile_table_"] {
        display: none !important;
    }

    [class*="st-key-transfer_desktop_table_"] .transfer-table-scroll {
        width: 100% !important;
        max-width: 100% !important;
        max-height: min(390px, 52dvh) !important;
        overflow-x: auto !important;
        overflow-y: auto !important;
        -webkit-overflow-scrolling: touch !important;
        overscroll-behavior: contain !important;
        scrollbar-gutter: stable !important;
    }

    [class*="st-key-transfer_desktop_table_"] table.neo-table {
        width: max-content !important;
        min-width: 760px !important;
        table-layout: auto !important;
        font-size: 0.70rem !important;
    }

    [class*="st-key-transfer_desktop_table_"] table.neo-table th,
    [class*="st-key-transfer_desktop_table_"] table.neo-table td {
        padding: 6px 8px !important;
        white-space: nowrap !important;
    }

    [class*="st-key-transfer_desktop_table_"] table.neo-table th:first-child,
    [class*="st-key-transfer_desktop_table_"] table.neo-table td:first-child {
        min-width: 104px !important;
    }

    /* Keep the sort controls compact above the mobile table. */
    [class*="st-key-transfer_desktop_table_"] div[data-testid="stHorizontalBlock"] {
        gap: 0.35rem !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


# ==============================================================================
# BASIC HELPERS
# ==============================================================================
POS_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
POS_LIMITS = {1: 2, 2: 5, 3: 5, 4: 3}


def clean_string(value):
    if value is None:
        return ""
    value = unicodedata.normalize("NFD", str(value)).encode("ascii", "ignore").decode("utf-8")
    return " ".join(
        value.lower()
        .replace("_", " ")
        .replace("-", " ")
        .replace("&", "and")
        .split()
    )


def player_key(player):
    pid = player.get("id")
    if pid is not None:
        return str(pid)
    return f"{clean_string(player.get('web_name'))}|{clean_string(player.get('team_name'))}"


def resolve_team_handoff_players(payload, players):
    """
    Resolve a squad exported from Team against the latest prediction player pool.

    Stable numeric IDs are preferred. Name + team + position is only a fallback
    for older snapshots where an ID may be absent.
    """
    if not isinstance(payload, dict):
        return []

    by_id = {
        str(p.get("id")): p
        for p in players
        if p.get("id") is not None
    }

    resolved = []
    seen = set()

    for pid in payload.get("player_ids", []) or []:
        p = by_id.get(str(pid))
        if p is not None and player_key(p) not in seen:
            resolved.append(p)
            seen.add(player_key(p))

    # Fallback only for any players not resolved by ID.
    for item in payload.get("player_fallbacks", []) or []:
        if len(resolved) >= 15:
            break

        target_name = clean_string(item.get("web_name"))
        target_team = clean_string(item.get("team_name"))
        target_pos = item.get("element_type")

        for p in players:
            if player_key(p) in seen:
                continue
            if clean_string(p.get("web_name")) != target_name:
                continue
            if clean_string(p.get("team_name")) != target_team:
                continue
            if target_pos is not None and get_position_id(p) != int(target_pos):
                continue

            resolved.append(p)
            seen.add(player_key(p))
            break

    return resolved


def get_position_id(player):
    raw = player.get("element_type", player.get("position"))
    if isinstance(raw, str):
        raw = raw.upper()
        reverse = {"GKP": 1, "GK": 1, "DEF": 2, "MID": 3, "FWD": 4}
        return reverse.get(raw, 3)
    try:
        return int(raw)
    except Exception:
        return 3


def get_cost_m(player):
    # Only owned copies carry sale proceeds. Pool entries (including rebuys)
    # always retain their full purchase cost.
    if player.get("_sell_tenths") is not None:
        return player["_sell_tenths"] / 10.0
    if player.get("now_cost_m") is not None:
        try:
            return float(player.get("now_cost_m"))
        except Exception:
            pass
    try:
        val = float(player.get("now_cost", 0) or 0)
        return val / 10.0 if val > 20 else val
    except Exception:
        return 0.0


def get_selected_percent(player):
    try:
        return float(player.get("selected_by_percent", 0.0) or 0.0)
    except Exception:
        return 0.0


def get_expected_minutes(player):
    try:
        return float(player.get("expected_minutes", 90.0) or 0.0)
    except Exception:
        return 0.0


def player_gw_xp(player, gw, optimizer=False):
    key = f"GW{int(gw)}"
    map_key = "optimizer_xp_by_gw" if optimizer else "predicted_xp_by_gw"
    xp_map = player.get(map_key, {}) or {}
    if key in xp_map:
        try:
            return max(0.0, float(xp_map[key] or 0.0))
        except Exception:
            pass

    fallback = player.get("optimizer_xP" if optimizer else "predicted_xP")
    if fallback is None:
        fallback = player.get("predicted_points", 0.0)
    try:
        return max(0.0, float(fallback or 0.0))
    except Exception:
        return 0.0


# Keep Transfer route-preview XI selection aligned with Team's main optimizer.
# This is decision-only and does not alter player xP or transfer recommendations.
_ROLE_RELIABLE_MINUTES_PER_COMPLETED_GW = 65.0
_ROLE_RELIABILITY_FLOOR = 0.68
_ROLE_START_SHARE = 0.65
_ROLE_MINUTES_SHARE = 0.35
_ROLE_EVIDENCE_DECAY_PER_FUTURE_GW = 0.25
_ROLE_EVIDENCE_MIN_FUTURE_WEIGHT = 0.10


def transfer_team_role_reliability_multiplier(player, gw, target_gws):
    """Exact Team-page live-role reliability logic for route-preview XI selection."""
    target_gws = list(target_gws or [])
    if not target_gws:
        return 1.0

    first_gw = int(target_gws[0])
    if first_gw <= 1:
        return 1.0

    completed_gws = max(1, first_gw - 1)

    try:
        live_minutes = max(0.0, float(player.get("minutes", 0.0) or 0.0))
    except (TypeError, ValueError):
        live_minutes = 0.0

    try:
        live_starts = max(0.0, float(player.get("starts", 0.0) or 0.0))
    except (TypeError, ValueError):
        live_starts = 0.0

    minute_target = _ROLE_RELIABLE_MINUTES_PER_COMPLETED_GW * completed_gws
    start_target = float(completed_gws)

    minute_rate = min(1.0, live_minutes / max(minute_target, 1.0))
    start_rate = min(1.0, live_starts / max(start_target, 1.0))

    role_evidence = (
        _ROLE_START_SHARE * start_rate
        + _ROLE_MINUTES_SHARE * minute_rate
    )

    immediate_multiplier = (
        _ROLE_RELIABILITY_FLOOR
        + (1.0 - _ROLE_RELIABILITY_FLOOR) * role_evidence
    )

    future_distance = max(0, int(gw) - first_gw)
    evidence_weight = max(
        _ROLE_EVIDENCE_MIN_FUTURE_WEIGHT,
        1.0 - _ROLE_EVIDENCE_DECAY_PER_FUTURE_GW * future_distance,
    )

    return 1.0 - evidence_weight * (1.0 - immediate_multiplier)


def team_aligned_decision_xp(player, gw, target_gws):
    """Team-equivalent Stage-2 decision xP; displayed canonical xP is unchanged."""
    base = player_gw_xp(player, gw, optimizer=True)
    return (
        base * transfer_team_role_reliability_multiplier(player, gw, target_gws)
        + close_call_secondary_bonus(player, base, gw=gw, target_gws=target_gws)
        + horizon_fixture_robustness_adjustment(player, gw, target_gws)
    )


def transfer_team_bench_insurance_weight(player):
    """Exact Team-page bench insurance weight."""
    try:
        availability = float(player.get("availability_multiplier", 1.0) or 0.0)
    except (TypeError, ValueError):
        availability = 1.0
    availability = max(0.0, min(1.0, availability))
    pos = get_position_id(player)
    base = 0.005 if pos == 1 else 0.02
    return base * availability


def transfer_team_bench_budget_rebate(player):
    """One-GW starter rebate from Team's bench-budget-efficiency objective."""
    cheap_baseline_m = {1: 4.0, 2: 4.0, 3: 4.5, 4: 4.5}
    bench_budget_penalty_per_m = 0.60
    pos = get_position_id(player)
    cost_m = get_cost_m(player)
    excess_cost_m = max(0.0, cost_m - cheap_baseline_m.get(pos, 4.5))
    return bench_budget_penalty_per_m * excess_cost_m


def transfer_team_starter_objective(player, gw, target_gws):
    """Starter-variable contribution used by Team's fixed-squad MILP objective."""
    xp = team_aligned_decision_xp(player, gw, target_gws)
    bench_w = transfer_team_bench_insurance_weight(player)
    return xp * (1.0 - bench_w) + transfer_team_bench_budget_rebate(player)


def fixture_fdr(player, gw):
    """
    Transfer-side fixture difficulty.

    Prefer the player model's prediction-safe EFFECTIVE/DYNAMIC FDR for that GW,
    because it already blends the official FPL prior with our Dynamic FDR state.
    Fall back to official FPL FDR for backwards compatibility.
    """
    key = f"GW{int(gw)}"

    dynamic_map = player.get("dynamic_opponent_fdr_by_gw", {}) or {}
    if key in dynamic_map:
        try:
            return float(dynamic_map[key])
        except Exception:
            pass

    fix = (player.get("upcoming_fixtures", {}) or {}).get(key, {}) or {}
    raw = fix.get(
        "team_fdr",
        fix.get("fdr", player.get("team_fdr", player.get("fdr", 3.0))),
    )
    try:
        return float(raw)
    except Exception:
        return 3.0


def fixture_label(player, gw):
    fix = (player.get("upcoming_fixtures", {}) or {}).get(f"GW{int(gw)}", {}) or {}
    opp = (
        fix.get("opponent_display")
        or player.get("opponent_team")
        or "N/A"
    )
    return str(opp)


def availability_ok(player):
    status = str(player.get("availability_label", player.get("status", "AVAILABLE")) or "").upper()
    try:
        mult = float(player.get("availability_multiplier", 1.0) or 0.0)
    except Exception:
        mult = 1.0
    return status not in {"OUT", "I", "S", "U", "N"} and mult > 0.0



def transfer_availability_detail(player):
    """
    Resolve availability from the same prediction/FPL fields used by App.

    Returns:
        display_label, colour_group, chance, news
    """
    raw_status = str(player.get("status", "") or "").strip().lower()
    label = str(player.get("availability_label", "") or "").strip().upper()

    chance_value = player.get("availability_chance")
    if chance_value is None:
        chance_value = player.get("chance_of_playing_next_round")
    if chance_value is None:
        chance_value = player.get("chance_of_playing_this_round")

    try:
        chance = float(chance_value) if chance_value is not None else 100.0
    except Exception:
        chance = 100.0

    try:
        multiplier = float(player.get("availability_multiplier", 1.0) or 0.0)
    except Exception:
        multiplier = 1.0

    news = str(player.get("news", "") or "").strip()

    out_codes = {"i", "s", "u", "n"}
    if (
        label == "OUT"
        or raw_status in out_codes
        or multiplier <= 0
        or chance <= 0
    ):
        return "OUT", "out", 0.0, news

    if chance < 100:
        return f"{int(round(chance))}%", "flagged", chance, news

    if label and label not in {"AVAILABLE", "A"}:
        return label, "flagged", chance, news

    if raw_status and raw_status != "a":
        return raw_status.upper(), "flagged", chance, news

    return "AVAILABLE", "available", 100.0, news


def transfer_availability_display(player):
    return transfer_availability_detail(player)[0]



# Request-local memoization. Streamlit reruns this module when inputs change, so
# these caches are automatically refreshed for a new squad/horizon while avoiding
# thousands of repeated horizon calculations inside one route build.
_HORIZON_WEIGHT_CACHE = {}
_WEIGHTED_XP_CACHE = {}
_AVG_FDR_CACHE = {}
_OPPORTUNITY_CACHE = {}
_SELL_URGENCY_CACHE = {}
_TRANSFER_OUT_PRIORITY_CACHE = {}
_ROUTE_TEAM_TARGET_CACHE = {}
# Page-run local: never shared between users or retained across prediction
# refreshes. Keep the original player objects alive for identity-based keys.
_WEEKLY_LINEUP_CACHE = {}
TRANSFER_ROUTE_POLICY_VERSION = "bench_quality_v9"


def _transfer_terminal_retention(horizon_len):
    """Relative weight of the last GW versus the first for transfer planning."""
    n = max(1, int(horizon_len or 1))
    if n <= 1: return 1.00
    if n <= 3: return 0.82
    if n <= 5: return 0.68
    if n <= 8: return 0.55
    if n <= 10: return 0.48
    if n <= 15: return 0.35
    if n <= 19: return 0.30
    return 0.25


def horizon_weights(gws):
    gws = tuple(gws)
    if gws in _HORIZON_WEIGHT_CACHE:
        return _HORIZON_WEIGHT_CACHE[gws]
    if not gws:
        return {}
    if len(gws) == 1:
        result = {gws[0]: 1.0}
        _HORIZON_WEIGHT_CACHE[gws] = result
        return result

    # Receding-horizon discount: the current fixture matters much more than
    # distant forecasts because the pipeline will be rerun after each GW.
    terminal_retention = _transfer_terminal_retention(len(gws))
    decay = terminal_retention ** (1.0 / max(len(gws) - 1, 1))
    raw = {gw: decay ** i for i, gw in enumerate(gws)}
    mean = sum(raw.values()) / len(raw)
    result = {gw: w / mean for gw, w in raw.items()}
    _HORIZON_WEIGHT_CACHE[gws] = result
    return result


def weighted_horizon_xp(player, gws):
    gws = tuple(gws)
    key = (player_key(player), gws)
    if key in _WEIGHTED_XP_CACHE:
        return _WEIGHTED_XP_CACHE[key]
    weights = horizon_weights(gws)
    value = sum(player_gw_xp(player, gw) * weights.get(gw, 1.0) for gw in gws)
    _WEIGHTED_XP_CACHE[key] = value
    return value


def team_aligned_horizon_score(player, gws):
    """Decision-only horizon score matching Team Stage 2; not displayed as xP."""
    gws = list(gws or [])
    if not gws:
        return 0.0
    weights = horizon_weights(tuple(gws))
    return sum(
        team_aligned_decision_xp(player, gw, gws) * weights.get(gw, 1.0)
        for gw in gws
    )


def avg_fdr(player, gws):
    gws = tuple(gws)
    key = (player_key(player), gws)
    if key in _AVG_FDR_CACHE:
        return _AVG_FDR_CACHE[key]
    vals = [fixture_fdr(player, gw) for gw in gws]
    value = sum(vals) / max(len(vals), 1)
    _AVG_FDR_CACHE[key] = value
    return value


def form_score(player):
    """
    Live form where available. Before live 26/27 evidence exists, this naturally
    contributes little and fixtures/xP carry more of the ranking.
    """
    try:
        form = float(player.get("form", 0.0) or 0.0)
    except Exception:
        form = 0.0

    try:
        recent_xg = float(player.get("recent_xg_per_90", 0.0) or 0.0)
    except Exception:
        recent_xg = 0.0

    try:
        recent_xa = float(player.get("recent_xa_per_90", 0.0) or 0.0)
    except Exception:
        recent_xa = 0.0

    return form + 2.0 * recent_xg + 1.5 * recent_xa


def opportunity_score(player, gws):
    """
    Universal ranking score for browse cards:
      projected xP + form + fixture friendliness + expected minutes.
    """
    gws = tuple(gws)
    if not gws:
        return 0.0
    key = (player_key(player), gws)
    if key in _OPPORTUNITY_CACHE:
        return _OPPORTUNITY_CACHE[key]

    avg_xp = sum(player_gw_xp(player, gw) for gw in gws) / len(gws)
    fdr = avg_fdr(player, gws)
    fixture_bonus = (3.0 - fdr) * 0.18
    minutes_bonus = (min(90.0, get_expected_minutes(player)) / 90.0) * 0.25
    value = avg_xp + 0.18 * form_score(player) + fixture_bonus + minutes_bonus
    _OPPORTUNITY_CACHE[key] = value
    return value


def _availability_chance(player):
    """Return current official/FPL availability chance on a 0-100 scale."""
    chance_value = player.get("availability_chance")
    if chance_value is None:
        chance_value = player.get("chance_of_playing_next_round")
    if chance_value is None:
        chance_value = player.get("chance_of_playing_this_round")
    try:
        chance = float(chance_value) if chance_value is not None else 100.0
    except (TypeError, ValueError):
        chance = 100.0
    return max(0.0, min(100.0, chance))


def _latest_injury_interruption(player):
    """Detect a likely injury-shortened latest appearance, generically.

    A currently flagged player who STARTED the latest match but was withdrawn
    unusually early after having a stable recent role should not be treated as a
    normal tactical/performance short appearance. This is intentionally generic:
    no player/team names and no external-news hard-coding are used.

    Returns True only when:
      * current official availability is below 100% (or status is doubtful/injured),
      * the latest match was a start,
      * latest minutes were <= 60,
      * recent prior starts averaged at least 70 minutes.

    The signal is used only for transfer-out timing/urgency; it does not alter
    canonical xP.
    """
    history = [h for h in (player.get("current_season_history", []) or []) if isinstance(h, dict)]
    if len(history) < 2:
        return False

    history = sorted(history, key=lambda h: int(h.get("round", 0) or 0))
    latest = history[-1]

    try:
        latest_minutes = float(latest.get("minutes", 0.0) or 0.0)
    except (TypeError, ValueError):
        latest_minutes = 0.0
    latest_started = int(latest.get("starts", 0) or 0) > 0

    raw_status = str(player.get("status", "") or "").strip().lower()
    label = str(player.get("availability_label", "") or "").strip().upper()
    chance = _availability_chance(player)
    currently_flagged = (
        chance < 100.0
        or raw_status in {"d", "i", "s", "u", "n"}
        or label not in {"", "AVAILABLE", "A"}
    )
    if not currently_flagged or not latest_started or latest_minutes <= 0.0 or latest_minutes > 60.0:
        return False

    prior = history[:-1][-3:]
    prior_minutes = []
    for row in prior:
        try:
            if int(row.get("starts", 0) or 0) > 0:
                prior_minutes.append(float(row.get("minutes", 0.0) or 0.0))
        except (TypeError, ValueError):
            pass
    if not prior_minutes:
        return False

    prior_avg = sum(prior_minutes) / len(prior_minutes)
    return prior_avg >= 70.0


def _latest_absence_is_availability_related(player):
    """Best-effort distinction between an injury/doubt absence and tactical benching.

    The live FPL API does not preserve historical injury status per Gameweek, so we
    only classify the *latest* 0-minute row as an availability absence when the
    player is currently flagged/doubtful/out. This prevents a current injury DNP
    from being counted simultaneously as a form blank, a benching and an injury.
    """
    history = [h for h in (player.get("current_season_history", []) or []) if isinstance(h, dict)]
    if not history:
        return False
    latest = max(history, key=lambda h: int(h.get("round", 0) or 0))
    try:
        latest_minutes = float(latest.get("minutes", 0.0) or 0.0)
    except (TypeError, ValueError):
        latest_minutes = 0.0
    if latest_minutes > 0.0:
        return False

    raw_status = str(player.get("status", "") or "").strip().lower()
    label = str(player.get("availability_label", "") or "").strip().upper()
    chance = _availability_chance(player)
    return (
        chance < 100.0
        or raw_status in {"d", "i", "s", "u", "n"}
        or label not in {"", "AVAILABLE", "A"}
    )


def _conditional_expected_minutes(player):
    """Estimate minutes *if available* so injury probability is not double-counted.

    Prediction data may already multiply expected minutes by availability chance.
    For a currently flagged player with a credible chance of playing, divide that
    probability back out for role assessment only. Player xP remains untouched.
    """
    try:
        expected = max(0.0, float(get_expected_minutes(player) or 0.0))
    except (TypeError, ValueError):
        expected = 0.0
    chance = _availability_chance(player)
    if 50.0 <= chance < 100.0:
        expected = min(90.0, expected / max(chance / 100.0, 0.50))
    return expected


def sell_urgency_score(player):
    """Bounded transfer-out urgency for owned players.

    Role deterioration and true availability risk matter, but a short injury DNP
    must not be triple-counted as: injury + tactical benching + poor form.  The
    latest 0-minute row is therefore treated as an availability absence when the
    live FPL fields show the player is currently flagged.
    """
    key = player_key(player)
    if key in _SELL_URGENCY_CACHE:
        return _SELL_URGENCY_CACHE[key]

    urgency = 0.0
    chance = _availability_chance(player)
    availability_absence = _latest_absence_is_availability_related(player)
    injury_interruption = _latest_injury_interruption(player)

    # Assess the underlying role conditional on being fit. This avoids treating a
    # 75%-available nailed starter as a 60-minute rotation player merely because
    # availability has already reduced his projected minutes.
    role_minutes = _conditional_expected_minutes(player)
    if role_minutes < 82.0:
        urgency += min(0.75, max(0.0, (82.0 - role_minutes) / 37.0) * 0.75)

    history = [h for h in (player.get("current_season_history", []) or []) if isinstance(h, dict)]
    if history:
        history = sorted(history, key=lambda h: int(h.get("round", 0) or 0))
        latest = history[-1]
        latest_started = int(latest.get("starts", 0) or 0) > 0
        latest_minutes = float(latest.get("minutes", 0.0) or 0.0)

        # Only treat a non-start/short cameo as role deterioration when the latest
        # row is not explained by a current availability flag.
        if not availability_absence:
            if not latest_started:
                urgency += 0.70
                if latest_minutes < 30.0:
                    urgency += 0.20

            if len(history) >= 2:
                prior = history[:-1][-2:]
                prior_minutes = [float(h.get("minutes", 0.0) or 0.0) for h in prior]
                prior_avg = sum(prior_minutes) / max(len(prior_minutes), 1)
                if prior_avg >= 60.0 and latest_minutes <= prior_avg - 25.0:
                    urgency += 0.20

    # Availability is its own signal. A plain 75% flag is still only a caution.
    # But when that flag follows an unusually early STARTED appearance after a
    # stable role, there is direct evidence that the availability issue affected
    # match time. Give that a meaningful transfer-timing penalty.
    if chance < 100.0:
        urgency += (100.0 - chance) / 100.0 * 1.20

    if injury_interruption:
        # 0.95 at 75% availability; rises modestly as official availability falls.
        # This is strong enough to move an injury-interrupted asset up the sell
        # queue, but remains below the 1.50 urgency cap and is not an automatic sale.
        urgency += 0.85 + 0.40 * ((100.0 - chance) / 100.0)

    try:
        live_minutes = float(player.get("minutes", 0.0) or 0.0)
        form = float(player.get("form", 0.0) or 0.0)
    except Exception:
        live_minutes = 0.0
        form = 0.0

    if live_minutes >= 180.0 and form < 2.0:
        urgency += min(0.20, (2.0 - max(0.0, form)) * 0.10)

    value = min(1.50, max(0.0, urgency))
    _SELL_URGENCY_CACHE[key] = value
    return value


def recent_points_profile(player, window=4):
    """Return recent *performance* diagnostics for transfer decisions.

    A current injury/doubt DNP is not a performance blank.  It is handled by the
    availability branch above.  Tactical/selection DNPs remain relevant because
    they indicate role risk.  The last-two total implements the generic rule that
    <=4 points across the last two meaningful participations is a concern.

    Returns:
        weighted_avg_points, blank_rate, consecutive_blanks, sample_size,
        last_two_points_total
    """
    history = [h for h in (player.get("current_season_history", []) or []) if isinstance(h, dict)]
    if not history:
        return 0.0, 0.0, 0, 0, None

    history = sorted(history, key=lambda h: int(h.get("round", 0) or 0))
    availability_absence = _latest_absence_is_availability_related(player)
    injury_interruption = _latest_injury_interruption(player)

    rows = []
    for idx, h in enumerate(history):
        try:
            mins = float(h.get("minutes", 0.0) or 0.0)
        except (TypeError, ValueError):
            mins = 0.0
        is_latest = idx == len(history) - 1
        if is_latest and (
            (availability_absence and mins <= 0.0)
            or injury_interruption
        ):
            # Do not score an injury-shortened match as a normal performance blank.
            # The availability/injury-interruption branch already handles its risk.
            continue
        rows.append(h)

    if not rows:
        return 0.0, 0.0, 0, 0, None

    rows = rows[-max(1, int(window)):]
    points = []
    for h in rows:
        try:
            points.append(float(h.get("total_points", 0.0) or 0.0))
        except (TypeError, ValueError):
            points.append(0.0)

    weights = [1.0 + 0.30 * i for i in range(len(points))]
    weighted_avg = sum(v * w for v, w in zip(points, weights)) / max(sum(weights), 1e-9)

    blanks = [1 if v <= 2.0 else 0 for v in points]
    blank_rate = sum(blanks) / max(len(blanks), 1)

    consecutive = 0
    for v in reversed(points):
        if v <= 2.0:
            consecutive += 1
        else:
            break

    # Last two meaningful participations: a short cameo counts because it is real
    # evidence of role/performance; a current injury DNP has already been removed.
    participated = []
    for h in rows:
        try:
            mins = float(h.get("minutes", 0.0) or 0.0)
            pts = float(h.get("total_points", 0.0) or 0.0)
        except (TypeError, ValueError):
            mins, pts = 0.0, 0.0
        if mins > 0.0:
            participated.append(pts)
    last_two_total = sum(participated[-2:]) if len(participated) >= 2 else None

    return float(weighted_avg), float(blank_rate), int(consecutive), len(points), last_two_total


def near_term_green_fixture_count(player, gws, window=5, green_threshold=2.5):
    """Count favourable fixtures using effective Dynamic/FPL FDR."""
    near_gws = list(gws or [])[:max(1, int(window))]
    return sum(1 for gw in near_gws if fixture_fdr(player, gw) <= float(green_threshold))


def transfer_out_priority_score(player, gws):
    """Generic priority for choosing which owned player should be sold first.

    Priority now distinguishes performance failure, role loss, temporary injury,
    and a currently flagged injury-shortened latest start. It combines
    role/availability urgency, recent actual output, the user's two-GW
    <=4-point rule, FPL form, and near-term fixture protection. It does not alter xP.
    """
    gws = tuple(gws or [])
    key = (player_key(player), gws)
    if key in _TRANSFER_OUT_PRIORITY_CACHE:
        return _TRANSFER_OUT_PRIORITY_CACHE[key]

    urgency = float(sell_urgency_score(player) or 0.0)
    recent_avg, blank_rate, consecutive_blanks, sample_n, last_two_total = recent_points_profile(player, window=4)
    sample = min(1.0, sample_n / 3.0)

    weak_form_signal = min(1.0, max(0.0, (3.0 - recent_avg) / 3.0))
    weak_form_credit = 0.85 * sample * weak_form_signal
    blank_credit = 0.65 * sample * blank_rate
    consecutive_credit = 0.18 * max(0, min(3, consecutive_blanks) - 1)

    # Two-GW rule: <=4 total across the last two actual participations is a clear
    # concern. Above 4 receives no sell penalty from this rule.
    two_gw_credit = 0.0
    if last_two_total is not None and last_two_total <= 4.0:
        two_gw_credit = 0.45 + 0.35 * max(0.0, min(1.0, (4.0 - last_two_total) / 4.0))

    try:
        fpl_form = max(0.0, float(player.get("form", 0.0) or 0.0))
    except (TypeError, ValueError):
        fpl_form = 0.0

    # Strong official FPL form is corroborating hold evidence. It cannot protect a
    # genuinely lost role because role/availability urgency remains separate.
    form_hold = 0.0
    if sample_n >= 3 and fpl_form >= 4.0:
        form_hold = min(0.65, 0.20 + 0.15 * (fpl_form - 4.0))

    green_count = near_term_green_fixture_count(player, gws, window=5) if gws else 0
    role_minutes = _conditional_expected_minutes(player)
    role_for_fixture_hold = min(1.0, max(0.0, (role_minutes - 55.0) / 25.0))
    fixture_hold = 0.0
    if green_count >= 2:
        fixture_hold = (0.40 + 0.10 * min(2, green_count - 2)) * role_for_fixture_hold

    # Temporary-doubt protection: a currently 75%+ player who had a stable role,
    # strong form and >4 points across his last two participations should normally
    # be monitored rather than pushed to the front of the sell queue.
    chance = _availability_chance(player)
    transient_doubt_hold = 0.0
    if (
        _latest_absence_is_availability_related(player)
        and chance >= 75.0
        and role_minutes >= 75.0
        and fpl_form >= 4.0
        and last_two_total is not None
        and last_two_total > 4.0
    ):
        transient_doubt_hold = 0.85

    raw = (
        urgency
        + weak_form_credit
        + blank_credit
        + consecutive_credit
        + two_gw_credit
        - form_hold
        - fixture_hold
        - transient_doubt_hold
    )
    value = min(3.0, max(0.0, raw))
    _TRANSFER_OUT_PRIORITY_CACHE[key] = value
    return value


# ============================================================================== 
# OWNED-ASSET HOLD QUALITY — TRANSFER DECISION ONLY
# ============================================================================== 
def owned_hold_quality_score(player, gws):
    """Bounded resistance to selling a healthy, nailed, in-form asset with good
    near-term fixtures.

    This is deliberately a *soft* transfer-order signal, not extra player xP and
    not an ownership lock.  It exists because a receding-horizon planner should
    not rush to sell a strong owned player after one quiet Gameweek when his role,
    broader live form and immediate fixture run remain good.  A clearly superior
    replacement can still overcome the penalty normally.
    """
    gws = list(gws or [])
    if not gws:
        return 0.0

    # Only trust live-form evidence once there is a meaningful sample.
    try:
        live_minutes = max(0.0, float(player.get("minutes", 0.0) or 0.0))
        form = max(0.0, float(player.get("form", 0.0) or 0.0))
    except (TypeError, ValueError):
        live_minutes = 0.0
        form = 0.0
    sample = min(1.0, live_minutes / 360.0)

    # A nailed player deserves some patience; a rotation/availability concern does not.
    expected_minutes = max(0.0, float(get_expected_minutes(player) or 0.0))
    role_signal = min(1.0, max(0.0, (expected_minutes - 70.0) / 20.0))
    role_credit = 0.35 * role_signal

    # Reward clearly above-average live form, but keep it bounded and sample-gated.
    form_signal = min(1.0, max(0.0, (form - 3.0) / 2.0))
    form_credit = 0.65 * sample * form_signal

    # Near-term fixture quality matters more than distant fixtures for the decision
    # being made now.  Use at most the first three GWs and the model's effective FDR.
    near_gws = gws[:3]
    near_fdr = sum(fixture_fdr(player, gw) for gw in near_gws) / max(len(near_gws), 1)
    fixture_signal = min(1.0, max(0.0, (3.0 - near_fdr) / 1.25))
    fixture_credit = 0.60 * fixture_signal

    # Stable starts/minutes prevent a single low-points result from being treated as
    # a reason to churn the player.  This deliberately ignores FPL points themselves.
    stability_credit = 0.0
    history = player.get("current_season_history", []) or []
    history = [h for h in history if isinstance(h, dict)]
    if history:
        history = sorted(history, key=lambda h: int(h.get("round", 0) or 0))[-4:]
        meaningful = []
        for h in history:
            try:
                mins = float(h.get("minutes", 0.0) or 0.0)
                started = int(h.get("starts", 0) or 0) > 0
            except (TypeError, ValueError):
                mins, started = 0.0, False
            if started and mins >= 60.0:
                meaningful.append(1)
        if history:
            stability_credit = 0.40 * (len(meaningful) / len(history))

    # If the player is actually fragile, do not simultaneously give a strong hold bonus.
    urgency = sell_urgency_score(player)
    raw = role_credit + form_credit + fixture_credit + stability_credit
    raw *= max(0.0, 1.0 - min(1.0, urgency / 1.25))
    return min(2.0, max(0.0, raw))


def _best_affordable_individual_upgrade(player_out, squad, pool, bank_m, gws):
    """Cheap, display-only same-position upgrade check for the Squad Decision Board."""
    best = None
    out_key = player_key(player_out)
    # A replacement must be new to the user's squad; the board must not
    # recommend a teammate they already own (e.g. Calafiori for Gvardiol).
    owned_keys = {player_key(p) for p in squad}
    out_xp = weighted_horizon_xp(player_out, gws)
    for candidate in pool:
        if player_key(candidate) in owned_keys:
            continue
        if get_position_id(candidate) != get_position_id(player_out):
            continue
        if not availability_ok(candidate):
            continue
        if not transfer_is_legal(squad, player_out, candidate, bank_m):
            continue
        in_xp = weighted_horizon_xp(candidate, gws)
        score = in_xp + 0.08 * opportunity_score(candidate, gws)
        if best is None or score > best[0]:
            best = (score, candidate, in_xp)
    if best is None:
        return None, 0.0
    return best[1], float(best[2] - out_xp)


def squad_role_context(player, squad, gws):
    """Classify the player's FUNCTION in the owned 15, not just his quality.

    Roles are dynamic and derived from the model's own weekly XI:
      CORE XI        - starts most of the next execution window
      ROTATION       - starts some weeks
      BENCH COVER    - normally benched but has genuine playing/xP utility
      DEADSPOT       - deliberately cheap/low-utility bench enabler

    A DEADSPOT can still appear in the display SELL column, but the Transfer
    Planner should not burn a valuable FT on him while the starting XI/core has
    a more important upgrade. This preserves the XI-first squad architecture.
    """
    gws = [int(g) for g in list(gws or [])[:5]]
    if not gws:
        return {
            "role": "BENCH COVER",
            "starts": 0,
            "window": 0,
            "current_starter": False,
            "priority_weight": 0.55,
        }

    key = player_key(player)
    starts = 0
    current_starter = False

    for i, gw in enumerate(gws):
        try:
            lineup = best_gameweek_lineup(squad, gw, [gw])
            xi_keys = {player_key(p) for p in lineup.get("xi", [])}
            is_starter = key in xi_keys
        except Exception:
            is_starter = False
        starts += int(is_starter)
        if i == 0:
            current_starter = is_starter

    n = max(1, len(gws))
    exp_mins = float(_conditional_expected_minutes(player) or 0.0)
    avg_xp = sum(
        float(player_gw_xp(player, gw, optimizer=False) or 0.0) for gw in gws
    ) / n

    core_cut = max(2, int((0.60 * n) + 0.999))
    if starts >= core_cut:
        role = "CORE XI"
        weight = 1.00
    elif starts >= 1:
        role = "ROTATION"
        weight = 0.80
    elif exp_mins < 50.0 or avg_xp < 1.75:
        role = "DEADSPOT"
        weight = 0.15
    else:
        role = "BENCH COVER"
        weight = 0.75

    return {
        "role": role,
        "starts": int(starts),
        "window": int(n),
        "current_starter": bool(current_starter),
        "priority_weight": float(weight),
        "avg_xp": float(avg_xp),
        "exp_mins": float(exp_mins),
    }



def squad_decision_classification(player, squad, pool, bank_m, gws):
    """Display-only Keep/Hold/Sell classification for one owned player."""
    gws = list(gws or [])
    horizon_len = max(1, len(gws))
    horizon_xp = weighted_horizon_xp(player, gws)
    priority = transfer_out_priority_score(player, gws)
    hold_quality = owned_hold_quality_score(player, gws)
    role_minutes = _conditional_expected_minutes(player)
    chance = _availability_chance(player)
    _, _, consecutive_blanks, _, last_two_total = recent_points_profile(player, window=4)
    green_count = near_term_green_fixture_count(player, gws, window=min(5, horizon_len)) if gws else 0
    near_fdr = avg_fdr(player, gws[:min(5, horizon_len)]) if gws else 3.0
    replacement, replacement_gain = _best_affordable_individual_upgrade(
        player, squad, pool, bank_m, gws
    )
    gain_per_gw = replacement_gain / horizon_len
    role_ctx = squad_role_context(player, squad, gws)
    squad_role = role_ctx["role"]

    try:
        fpl_form = float(player.get("form", 0.0) or 0.0)
    except (TypeError, ValueError):
        fpl_form = 0.0

    status_label = transfer_availability_display(player)
    evidence = owned_transfer_evidence(player, pool, gws) if gws else {}
    fixture_hold = bool(evidence.get("fixture_hold"))
    sell = False
    sell_reason = None

    # Healthy CORE/ROTATION assets with a strong role and at least one favourable
    # near-term fixture should not be pushed into SELL by a generic composite
    # priority score alone. They can still be sold when the replacement edge is
    # materially large. This protects useful owned players without hard-coding names.
    healthy_role_fixture_shield = (
        chance >= 100.0
        and role_minutes >= 80.0
        and squad_role in {"CORE XI", "ROTATION"}
        and (green_count >= 1 or near_fdr <= 3.0)
    )
    material_upgrade = gain_per_gw >= 0.30

    # Availability policy is intentionally dynamic:
    # 75%/doubtful => MONITOR/HOLD unless other sell evidence is overwhelming.
    # Official OUT / very low chance => SELL.
    if chance <= 25.0 or status_label == "OUT":
        sell = True
        sell_reason = f"availability risk ({status_label})"
    elif role_minutes < 50.0 and gain_per_gw >= 0.10:
        sell = True
        sell_reason = f"weak role ({role_minutes:.0f} exp mins)"
    elif (
        priority >= 1.45
        and gain_per_gw >= 0.10
        and not fixture_hold
        and (not healthy_role_fixture_shield or material_upgrade)
    ):
        sell = True
        sell_reason = "form/role/fixture risk"
    elif (
        last_two_total is not None
        and last_two_total <= 4.0
        and consecutive_blanks >= 2
        and near_fdr >= 3.0
        and gain_per_gw >= 0.10
        and not fixture_hold
    ):
        sell = True
        sell_reason = f"{consecutive_blanks} straight blanks + difficult run"

    if sell:
        repl = replacement.get("web_name", "") if replacement else ""
        reason = f"Sell now: {sell_reason}."
        if repl and replacement_gain > 0:
            reason += f" {repl} projects +{replacement_gain:.1f} xP."
        return {
            "decision": "SELL", "player": player, "horizon_xp": horizon_xp,
            "reason": reason, "replacement": repl or "—",
            "replacement_gain": replacement_gain,
            "squad_role": squad_role,
            "role_context": role_ctx,
        }

    monitor_signals = []
    if chance < 100.0:
        monitor_signals.append(f"{int(round(chance))}% availability")
    if role_minutes < 75.0:
        monitor_signals.append(f"{role_minutes:.0f} exp mins")
    if last_two_total is not None and last_two_total <= 4.0:
        monitor_signals.append(f"{last_two_total:.0f} pts last 2")
    elif consecutive_blanks >= 2:
        monitor_signals.append(f"{consecutive_blanks} blanks")
    if near_fdr >= 3.45 and green_count == 0:
        monitor_signals.append("tough near fixtures")
    if gain_per_gw >= 0.12:
        monitor_signals.append("affordable upgrade close")
    if priority >= 0.70:
        monitor_signals.append("sell pressure rising")

    if monitor_signals and fixture_hold:
        reason = "Keep for the upcoming fixture. Strong season rank and favourable matchup."
        if evidence.get("matchup_reason"):
            reason = f"Keep for the upcoming fixture. {evidence['matchup_reason']}"
        return {
            "decision": "KEEP", "player": player, "horizon_xp": horizon_xp,
            "reason": reason,
            "replacement": replacement.get("web_name", "") if replacement else "—",
            "replacement_gain": replacement_gain,
            "squad_role": squad_role,
            "role_context": role_ctx,
            "fixture_hold": True,
        }

    if monitor_signals:
        return {
            "decision": "HOLD", "player": player, "horizon_xp": horizon_xp,
            "reason": "Monitor: " + ", ".join(monitor_signals[:2]) + ".",
            "replacement": replacement.get("web_name", "") if replacement else "—",
            "replacement_gain": replacement_gain,
            "squad_role": squad_role,
            "role_context": role_ctx,
        }

    keep_bits = []
    if role_minutes >= 80.0:
        keep_bits.append("secure role")
    if fpl_form >= 4.0:
        keep_bits.append("good form")
    if green_count >= 2:
        keep_bits.append(f"{green_count} favourable fixtures")
    if hold_quality >= 0.75:
        keep_bits.append("strong hold profile")
    if not keep_bits:
        keep_bits.append("solid horizon projection")

    return {
        "decision": "KEEP", "player": player, "horizon_xp": horizon_xp,
        "reason": "Keep: " + ", ".join(keep_bits[:2]) + ".",
        "replacement": replacement.get("web_name", "") if replacement else "—",
        "replacement_gain": replacement_gain,
            "squad_role": squad_role,
            "role_context": role_ctx,
    }


def _comparison_history_summary(player):
    rows = [r for r in (player.get("current_season_history", []) or []) if isinstance(r, dict)]
    rows = sorted(rows, key=lambda r: int(r.get("round", 0) or 0))
    apps = starts = 0
    minutes = points = goals = assists = xg = xa = clean_sheets = defcon = 0.0
    for r in rows:
        mins = float(r.get("minutes", 0.0) or 0.0)
        started = int(r.get("starts", 0) or 0)
        apps += 1 if mins > 0 else 0
        starts += 1 if started > 0 else 0
        minutes += mins
        points += float(r.get("total_points", 0.0) or 0.0)
        goals += float(r.get("goals_scored", 0.0) or 0.0)
        assists += float(r.get("assists", 0.0) or 0.0)
        xg += float(r.get("expected_goals", 0.0) or 0.0)
        xa += float(r.get("expected_assists", 0.0) or 0.0)
        clean_sheets += float(r.get("clean_sheets", 0.0) or 0.0)
        defcon += float(r.get("defensive_contribution", 0.0) or 0.0)
    per90 = (90.0 / minutes) if minutes > 0 else 0.0
    return {
        "apps": apps, "starts": starts,
        "minutes_per_game": minutes / apps if apps else 0.0,
        "points": points, "points_per_90": points * per90,
        "goals": goals, "assists": assists, "gi": goals + assists,
        "gi_per_90": (goals + assists) * per90,
        "xgi_per_90": (xg + xa) * per90,
        "defcon": defcon, "defcon_per_90": defcon * per90,
        "clean_sheets": clean_sheets,
    }


_FPL_TEAM_SHORT = {
    "Arsenal": "ARS",
    "Aston Villa": "AVL",
    "Bournemouth": "BOU",
    "Brentford": "BRE",
    "Brighton": "BHA",
    "Chelsea": "CHE",
    "Coventry City": "COV",
    "Crystal Palace": "CRY",
    "Everton": "EVE",
    "Fulham": "FUL",
    "Hull City": "HUL",
    "Ipswich Town": "IPS",
    "Leeds": "LEE",
    "Liverpool": "LIV",
    "Man City": "MCI",
    "Man Utd": "MUN",
    "Newcastle": "NEW",
    "Nott'm Forest": "NFO",
    "Spurs": "TOT",
    "Sunderland": "SUN",
}


def _comparison_fixture_short_label(player, gw):
    full_label = str(fixture_label(player, gw) or "—").strip()
    match = re.match(r"^(.*?)(?:\s+\(([HA])\))$", full_label)
    if match:
        team_name = match.group(1).strip()
        venue = match.group(2)
    else:
        team_name = full_label
        venue = ""
    short = _FPL_TEAM_SHORT.get(team_name)
    if not short:
        letters = [part[0] for part in re.findall(r"[A-Za-z]+", team_name) if part]
        short = "".join(letters[:3]).upper() if len(letters) >= 2 else team_name[:3].upper()
    return f"{short} ({venue})" if venue else short


def _comparison_fixture_strip(player, gws):
    gws = list(gws or [])
    pills = []
    for gw in gws[:5]:
        fdr = fixture_fdr(player, gw)
        full_label = html.escape(fixture_label(player, gw))
        label = html.escape(_comparison_fixture_short_label(player, gw))
        if fdr <= 2.5:
            bg, fg = "#16e58a", "#082718"
            border = "1px solid color-mix(in srgb,#16e58a 70%,#082718 30%)"
        elif fdr >= 3.6:
            bg, fg = "#ff2f63", "#ffffff"
            border = "1px solid color-mix(in srgb,#ff2f63 72%,#7f1737 28%)"
        else:
            bg, fg = "var(--fpl-card)", "var(--fpl-text)"
            border = "1px solid color-mix(in srgb,var(--fpl-text) 30%,transparent)"
        pills.append(
            f'<span class="pc-fixture-pill" title="{full_label}" style="background:{bg};color:{fg};border:{border};">{label}</span>'
        )
    remaining = max(0, len(gws) - 5)
    if remaining:
        pills.append(
            f'<span class="pc-fixture-pill pc-fixture-more" title="{remaining} more selected gameweeks">+{remaining}</span>'
        )
    return "".join(pills)


def planner_owned_decision_tier(player, squad, pool, bank_m, gws):
    """Return role-aware transfer priority plus the display decision label.

    Important distinction:
      - display decision = KEEP / HOLD(MONITOR) / SELL
      - transfer priority = how urgently we should spend an FT on that slot

    Rules:
      * A deliberate DEADSPOT is low priority even if its isolated player quality
        would place it in SELL.
      * A genuine BENCH COVER / ROTATION / CORE player that is SELL remains SELL.
        Being on the bench does NOT erase a real weak-slot problem.
      * A currently flagged/doubtful HOLD player gets elevated transfer priority
        (while still displaying as HOLD/MONITOR), because availability risk matters
        when choosing between otherwise similar outgoing slots.
    """
    try:
        info = squad_decision_classification(player, squad, pool, bank_m, gws)
        label = str(info.get("decision", "HOLD") or "HOLD").upper()
        role = str(info.get("squad_role", "BENCH COVER") or "BENCH COVER")
    except Exception:
        label = "HOLD"
        role = "BENCH COVER"

    base = 2 if label == "SELL" else (1 if label in {"HOLD", "MONITOR"} else 0)

    # Only a deliberate deadspot is structurally protected from transfer spend.
    if role == "DEADSPOT":
        effective = 0
    else:
        effective = base

    # A yellow/doubtful player can remain HOLD/MONITOR on the board, but should
    # outrank a healthy marginal sell candidate when we are choosing an outgoing
    # slot. This is transfer-order priority only; it does not rewrite player xP.
    try:
        chance = float(_availability_chance(player) or 100.0)
    except Exception:
        chance = 100.0

    if (
        label in {"HOLD", "MONITOR"}
        and chance < 100.0
        and role != "DEADSPOT"
    ):
        # 75% remains a monitor display state, but is a genuine repair candidate.
        # Stronger official flags naturally rise further through urgency/xP.
        effective = max(effective, 3 if chance <= 75.0 else 2)

    return int(effective), label


def render_player_comparison(player_a, player_b, gws):
    """Render a two-player comparison using metrics already in prediction data."""
    if not player_a or not player_b:
        return

    a_hist = _comparison_history_summary(player_a)
    b_hist = _comparison_history_summary(player_b)
    horizon_len = max(1, len(list(gws or [])))

    a_horizon_xp = float(weighted_horizon_xp(player_a, gws) or 0.0)
    b_horizon_xp = float(weighted_horizon_xp(player_b, gws) or 0.0)
    a_exp_mins = float(get_expected_minutes(player_a) or 0.0)
    b_exp_mins = float(get_expected_minutes(player_b) or 0.0)
    a_form = float(player_a.get("form", 0) or 0.0)
    b_form = float(player_b.get("form", 0) or 0.0)

    def fixture_outlook(player):
        values = []
        for gw in list(gws or []):
            try:
                values.append(float(fixture_fdr(player, gw)))
            except Exception:
                continue
        if not values:
            return {"avg": 3.0, "easy": 0, "hard": 0, "count": 0}
        return {
            "avg": sum(values) / len(values),
            "easy": sum(1 for value in values if value <= 2.5),
            "hard": sum(1 for value in values if value >= 3.6),
            "count": len(values),
        }

    a_fx = fixture_outlook(player_a)
    b_fx = fixture_outlook(player_b)

    def fmt(value, decimals=1):
        try:
            return f"{float(value):.{decimals}f}"
        except Exception:
            return "—"

    # label, display A, display B, numeric A, numeric B
    # The numeric values are used only for visual highlighting; the model values
    # themselves are not altered.
    rows = [
        (
            "Apps (Starts)",
            f"{a_hist['apps']} ({a_hist['starts']})",
            f"{b_hist['apps']} ({b_hist['starts']})",
            float(a_hist["apps"]) + float(a_hist["starts"]) / 100.0,
            float(b_hist["apps"]) + float(b_hist["starts"]) / 100.0,
        ),
        ("Minutes per Game", f"{a_hist['minutes_per_game']:.0f}'", f"{b_hist['minutes_per_game']:.0f}'", a_hist["minutes_per_game"], b_hist["minutes_per_game"]),
        ("GW Score", str(int(float(player_a.get('event_points', 0) or 0))), str(int(float(player_b.get('event_points', 0) or 0))), float(player_a.get('event_points', 0) or 0), float(player_b.get('event_points', 0) or 0)),
        ("Form", fmt(a_form, 1), fmt(b_form, 1), a_form, b_form),
        ("Expected Mins", fmt(a_exp_mins, 1), fmt(b_exp_mins, 1), a_exp_mins, b_exp_mins),
        ("Horizon xP", fmt(a_horizon_xp, 2), fmt(b_horizon_xp, 2), a_horizon_xp, b_horizon_xp),
        ("xP / GW", fmt(a_horizon_xp / horizon_len, 2), fmt(b_horizon_xp / horizon_len, 2), a_horizon_xp / horizon_len, b_horizon_xp / horizon_len),
        ("Points", fmt(a_hist["points"], 0), fmt(b_hist["points"], 0), a_hist["points"], b_hist["points"]),
        ("Points per 90", fmt(a_hist["points_per_90"], 2), fmt(b_hist["points_per_90"], 2), a_hist["points_per_90"], b_hist["points_per_90"]),
        ("Goals", fmt(a_hist["goals"], 0), fmt(b_hist["goals"], 0), a_hist["goals"], b_hist["goals"]),
        ("Assists", fmt(a_hist["assists"], 0), fmt(b_hist["assists"], 0), a_hist["assists"], b_hist["assists"]),
        ("Goal Involvements", fmt(a_hist["gi"], 0), fmt(b_hist["gi"], 0), a_hist["gi"], b_hist["gi"]),
        ("GI per 90", fmt(a_hist["gi_per_90"], 2), fmt(b_hist["gi_per_90"], 2), a_hist["gi_per_90"], b_hist["gi_per_90"]),
        ("xGI per 90", fmt(a_hist["xgi_per_90"], 2), fmt(b_hist["xgi_per_90"], 2), a_hist["xgi_per_90"], b_hist["xgi_per_90"]),
        ("DefCon", fmt(a_hist["defcon"], 0), fmt(b_hist["defcon"], 0), a_hist["defcon"], b_hist["defcon"]),
        ("DefCon per 90", fmt(a_hist["defcon_per_90"], 2), fmt(b_hist["defcon_per_90"], 2), a_hist["defcon_per_90"], b_hist["defcon_per_90"]),
        ("Clean Sheets", fmt(a_hist["clean_sheets"], 0), fmt(b_hist["clean_sheets"], 0), a_hist["clean_sheets"], b_hist["clean_sheets"]),
        ("Selected %", fmt(get_selected_percent(player_a), 1), fmt(get_selected_percent(player_b), 1), get_selected_percent(player_a), get_selected_percent(player_b)),
    ]

    def comparison_cell(value_text, own_value, other_value):
        cls = "pc-stat-better" if float(own_value) > float(other_value) + 1e-9 else ""
        return f'<td class="{cls}">{html.escape(str(value_text))}</td>'

    body = "".join(
        "<tr>"
        f"<th>{html.escape(label)}</th>"
        f"{comparison_cell(a_text, a_raw, b_raw)}"
        f"{comparison_cell(b_text, b_raw, a_raw)}"
        "</tr>"
        for label, a_text, b_text, a_raw, b_raw in rows
    )

    a_name_raw = str(player_a.get("web_name", "Player A"))
    b_name_raw = str(player_b.get("web_name", "Player B"))
    a_name = html.escape(a_name_raw)
    b_name = html.escape(b_name_raw)
    a_meta = f"{POS_MAP.get(get_position_id(player_a), '')} · £{get_cost_m(player_a):.1f}M · {get_selected_percent(player_a):.1f}%"
    b_meta = f"{POS_MAP.get(get_position_id(player_b), '')} · £{get_cost_m(player_b):.1f}M · {get_selected_percent(player_b):.1f}%"

    # Model verdict: xP remains primary, but close calls also expose the
    # fixture/minutes/form trade-off so the user can see WHY one player is preferred.
    xp_gap = a_horizon_xp - b_horizon_xp
    fx_gap = b_fx["avg"] - a_fx["avg"]  # positive => A has easier fixtures
    mins_gap = a_exp_mins - b_exp_mins
    form_gap = a_form - b_form

    def build_pros(player_name, is_a=True):
        pros = []
        cons = []
        own_xp, other_xp = (a_horizon_xp, b_horizon_xp) if is_a else (b_horizon_xp, a_horizon_xp)
        own_fx, other_fx = (a_fx, b_fx) if is_a else (b_fx, a_fx)
        own_mins, other_mins = (a_exp_mins, b_exp_mins) if is_a else (b_exp_mins, a_exp_mins)
        own_form, other_form = (a_form, b_form) if is_a else (b_form, a_form)

        if own_xp > other_xp + 0.05:
            pros.append(f"higher horizon xP ({own_xp:.2f} vs {other_xp:.2f})")
        elif own_xp + 0.05 < other_xp:
            cons.append(f"lower horizon xP ({own_xp:.2f} vs {other_xp:.2f})")

        if own_fx["avg"] + 0.12 < other_fx["avg"]:
            pros.append(f"easier fixture run (avg FDR {own_fx['avg']:.2f}; {own_fx['easy']} easy)")
        elif own_fx["avg"] > other_fx["avg"] + 0.12:
            cons.append(f"tougher fixture run (avg FDR {own_fx['avg']:.2f}; {own_fx['hard']} hard)")

        if own_mins > other_mins + 2.0:
            pros.append(f"safer minutes ({own_mins:.1f} vs {other_mins:.1f})")
        elif own_mins + 2.0 < other_mins:
            cons.append(f"weaker minutes ({own_mins:.1f} vs {other_mins:.1f})")

        if own_form > other_form + 1.0:
            pros.append(f"better form ({own_form:.1f} vs {other_form:.1f})")
        elif own_form + 1.0 < other_form:
            cons.append(f"weaker form ({own_form:.1f} vs {other_form:.1f})")

        if not pros:
            pros.append("no clear secondary edge")
        if not cons:
            cons.append("no major drawback versus the comparison player")
        return pros[:3], cons[:2]

    a_pros, a_cons = build_pros(a_name_raw, True)
    b_pros, b_cons = build_pros(b_name_raw, False)

    # Judge xP separation on a PER-GW basis so a normal multi-GW horizon does not
    # make a modest cumulative difference look artificially "clear".
    # A gap below 0.50 xP/GW remains a close call and can use fixture outlook,
    # expected minutes and form as secondary evidence.
    comparison_gw_count = max(1, len(gws))
    xp_gap_per_gw = xp_gap / comparison_gw_count

    if abs(xp_gap_per_gw) >= 0.50:
        winner_is_a = xp_gap > 0
        decision_basis = "clear selected-horizon xP advantage"
        verdict_strength = "clear preference"
    else:
        a_votes = 2 if xp_gap > 0.05 else 0
        b_votes = 2 if xp_gap < -0.05 else 0
        if fx_gap > 0.18:
            a_votes += 1
        elif fx_gap < -0.18:
            b_votes += 1
        if mins_gap > 2.0:
            a_votes += 1
        elif mins_gap < -2.0:
            b_votes += 1
        if form_gap > 1.0:
            a_votes += 1
        elif form_gap < -1.0:
            b_votes += 1

        if a_votes == b_votes:
            winner_is_a = xp_gap >= 0
            decision_basis = "near-even comparison; horizon xP used as the final tie-breaker"
        else:
            winner_is_a = a_votes > b_votes
            decision_basis = "close xP call resolved by fixture outlook, expected minutes and form"
        verdict_strength = "slight preference"

    winner_name = a_name_raw if winner_is_a else b_name_raw
    winner_pros = a_pros if winner_is_a else b_pros
    loser_name = b_name_raw if winner_is_a else a_name_raw
    loser_pros = b_pros if winner_is_a else a_pros
    winner_cons = a_cons if winner_is_a else b_cons

    verdict_lines = [
        f"Why: {decision_basis}.",
        f"{winner_name} advantages: {'; '.join(winner_pros)}.",
        f"Trade-off: {winner_name} — {'; '.join(winner_cons)}.",
        f"{loser_name} still offers: {'; '.join(loser_pros)}.",
    ]

    comparison_html = textwrap.dedent(
        f"""
        <style>
        .transfer-player-compare {{
            width:min(100%,860px);
            margin:0 auto;
            border-radius:18px;
            overflow:hidden;
            background:var(--fpl-card);
            box-shadow:5px 5px 14px color-mix(in srgb,var(--fpl-text) 12%,transparent),
                       -5px -5px 14px color-mix(in srgb,var(--fpl-bg) 72%,white 28%);
            border:1px solid color-mix(in srgb,var(--fpl-text) 10%,transparent);
        }}
        .transfer-player-compare .pc-head {{
            display:grid;
            grid-template-columns:34% 33% 33%;
            align-items:stretch;
            width:100%;
        }}
        .transfer-player-compare .pc-label-spacer {{grid-column:1;min-width:0;}}
        .transfer-player-compare .pc-player-a {{grid-column:2;}}
        .transfer-player-compare .pc-player-b {{grid-column:3;}}
        .transfer-player-compare .pc-player {{
            padding:10px 8px 9px;
            text-align:center;
            min-width:0;
            box-sizing:border-box;
        }}
        .transfer-player-compare .pc-player-b {{
            border-left:1px solid color-mix(in srgb,var(--fpl-text) 8%,transparent);
        }}
        .transfer-player-compare .pc-name {{
            font-size:.96rem;
            font-weight:900;
            color:var(--fpl-text);
            line-height:1.12;
        }}
        .transfer-player-compare .pc-meta {{
            font-size:.70rem;
            color:var(--fpl-muted);
            margin:2px 0 6px;
            line-height:1.15;
        }}
        .transfer-player-compare .pc-fixtures {{
            display:flex;
            gap:3px;
            justify-content:center;
            align-items:center;
            flex-wrap:nowrap;
            width:100%;
            min-width:0;
        }}
        .transfer-player-compare .pc-fixture-pill {{
            display:inline-block;
            min-width:0;
            text-align:center;
            padding:3px 5px;
            border-radius:6px;
            font-weight:800;
            font-size:.61rem;
            line-height:1.15;
            box-sizing:border-box;
            white-space:nowrap;
        }}
        .transfer-player-compare .pc-fixture-more {{
            background:color-mix(in srgb,var(--fpl-card) 82%,var(--fpl-text) 18%);
            color:var(--fpl-text);
            border:1px solid color-mix(in srgb,var(--fpl-text) 24%,transparent);
        }}
        .transfer-player-compare table {{width:100%;border-collapse:collapse;table-layout:fixed;}}
        .transfer-player-compare th,
        .transfer-player-compare td {{
            padding:4px 8px;
            border-top:1px solid color-mix(in srgb,var(--fpl-text) 9%,transparent);
            color:var(--fpl-text);
            font-size:.72rem;
            line-height:1.12;
            box-sizing:border-box;
        }}
        .transfer-player-compare th {{text-align:left;color:var(--fpl-muted);font-weight:800;}}
        .transfer-player-compare td {{text-align:center;font-weight:800;}}
        .transfer-player-compare td.pc-stat-better {{
            background:color-mix(in srgb,#16e58a 22%,var(--fpl-card) 78%);
            color:color-mix(in srgb,var(--fpl-text) 86%,#067a4a 14%);
            font-weight:900;
        }}
        .pc-model-verdict {{
            width:min(100%,860px);
            margin:10px auto 18px;
            padding:10px 14px;
            box-sizing:border-box;
            border-radius:12px;
            background:color-mix(in srgb,#16e58a 10%,var(--fpl-card) 90%);
            border:1px solid color-mix(in srgb,#16e58a 34%,var(--fpl-text) 10%);
            color:var(--fpl-text);
            font-size:.82rem;
            line-height:1.35;
        }}
        .pc-model-verdict strong {{font-weight:900;}}

        @media(max-width:640px) {{
            .transfer-player-compare {{width:100%;max-width:100%;}}
            .transfer-player-compare .pc-head {{grid-template-columns:36% 32% 32%;}}
            .transfer-player-compare .pc-player {{padding:8px 2px 7px;}}
            .transfer-player-compare .pc-name {{font-size:.82rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}
            .transfer-player-compare .pc-meta {{font-size:.54rem;margin:2px 0 5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}
            .transfer-player-compare .pc-fixtures {{
                display:grid;
                grid-template-columns:repeat(3,minmax(0,1fr));
                gap:3px 2px;
                width:100%;
                padding:0 2px;
                box-sizing:border-box;
            }}
            .transfer-player-compare .pc-fixture-pill {{
                width:100%;
                min-width:0;
                padding:3px 2px;
                font-size:.43rem;
                line-height:1.05;
                white-space:nowrap;
                overflow:visible;
                text-overflow:clip;
            }}
            .transfer-player-compare th,
            .transfer-player-compare td {{padding:6px 4px;font-size:.67rem;}}
            .pc-model-verdict {{width:100%;font-size:.72rem;padding:10px 11px;margin:10px auto 16px;}}
        }}
        </style>

        <div class="transfer-player-compare">
            <div class="pc-head">
                <div class="pc-label-spacer" aria-hidden="true"></div>
                <div class="pc-player pc-player-a">
                    <div class="pc-name">{a_name}</div>
                    <div class="pc-meta">{html.escape(a_meta)}</div>
                    <div class="pc-fixtures">{_comparison_fixture_strip(player_a, gws)}</div>
                </div>
                <div class="pc-player pc-player-b">
                    <div class="pc-name">{b_name}</div>
                    <div class="pc-meta">{html.escape(b_meta)}</div>
                    <div class="pc-fixtures">{_comparison_fixture_strip(player_b, gws)}</div>
                </div>
            </div>
            <table>
                <colgroup><col style="width:34%"><col style="width:33%"><col style="width:33%"></colgroup>
                <tbody>{body}</tbody>
            </table>
        </div>
        <div class="pc-model-verdict">
            <strong>Model preference: {html.escape(winner_name)}</strong><br>
            {"<br>".join(html.escape(line) for line in verdict_lines)}
        </div>
        """
    ).strip()
    st.markdown(comparison_html, unsafe_allow_html=True)


def available_gameweeks(players):
    gws = set()
    for p in players:
        for key in (p.get("predicted_xp_by_gw", {}) or {}).keys():
            s = str(key).upper()
            if s.startswith("GW") and s[2:].isdigit():
                gws.add(int(s[2:]))
    return sorted(gws)




def _mobile_transfer_columns(df):
    """Choose a compact, decision-useful subset for the phone card view."""
    columns = list(df.columns)

    if "Recommendation" in columns:
        preferred = [
            "GW", "Recommendation", "Transfers", "Hits", "Hit cost",
            "Projected net horizon gain", "Bank after", "FT available next GW",
        ]
    elif "Gain vs out" in columns:
        fixture_cols = [c for c in columns if str(c).endswith(" fixture")]
        gw_xp_cols = [c for c in columns if str(c).endswith(" xP") and str(c).startswith("GW")]
        preferred = [
            "Rank", "Player", "Cost", "Status", "GW Score",
            *(fixture_cols[:1]), *(gw_xp_cols[:1]), "Horizon xP", "Gain vs out",
        ]
    elif "Avg decision xP" in columns:
        preferred = [
            "Player", "Pos", "Team", "Cost", "Avg decision xP",
            "Expected mins", "Form", "Selected %", "Availability", "Avg FDR",
        ]
    else:
        gw_xp_cols = [c for c in columns if " xP" in str(c)]
        preferred = ["Player", "Pos", "Team", "Cost", *(gw_xp_cols[:2])]

    selected = []
    for col in preferred:
        if col in columns and col not in selected:
            selected.append(col)

    # Keep the default phone card compact. The full sortable table remains
    # available on desktop, while the mobile sorter can sort by every source column.
    return selected[:6] if selected else columns[:6]


def _mobile_transfer_cards_html(display_df):
    """Build a compact card list for phones without changing the desktop table."""
    if display_df is None or display_df.empty:
        return ""

    visible_cols = _mobile_transfer_columns(display_df)
    all_cols = list(display_df.columns)

    option_html = "".join(
        f'<option value="{idx}">{html.escape(str(col))}</option>'
        for idx, col in enumerate(all_cols)
    )

    cards = []
    for row_idx, (_, row) in enumerate(display_df.iterrows()):
        hidden_sort_values = "".join(
            '<span class="mobile-sort-value" '
            f'data-sort-index="{idx}">{html.escape(str(row[col]))}</span>'
            for idx, col in enumerate(all_cols)
        )

        title_col = next(
            (c for c in ("Player", "Recommendation", "GW", "Rank") if c in visible_cols),
            visible_cols[0],
        )
        title = html.escape(str(row[title_col]))

        fields = []
        for col in visible_cols:
            if col == title_col:
                continue
            value = html.escape(str(row[col]))
            label = html.escape(str(col))
            status_class = ""
            if str(col).lower() in {"status", "availability"}:
                v = str(row[col]).strip().upper()
                if v in {"OUT", "I", "S", "U", "N"}:
                    status_class = " mobile-value-out"
                elif v != "AVAILABLE":
                    status_class = " mobile-value-flagged"
            fields.append(
                '<div class="mobile-transfer-field">'
                f'<div class="mobile-transfer-label">{label}</div>'
                f'<div class="mobile-transfer-value{status_class}">{value}</div>'
                '</div>'
            )

        cards.append(
            f'<article class="mobile-transfer-card" data-orig-index="{row_idx}">'
            f'{hidden_sort_values}'
            f'<div class="mobile-transfer-card-title">{title}</div>'
            f'<div class="mobile-transfer-grid">{"".join(fields)}</div>'
            '</article>'
        )

    return (
        '<div class="mobile-transfer-view">'
        '<div class="mobile-transfer-sortbar">'
        '<label>Sort</label>'
        f'<select class="mobile-transfer-sort-select">{option_html}</select>'
        '<button type="button" class="mobile-transfer-sort-direction" '
        'data-direction="desc">↓</button>'
        '</div>'
        '<div class="mobile-transfer-card-scroll">'
        + "".join(cards)
        + '</div></div>'
    )


def _mobile_native_cards_html(display_df):
    """Render compact mobile cards in the parent Streamlit document."""
    if display_df is None or display_df.empty:
        return '<div class="mobile-transfer-card-scroll"></div>'

    visible_cols = _mobile_transfer_columns(display_df)
    cards = []

    for _, row in display_df.iterrows():
        title_col = next(
            (c for c in ("Player", "Recommendation", "GW", "Rank") if c in visible_cols),
            visible_cols[0],
        )
        title = html.escape(str(row[title_col]))
        fields = []
        for col in visible_cols:
            if col == title_col:
                continue
            raw_value = str(row[col])
            value = html.escape(raw_value)
            label = html.escape(str(col))
            status_class = ""
            if str(col).lower() in {"status", "availability"}:
                v = raw_value.strip().upper()
                if v in {"OUT", "I", "S", "U", "N"}:
                    status_class = " mobile-value-out"
                elif v != "AVAILABLE":
                    status_class = " mobile-value-flagged"
            fields.append(
                '<div class="mobile-transfer-field">'
                f'<div class="mobile-transfer-label">{label}</div>'
                f'<div class="mobile-transfer-value{status_class}">{value}</div>'
                '</div>'
            )

        cards.append(
            '<article class="mobile-transfer-card">'
            f'<div class="mobile-transfer-card-title">{title}</div>'
            f'<div class="mobile-transfer-grid">{"".join(fields)}</div>'
            '</article>'
        )

    return '<div class="mobile-transfer-card-scroll">' + "".join(cards) + '</div>'


_TRANSFER_TABLE_INSTANCE = 0


def _sort_transfer_mobile_df(df, column, descending=True):
    """Stable user-facing sort that handles currency, %, xP and plain text."""
    if column not in df.columns:
        return df

    work = df.copy()
    raw = work[column].astype(str)
    numeric = pd.to_numeric(
        raw.str.replace(r"[^0-9.\-]+", "", regex=True),
        errors="coerce",
    )
    if numeric.notna().sum() >= max(1, len(work) // 2):
        work["__mobile_sort"] = numeric
    else:
        work["__mobile_sort"] = raw.str.lower()

    work = work.sort_values(
        "__mobile_sort",
        ascending=not descending,
        kind="stable",
        na_position="last",
    ).drop(columns=["__mobile_sort"])
    return work


def _desktop_transfer_table_html(display_df):
    """Render the desktop transfer table directly in the Streamlit DOM."""
    if display_df is None or display_df.empty:
        return ""

    columns = list(display_df.columns)

    head = "".join(
        f"<th>{html.escape(str(col))}</th>"
        for col in columns
    )

    body_rows = []
    for _, row in display_df.iterrows():
        row_classes = []
        if "Player" in columns and "★ CURRENT" in str(row.get("Player", "")):
            row_classes.append("current-player-row")

        cells = []
        for col in columns:
            raw = str(row[col])
            cell_classes = []
            if str(col).lower() in {"status", "availability"}:
                status = raw.strip().upper()
                if status in {"OUT", "I", "S", "U", "N"}:
                    cell_classes.append("status-out")
                elif status != "AVAILABLE":
                    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", status)
                    pct = float(pct_match.group(1)) if pct_match else None
                    if pct is not None and pct <= 25:
                        cell_classes.append("status-out")
                    elif pct is not None and pct <= 50:
                        cell_classes.append("status-orange")
                    else:
                        cell_classes.append("status-flagged")

            class_attr = (
                f' class="{" ".join(cell_classes)}"'
                if cell_classes else ""
            )

            # Keep availability colours reliable across both light/dark themes.
            # Inline !important styles prevent general table/row theme rules from
            # washing out warning cells such as 50% or 75%.
            status_style = ""
            if "status-out" in cell_classes:
                status_style = (
                    ' style="background:#ff4b4b !important;'
                    'color:#ffffff !important;'
                    '-webkit-text-fill-color:#ffffff !important;'
                    'font-weight:900 !important;"'
                )
            elif "status-orange" in cell_classes:
                status_style = (
                    ' style="background:#ff9f1c !important;'
                    'color:#111111 !important;'
                    '-webkit-text-fill-color:#111111 !important;'
                    'font-weight:900 !important;"'
                )
            elif "status-flagged" in cell_classes:
                status_style = (
                    ' style="background:#ffd84d !important;'
                    'color:#111111 !important;'
                    '-webkit-text-fill-color:#111111 !important;'
                    'font-weight:900 !important;"'
                )

            cell_content = html.escape(raw)
            if str(col).lower() in {"status", "availability"} and cell_classes:
                # Render the warning itself as a coloured badge.  This is more
                # robust than relying on the <td> background because later
                # table/theme rules intentionally repaint row surfaces.
                if "status-out" in cell_classes:
                    badge_bg, badge_fg = "#ff4b4b", "#ffffff"
                elif "status-orange" in cell_classes:
                    badge_bg, badge_fg = "#ff9f1c", "#111111"
                else:
                    badge_bg, badge_fg = "#ffd84d", "#111111"
                cell_content = (
                    f'<span class="transfer-status-badge" '
                    f'style="display:inline-block !important;'
                    f'background:{badge_bg} !important;'
                    f'color:{badge_fg} !important;'
                    f'-webkit-text-fill-color:{badge_fg} !important;'
                    f'border:2px solid #111111 !important;'
                    f'border-radius:999px !important;'
                    f'padding:2px 8px !important;'
                    f'line-height:1.15 !important;'
                    f'font-weight:900 !important;">{html.escape(raw)}</span>'
                )

            cells.append(
                f"<td{class_attr}{status_style}>{cell_content}</td>"
            )

        row_class_attr = (
            f' class="{" ".join(row_classes)}"'
            if row_classes else ""
        )
        body_rows.append(
            f"<tr{row_class_attr}>{''.join(cells)}</tr>"
        )

    return (
        '<div class="transfer-table-scroll">'
        '<table class="neo-table transfer-native-desktop-table">'
        f"<thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def render_sortable_transfer_table(
    df,
    *,
    height=520,
    empty_message="No data available.",
    default_sort=None,
    default_desc=True,
):
    """Render Transfers tables with the same native header sorting as Predictions.

    Clicking any column header cycles through descending, ascending and the
    original/default row order. No separate sort dropdown or direction button is
    rendered. The incoming row order therefore remains the authoritative default
    (Direct Transfer Finder passes Rank order).
    """
    global _TRANSFER_TABLE_INSTANCE
    _TRANSFER_TABLE_INSTANCE += 1

    if df is None:
        st.info(empty_message)
        return
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    if df.empty:
        st.info(empty_message)
        return

    display_df = df.copy().where(pd.notna(df), "—")

    table_html = display_df.to_html(
        escape=True,
        index=False,
        classes="neo-table predictions-default-table transfer-predictions-table",
        border=0,
    )

    try:
        with open("style.css", "r", encoding="utf-8") as f:
            css_styles = f.read()
    except FileNotFoundError:
        css_styles = ""

    table_height = max(220, int(height) - 20)

    from utils.components import component_styles
    shared_table_css = component_styles()

    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700;800;900&display=swap" rel="stylesheet">
        <style>
            :root {{
                --fpl-bg: #e8e8e3;
                --fpl-card: #f7f7f2;
                --fpl-text: #111111;
                --fpl-muted: #555555;
                --fpl-border: #111111;
                --fpl-border-soft: #dfdfd7;
                --fpl-table-head: #e0e0d8;
                --fpl-accent: #ff6b00;
                --bg-color: var(--fpl-bg);
                --card-bg: var(--fpl-card);
                --text-main: var(--fpl-text);
                --border-main: var(--fpl-border);
                --accent-orange: var(--fpl-accent);
            }}

            {css_styles}

            /* Match the Predictions-page table treatment exactly: soft outer
               surface, lightly tinted header, and subtle separators rather than
               hard black row/column grid lines. Sorting mechanics stay unchanged. */
            table.neo-table.transfer-predictions-table {{
                border: 0 !important;
                border-radius: 12px !important;
                box-shadow:
                    0 4px 10px color-mix(in srgb, var(--fpl-text) 9%, transparent) !important;
                background: var(--fpl-card) !important;
                border-collapse: separate !important;
                border-spacing: 0 !important;
                overflow: hidden !important;
            }}

            table.neo-table.transfer-predictions-table thead th {{
                background:
                    color-mix(in srgb, var(--fpl-card) 91%, var(--fpl-accent) 9%) !important;
                color: var(--fpl-text) !important;
                -webkit-text-fill-color: var(--fpl-text) !important;
                border-top-width: 0 !important;
                border-left-width: 0 !important;
                border-right-width: 1px !important;
                border-bottom-width: 1px !important;
                border-style: solid !important;
                border-color:
                    color-mix(in srgb, var(--fpl-border) 18%, transparent) !important;
            }}

            table.neo-table.transfer-predictions-table tbody td,
            table.neo-table.transfer-predictions-table tbody tr:nth-child(odd) td,
            table.neo-table.transfer-predictions-table tbody tr:nth-child(even) td {{
                background: var(--fpl-card) !important;
                color: var(--fpl-text) !important;
                -webkit-text-fill-color: var(--fpl-text) !important;
                border-top-width: 0 !important;
                border-left-width: 0 !important;
                border-right-width: 1px !important;
                border-bottom-width: 1px !important;
                border-style: solid !important;
                border-color:
                    color-mix(in srgb, var(--fpl-border) 12%, transparent) !important;
            }}

            table.neo-table.transfer-predictions-table th:last-child,
            table.neo-table.transfer-predictions-table td:last-child {{
                border-right-width: 0 !important;
            }}

            table.neo-table.transfer-predictions-table tbody tr:last-child td {{
                border-bottom-width: 0 !important;
            }}

            table.neo-table.transfer-predictions-table tbody tr:hover td {{
                background:
                    color-mix(in srgb, var(--fpl-card) 95%, var(--fpl-accent) 5%) !important;
            }}

            html, body {{
                margin: 0;
                padding: 0;
                background: transparent !important;
                color: var(--fpl-text);
                font-family: "Space Grotesk", sans-serif;
            }}

            .transfer-table-scroll {{
                width: 100%;
                max-width: 100%;
                max-height: {table_height}px;
                overflow: auto;
                -webkit-overflow-scrolling: touch;
                scrollbar-gutter: stable;
                scrollbar-width: thin;
                scrollbar-color:
                    color-mix(in srgb, var(--fpl-text) 42%, var(--fpl-card))
                    color-mix(in srgb, var(--fpl-card) 88%, var(--fpl-bg));
            }}

            /* Theme-aware table scrollbars. The iframe inherits the live FP2
               theme variables from the parent page, so dark mode stays dark
               instead of falling back to the browser's white scrollbar. */
            .transfer-table-scroll::-webkit-scrollbar {{
                width: 11px;
                height: 11px;
            }}

            .transfer-table-scroll::-webkit-scrollbar-track {{
                background: color-mix(in srgb, var(--fpl-card) 88%, var(--fpl-bg));
                border-radius: 999px;
            }}

            .transfer-table-scroll::-webkit-scrollbar-thumb {{
                background: color-mix(in srgb, var(--fpl-text) 42%, var(--fpl-card));
                border: 2px solid color-mix(in srgb, var(--fpl-card) 88%, var(--fpl-bg));
                border-radius: 999px;
            }}

            .transfer-table-scroll::-webkit-scrollbar-thumb:hover {{
                background: color-mix(in srgb, var(--fpl-text) 58%, var(--fpl-card));
            }}

            .transfer-table-scroll::-webkit-scrollbar-corner {{
                background: color-mix(in srgb, var(--fpl-card) 88%, var(--fpl-bg));
            }}

            table.neo-table.transfer-predictions-table {{
                margin: 0 !important;
                width: 100% !important;
                min-width: 980px !important;
                table-layout: auto !important;
            }}

            table.neo-table.transfer-predictions-table th,
            table.neo-table.transfer-predictions-table td {{
                white-space: nowrap !important;
                overflow: visible !important;
                text-overflow: clip !important;
                vertical-align: middle !important;
            }}

            table.neo-table.transfer-predictions-table th {{
                cursor: pointer;
                user-select: none;
                position: sticky;
                top: 0;
                z-index: 10;
            }}

            table.neo-table.transfer-predictions-table th:hover {{
                background: color-mix(
                    in srgb,
                    var(--fpl-card) 84%,
                    var(--fpl-accent) 16%
                ) !important;
            }}

            .sort-icon {{
                display: inline-block;
                margin-left: 6px;
                font-size: 0.85em;
            }}

            @media (max-width: 640px) {{
                table.neo-table.transfer-predictions-table {{
                    min-width: 900px !important;
                }}
                table.neo-table.transfer-predictions-table th,
                table.neo-table.transfer-predictions-table td {{
                    font-size: 0.67rem !important;
                    padding: 6px 7px !important;
                }}
            }}
            {shared_table_css}
        </style>
    </head>
    <body>
        <div class="transfer-table-scroll">
            {table_html}
        </div>

        <script>
        document.addEventListener("DOMContentLoaded", () => {{
            const table = document.querySelector("table.neo-table.transfer-predictions-table");
            if (!table) return;

            const tbody = table.querySelector("tbody") || table;
            const rows = Array.from(tbody.querySelectorAll("tr")).filter(r => !r.querySelector("th"));
            rows.forEach((row, idx) => row.setAttribute("data-orig-index", idx));

            const headers = table.querySelectorAll("th");
            headers.forEach((headerCell, columnIndex) => {{
                headerCell.setAttribute("data-label", headerCell.innerText.trim());
                headerCell.setAttribute("data-sort-state", "0");

                headerCell.addEventListener("click", () => {{
                    const currentState = parseInt(
                        headerCell.getAttribute("data-sort-state") || "0",
                        10
                    );
                    const nextState = (currentState + 1) % 3;

                    headers.forEach(h => {{
                        h.setAttribute("data-sort-state", "0");
                        h.innerText = h.getAttribute("data-label");
                    }});

                    headerCell.setAttribute("data-sort-state", nextState.toString());
                    const baseLabel = headerCell.getAttribute("data-label");

                    if (nextState === 1) {{
                        headerCell.innerHTML = `${{baseLabel}} <span class="sort-icon">▼</span>`;
                    }} else if (nextState === 2) {{
                        headerCell.innerHTML = `${{baseLabel}} <span class="sort-icon">▲</span>`;
                    }} else {{
                        headerCell.innerText = baseLabel;
                    }}

                    const currentRows = Array.from(tbody.querySelectorAll("tr"))
                        .filter(r => !r.querySelector("th"));

                    currentRows.sort((rowA, rowB) => {{
                        if (nextState === 0) {{
                            return (
                                parseInt(rowA.getAttribute("data-orig-index"), 10) -
                                parseInt(rowB.getAttribute("data-orig-index"), 10)
                            );
                        }}

                        const cellA = rowA.children[columnIndex].innerText.trim();
                        const cellB = rowB.children[columnIndex].innerText.trim();

                        const numA = parseFloat(cellA.replace(/[^0-9.-]+/g, ""));
                        const numB = parseFloat(cellB.replace(/[^0-9.-]+/g, ""));

                        let comparison = 0;
                        if (!isNaN(numA) && !isNaN(numB)) {{
                            comparison = numA - numB;
                        }} else {{
                            comparison = cellA.localeCompare(cellB);
                        }}

                        return nextState === 1 ? -comparison : comparison;
                    }});

                    currentRows.forEach(row => tbody.appendChild(row));
                }});
            }});
        }});
        </script>

        <script>
        (() => {{
            const root = document.documentElement;
            const names = [
                "--fpl-bg",
                "--fpl-card",
                "--fpl-text",
                "--fpl-muted",
                "--fpl-border",
                "--fpl-border-soft",
                "--fpl-table-head",
                "--fpl-accent",
                "--fpl-fdr3-bg"
            ];

            function syncTheme() {{
                try {{
                    const parentRoot = window.parent.document.documentElement;
                        root.dataset.fplColorMode = parentRoot.dataset.fplColorMode || "light";
                    const cs = getComputedStyle(parentRoot);
                    for (const name of names) {{
                        const value = cs.getPropertyValue(name).trim();
                        if (value) root.style.setProperty(name, value);
                    }}
                }} catch (_) {{}}
            }}

            syncTheme();
            window.setInterval(syncTheme, 100);
        }})();
        </script>
    </body>
    </html>
    """

    with st.container(key=f"transfer_predictions_style_table_{_TRANSFER_TABLE_INSTANCE}"):
        st.iframe(full_html, height=int(height))
    # [KEYWORD: SINGLE_TRANSFER_TABLE_RENDER] The same sortable, touch-scrollable
    # iframe serves every viewport. Do not emit a second device-specific copy:
    # container visibility overrides can otherwise expose both after reruns.

def load_players():
    # Single authoritative source. Never fall back to an old numbered export,
    # otherwise Transfers can silently disagree with App/Team.
    candidates = ["fpl_predictions_latest.json"]

    data = None
    source = None
    for path in candidates:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                source = path
                break
            except Exception:
                continue

    if not isinstance(data, list):
        return [], None

    players = []
    for p in data:
        if not isinstance(p, dict):
            continue

        q = dict(p)
        q["element_type"] = get_position_id(q)
        q["now_cost_m"] = get_cost_m(q)
        q["_key"] = player_key(q)
        players.append(q)

    # Deduplicate by stable player key.
    deduped = {}
    for p in players:
        deduped[p["_key"]] = p

    return list(deduped.values()), source


# ==============================================================================
# SQUAD RULES
# ==============================================================================
def validate_squad(squad):
    if len(squad) != 15:
        return False, "Select exactly 15 players."

    counts = Counter(get_position_id(p) for p in squad)
    for pos_id, required in POS_LIMITS.items():
        if counts.get(pos_id, 0) != required:
            return False, f"Squad must contain exactly {required} {POS_MAP[pos_id]} players."

    team_counts = Counter(str(p.get("team_id", p.get("team_name"))) for p in squad)
    offenders = [team for team, n in team_counts.items() if n > 3]
    if offenders:
        return False, "Maximum 3 players from one club."

    return True, None


def transfer_is_legal(squad, player_out, player_in, bank_m):
    if get_position_id(player_out) != get_position_id(player_in):
        return False

    if player_key(player_out) == player_key(player_in):
        return False

    # A same-position swap cannot buy someone already occupying another
    # squad slot, even if budget and the three-per-club cap would allow it.
    incoming_key = player_key(player_in)
    if any(player_key(p) == incoming_key for p in squad):
        return False

    new_bank = bank_m + get_cost_m(player_out) - get_cost_m(player_in)
    if new_bank < -1e-9:
        return False

    new_squad = [
        player_in if player_key(p) == player_key(player_out) else p
        for p in squad
    ]

    team_counts = Counter(str(p.get("team_id", p.get("team_name"))) for p in new_squad)
    if any(n > 3 for n in team_counts.values()):
        return False

    return True


def apply_transfer(squad, player_out, player_in):
    return [
        player_in if player_key(p) == player_key(player_out) else p
        for p in squad
    ]


# ==============================================================================
# TRANSFER RECOMMENDATION ENGINE
# ==============================================================================

# ECONOMIC RULE FOR TRANSFERS
# ---------------------------
# Cash in the bank is NOT worth points by itself. A cheaper transfer is valuable
# only when the saved money changes what the route can actually afford later and
# therefore creates additional projected horizon xP.
#
# Affordability is already stateful: ``new_bank`` is carried into the lookahead
# and every subsequent Gameweek in ``build_transfer_route``. Consequently a
# £0.3m saving receives value naturally if it unlocks a better future transfer,
# but receives zero artificial reward if it simply remains unused in the bank.
#
# Keep this helper for diagnostics/UI compatibility; its score adjustment is
# intentionally zero.

def transfer_bank_value_adjustment(player_out, player_in):
    """Return bank change without assigning standalone utility to unused cash."""
    bank_delta = get_cost_m(player_out) - get_cost_m(player_in)
    return 0.0, bank_delta



# ==============================================================================
# CLOSE-CALL SECONDARY EVIDENCE — TRANSFER DECISION ONLY
# ==============================================================================
CLOSE_CALL_AVG_XP_MARGIN = 0.50
CLOSE_CALL_SECONDARY_MAX_BONUS = 0.45
CLOSE_CALL_PRICE_VALUE_PER_0_1M = 0.04
CLOSE_CALL_PRICE_MAX_BONUS = 0.16

def close_call_secondary_bonus(player, base_xp, gw=None, target_gws=None):
    """Exact Team Stage-2 live-evidence logic for transfer close calls.

    Canonical xP is untouched.  This score only separates near-equal options and
    deliberately uses the same returns/blanks/minutes/form evidence as Team.
    """
    try:
        base_xp = max(0.0, float(base_xp or 0.0))
    except (TypeError, ValueError):
        base_xp = 0.0
    try:
        minutes = max(0.0, float(player.get("minutes", 0.0) or 0.0))
    except (TypeError, ValueError):
        minutes = 0.0
    try:
        starts = max(0.0, float(player.get("starts", 0.0) or 0.0))
    except (TypeError, ValueError):
        starts = 0.0
    authority = min(1.0, max(minutes / 450.0, starts / 5.0))

    history = player.get("current_season_history")
    observed = returns_5 = blanks = attacking_returns = 0
    if isinstance(history, list):
        for row in history:
            if not isinstance(row, dict):
                continue
            try:
                row_minutes = float(row.get("minutes", 0.0) or 0.0)
            except (TypeError, ValueError):
                row_minutes = 0.0
            if row_minutes <= 0.0:
                continue
            observed += 1
            try:
                pts = float(row.get("total_points", 0.0) or 0.0)
            except (TypeError, ValueError):
                pts = 0.0
            if pts >= 5.0:
                returns_5 += 1
            if pts <= 2.0:
                blanks += 1
            try:
                goals = float(row.get("goals_scored", 0.0) or 0.0)
                assists = float(row.get("assists", 0.0) or 0.0)
            except (TypeError, ValueError):
                goals = assists = 0.0
            if goals > 0.0 or assists > 0.0:
                attacking_returns += 1

    if observed > 0:
        return_rate = returns_5 / observed
        blank_rate = blanks / observed
        reliability_signal = (0.55 * return_rate) + (0.45 * (1.0 - blank_rate))
        reliability_bonus = 0.50 * authority * ((reliability_signal - 0.50) * 2.0)
    else:
        reliability_bonus = 0.0

    repeat_attack_signal = min(1.0, max(0, attacking_returns - 1) / 3.0)
    repeat_attack_bonus = 0.10 * authority * repeat_attack_signal
    try:
        form = max(0.0, float(player.get("form", 0.0) or 0.0))
    except (TypeError, ValueError):
        form = 0.0
    form_signal = max(-1.0, min(1.0, (form - base_xp) / 4.0))
    form_bonus = 0.08 * authority * form_signal

    realised_bonus = 0.0
    if observed >= 4:
        try:
            total_live_points = sum(
                float(row.get('total_points', 0.0) or 0.0)
                for row in history
                if isinstance(row, dict) and float(row.get('minutes', 0.0) or 0.0) > 0.0
            )
            realised_ppg = total_live_points / max(1, observed)
            realised_signal = max(0.0, min(1.0, (realised_ppg - base_xp) / 3.0))
            sample_strength = min(1.0, observed / 6.0)
            realised_bonus = 0.25 * authority * sample_strength * realised_signal
        except (TypeError, ValueError):
            realised_bonus = 0.0

    value = reliability_bonus + repeat_attack_bonus + form_bonus + realised_bonus
    horizon_len = len(list(target_gws or []))
    if horizon_len >= 8:
        if minutes < 270.0:
            value -= 0.16 * (1.0 - (minutes / 270.0))
        elif minutes < 450.0:
            value -= 0.06 * (1.0 - ((minutes - 270.0) / 180.0))

    try:
        first_gw = min(int(x) for x in (target_gws or []))
        forecast_distance = max(0, int(gw) - first_gw) if gw is not None else 0
    except (TypeError, ValueError):
        forecast_distance = 0
    if forecast_distance >= 5:
        decay_steps = (forecast_distance - 4) / 2.0
        value *= max(0.45, 0.90 ** decay_steps)
    if 3 <= horizon_len <= 6:
        value *= 1.20

    return max(-0.25, min(0.60, value))


def horizon_fixture_robustness_adjustment(player, gw, target_gws):
    """Exact Team defensive-horizon close-call adjustment."""
    if get_position_id(player) not in (1, 2):
        return 0.0
    target_gws = list(target_gws or [])
    if not target_gws:
        return 0.0
    xg_map = player.get('projected_opponent_xg_by_gw', {}) or {}
    fixtures = player.get('upcoming_fixtures', {}) or {}
    xgs, fdrs = [], []
    for target_gw in target_gws:
        key = f"GW{target_gw}"
        try:
            xg = float(xg_map.get(key))
            if xg > 0:
                xgs.append(xg)
        except (TypeError, ValueError):
            pass
        info = fixtures.get(key, {}) if isinstance(fixtures, dict) else {}
        try:
            fdrs.append(max(1.0, min(5.0, float(info.get('team_fdr', 3.0) or 3.0))))
        except (TypeError, ValueError):
            fdrs.append(3.0)
    adjustment = 0.0
    if xgs:
        red_share = sum(1 for x in xgs if x >= 1.55) / len(xgs)
        green_share = sum(1 for x in xgs if x <= 1.05) / len(xgs)
        front = xgs[:min(4, len(xgs))]
        front_red_share = sum(1 for x in front if x >= 1.55) / max(1, len(front))
        front_severe_share = sum(1 for x in front if x >= 1.90) / max(1, len(front))
        front_avg = sum(front) / max(1, len(front))
        adjustment -= 0.10 * red_share
        adjustment -= 0.25 * front_red_share
        adjustment -= 0.12 * front_severe_share
        adjustment -= 0.15 * max(0.0, front_avg - 1.35)
        adjustment += 0.04 * green_share
    elif fdrs:
        avg_fdr = sum(fdrs) / len(fdrs)
        red_share = sum(1 for v in fdrs if v >= 4.0) / len(fdrs)
        front = fdrs[:min(4, len(fdrs))]
        front_red_share = sum(1 for v in front if v >= 4.0) / max(1, len(front))
        adjustment -= 0.10 * max(0.0, avg_fdr - 3.0)
        adjustment -= 0.12 * red_share
        adjustment -= 0.10 * front_red_share
    cs_map = player.get('fixture_cs_prob_by_gw', {}) or {}
    cs_vals = []
    for target_gw in target_gws:
        try:
            cs_vals.append(float(cs_map.get(f"GW{target_gw}")))
        except (TypeError, ValueError):
            pass
    if cs_vals:
        avg_cs = sum(cs_vals) / len(cs_vals)
        adjustment += max(-0.07, min(0.07, (avg_cs - 33.0) * 0.006))
    return max(-0.32, min(0.12, adjustment))

def _close_call_group_key(candidate):
    p = candidate.get("player", {}) or {}
    team_identity = p.get("team_name") or p.get("club") or p.get("team") or p.get("team_id") or ""
    return (get_position_id(p), clean_string(team_identity))


def apply_close_call_price_only(candidates, gws):
    """Price tie-break only within same-team, same-position close calls."""
    if not candidates:
        return candidates
    horizon_len = max(1, len(list(gws)))
    groups = {}
    for c in candidates:
        groups.setdefault(_close_call_group_key(c), []).append(c)
    for group in groups.values():
        for c in group:
            c["close_call_price_bonus"] = 0.0
        if len(group) < 2:
            continue
        best_avg = max(float(c.get("in_xp", 0.0)) / horizon_len for c in group)
        leaders = [c for c in group if abs(float(c.get("in_xp",0.0))/horizon_len - best_avg) < 1e-9]
        reference_cost = min(get_cost_m(c["player"]) for c in leaders)
        for c in group:
            avg_xp = float(c.get("in_xp", 0.0)) / horizon_len
            if best_avg - avg_xp <= CLOSE_CALL_AVG_XP_MARGIN:
                saving = max(0.0, reference_cost - get_cost_m(c["player"]))
                bonus = min(CLOSE_CALL_PRICE_MAX_BONUS, (saving / 0.1) * CLOSE_CALL_PRICE_VALUE_PER_0_1M)
                c["close_call_price_bonus"] = bonus
                c["score"] = float(c.get("score",0.0)) + bonus * horizon_len
    return candidates


def apply_close_call_rerank(candidates, gws):
    """Use 0.50 xP close-call logic only within same team and same position."""
    if not candidates:
        return candidates
    horizon_len = max(1, len(list(gws)))
    groups = {}
    for c in candidates:
        groups.setdefault(_close_call_group_key(c), []).append(c)
    for group in groups.values():
        for c in group:
            c["close_call_bonus"] = 0.0
            c["close_call_price_bonus"] = 0.0
        if len(group) < 2:
            continue
        best_avg = max(float(c.get("in_xp",0.0))/horizon_len for c in group)
        leaders = [c for c in group if abs(float(c.get("in_xp",0.0))/horizon_len - best_avg) < 1e-9]
        reference_cost = min(get_cost_m(c["player"]) for c in leaders)
        for c in group:
            avg_xp = float(c.get("in_xp",0.0))/horizon_len
            if best_avg - avg_xp > CLOSE_CALL_AVG_XP_MARGIN:
                continue
            live_bonus = close_call_secondary_bonus(c["player"], avg_xp)
            saving = max(0.0, reference_cost - get_cost_m(c["player"]))
            price_bonus = min(CLOSE_CALL_PRICE_MAX_BONUS, (saving / 0.1) * CLOSE_CALL_PRICE_VALUE_PER_0_1M)
            c["close_call_bonus"] = live_bonus
            c["close_call_price_bonus"] = price_bonus
            c["score"] = float(c.get("score",0.0)) + (live_bonus + price_bonus) * horizon_len
    return candidates


# ==============================================================================
# EXACT TEAM-OPTIMAL DESTINATION ALIGNMENT
# ==============================================================================
TEAM_TARGET_IN_BONUS_PER_GW = 0.14
TEAM_TARGET_OUT_PENALTY_PER_GW = 0.10

def _active_team_target_keys(gws):
    """Return Team's exact model-optimal 15 for this horizon and prediction snapshot.

    Team stores a horizon-indexed registry because the user can inspect GW7, GW7-11
    and GW7-19 in the same Streamlit session.  Transfers previously looked only at
    the single ``persisted_model_optimal_*`` fields, so visiting another Team horizon
    could silently replace the target and make the Transfer Planner fall back to its
    own local logic.  That was the source of contradictions such as Team keeping
    Gvardiol for GW7-19 while Transfers proposed Gvardiol -> Tarkowski.

    Prefer the exact horizon registry and verify it was produced from the currently
    loaded prediction file.  The older single-target fields remain as a compatibility
    fallback for sessions created before the registry existed.
    """
    gws = list(gws or [])
    if not gws:
        return None

    # During a multi-GW route, candidate scoring uses the *remaining* weeks
    # (GW8-GW19, GW9-GW19, ...), but destination alignment must remain anchored
    # to the ORIGINAL user-selected horizon (e.g. GW7-GW19).  Otherwise the
    # exact Team target disappears after GW7 and contradictory moves such as
    # Gvardiol -> Tarkowski can reappear in later route steps.
    root_gws = st.session_state.get("_transfer_route_root_target_gws")
    lookup_gws = list(root_gws or gws)
    start_gw, end_gw = int(lookup_gws[0]), int(lookup_gws[-1])
    if not root_gws:
        return _resolve_team_target_keys(start_gw, end_gw)
    key = (start_gw, end_gw)
    if key not in _ROUTE_TEAM_TARGET_CACHE:
        _ROUTE_TEAM_TARGET_CACHE[key] = _resolve_team_target_keys(start_gw, end_gw)
    return _ROUTE_TEAM_TARGET_CACHE[key]


def _resolve_team_target_keys(start_gw, end_gw):
    horizon_key = f"{start_gw}_{end_gw}"
    from utils.shared_team_optimizer import OPTIMIZER_POLICY_VERSION
    registry = st.session_state.get("model_optimal_targets_by_horizon", {}) or {}
    record = registry.get(horizon_key) if isinstance(registry, dict) else None

    if isinstance(record, dict):
        ids = [str(x) for x in (record.get("player_ids", []) or []) if x is not None]
        record_mtime = record.get("prediction_mtime")
        try:
            current_mtime = os.path.getmtime("fpl_predictions_latest.json")
        except OSError:
            current_mtime = None

        same_snapshot = (
            record_mtime is None
            or current_mtime is None
            or abs(float(record_mtime) - float(current_mtime)) < 1e-6
        )
        if len(ids) == 15 and same_snapshot and record.get('optimizer_policy') == OPTIMIZER_POLICY_VERSION:
            return set(ids)

    # Separate browser tabs create separate Streamlit sessions.  Use Team's
    # deterministic cross-tab registry before falling back to legacy session-only
    # state.  The registry itself rejects stale prediction snapshots.
    shared_target = load_model_optimal_target(start_gw, end_gw)
    if shared_target:
        return set(shared_target)

    # True two-way independence: Transfers may be the first page opened.  When
    # Team has not yet written this horizon to the registry, resolve the exact
    # same deterministic target with the shared Team optimizer, persist it, and
    # continue planning from the user's OWN loaded squad toward that destination.
    # This computation is horizon/snapshot specific and runs only on a cache miss.
    # [KEYWORD: RESTORED_TRANSFER_CACHE] Rebuild targets after refreshed forecasts.
    _compute_key = f"{start_gw}_{end_gw}_{OPTIMIZER_POLICY_VERSION}_{os.path.getmtime('fpl_predictions_latest.json')}"
    _attempted = st.session_state.setdefault("_transfer_target_compute_attempted", set())
    if _compute_key not in _attempted:
        _attempted.add(_compute_key)
        try:
            computed, _compute_err = compute_model_optimal_target(start_gw, end_gw)
        except Exception:
            computed, _compute_err = None, "shared target computation failed"
        if computed and not _compute_err:
            ids = [str(x) for x in (computed.get("player_ids", []) or [])]
            if len(ids) == 15 and len(set(ids)) == 15:
                save_model_optimal_target(start_gw, end_gw, ids)
                return set(ids)

    # Compatibility fallback: only valid when its horizon exactly matches.
    sig = st.session_state.get("persisted_model_optimal_horizon")
    if tuple(sig or ()) == (start_gw, end_gw):
        ids = [
            str(x)
            for x in (st.session_state.get("persisted_model_optimal_team_ids", []) or [])
            if x is not None
        ]
        if len(ids) == 15:
            return set(ids)

    return None


def _active_transfer_chip_schedule(gws):
    """Reuse Team's saved manual chip plan when it overlaps this transfer horizon."""
    gws = set(int(x) for x in (gws or []))
    strategy = st.session_state.get('manual_chip_strategy') or {}
    schedule = strategy.get('chip_schedule', {}) if isinstance(strategy, dict) else {}
    result = {}
    for gw, chip in (schedule or {}).items():
        try:
            igw = int(gw)
        except (TypeError, ValueError):
            continue
        if igw in gws and chip:
            result[igw] = str(chip)
    return result

def _same_team_same_position_close_call_prefers_out(player_out, player_in, gws):
    """Return True when a proposed sideways teammate swap should be rejected.

    The 0.50 xP close-call rule is ONLY for players from the same club and same
    position.  It compares the currently owned player against the incoming player
    using the same bounded live-evidence bonus plus a small price/flexibility
    tie-break.  This prevents spending an FT to move from a cheaper near-equivalent
    teammate to a more expensive one, while still allowing the transfer when the
    incoming player becomes clearly superior.
    """
    if get_position_id(player_out) != get_position_id(player_in):
        return False

    out_team = clean_string(
        player_out.get("team_name") or player_out.get("club")
        or player_out.get("team") or player_out.get("team_id") or ""
    )
    in_team = clean_string(
        player_in.get("team_name") or player_in.get("club")
        or player_in.get("team") or player_in.get("team_id") or ""
    )
    if not out_team or out_team != in_team:
        return False

    gws = list(gws or [])
    if not gws:
        return False

    horizon_len = max(1, len(gws))
    out_avg = weighted_horizon_xp(player_out, gws) / horizon_len
    in_avg = weighted_horizon_xp(player_in, gws) / horizon_len

    # Outside the close-call band, projected xP decides normally.
    if abs(in_avg - out_avg) > CLOSE_CALL_AVG_XP_MARGIN:
        return False

    out_live = close_call_secondary_bonus(player_out, out_avg)
    in_live = close_call_secondary_bonus(player_in, in_avg)

    out_cost = get_cost_m(player_out)
    in_cost = get_cost_m(player_in)
    price_gap = abs(in_cost - out_cost)
    price_bonus = min(
        CLOSE_CALL_PRICE_MAX_BONUS,
        (price_gap / 0.1) * CLOSE_CALL_PRICE_VALUE_PER_0_1M,
    )
    out_price = price_bonus if out_cost < in_cost else 0.0
    in_price = price_bonus if in_cost < out_cost else 0.0

    out_decision = out_avg + out_live + out_price
    in_decision = in_avg + in_live + in_price

    # Only make the sideways swap if the incoming teammate actually wins the
    # close-call decision after live evidence and flexibility are considered.
    return in_decision <= out_decision + 1e-9


# ==============================================================================
# TEAM-ALIGNED FIXED-SQUAD HORIZON OBJECTIVE
# ==============================================================================
# Transfers must not immediately dismantle a squad that Team has just declared
# optimal for the same horizon. The old transfer gain compared only the OUT and
# IN players' individual horizon xP. Team, however, optimizes the *whole 15-man
# squad*: legal XI selection each GW, normal captaincy, bench insurance, live-role
# reliability, close-call evidence and bench-budget efficiency all matter.
#
# Evaluate transfer gain as the change in that same fixed-squad objective. This
# keeps transfer sequencing path-dependent, but makes the two pages agree on what
# constitutes an improvement to a given squad.
_FIXED_SQUAD_OBJECTIVE_CACHE = {}
_TEAM_ALIGNED_PLAYER_XP_CACHE = {}


def _team_horizon_weights_for_transfers(gws):
    """Front-loaded transfer-route weighting for the fixed-squad objective."""
    gws = list(gws or [])
    if not gws:
        return {}
    n = len(gws)
    if n <= 1:
        return {gws[0]: 1.0}
    terminal_retention = _transfer_terminal_retention(n)
    decay = terminal_retention ** (1.0 / float(n - 1))
    raw = [(gw, decay ** i) for i, gw in enumerate(gws)]
    mean_w = sum(w for _, w in raw) / len(raw)
    return {gw: (w / mean_w if mean_w > 0 else 1.0) for gw, w in raw}

def _team_optimizer_player_xp(player, gw, target_gws):
    """Match Team's decision xP: role-adjusted optimizer xP + bounded live evidence."""
    target_tuple = tuple(int(x) for x in (target_gws or []))
    cache_key = (player_key(player), int(gw), target_tuple)
    if cache_key in _TEAM_ALIGNED_PLAYER_XP_CACHE:
        return _TEAM_ALIGNED_PLAYER_XP_CACHE[cache_key]

    optimizer_base = player_gw_xp(player, gw, optimizer=True)
    role_adjusted = optimizer_base * transfer_team_role_reliability_multiplier(
        player, gw, target_tuple
    )
    # Team applies this bounded evidence bonus to the unadjusted optimizer base
    # after its role-reliability layer. Keep Transfers numerically aligned with
    # that decision objective without changing displayed/predicted xP.
    value = (
        role_adjusted
        + close_call_secondary_bonus(player, optimizer_base, gw=gw, target_gws=target_tuple)
        + horizon_fixture_robustness_adjustment(player, gw, target_tuple)
    )
    _TEAM_ALIGNED_PLAYER_XP_CACHE[cache_key] = float(value)
    return float(value)

def _fixed_squad_best_gw_objective(squad, gw, target_gws, gw_weight, total_weight):
    """Best legal XI+captain objective for one GW, matching Team's MILP terms."""
    players = list(squad or [])
    by_pos = {1: [], 2: [], 3: [], 4: []}
    xp = {}
    bench_w = {}
    rebate = {}

    for p in players:
        k = player_key(p)
        xp[k] = _team_optimizer_player_xp(p, gw, target_gws)
        bench_w[k] = transfer_team_bench_insurance_weight(p)
        # Team charges a one-time luxury-bench penalty and rebates it in
        # proportion to weighted starts across the horizon.
        rebate[k] = transfer_team_bench_budget_rebate(p) * (gw_weight / max(total_weight, 1e-9))
        pos = get_position_id(p)
        if pos in by_pos:
            by_pos[pos].append(p)

    chip_schedule = _active_transfer_chip_schedule(target_gws)
    bench_boost_week = chip_schedule.get(int(gw)) == 'Bench Boost'

    # On a planned Bench Boost, all 15 score at full value just as on Team. We
    # still choose a legal XI below so captaincy comes from a starter.
    if bench_boost_week:
        base = sum(xp[player_key(p)] * gw_weight for p in players)
    else:
        base = sum(xp[player_key(p)] * gw_weight * bench_w[player_key(p)] for p in players)

    best = None
    for n_def in range(3, 6):
        for n_mid in range(2, 6):
            n_fwd = 10 - n_def - n_mid
            if not (1 <= n_fwd <= 3):
                continue
            if len(by_pos[1]) < 1 or len(by_pos[2]) < n_def or len(by_pos[3]) < n_mid or len(by_pos[4]) < n_fwd:
                continue

            # For each formation, the starter coefficient is Team's
            # (1-bench_weight)*xP plus the proportional bench-budget rebate.
            chosen = []
            for pos, count in ((1,1),(2,n_def),(3,n_mid),(4,n_fwd)):
                ranked = sorted(
                    by_pos[pos],
                    key=lambda p: (
                        xp[player_key(p)] * gw_weight * (1.0 - bench_w[player_key(p)])
                        + rebate[player_key(p)]
                    ),
                    reverse=True,
                )
                chosen.extend(ranked[:count])

            if bench_boost_week:
                starter_add = sum(rebate[player_key(p)] for p in chosen)
            else:
                starter_add = sum(
                    xp[player_key(p)] * gw_weight * (1.0 - bench_w[player_key(p)])
                    + rebate[player_key(p)]
                    for p in chosen
                )
            captain_add = max((xp[player_key(p)] * gw_weight for p in chosen), default=0.0)
            value = base + starter_add + captain_add
            if best is None or value > best:
                best = value

    return float(best if best is not None else base)

def fixed_squad_horizon_objective_raw(squad, gws):
    """Published XI + captain xP, using the same lineup selection as Team."""
    gws = tuple(int(gw) for gw in (gws or []))
    squad_sig = tuple(sorted(player_key(p) for p in (squad or [])))
    cache_key = (squad_sig, gws)
    if cache_key in _FIXED_SQUAD_OBJECTIVE_CACHE:
        return _FIXED_SQUAD_OBJECTIVE_CACHE[cache_key]
    if not gws:
        return 0.0

    # [KEYWORD: ONE_PUBLISHED_XP_ACCOUNTING] Do not reprice player xP with
    # hidden role multipliers, bench-budget deductions or a second captain
    # objective. Ownership/form/risk belong to explicit decision preferences.
    total = sum(float(best_gameweek_lineup(squad,gw,[gw])['total_xp']) for gw in gws)

    _FIXED_SQUAD_OBJECTIVE_CACHE[cache_key] = float(total)
    return float(total)

def _live_next_gw_from_player(player):
    """Best estimate of the live upcoming GW from completed history."""
    history = [
        h for h in (player.get("current_season_history", []) or [])
        if isinstance(h, dict)
    ]
    completed = []
    for h in history:
        try:
            rnd = int(h.get("round", 0) or 0)
        except Exception:
            rnd = 0
        if rnd > 0:
            completed.append(rnd)
    return (max(completed) + 1) if completed else None


def transfer_availability_risk_penalty(player, gws):
    """Transfer-decision-only persistence penalty for a currently flagged injury.

    Canonical player xP is never changed. This only adjusts the Transfer Planner's
    fixed-squad objective so a currently injured/doubtful player is not treated as
    fully healthy again from the very next simulated Gameweek.

    The live upcoming GW is assumed already availability-adjusted by the prediction
    model, so the extra penalty begins from the following GW and decays quickly.
    """
    gws = [int(gw) for gw in (gws or [])]
    if not gws:
        return 0.0

    chance = float(_availability_chance(player) or 100.0)
    if chance >= 100.0:
        return 0.0

    news = str(player.get("news", "") or "").lower()
    status = str(player.get("status", "") or "").lower()
    injury_like = (
        _latest_injury_interruption(player)
        or "injur" in news
        or status in {"d", "i", "u"}
    )

    # Plain doubts decay faster. A confirmed injury / injury-shortened appearance
    # carries more persistence because the future status is genuinely uncertain.
    deficit = max(0.0, min(1.0, (100.0 - chance) / 100.0))
    if injury_like:
        base_risk = max(deficit, 0.35)
        decay = {1: 0.75, 2: 0.45, 3: 0.20, 4: 0.08}
    else:
        base_risk = deficit
        decay = {1: 0.40, 2: 0.15, 3: 0.05}

    live_next = _live_next_gw_from_player(player)
    if live_next is None:
        live_next = min(gws)

    # Scale by likely squad-use value so bench/dead assets do not receive the same
    # risk penalty as a core starter.
    starter_share = 1.0 - float(transfer_team_bench_insurance_weight(player) or 0.0)
    starter_share = max(0.35, min(1.0, starter_share))

    penalty = 0.0
    for gw in gws:
        offset = int(gw) - int(live_next)
        if offset <= 0:
            # Upcoming-GW canonical xP already carries the live availability flag.
            continue
        factor = decay.get(offset, 0.0)
        if factor <= 0.0:
            continue
        xp = float(player_gw_xp(player, gw, optimizer=False) or 0.0)
        penalty += xp * base_risk * factor * starter_share

    return float(max(0.0, penalty))


def transfer_risk_adjusted_fixed_squad_objective(squad, gws):
    """Team-aligned squad objective minus temporary availability persistence risk."""
    raw = fixed_squad_horizon_objective_raw(squad, gws)
    risk = sum(transfer_availability_risk_penalty(p, gws) for p in (squad or []))
    return float(raw - risk)



def fixed_squad_horizon_objective(squad, gws):
    """Forecast totals stay on published xP; urgency is ranked separately."""
    return fixed_squad_horizon_objective_raw(squad, gws)



def best_replacement_for_player(player_out, squad, pool, bank_m, gws, top_n=8, exact_shortlist_cap=None):
    """Return the strongest legal same-position replacements.

    Team-aligned whole-squad scoring is intentionally more expensive than the old
    player-vs-player comparison. To keep long routes responsive, first make a wide
    cheap shortlist using the existing individual horizon signals, then run the
    exact whole-squad objective only on that shortlist. The shortlist is deliberately
    much wider than the returned top_n, so the Team/Transfers alignment is preserved
    without evaluating every player in the 650+ player pool for every lookahead.
    """
    owned = {player_key(p) for p in squad}
    prelim = []
    target_keys = _active_team_target_keys(gws)
    out_is_target = bool(target_keys and player_key(player_out) in target_keys)

    out_xp = weighted_horizon_xp(player_out, gws)
    out_cost = get_cost_m(player_out)
    sell_urgency = sell_urgency_score(player_out)
    transfer_out_priority = transfer_out_priority_score(player_out, gws)
    out_opportunity = opportunity_score(player_out, gws)
    hold_quality = owned_hold_quality_score(player_out, gws)

    for p in pool:
        if player_key(p) in owned:
            continue
        if not availability_ok(p):
            continue
        # Transfer Planner should not proactively BUY a currently flagged/doubtful
        # player. A 75% player may be a reasonable hold, but is not a sensible new
        # transfer-in until availability clears.
        if float(_availability_chance(p) or 100.0) < 100.0:
            continue
        if get_position_id(p) != get_position_id(player_out):
            continue
        if not transfer_is_legal(squad, player_out, p, bank_m):
            continue

        in_is_target = bool(target_keys and player_key(p) in target_keys)

        # Avoid paying for a non-target second defender from the same club.
        # The Team optimizer has already evaluated the horizon's defensive
        # concentration. A transfer route may deviate for budget reasons, but
        # should not ADD duplication with an out-of-target defender.
        if target_keys and get_position_id(p) == 2 and not in_is_target:
            incoming_club = clean_string(p.get("team_name"))
            if incoming_club and any(
                get_position_id(owned_p) == 2
                and player_key(owned_p) != player_key(player_out)
                and clean_string(owned_p.get("team_name")) == incoming_club
                for owned_p in squad
            ):
                continue

        # Do not burn an FT on a sideways same-club/same-position close call when
        # the currently owned player still wins after live evidence + price
        # flexibility. This is deliberately NOT a permanent ownership lock.
        if _same_team_same_position_close_call_prefers_out(player_out, p, gws):
            continue

        in_xp = weighted_horizon_xp(p, gws)
        opportunity_delta = opportunity_score(p, gws) - out_opportunity
        approx_gain = in_xp - out_xp
        approx_score = (
            approx_gain
            + 0.08 * opportunity_delta
            + 4.00 * transfer_out_priority
            - hold_quality
        )
        # Carry the candidate-specific Team-target flag into the exact-scoring
        # stage. Reusing the loop variable later can otherwise assign the final
        # pool player's target status to every shortlisted candidate.
        prelim.append((approx_score, p, in_xp, opportunity_delta, in_is_target))

    if not prelim:
        return []

    prelim.sort(key=lambda x: x[0], reverse=True)
    # 3x the requested result size, with a floor of 12 and ceiling of 24. This
    # cuts the expensive whole-squad evaluations dramatically while remaining
    # broad enough to retain formation/bench-value alternatives.
    shortlist_n = min(len(prelim), max(12, min(24, int(top_n) * 3)))
    # Delay-lookahead only needs an estimate of the *next* best move. Allow that
    # internal probe to use a tighter exact shortlist without changing the full
    # candidate search used for the transfer we actually recommend. This keeps
    # long horizons responsive while preserving the main route logic.
    if exact_shortlist_cap is not None:
        try:
            cap = max(int(top_n), int(exact_shortlist_cap))
            shortlist_n = min(shortlist_n, cap)
        except (TypeError, ValueError):
            pass
    shortlist = prelim[:shortlist_n]
    # A Team-target player can rank below the cheap per-player proxy while
    # winning once bench rotation, captaincy and fixture overlap are considered.
    # Always pass every affordable legal same-position target through exact
    # whole-squad evaluation, without truncating to the proxy shortlist.
    if target_keys:
        seen = {player_key(item[1]) for item in shortlist}
        for item in prelim[shortlist_n:]:
            if item[4] and player_key(item[1]) not in seen:
                shortlist.append(item)
                seen.add(player_key(item[1]))

    squad_objective_before = fixed_squad_horizon_objective(squad, gws)
    candidates = []
    for _, p, in_xp, opportunity_delta, in_is_target in shortlist:
        candidate_squad = apply_transfer(squad, player_out, p)
        gain = fixed_squad_horizon_objective(candidate_squad, gws) - squad_objective_before
        new_bank = bank_m + out_cost - get_cost_m(p)

        bank_value_adjustment, bank_delta = transfer_bank_value_adjustment(
            player_out,
            p,
        )

        # Same-horizon Team membership is a SOFT route-direction signal only.
        # It should encourage convergence without making any player unsellable.
        target_adjustment = 0.0
        if target_keys:
            if in_is_target and not out_is_target:
                target_adjustment += TEAM_TARGET_IN_BONUS_PER_GW * len(gws)
            elif out_is_target and not in_is_target:
                target_adjustment -= TEAM_TARGET_OUT_PENALTY_PER_GW * len(gws)
        decision_score = (
            gain
            + 0.08 * opportunity_delta
            + 4.00 * transfer_out_priority
            + target_adjustment
            - hold_quality
        )

        candidates.append({
            "player": p,
            "gain": gain,
            "in_xp": in_xp,
            "out_xp": out_xp,
            "new_bank": new_bank,
            "bank_delta": bank_delta,
            "bank_value_adjustment": bank_value_adjustment,
            "sell_urgency": sell_urgency,
            "transfer_out_priority": transfer_out_priority,
            "hold_quality": hold_quality,
            "opportunity_delta": opportunity_delta,
            "team_target_adjustment": target_adjustment,
            "team_target_in": in_is_target,
            "team_target_out": out_is_target,
            "score": decision_score,
        })

    # The 0.50 xP close-call rule is deliberately restricted to players from
    # the same team and same position. It must not influence cross-team/cross-
    # position priorities such as a Bournemouth MID versus a Man City DEF.
    candidates = apply_close_call_rerank(candidates, gws)
    candidates.sort(key=lambda x: x["score"], reverse=True)
    selected = candidates[:top_n]
    # Never lose all exact same-horizon target options to a top-N score cut.
    # Downstream filters can then fairly choose target progress rather than
    # accidentally comparing only non-target detours.
    if target_keys and not any(c.get("team_target_in") for c in selected):
        target_options = [c for c in candidates if c.get("team_target_in")]
        if target_options:
            selected = selected[:-1] + [target_options[0]] if selected else [target_options[0]]
    return selected


def free_transfer_required_gain(
    gws,
    ft_bank=1,
    saved_ft_cap=5,
    base_min_gain=0.40,
):
    """
    Minimum projected horizon gain required to SPEND a free transfer.

    Why this exists:
      - a free transfer is not strategically costless because it can be banked;
      - forecast uncertainty grows with the number of future Gameweeks;
      - when the FT bank is close to its cap, holding becomes less valuable
        because another roll may waste transfer capacity.

    The hurdle is generic and player-agnostic. It does not alter player xP.
    """
    horizon_len = max(1, len(list(gws)))
    ft_bank = max(0, int(ft_bank))
    saved_ft_cap = max(1, int(saved_ft_cap))
    base_min_gain = max(0.0, float(base_min_gain))

    # A free transfer has opportunity value, but it should NOT become more
    # expensive merely because the user selected a long horizon. The old rule
    # scaled the hurdle with horizon length (up to 4.0 xP), which could make the
    # planner hoard transfers for many weeks and then perform a final-GW cleanup.
    #
    # The route already evaluates IN-vs-OUT xP over the *whole remaining horizon*,
    # so a durable upgrade naturally earns more gain when bought early. Keep the
    # spend hurdle modest and approximately horizon-invariant: enough to suppress
    # tiny forecast-noise moves, but low enough to improve the squad promptly.
    if horizon_len == 1:
        horizon_hurdle = max(base_min_gain, 0.65)
    elif horizon_len <= 3:
        horizon_hurdle = max(base_min_gain, 0.90)
    else:
        horizon_hurdle = max(base_min_gain, 1.25)

    # Banking still has real option value with only one FT. As the bank fills,
    # lower the hurdle aggressively because another roll increasingly risks
    # delaying useful upgrades for no scoring benefit.
    if saved_ft_cap <= 1:
        bank_fill = 1.0
    else:
        bank_fill = max(
            0.0,
            min(1.0, (ft_bank - 1) / (saved_ft_cap - 1)),
        )

    # Use banked transfers proactively. With 3-4 FTs available, there is much
    # less reason to hoard another transfer if a real near-term upgrade exists.
    # This is still not a forced transfer: the move must remain positive.
    bank_multiplier = 1.0 - 0.62 * bank_fill

    # At the saved-FT cap, rolling again cannot increase the bank: the newly
    # earned FT would simply be lost. In that exact state the opportunity cost
    # of spending ONE free transfer is therefore close to zero. Allow any
    # genuinely positive horizon upgrade to use that otherwise-expiring FT.
    #
    # This is deliberately not a forced transfer: if no legal move improves the
    # remaining-horizon projection, the route can still roll at the cap. Once
    # one FT has been spent, later moves in the same GW are evaluated with the
    # normal lower-bank hurdle again.
    if ft_bank >= saved_ft_cap:
        return 0.05

    return max(
        base_min_gain,
        horizon_hurdle * bank_multiplier,
    )


# Weak-slot-first transfer ordering.  Recent form/blank/role evidence should decide
# WHICH owned slot needs attention before long-horizon replacement upside decides
# WHO comes in.  This is deliberately a candidate-pool rule rather than extra xP.
# Rolling execution horizon.
# Transfer timing is decided on the next 5 GWs; the full selected horizon remains
# a strategic destination / sanity-check only.
EXECUTION_WINDOW_GWS = 5

# When hits are enabled, permission is not an instruction. The best hit package
# must beat the best no-hit near-term option by a meaningful amount after -4.
HIT_ROUTE_ADVANTAGE_MIN = 1.00

# Long-horizon FT discipline.
# These do NOT change player xP or the GW7-11 selection hierarchy.
# They only stop marginal late-route transfers from being made just because
# the model can find a tiny positive number.
CAP_MICRO_MOVE_MIN_HORIZON_GAIN = 0.75
CAP_MICRO_MOVE_MIN_CURRENT_GW_GAIN = 0.15

# FT-cap package mode: active only on horizons longer than five GWs.
# The cap is an opportunity to optimise, not permission to rebuild the squad.
FT_CAP_PACKAGE_MAX_MOVES = 3
FT_CAP_MIN_LIVE_XI_GAIN = 0.10
FT_CAP_MIN_SHORT_GAIN = 0.60
FT_CAP_MAX_NEXT2_DAMAGE = 0.35

WEAK_SLOT_PRIORITY_THRESHOLD = 0.90
WEAK_SLOT_PRIORITY_BAND = 0.45
WEAK_SLOT_GAIN_OVERRIDE = 8.00

# Same-horizon Team protection. If Team's current model-optimal 15 says an owned
# player still belongs in the destination squad, Transfers should not casually
# spend an FT moving that player out -- especially not for another player who is
# ALSO in the same optimal 15. That creates churn instead of convergence.
#
# This is intentionally a route-selection rule, not extra xP and not a permanent
# player lock. A genuinely urgent new sell signal or an exceptional projected
# improvement can still override it.
TEAM_CORE_SELL_PRIORITY_OVERRIDE = 1.60
TEAM_CORE_SELL_URGENCY_OVERRIDE = 1.05
TEAM_CORE_GAIN_OVERRIDE = 8.00


def _prioritise_weak_owned_slots(candidates):
    """Prefer genuinely weak owned slots when they have a worthwhile upgrade.

    If at least one legal positive-gain move sells an owned player whose generic
    transfer-out priority is high, keep the first-move search focused on that
    weakest band.  A healthy asset is allowed back into consideration only when
    its projected horizon gain beats the best weak-slot move by a large margin.

    This prevents a 10-15 GW forecast from routinely selling a healthy, productive
    player before a benched/repeatedly-blanking squad member, while still allowing
    an exceptional model opportunity to override the ordering.
    """
    if not candidates:
        return candidates

    max_priority = max(float(c.get("transfer_out_priority", 0.0) or 0.0) for c in candidates)
    if max_priority < WEAK_SLOT_PRIORITY_THRESHOLD:
        return candidates

    priority_floor = max(WEAK_SLOT_PRIORITY_THRESHOLD, max_priority - WEAK_SLOT_PRIORITY_BAND)
    weak = [
        c for c in candidates
        if float(c.get("transfer_out_priority", 0.0) or 0.0) >= priority_floor
    ]
    if not weak:
        return candidates

    best_weak_gain = max(float(c.get("gain", 0.0) or 0.0) for c in weak)
    exceptional = [
        c for c in candidates
        if c not in weak
        and float(c.get("gain", 0.0) or 0.0) >= best_weak_gain + WEAK_SLOT_GAIN_OVERRIDE
    ]
    return weak + exceptional


def _protect_same_horizon_team_core(candidates, gws):
    """Do not sell a healthy player that Team wants for the exact same horizon.

    For the same horizon, Team is the source of truth for the destination 15.  A
    Transfer route may still sell a target player when there is a genuine new sell
    signal (availability/role urgency), but it must not manufacture a fixture rental
    that contradicts Team's own robust solution.  Temporary target-out rentals can
    be reconsidered later only after Team itself drops that player or the player's
    sell urgency becomes material.

    This is deliberately stronger than the previous soft gain override.  The old
    rule allowed a modest whole-squad gain to sell a target asset, which is exactly
    how Gvardiol -> Tarkowski survived even though Gvardiol was in Team's GW7-19
    optimal squad.
    """
    if not candidates:
        return candidates

    target_keys = _active_team_target_keys(gws)
    if not target_keys:
        return candidates

    protected = []
    for c in candidates:
        if not bool(c.get("team_target_out", False)):
            protected.append(c)
            continue

        priority = float(c.get("transfer_out_priority", 0.0) or 0.0)
        urgency = float(c.get("sell_urgency", 0.0) or 0.0)
        urgent_override = (
            priority >= TEAM_CORE_SELL_PRIORITY_OVERRIDE
            or urgency >= TEAM_CORE_SELL_URGENCY_OVERRIDE
        )

        # Same-horizon target assets stay owned unless new evidence makes them an
        # urgent sell.  In particular, target -> non-target and target -> target
        # sideways churn is not permitted merely because distant xP differs slightly.
        if urgent_override:
            protected.append(c)

    return protected


def _prefer_team_target_progress(candidates, gws):
    """When a legal positive move toward Team's target exists, take that direction.

    The route is path-dependent and may not be able to reach the full target 15 in
    one Gameweek.  But if at least one candidate increases the number of exact Team
    target players owned, prefer those candidates over a non-target detour.  If no
    target-progress move is legal/positive (usually because of price or position),
    normal route logic remains available.
    """
    if not candidates or not _active_team_target_keys(gws):
        return candidates

    progress = [
        c for c in candidates
        if bool(c.get("team_target_in", False))
        and not bool(c.get("team_target_out", False))
        and float(c.get("gain", 0.0) or 0.0) > 0.0
    ]

    if not progress:
        return candidates

    # Exact Team-target progress is normally preferred, but it must not suppress a
    # genuinely urgent/flagged repair. Keep those urgent positive-gain candidates
    # in the decision set so availability risk can compete with destination value.
    urgent_repairs = [
        c for c in candidates
        if float(c.get("sell_urgency", 0.0) or 0.0) >= 0.80
        and float(c.get("gain", 0.0) or 0.0) > 0.0
    ]

    merged = []
    seen = set()
    for c in progress + urgent_repairs:
        key = (player_key(c["out"]), player_key(c["in"]))
        if key not in seen:
            seen.add(key)
            merged.append(c)
    return merged


def _prefer_same_horizon_team_destinations(candidates, gws):
    """Prefer exact Team-optimizer destinations when repairing a non-target slot.

    Team and Transfers should not disagree about the *incoming* player for the exact
    same horizon when a legal positive-gain route toward Team's optimal 15 already
    exists.  For each owned player that is outside Team's exact optimal squad, keep
    the normal candidate set unless at least one legal replacement is itself inside
    that target 15.  When such a target replacement exists, discard non-target
    alternatives for that outgoing player.

    This is deliberately a direction-of-travel rule, not a player lock:
      - it applies only to the exact active horizon/prediction snapshot;
      - it falls back to the normal candidates when no target replacement is legal;
      - it does not protect an outgoing target asset (that remains the job of
        `_protect_same_horizon_team_core`).
    """
    if not candidates:
        return candidates

    target_keys = _active_team_target_keys(gws)
    if not target_keys:
        return candidates

    by_out = {}
    for c in candidates:
        by_out.setdefault(player_key(c["out"]), []).append(c)

    filtered = []
    for group in by_out.values():
        out_is_target = bool(group[0].get("team_target_out", False))
        if out_is_target:
            filtered.extend(group)
            continue

        target_options = [
            c for c in group
            if bool(c.get("team_target_in", False))
            and float(c.get("gain", 0.0) or 0.0) > 0.0
        ]
        filtered.extend(target_options if target_options else group)

    return filtered


def _single_transfer_candidates(squad, pool, bank_m, gws, min_gain=0.35, per_out=5, exact_shortlist_cap=None, excluded_out_keys=None):
    """Return legal one-transfer candidates using horizon score + weak-slot ordering."""
    candidates = []
    excluded_out_keys = set(excluded_out_keys or [])
    current_before = None

    for player_out in squad:
        if player_key(player_out) in excluded_out_keys:
            continue
        replacements = best_replacement_for_player(
            player_out,
            squad,
            pool,
            bank_m,
            gws,
            top_n=per_out,
            exact_shortlist_cap=exact_shortlist_cap,
        )

        # Normal free-transfer candidates must clear the horizon-gain hurdle.
        # Narrow exception: a CURRENTLY FLAGGED / genuinely urgent owned player
        # may enter the shortlist when the move is still clearly positive but only
        # narrowly misses the FT hurdle. This lets the subsequent same-incoming
        # coherence rule compare "sell the injured slot" against "sell the healthy
        # slot" fairly, without reopening negative-gain churn.
        out_urgency = float(sell_urgency_score(player_out) or 0.0)
        chance = float(_availability_chance(player_out) or 100.0)
        flagged_urgent = chance < 100.0 and out_urgency >= 0.80
        decision_tier, decision_label = planner_owned_decision_tier(
            player_out, squad, pool, bank_m, gws
        )
        fixture_hold = (
            decision_label != "SELL" and bool(gws)
            and owned_transfer_evidence(player_out, pool, gws)["fixture_hold"]
        )
        role_ctx = squad_role_context(player_out, squad, gws)

        for rec in replacements:
            gain = float(rec.get("gain", 0.0) or 0.0)
            if gain < min_gain:
                urgent_floor = max(0.50, float(min_gain) - 0.75)
                if not (flagged_urgent and gain >= urgent_floor):
                    continue
            if fixture_hold:
                if current_before is None:
                    current_before = fixed_squad_horizon_objective(squad, gws[:1])
                swapped = apply_transfer(squad, player_out, rec["player"])
                immediate_gain = fixed_squad_horizon_objective(swapped, gws[:1]) - current_before
                if immediate_gain <= CURRENT_GW_PROTECTION_TOLERANCE + 1e-9:
                    continue
            candidates.append({
                "out": player_out,
                "in": rec["player"],
                "decision_tier": int(decision_tier),
                "decision_label": decision_label,
                "squad_role": role_ctx["role"],
                "role_priority_weight": float(role_ctx["priority_weight"]),
                "current_starter": bool(role_ctx["current_starter"]),
                **rec,
            })


    # Same-incoming coherence: if several owned players can be sold for the exact
    # same incoming player, avoid selling the healthier/stronger current asset when
    # an equally legal higher-risk slot can be repaired instead. This is generic and
    # only acts inside a close horizon-gain band, so it cannot override a genuinely
    # superior structural transfer.
    by_incoming = {}
    for c in candidates:
        by_incoming.setdefault(player_key(c["in"]), []).append(c)

    coherent = []
    SAME_INCOMING_GAIN_BAND = 1.50
    for group in by_incoming.values():
        if len(group) == 1:
            coherent.extend(group)
            continue

        best_gain = max(float(c.get("gain", 0.0) or 0.0) for c in group)
        close = [
            c for c in group
            if float(c.get("gain", 0.0) or 0.0) >= best_gain - SAME_INCOMING_GAIN_BAND
        ]
        if not close:
            coherent.extend(group)
            continue

        def outgoing_repair_score(c):
            out = c["out"]
            current_gw = int(gws[0]) if gws else None
            current_xp = (
                float(player_gw_xp(out, current_gw, optimizer=False) or 0.0)
                if current_gw is not None else 0.0
            )
            return (
                2.40 * float(c.get("decision_tier", 0) or 0)
                + 1.25 * float(c.get("sell_urgency", 0.0) or 0.0)
                + 0.45 * float(c.get("transfer_out_priority", 0.0) or 0.0)
                - 0.12 * current_xp
                - 0.20 * float(c.get("hold_quality", 0.0) or 0.0)
            )

        preferred = max(close, key=outgoing_repair_score)
        # Keep the preferred outgoing route plus any candidate that is materially
        # better on true horizon gain.
        for c in group:
            if c is preferred or float(c.get("gain", 0.0) or 0.0) > best_gain + 0.01:
                coherent.append(c)

    candidates = coherent

    # [KEYWORD: TEAM_TARGET_IS_SOFT_FOR_OWNED_SQUADS] best_replacement_for_player
    # already includes a bounded target_adjustment in decision score. Do not
    # additionally discard legal repairs because the outgoing player belongs to
    # a fresh optimal 15, or force a particular incoming target. Existing managers
    # have different ownership, bank, bench coverage and transfer opportunity cost.

    # Do NOT prune outgoing slots here by generic sell priority alone.
    # The first transfer happens before the next deadline, so best_one_transfer()
    # must first measure the exact current-GW squad effect of every viable move.
    # Pruning here was the reason a fit but low-form player could be sold before a
    # flagged player even when the flagged player's same-GW replacement was better.
    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates


CURRENT_GW_PROTECTION_PENALTY = 1.50

# A long-horizon route should not rush a healthy, nailed, in-form owned asset out
# merely because the replacement wins mainly in distant forecasts.  We still allow
# the sale when the replacement helps soon, or when the owned player has genuine
# sell urgency.  This is a timing penalty only; it does not alter player xP.
NEAR_TERM_HOLD_WINDOW = 3
NEAR_TERM_HOLD_MIN_GAIN = 1.00
NEAR_TERM_HOLD_MIN_QUALITY = 0.75
NEAR_TERM_HOLD_PENALTY = 1.60

# Optional-upgrade hurdle. A healthy, stable owned player should not be sold merely
# because another player projects a modest edge across the horizon. This applies
# only to NON-URGENT free-transfer moves; weak/fragile slots keep the normal hurdle.
# The test is horizon-aware and uses both total gain and gain per GW so a long
# horizon cannot make a small weekly edge look artificially compelling.
HEALTHY_UPGRADE_MIN_HOLD_QUALITY = 0.65
HEALTHY_UPGRADE_MAX_SELL_URGENCY = 0.35
HEALTHY_UPGRADE_MAX_OUT_PRIORITY = WEAK_SLOT_PRIORITY_THRESHOLD

# On very long horizons, a distant cumulative edge should not trigger an early sale
# of a healthy/stable asset unless the move would also be good enough over the next
# five GWs.  Re-use the existing healthy-upgrade hurdle on that five-GW window rather
# than inventing a separate set of player-specific thresholds.
LONG_HORIZON_EARLY_CHECK_MIN_GWS = 11
LONG_HORIZON_EARLY_WINDOW = 5

# Forecast-noise floor for OPTIONAL healthy transfers when the FT bank is full.
# Reaching the saved-FT cap makes one transfer cheaper strategically, but it does
# not make tiny model differences reliable. This floor applies only to healthy,
# non-urgent assets; corrective weak-slot moves remain exempt.
CAP_OPTIONAL_UPGRADE_MIN_TOTAL = 1.25
CAP_OPTIONAL_UPGRADE_MIN_PER_GW = 0.30


def healthy_upgrade_required_gain(gws):
    """Return (minimum total gain, minimum gain/GW) for an optional healthy sale.

    The total hurdle rises with horizon length but is capped so the planner can
    still make a clearly superior long-term upgrade. The per-GW hurdle prevents
    distant forecast accumulation from manufacturing churn.
    """
    horizon_len = max(1, len(list(gws)))
    min_total = min(8.0, 3.5 + 0.5 * horizon_len)

    if horizon_len <= 5:
        min_per_gw = 1.00
    elif horizon_len <= 10:
        min_per_gw = 0.75
    else:
        min_per_gw = 0.50

    return float(min_total), float(min_per_gw)


def _is_optional_healthy_upgrade(candidate):
    """True when selling the owned player is optional rather than corrective."""
    return (
        float(candidate.get("hold_quality", 0.0) or 0.0) >= HEALTHY_UPGRADE_MIN_HOLD_QUALITY
        and float(candidate.get("sell_urgency", 0.0) or 0.0) < HEALTHY_UPGRADE_MAX_SELL_URGENCY
        and float(candidate.get("transfer_out_priority", 0.0) or 0.0) < HEALTHY_UPGRADE_MAX_OUT_PRIORITY
    )


def best_one_transfer(squad, pool, bank_m, gws, min_gain=0.35, use_delay_lookahead=True, paid_transfer=False, hit_cost_points=4.0, ft_bank=1, saved_ft_cap=5, excluded_out_keys=None):
    """
    Pick the best transfer now, with a shallow one-Gameweek lookahead.

    For a multi-GW horizon, compare not only "A now" versus "B now", but also:
      A now -> best remaining move next GW
      B now -> best remaining move next GW

    This measures the real cost of delaying an urgent sale by one Gameweek instead
    of relying only on a static urgency bonus. It is deliberately only one step
    deep so the route remains stable, fast and easy to audit.
    """
    gws = list(gws)
    first_candidates = _single_transfer_candidates(
        squad,
        pool,
        bank_m,
        gws,
        min_gain=min_gain,
        per_out=5,
        excluded_out_keys=excluded_out_keys,
    )

    if not first_candidates:
        return None

    next_gws = gws[1:] if len(gws) >= 2 else []
    evaluated_candidates = []

    # Current-GW protection. Long-horizon planning may accept a small immediate
    # sacrifice, but it should not casually give away a material amount in the
    # fixture about to be played. This is a soft penalty, not a hard override.
    current_gw = gws[0]
    current_before = fixed_squad_horizon_objective(squad, [current_gw])

    # Also measure the first few GWs directly.  This is important on long horizons:
    # a transfer can look excellent over 15 weeks while offering almost nothing in
    # the fixtures immediately ahead.  In that situation, a strong owned asset can
    # usually be held for now and the distant move reconsidered after the next run.
    near_term_gws = gws[:min(NEAR_TERM_HOLD_WINDOW, len(gws))]
    near_term_before = fixed_squad_horizon_objective(squad, near_term_gws)

    # Compute the five-GW long-horizon timing check lazily below, after cheaper
    # filters have removed candidates that do not need it. Earlier versions scored
    # this extra window for every candidate up front, which added noticeable cost
    # to GW6→GW19 routes without changing short-horizon behaviour.
    early_window_gws = gws[:min(LONG_HORIZON_EARLY_WINDOW, len(gws))]

    for c in first_candidates:
        candidate_squad = apply_transfer(squad, c["out"], c["in"])
        current_after = fixed_squad_horizon_objective(candidate_squad, [current_gw])
        c["current_gw_gain"] = float(current_after - current_before)
        near_term_after = fixed_squad_horizon_objective(candidate_squad, near_term_gws)
        c["near_term_gain"] = float(near_term_after - near_term_before)
        c["early_window_gain"] = None

    # ------------------------------------------------------------------
    # CURRENT-DEADLINE FIRST-MOVE ORDERING
    # ------------------------------------------------------------------
    # A transfer route may optimise many future GWs, but transfer #1 is made now.
    # Therefore a clearly weaker / availability-risk slot with a better immediate
    # replacement must not be skipped merely to make a tiny funding move elsewhere.
    #
    # Use exact whole-squad current-GW gain first, then availability/role urgency.
    # Generic transfer-out priority is only a light tertiary signal.
    #
    # This is deliberately player-agnostic and does not alter canonical xP.
    by_out = {}
    for c in first_candidates:
        out_key = player_key(c["out"])
        slot = by_out.setdefault(out_key, {
            "best_current": -999.0,
            "best_horizon": -999.0,
            "urgency": float(c.get("sell_urgency", 0.0) or 0.0),
            "priority": float(c.get("transfer_out_priority", 0.0) or 0.0),
            "decision_tier": int(c.get("decision_tier", 0) or 0),
            "squad_role": str(c.get("squad_role", "BENCH COVER") or "BENCH COVER"),
            "role_priority_weight": float(c.get("role_priority_weight", 0.5) or 0.5),
        })
        slot["best_current"] = max(
            slot["best_current"],
            float(c.get("current_gw_gain", 0.0) or 0.0),
        )
        slot["best_horizon"] = max(
            slot["best_horizon"],
            float(c.get("gain", 0.0) or 0.0),
        )

    if by_out:
        sell_slots = {
            k: v for k, v in by_out.items()
            if int(v.get("decision_tier", 0) or 0) >= 2
            and (
                float(v.get("best_current", 0.0) or 0.0) > 0.0
                or float(v.get("best_horizon", 0.0) or 0.0) > 0.0
            )
        }
        if sell_slots:
            best_sell_current = max(
                float(v.get("best_current", 0.0) or 0.0) for v in sell_slots.values()
            )
            best_sell_horizon = max(
                float(v.get("best_horizon", 0.0) or 0.0) for v in sell_slots.values()
            )

            SELL_OVERRIDE_CURRENT = 1.25
            SELL_OVERRIDE_HORIZON = 5.00

            preferred = []
            for c in first_candidates:
                tier = int(c.get("decision_tier", 0) or 0)
                if tier >= 2:
                    preferred.append(c)
                    continue

                current_edge = (
                    float(c.get("current_gw_gain", 0.0) or 0.0)
                    - best_sell_current
                )
                horizon_edge = (
                    float(c.get("gain", 0.0) or 0.0)
                    - best_sell_horizon
                )
                if (
                    current_edge >= SELL_OVERRIDE_CURRENT
                    or horizon_edge >= SELL_OVERRIDE_HORIZON
                ):
                    preferred.append(c)

            if preferred:
                first_candidates = preferred
                # rebuild by_out after SELL-priority filtering
                by_out = {}
                for c in first_candidates:
                    out_key = player_key(c["out"])
                    slot = by_out.setdefault(out_key, {
                        "best_current": -999.0,
                        "best_horizon": -999.0,
                        "urgency": float(c.get("sell_urgency", 0.0) or 0.0),
                        "priority": float(c.get("transfer_out_priority", 0.0) or 0.0),
                        "decision_tier": int(c.get("decision_tier", 0) or 0),
                        "squad_role": str(c.get("squad_role", "BENCH COVER") or "BENCH COVER"),
                        "role_priority_weight": float(c.get("role_priority_weight", 0.5) or 0.5),
                    })
                    slot["best_current"] = max(
                        slot["best_current"],
                        float(c.get("current_gw_gain", 0.0) or 0.0),
                    )
                    slot["best_horizon"] = max(
                        slot["best_horizon"],
                        float(c.get("gain", 0.0) or 0.0),
                    )

        for slot in by_out.values():
            # Upcoming GW remains the primary timing signal, but the planner must
            # respect its own squad board: SELL > MONITOR/HOLD > KEEP.
            role_w = float(slot.get("role_priority_weight", 0.5) or 0.5)
            slot["deadline_score"] = (
                1.55 * float(slot["best_current"])
                + role_w * (
                    1.50 * float(slot["decision_tier"])
                    + 0.75 * float(slot["urgency"])
                    + 0.10 * float(slot["priority"])
                )
            )

        best_slot_key, best_slot = max(
            by_out.items(),
            key=lambda kv: float(kv[1]["deadline_score"]),
        )

        best_deadline_score = float(best_slot["deadline_score"])
        best_current_gain = float(best_slot["best_current"])
        best_urgency = float(best_slot["urgency"])

        corrective = (
            best_current_gain >= 0.40
            or best_urgency >= 0.70
        )

        if corrective:
            # Keep slots that are genuinely close for this deadline. A different
            # outgoing slot may override only for a materially superior horizon
            # gain; +0.2/+0.3 this week is not enough reason to postpone a flagged
            # corrective transfer.
            DEADLINE_SCORE_BAND = 0.30
            HORIZON_OVERRIDE_MARGIN = 6.00
            best_slot_horizon = float(best_slot["best_horizon"])

            gated = []
            for c in first_candidates:
                slot = by_out[player_key(c["out"])]
                close_deadline = (
                    float(slot["deadline_score"])
                    >= best_deadline_score - DEADLINE_SCORE_BAND
                )
                exceptional_horizon = (
                    float(c.get("gain", 0.0) or 0.0)
                    >= best_slot_horizon + HORIZON_OVERRIDE_MARGIN
                )
                if close_deadline or exceptional_horizon:
                    gated.append(c)

            if gated:
                first_candidates = gated

    # For a one-GW request there is no future sequencing question. Choose directly
    # from the deadline-aware candidate set, using exact current-GW squad gain as
    # the primary signal and the existing robust score as the tie-breaker.
    if not use_delay_lookahead or len(gws) < 2:
        return max(
            first_candidates,
            key=lambda c: (
                1.50 * float(c.get("current_gw_gain", 0.0) or 0.0)
                + float(c.get("role_priority_weight", 0.5) or 0.5) * (
                    1.10 * float(c.get("decision_tier", 0) or 0)
                    + 0.70 * float(c.get("sell_urgency", 0.0) or 0.0)
                ),
                float(c.get("score", 0.0) or 0.0),
            ),
        )

    # Optional healthy-to-healthy upgrades must clear a stronger hurdle than a
    # corrective transfer. This is deliberately an acceptance filter, not a new
    # player score: it cannot change xP or make a weak player look strong.
    #
    # At the saved-FT cap we relax the normal hurdle because another roll would
    # waste transfer capacity, but KEEP a small forecast-noise floor. This stops
    # +0.1/+0.2 xP healthy-player churn while still allowing an expiring FT to
    # make a useful improvement.
    if not paid_transfer:
        horizon_len_for_hurdle = max(1, len(gws))
        at_ft_cap = int(ft_bank) >= int(saved_ft_cap)
        if at_ft_cap:
            # IMPORTANT: when the FT bank is full, do not apply the normal
            # healthy-upgrade acceptance hurdle here. The outer route engine's
            # FT-cap package safety layer evaluates:
            #   - upcoming-GW XI gain,
            #   - next-3-GW gain,
            #   - damage to the following 2 GWs.
            # Pre-filtering here was preventing cap mode from ever seeing
            # otherwise sensible expiring-FT upgrades.
            pass
        else:
            min_total_gain, min_gain_per_gw = healthy_upgrade_required_gain(gws)

            filtered = []
            for c in first_candidates:
                if not _is_optional_healthy_upgrade(c):
                    filtered.append(c)
                    continue

                gain = float(c.get("gain", 0.0) or 0.0)
                gain_per_gw = gain / horizon_len_for_hurdle
                if gain >= min_total_gain and gain_per_gw >= min_gain_per_gw:
                    filtered.append(c)

            first_candidates = filtered
            if not first_candidates:
                return None

    # Long-horizon timing gate for healthy assets.  A move that is attractive only
    # because a modest edge accumulates through GW15/GW19 should be deferred. For a
    # healthy/stable owned player, require the move to independently clear our normal
    # healthy-upgrade standard over the first five GWs as well. Weak/urgent slots are
    # exempt, so this cannot delay corrective moves such as a player who has lost his
    # role.  The move can be reconsidered automatically as the rolling horizon moves
    # forward and those distant fixtures become near-term fixtures.
    at_ft_cap_for_timing = (
        not paid_transfer
        and int(ft_bank) >= int(saved_ft_cap)
    )

    if (
        len(gws) >= LONG_HORIZON_EARLY_CHECK_MIN_GWS
        and not at_ft_cap_for_timing
    ):
        early_total_min, early_per_gw_min = healthy_upgrade_required_gain(early_window_gws)
        early_len = max(1, len(early_window_gws))
        early_window_before = None
        timing_filtered = []
        for c in first_candidates:
            if not _is_optional_healthy_upgrade(c):
                timing_filtered.append(c)
                continue

            if early_window_before is None:
                early_window_before = fixed_squad_horizon_objective(squad, early_window_gws)
            candidate_squad = apply_transfer(squad, c["out"], c["in"])
            early_after = fixed_squad_horizon_objective(candidate_squad, early_window_gws)
            early_gain = float(early_after - early_window_before)
            c["early_window_gain"] = early_gain
            if (
                early_gain >= early_total_min
                and (early_gain / early_len) >= early_per_gw_min
            ):
                timing_filtered.append(c)

        first_candidates = timing_filtered
        if not first_candidates:
            return None

    best_current_gw_gain = max(float(c.get("current_gw_gain",0.0)) for c in first_candidates)

    # A paid transfer must not bypass the same hold-quality / near-term timing
    # protection used for free transfers.  When we are paying -4 to sell a
    # healthy, nailed, in-form asset with good immediate fixtures, require the
    # replacement to repay that hit across the near-term window rather than
    # relying mainly on distant-horizon forecasts.  Fragile/injured/role-risk
    # players are exempt because their sell urgency already justifies acting now.
    if paid_transfer:
        paid_filtered = []
        for c in first_candidates:
            hold_q = float(c.get("hold_quality", 0.0) or 0.0)
            urgency = float(c.get("sell_urgency", 0.0) or 0.0)
            near_gain = float(c.get("near_term_gain", 0.0) or 0.0)
            if (
                len(gws) >= 2
                and hold_q >= NEAR_TERM_HOLD_MIN_QUALITY
                and urgency < 0.35
                and near_gain < float(hit_cost_points)
            ):
                continue
            paid_filtered.append(c)
        first_candidates = paid_filtered
        if not first_candidates:
            return None
        best_current_gw_gain = max(float(c.get("current_gw_gain", 0.0)) for c in first_candidates)

    # Evaluate only the strongest first-move candidates. Long horizons used to
    # re-run a full second-transfer search for 18 alternatives, which was the main
    # source of the GW4->GW19 slowdown. The first-pass ranking already removes weak
    # options, so a smaller adaptive shortlist preserves the useful delay comparison.
    horizon_len = len(gws)
    # Long horizons are the expensive case because every simulated second move
    # re-scores a 15-man squad across many remaining GWs. Four strong first-move
    # alternatives are enough for the delay check once the horizon reaches 10+
    # GWs; the actual first-transfer candidate search above remains unchanged.
    lookahead_limit = 8 if horizon_len >= 10 else (10 if horizon_len >= 6 else 12)

    # If the top first move is already far ahead of the field, there is little value
    # in deeply simulating many clearly weaker alternatives. Still compare at least
    # four so urgent-sale ordering can overturn a superficial first-pass lead.
    if len(first_candidates) > 1:
        lead = float(first_candidates[0]["score"]) - float(first_candidates[1]["score"])
        if lead >= 4.0:
            lookahead_limit = min(lookahead_limit, 6)

    for first in first_candidates[:lookahead_limit]:
        squad_after = apply_transfer(squad, first["out"], first["in"])
        bank_after = float(first["new_bank"])

        second_candidates = _single_transfer_candidates(
            squad_after,
            pool,
            bank_after,
            next_gws,
            min_gain=0.0,
            per_out=3,
            # Performance-only: this is an internal one-step estimate, not the
            # candidate search that chooses the recommended transfer itself.
            exact_shortlist_cap=8 if horizon_len >= 10 else 10,
        )

        # IMPORTANT: do not compare only the single "best" second move.
        #
        # Two different first moves can reach the exact same squad one GW later
        # through different second moves. If we retain only second_candidates[0],
        # that equivalent path can disappear before the sequencing rule ever sees
        # it. Keep a small set of strong second-step alternatives so transfer order
        # can be compared fairly without turning this into a deep/expensive search.
        second_options = second_candidates[:8] if second_candidates else [None]

        for second in second_options:
            # Record the state reached after this two-step path.
            if second is not None:
                lookahead_final_squad = apply_transfer(squad_after, second["out"], second["in"])
                lookahead_final_bank = float(second.get("new_bank", bank_after))
            else:
                lookahead_final_squad = list(squad_after)
                lookahead_final_bank = float(bank_after)

            lookahead_final_sig = tuple(sorted(player_key(p) for p in lookahead_final_squad))

            # Combined projected gain of the two-step plan. The second move is valued
            # only over future GWs, so delaying it naturally loses its current-GW gain.
            combined_gain = float(first["gain"])
            combined_score = float(first["score"])
            if second is not None:
                combined_gain += float(second["gain"])
                combined_score += float(second["score"])

            # Small explicit penalty for postponing a genuinely fragile owned player.
            # This does NOT alter xP; it only breaks near-ties in transfer order.
            delayed_urgency = 0.0
            first_out_key = player_key(first["out"])
            for owned in squad:
                if player_key(owned) == first_out_key:
                    continue
                urgency = sell_urgency_score(owned)
                if urgency <= 0.0:
                    continue
                if second is not None and player_key(second["out"]) == player_key(owned):
                    delayed_urgency += 0.55 * urgency

            immediate_shortfall = max(
                0.0,
                best_current_gw_gain - float(first.get("current_gw_gain", 0.0)) - CURRENT_GW_PROTECTION_TOLERANCE,
            )
            current_gw_penalty = CURRENT_GW_PROTECTION_PENALTY * immediate_shortfall

            near_term_penalty = 0.0
            first_hold_quality = float(first.get("hold_quality", 0.0) or 0.0)
            first_sell_urgency = float(first.get("sell_urgency", 0.0) or 0.0)
            first_near_gain = float(first.get("near_term_gain", 0.0) or 0.0)
            if (
                horizon_len >= 6
                and first_hold_quality >= NEAR_TERM_HOLD_MIN_QUALITY
                and first_sell_urgency < 0.35
                and first_near_gain < NEAR_TERM_HOLD_MIN_GAIN
            ):
                shortfall = NEAR_TERM_HOLD_MIN_GAIN - first_near_gain
                horizon_uncertainty = 1.0 + min(1.0, max(0.0, (horizon_len - 5) / 10.0))
                near_term_penalty = min(
                    4.0,
                    NEAR_TERM_HOLD_PENALTY
                    * first_hold_quality
                    * shortfall
                    * horizon_uncertainty,
                )

            planning_score = combined_score - delayed_urgency - current_gw_penalty - near_term_penalty

            candidate = {
                **first,
                "planning_score": planning_score,
                "lookahead_gain": combined_gain,
                "delay_penalty": delayed_urgency,
                "current_gw_gain": float(first.get("current_gw_gain", 0.0)),
                "current_gw_penalty": current_gw_penalty,
                "near_term_gain": first_near_gain,
                "near_term_hold_penalty": near_term_penalty,
                "lookahead_next": second,
                "lookahead_final_sig": lookahead_final_sig,
                "lookahead_final_bank": lookahead_final_bank,
            }
            evaluated_candidates.append(candidate)

    if not evaluated_candidates:
        return first_candidates[0]

    # Path-equivalence sequencing rule.
    #
    # Example (generic):
    #   GWn:  A -> X, GWn+1: B -> Y
    #   GWn:  B -> X, GWn+1: A -> Y
    #
    # If both paths reach the SAME squad with effectively the SAME bank after the
    # next GW, their future value from that point onward is identical. Therefore
    # choose the ordering that gives the stronger current-GW result while also
    # penalising the risk of delaying an urgent/injured sale. This prevents a
    # tiny +0.2 current-GW funding move from being preferred when the exact same
    # destination can be reached by fixing the fragile slot first.
    equivalent_groups = {}
    for c in evaluated_candidates:
        bank_bucket = round(float(c.get("lookahead_final_bank", 0.0) or 0.0), 2)
        group_key = (c.get("lookahead_final_sig"), bank_bucket)
        equivalent_groups.setdefault(group_key, []).append(c)

    representatives = []
    for group in equivalent_groups.values():
        if len(group) == 1:
            representatives.append(group[0])
            continue

        def sequence_value(c):
            first_out_urgency = float(c.get("sell_urgency", 0.0) or 0.0)
            return (
                float(c.get("current_gw_gain", 0.0) or 0.0)
                + 0.45 * first_out_urgency
                - float(c.get("delay_penalty", 0.0) or 0.0)
                - float(c.get("current_gw_penalty", 0.0) or 0.0)
            )

        representatives.append(
            max(
                group,
                key=lambda c: (
                    sequence_value(c),
                    float(c.get("planning_score", 0.0) or 0.0),
                ),
            )
        )

    return max(
        representatives,
        key=lambda c: float(c.get("planning_score", 0.0) or 0.0),
    )


def route_projected_total(route):
    """
    Projected FPL points across the selected horizon AFTER transfer-hit costs.

    This uses each Gameweek's projected squad score minus any hit deduction.
    It is therefore the right quantity for comparing a no-hit route with a
    hit-enabled route.
    """
    return sum(
        float(step.get("gw_after", 0.0) or 0.0)
        - float(step.get("hit_cost", 0.0) or 0.0)
        for step in (route or [])
    )





def _transfer_opponent_match(attacker, defender, gw):
    """Whether a defender faces the attacker in this particular fixture."""
    def clean(value):
        import re
        return re.sub(r"[^a-z0-9]", "", re.sub(r"\s*\([HAha]\).*", "", str(value or "")).lower())
    a_club = clean(attacker.get("team_name"))
    d_club = clean(defender.get("team_name"))
    d_opp = clean(fixture_label(defender, gw))
    a_opp = clean(fixture_label(attacker, gw))
    if not a_club or not d_club or a_club == d_club:
        return False
    return (d_opp == a_club or a_opp == d_club)


def _transfer_lineup_conflict_penalty(xi, gw):
    """Soft correlation penalty, charged once per opposing attacking/defensive pair."""
    defenders = [p for p in xi if get_position_id(p) in (1, 2)]
    attackers = [p for p in xi if get_position_id(p) in (3, 4)]
    return sum(0.9 for d in defenders for a in attackers
               if _transfer_opponent_match(a, d, gw))

def _legacy_partial_gameweek_lineup(squad, gw, target_gws=None):
    """Return the best legal XI for a fixed transfer-route squad.

    Weekly XI authority is the same canonical/displayed xP used by the Team page.
    Availability and expected minutes are already embedded upstream in xP, so
    hidden form, role-reliability or robustness bonuses must not make a lower-xP
    player start ahead of a higher-xP player once the 15-man squad is fixed.

    Transfer candidate selection can still use horizon/reliability close-call
    layers; this function is only the weekly XI/captain authority.
    """
    players = [dict(p) for p in (squad or [])]
    by_pos = {1: [], 2: [], 3: [], 4: []}

    def weekly_xp(player):
        return float(player_gw_xp(player, gw, optimizer=False) or 0.0)

    for p in players:
        pos_id = get_position_id(p)
        if pos_id in by_pos:
            by_pos[pos_id].append(p)

    for group in by_pos.values():
        group.sort(key=weekly_xp, reverse=True)

    best = None
    for n_def in range(3, 6):
        for n_mid in range(2, 6):
            n_fwd = 10 - n_def - n_mid
            if not (1 <= n_fwd <= 3):
                continue
            if (
                len(by_pos[1]) < 1
                or len(by_pos[2]) < n_def
                or len(by_pos[3]) < n_mid
                or len(by_pos[4]) < n_fwd
            ):
                continue

            xi = (
                by_pos[1][:1]
                + by_pos[2][:n_def]
                + by_pos[3][:n_mid]
                + by_pos[4][:n_fwd]
            )
            captain = max(xi, key=weekly_xp, default=None)
            objective = sum(weekly_xp(p) for p in xi)
            if captain is not None:
                objective += weekly_xp(captain)
            # Only use this adjustment for XI selection, never change raw
            # predicted points displayed for the selected players.
            objective -= _transfer_lineup_conflict_penalty(xi, gw)

            if best is None or objective > best[0]:
                best = (
                    objective,
                    xi,
                    f"{n_def}-{n_mid}-{n_fwd}",
                    captain,
                )

    if best is None:
        xi = sorted(players, key=weekly_xp, reverse=True)[:11]
        formation = "—"
        captain = max(xi, key=weekly_xp, default=None)
    else:
        _, xi, formation, captain = best

    xi_ids = {int(p.get("id", p.get("element", -1)) or -1) for p in xi}
    bench = [
        p for p in players
        if int(p.get("id", p.get("element", -1)) or -1) not in xi_ids
    ]
    bench.sort(key=lambda p: (get_position_id(p) != 1, -weekly_xp(p)))

    base_xp = sum(weekly_xp(p) for p in xi)
    captain_xp = weekly_xp(captain) if captain else 0.0

    return {
        "xi": xi,
        "bench": bench,
        "captain": captain,
        "formation": formation,
        "base_xp": float(base_xp),
        "total_xp": float(base_xp + captain_xp),
    }


def best_gameweek_lineup(squad, gw, target_gws=None):
    # Keep the points-first XI and bench. Apply Team preferences only to the armband.
    from utils.shared_team_optimizer import (
        choose_model_captain, player_gw_xp, safeguard_home_captain, weekly_lineup_projection,
    )
    if len(squad or [])!=15:return _legacy_partial_gameweek_lineup(squad,gw,target_gws)
    # Preserve input order as well as identity: exact ties must resolve exactly
    # as they do without memoization. Different records with the same FPL ID
    # must not accidentally reuse a forecast from an older player object.
    cache = globals().get('_WEEKLY_LINEUP_CACHE')
    key = (int(gw), tuple(id(p) for p in squad))
    entry = cache.get(key) if cache is not None else None
    if entry is None:
        result = weekly_lineup_projection(squad, gw, points_only=True)
        if result is None:
            return _legacy_partial_gameweek_lineup(squad,gw,target_gws)
        xi = result['xi']
        captain = safeguard_home_captain(xi, choose_model_captain(xi, gw), gw)
        result = dict(result, captain=captain, total_xp=result['base_xp'] + player_gw_xp(captain, gw))
        if cache is not None:
            if len(cache) >= 4096:
                cache.pop(next(iter(cache)))
            cache[key] = (tuple(squad), result)
    else:
        result = entry[1]
    # Callers may sort or edit the returned containers; never expose cached
    # containers to those edits. Player objects retain their usual identities.
    return dict(result, xi=list(result['xi']), bench=list(result['bench']))


# ==============================================================================
# HIT MODE — CURRENT-GW OPTIMAL-XI BOOSTER
# ==============================================================================
# A hit is fundamentally different from a normal free transfer:
#   * the FREE transfer remains horizon-aware;
#   * an EXTRA paid transfer must justify itself in the Gameweek being played.
#
# This avoids paying -4 merely to accelerate a distant-horizon route.
HIT_TARGET_PLAYER_EDGE_MIN = 0.50       # ignore near-equal player swaps
HIT_CURRENT_GW_MIN_LINEUP_GAIN = 0.50     # extra transfer must improve this week's XI
HIT_HORIZON_SAFETY_MARGIN = 0.20          # and justify the -4 across selected horizon
HIT_FREE_ANCHOR_MAX_HORIZON_LOSS = 0.25

def _hit_week_weights(weeks):
    if weeks == 1:
        return [1.0]
    if weeks == 2:
        return [2 / 3, 1 / 3]
    return [.60, .30] + [.10 / (weeks - 2)] * (weeks - 2)


def _paid_players_start_in_both_weeks(step, next_step=None):
    paid_ids = {player_key(move['in']) for move in step['transfers'] if move.get('paid')}
    if not paid_ids:
        return False
    weeks = (step,) if next_step is None else (step, next_step)
    return all(paid_ids <= {player_key(p) for p in best_gameweek_lineup(
        week['squad'], week['gw'], [week['gw']],
    )['xi']} for week in weeks)


_CURRENT_GW_TARGET_XI_CACHE = {}


def _current_gw_optimal_xi_keys(gw, pool):
    """Return the exact Team-model optimal XI player keys for one Gameweek.

    This deliberately ignores the transfer route's root-horizon target.  Hit-mode
    asks a different question: "which players belong in the optimal XI for the
    Gameweek about to be played?"
    """
    gw = int(gw)
    if gw in _CURRENT_GW_TARGET_XI_CACHE:
        return _CURRENT_GW_TARGET_XI_CACHE[gw]

    computed, err = compute_model_optimal_target(gw, gw)
    xi = computed['result']['starting_xi'] if computed and not err else []
    allowable = {player_key(player) for player in pool}
    xi_keys = {player_key(player) for player in xi} & allowable
    _CURRENT_GW_TARGET_XI_CACHE[gw] = xi_keys
    return xi_keys



def _execution_window(gws, size=EXECUTION_WINDOW_GWS):
    """Short rolling window used for transfer timing/execution."""
    gws = list(gws)
    return gws[: max(1, int(size))]


def _full_horizon_gain_for_move(squad_before, squad_after, remaining_gws):
    """Strategic accounting only; selection itself uses the rolling window."""
    before = float(fixed_squad_horizon_objective(squad_before, remaining_gws))
    after = float(fixed_squad_horizon_objective(squad_after, remaining_gws))
    return after - before



def _lineup_window_score(squad, gws):
    """Best-XI + captain total across the supplied GWs."""
    total = 0.0
    for _gw in list(gws or []):
        try:
            total += float(best_gameweek_lineup(squad, int(_gw), [int(_gw)])["total_xp"])
        except Exception:
            pass
    return float(total)


def _retain_starter_when_freeing_club_slot(squad, planned_squad, transfers, pool, bank, gws, remaining, recently_sold):
    """Compare a two-move club-slot release with selling a less-used teammate."""
    if len(transfers) != 2:
        return None

    def club(player):
        return str(player.get("team_id", player.get("team_name")))

    release, upgrade = transfers
    target_club = club(upgrade["in"])
    protected = release["out"]
    if (
        club(protected) != target_club
        or club(release["in"]) == target_club
        or club(upgrade["out"]) == target_club
        or sum(club(p) == target_club for p in squad) != 3
    ):
        return None

    start_counts = Counter(
        player_key(p)
        for gw in gws
        for p in best_gameweek_lineup(squad, gw, [gw])["xi"]
    )
    protected_starts = start_counts[player_key(protected)]
    if not protected_starts:
        return None

    gw = gws[0]
    before = _lineup_window_score(squad, remaining)
    planned = _lineup_window_score(planned_squad, remaining)
    planned_week = _lineup_window_score(planned_squad, [gw])
    best = None
    for blocker in squad:
        if club(blocker) != target_club or start_counts[player_key(blocker)] >= protected_starts:
            continue
        for incoming in pool:
            sold_gw = recently_sold.get(player_key(incoming))
            if (
                club(incoming) == target_club
                or player_key(incoming) == player_key(upgrade["in"])
                or get_position_id(incoming) != get_position_id(blocker)
                or not availability_ok(incoming)
                or _availability_chance(incoming) < 100
                or (get_position_id(incoming) == 1 and get_expected_minutes(incoming) < 60)
                or (sold_gw is not None and gw - sold_gw < 3)
                or not transfer_is_legal(squad, blocker, incoming, bank)
            ):
                continue
            first_squad = apply_transfer(squad, blocker, incoming)
            first_bank = bank + get_cost_m(blocker) - get_cost_m(incoming)
            for outgoing in squad:
                if club(outgoing) == target_club or get_position_id(outgoing) != get_position_id(upgrade["out"]):
                    continue
                if not transfer_is_legal(first_squad, outgoing, upgrade["in"], first_bank):
                    continue
                final_squad = apply_transfer(first_squad, outgoing, upgrade["in"])
                projected = _lineup_window_score(final_squad, remaining)
                current = _lineup_window_score(final_squad, [gw])
                # Retention can decide a close call while the legal pair
                # still improves the squad and stays close to the original.
                if projected <= before or planned - projected > .60 * len(remaining) or planned_week - current > .75:
                    continue
                final_bank = first_bank + get_cost_m(outgoing) - get_cost_m(upgrade["in"])
                key = (round(projected, 8), round(current, 8),
                       -start_counts[player_key(outgoing)], final_bank)
                if best is None or key > best[0]:
                    first_gain = _lineup_window_score(first_squad, remaining) - before
                    best = (key, final_squad, final_bank, [
                        {"out": blocker, "in": incoming, "paid": False, "gain": first_gain},
                        {**upgrade, "out": outgoing, "gain": projected - before - first_gain},
                    ], projected - before)
    return best



def _build_transfer_route_core(
    starting_squad,
    pool,
    target_gws,
    starting_bank_m=0.0,
    starting_ft=1,
    saved_ft_cap=5,
    hit_cost_points=4.0,
    free_transfer_min_gain=0.40,
    paid_transfer_extra_margin=0.20,
    progress_callback=None,
    recent_purchases=None,
    recent_sales=None,
    first_week_only=False,
):
    """
    Stateful FREE-transfer route. Paid-transfer logic is handled only by the public wrapper.

    Rules modelled:
      - one new FT is earned for the following Gameweek;
      - unused FTs roll up to `saved_ft_cap`;
      - multiple banked free transfers can be used in one GW;
      - squad and bank persist from one GW to the next.

    Transfer execution uses a rolling 5-GW window (GW7-GW11, then GW8-GW12,
    etc.). The full selected horizon remains a strategic destination / sanity
    check rather than controlling exact transfer timing.

    On horizons longer than five GWs, reaching the saved-FT cap activates a
    compact package mode (maximum three free transfers in that GW). The package
    is allowed only when it improves the upcoming XI or the next three-GW window
    and does not materially weaken the following two GWs. This uses the current
    squad as the base; it does not rebuild toward the entire weekly optimal 15.

    """
    squad = [dict(p) for p in starting_squad]
    # Keep one immutable destination horizon for the whole route. Remaining-GW
    # lists still drive xP timing, but Team-target membership must never silently
    # change from GW7-GW19 to GW8-GW19, GW9-GW19, etc.
    st.session_state["_transfer_route_root_target_gws"] = tuple(int(gw) for gw in target_gws)
    bank_m = float(starting_bank_m)
    ft_bank = max(0, int(starting_ft))
    hit_cost_points = max(0.0, float(hit_cost_points))
    route = []
    recently_sold = dict(recent_sales or {})  # player_key -> GW sold
    recent_purchases = dict(recent_purchases or {})  # player_key -> purchase GW

    total_route_gws = max(1, len(target_gws))
    for idx, gw in enumerate(target_gws):
        if progress_callback is not None:
            progress_callback(idx, total_route_gws, gw, "optimizing")
        remaining = list(target_gws[idx:])
        decision_gws = _execution_window(remaining)

        # Keep the route-table Gameweek scores on the exact same basis as the
        # "View squad after each Gameweek" cards: best legal XI + normal
        # captaincy from this fixed 15-player squad. Previously these columns
        # summed raw xP for all 15 players, so they were not comparable with
        # the lineup-card total. This is display/accounting only; transfer
        # recommendation logic is unchanged.
        before_lineup = best_gameweek_lineup(squad, gw, [gw])
        before_score = float(before_lineup["total_xp"])

        transfers = []
        same_gw_locked_in = set()
        hits_used = 0
        gross_horizon_gain = 0.0
        bank_before_gw = bank_m
        squad_before_gw = squad
        sales_before_gw = recently_sold.copy()
        purchases_before_gw = recent_purchases.copy()
        free_transfer_hurdle = free_transfer_required_gain(
            decision_gws,
            ft_bank=max(1, ft_bank),
            saved_ft_cap=saved_ft_cap,
            base_min_gain=free_transfer_min_gain,
        )

        free_slots_at_start = ft_bank

        # Long-horizon FT-cap mode.
        # Once the bank is full, we may use a SMALL PACKAGE of transfers to improve
        # the upcoming XI rather than wasting transfer capacity week after week.
        # This is deliberately disabled for 5-GW-or-shorter horizons so GW7-11
        # behaviour remains exactly as already validated.
        cap_package_mode = (
            len(target_gws) > 5
            and int(ft_bank) >= int(saved_ft_cap)
        )
        max_moves_this_gw = int(free_slots_at_start)
        if cap_package_mode:
            max_moves_this_gw = min(
                int(free_slots_at_start),
                int(FT_CAP_PACKAGE_MAX_MOVES),
            )

        # Normal free-transfer planning only. Hits are represented by virtual
        # extra FTs in build_transfer_route(), so there is one selection engine.
        package_used = False

        for move_idx in range(max_moves_this_gw):
            free_ft_remaining_before_move = max(1, free_slots_at_start - move_idx)
            min_gain = free_transfer_required_gain(
                decision_gws,
                ft_bank=free_ft_remaining_before_move,
                saved_ft_cap=saved_ft_cap,
                base_min_gain=free_transfer_min_gain,
            )
            if cap_package_mode:
                # At the FT cap, transfer opportunity cost is much lower.
                # Let the normal ranking engine surface the best reachable move;
                # package-safety checks below decide whether it is worth executing.
                min_gain = min(float(min_gain), 0.05)

            cooldown_pool = [
                p for p in pool
                if (
                    player_key(p) not in recently_sold
                    or int(gw) - int(recently_sold[player_key(p)]) >= 3
                )
            ]

            rec = best_one_transfer(
                squad,
                cooldown_pool,
                bank_m,
                decision_gws,
                min_gain=min_gain,
                paid_transfer=False,
                hit_cost_points=hit_cost_points,
                ft_bank=free_ft_remaining_before_move,
                saved_ft_cap=saved_ft_cap,
                excluded_out_keys=same_gw_locked_in,
            )

            if rec is None:
                break

            # Timing discipline for the LIVE upcoming GW only:
            # measure the REAL best-XI+captain effect, not the internal fixed-squad
            # objective (which also values bench insurance). If the urgent player
            # is already safely benched and a lone FT does not improve the actual
            # GW score, bank the transfer and repair the slot next week with 2 FTs.
            preview_squad = apply_transfer(squad, rec["out"], rec["in"])
            live_preview_score = float(
                best_gameweek_lineup(preview_squad, gw, [gw])["total_xp"]
            )
            live_xi_gain = live_preview_score - before_score

            if (
                idx == 0
                and free_slots_at_start == 1
                and int(ft_bank) < int(saved_ft_cap)
                and float(rec.get("sell_urgency", 0.0) or 0.0) >= 0.80
                and live_xi_gain < 0.25
            ):
                break

            out_p = rec["out"]
            in_p = rec["in"]

            squad_before_move = squad

            # --------------------------------------------------------------
            # FT-cap package safety
            # --------------------------------------------------------------
            # We are NOT trying to transform the full 15 into the weekly optimal
            # squad. We only take a compact package when it improves the reachable
            # XI while preserving the next couple of GWs.
            if cap_package_mode:
                short_gws = list(remaining[:3])
                next2_gws = list(remaining[1:3])

                short_before = _lineup_window_score(squad_before_move, short_gws)
                short_after = _lineup_window_score(preview_squad, short_gws)
                short_gain = float(short_after - short_before)

                next2_before = _lineup_window_score(squad_before_move, next2_gws)
                next2_after = _lineup_window_score(preview_squad, next2_gws)
                next2_delta = float(next2_after - next2_before)

                decision_tier = int(rec.get("decision_tier", 0) or 0)
                urgency = float(rec.get("sell_urgency", 0.0) or 0.0)
                genuine_repair = decision_tier >= 2 or urgency >= 0.80

                useful_now = live_xi_gain >= FT_CAP_MIN_LIVE_XI_GAIN
                useful_short = short_gain >= FT_CAP_MIN_SHORT_GAIN
                future_safe = next2_delta >= -FT_CAP_MAX_NEXT2_DAMAGE

                if not future_safe:
                    break

                if not genuine_repair and not (useful_now or useful_short):
                    break

            bank_before_move = float(bank_m)
            bank_m = rec["new_bank"]
            squad = preview_squad
            same_gw_locked_in.add(player_key(in_p))

            strategic_gain = _full_horizon_gain_for_move(
                squad_before_move,
                squad,
                remaining,
            )

            # --------------------------------------------------------------
            # Long-horizon transfer discipline
            # --------------------------------------------------------------
            # If we are NOT at the saved-FT cap, a marginal transfer should be
            # banked rather than spent.  That option value is already represented
            # by free_transfer_required_gain(), so no extra restriction is needed.
            #
            # At the cap, however, the ordinary hurdle intentionally falls close
            # to zero because another roll would waste an FT.  That can create
            # cosmetic +0.1/+0.2 xP churn.  Permit a cap-spend only when the move
            # either:
            #   (a) materially improves the upcoming GW XI, OR
            #   (b) has a worthwhile remaining-horizon gain.
            #
            # Genuine weak-slot/availability repairs remain allowed because they
            # carry a high decision tier / urgency in the normal selection engine.
            at_ft_cap_before_move = (
                int(free_ft_remaining_before_move) >= int(saved_ft_cap)
            )
            if at_ft_cap_before_move and not cap_package_mode:
                decision_tier = int(rec.get("decision_tier", 0) or 0)
                urgency = float(rec.get("sell_urgency", 0.0) or 0.0)
                genuine_repair = decision_tier >= 2 or urgency >= 0.80

                if (
                    not genuine_repair
                    and live_xi_gain < CAP_MICRO_MOVE_MIN_CURRENT_GW_GAIN
                    and strategic_gain < CAP_MICRO_MOVE_MIN_HORIZON_GAIN
                ):
                    # Undo the trial transfer and keep the squad.  We accept that
                    # the FT may expire rather than manufacture low-value churn.
                    squad = squad_before_move
                    bank_m = bank_before_move
                    break

            # A freshly purchased player is not sold the very next GW unless
            # replacing him delivers a material real XI gain over holding him.
            # This is a general opportunity-cost safeguard, not a player ban.
            purchase_gw = recent_purchases.get(player_key(out_p))
            # [KEYWORD: KEEPER_TRANSFER_OPPORTUNITY_COST] Give a newly bought
            # fit keeper a four-GW runway; exceptional XI gains can still override.
            cooldown = 4 if get_position_id(out_p)==1 else 1
            if purchase_gw is not None and 0 < int(gw) - int(purchase_gw) <= cooldown:
                hold_xi = float(before_lineup["total_xp"])
                switch_xi = live_preview_score
                near_gws = decision_gws[:min(3, len(decision_gws))]
                keep_future = _lineup_window_score(squad_before_move, near_gws)
                switch_future = _lineup_window_score(preview_squad, near_gws)
                # Banking the FT retains substantial optionality. Do not spend it
                # merely to undo the previous week's single-GW acquisition.
                if switch_xi - hold_xi < 1.25 or switch_future - keep_future < 2.5:
                    squad = squad_before_move
                    bank_m = bank_before_move
                    break

            # Rolling-window selection may occasionally prefer a near-term move that
            # is slightly weaker on a very long forecast. Allow tiny disagreement,
            # but reject a material strategic sacrifice.
            if strategic_gain < -1.00:
                # Undo and stop spending this FT; banking is better.
                squad = squad_before_move
                bank_m = bank_before_move
                break

            gross_horizon_gain += strategic_gain
            recently_sold[player_key(out_p)] = int(gw)
            recent_purchases[player_key(in_p)] = int(gw)
            transfers.append({
                "out": out_p,
                "in": in_p,
                "gain": float(strategic_gain),
                "paid": False,
                "current_gw_gain": float(rec.get("current_gw_gain", 0.0) or 0.0),
                "hit_target_xi": bool(rec.get("hit_target_xi", False)),
            })

        if len(transfers) == 2:
            alternative = _retain_starter_when_freeing_club_slot(
                squad_before_gw, squad, transfers, pool, bank_before_gw, decision_gws, remaining, sales_before_gw
            )
            if alternative is not None:
                _, squad, bank_m, transfers, gross_horizon_gain = alternative
                recently_sold = {**sales_before_gw, **{player_key(t["out"]): int(gw) for t in transfers}}
                recent_purchases = {**purchases_before_gw, **{player_key(t["in"]): int(gw) for t in transfers}}

        free_transfers_used = min(
            sum(1 for t in transfers if not t.get("paid")),
            free_slots_at_start,
        )
        ft_bank = max(0, ft_bank - free_transfers_used)
        ft_remaining_after_moves = ft_bank

        hit_cost = hits_used * hit_cost_points
        net_horizon_gain = gross_horizon_gain - hit_cost

        after_lineup = best_gameweek_lineup(squad, gw, [gw])
        after_score = float(after_lineup["total_xp"])

        if transfers:
            names = [
                f"{t['out'].get('web_name')} → {t['in'].get('web_name')}"
                + (" (-4)" if t["paid"] else "")
                for t in transfers
            ]
            action = (
                "HIT"
                if hits_used > 0
                else ("TRANSFERS" if len(transfers) > 1 else "TRANSFER")
            )
            description = " | ".join(names)
        else:
            action = "ROLL"
            description = "Roll free transfer"

        if idx < len(target_gws) - 1:
            ft_bank = min(int(saved_ft_cap), ft_bank + 1)

        route.append({
            "gw": gw,
            "action": action,
            "description": description,
            "transfers": transfers,
            "transfer_count": len(transfers),
            "free_transfers_used": free_transfers_used,
            "ft_remaining_after_moves": ft_remaining_after_moves,
            "hits_used": hits_used,
            "hit_cost": hit_cost,
            "gross_gain": gross_horizon_gain,
            "gain": net_horizon_gain,
            "free_transfer_hurdle": free_transfer_hurdle,
            "gw_before": before_score,
            "gw_after": after_score,
            "gw_after_net": after_score - hit_cost,
            "bank_before": bank_before_gw,
            "bank_after": bank_m,
            "ft_for_next_gw": ft_bank,
            "squad": [dict(p) for p in squad],
        })

        if progress_callback is not None:
            progress_callback(idx + 1, total_route_gws, gw, "completed")
        if first_week_only:
            break

    st.session_state.pop("_transfer_route_root_target_gws", None)
    return route



def _route_total_hits(route):
    return sum(int(step.get("hits_used", 0) or 0) for step in (route or []))


def _mark_virtual_extra_transfers_as_hits(route, real_starting_ft, max_hits_per_gw, hit_cost_points):
    """Convert extra first-GW virtual FTs into paid transfers.

    The player choices are NOT re-optimised here.  They are exactly the choices
    made by the normal free-transfer engine with additional starting FTs.
    """
    import copy
    route = copy.deepcopy(route)
    if not route:
        return route

    first = route[0]
    transfers = list(first.get("transfers", []) or [])
    real_ft = max(0, int(real_starting_ft))
    allowed_hits = max(0, int(max_hits_per_gw))
    extra_used = max(0, len(transfers) - real_ft)
    paid_count = min(extra_used, allowed_hits)

    if paid_count <= 0:
        return route

    # The normal multi-FT engine has already chosen and ordered the moves.
    # Moves beyond the real FT allowance are simply paid transfers.
    for i, tr in enumerate(transfers):
        tr["paid"] = bool(i >= real_ft and i < real_ft + paid_count)

    hit_cost = float(paid_count) * float(hit_cost_points)
    first["transfers"] = transfers
    first["hits_used"] = int(paid_count)
    first["hit_cost"] = hit_cost
    first["free_transfers_used"] = min(real_ft, len(transfers))
    first["ft_remaining_after_moves"] = max(0, real_ft - first["free_transfers_used"])
    first["gain"] = float(first.get("gain", 0.0) or 0.0) - hit_cost
    first["gw_after_net"] = float(first.get("gw_after", 0.0) or 0.0) - hit_cost
    first["action"] = "HIT"
    first["description"] = " | ".join(
        f"{t['out'].get('web_name')} → {t['in'].get('web_name')}" + (" (-4)" if t.get("paid") else "")
        for t in transfers
    )
    return route


def _paid_club_slot_package(squad, pool, ranked_incoming, gws, bank, before):
    """Try a legal bench sale followed by the starting-XI upgrade it unlocks."""
    gw = gws[0]
    starters = {player_key(p) for p in best_gameweek_lineup(squad, gw, [gw])["xi"]}
    owned = {player_key(p) for p in squad}

    def club(p):
        return str(p.get("team_id", p.get("team_name")))

    counts = Counter(club(p) for p in squad)
    keepers = [
        p for p in pool if get_position_id(p) == 1 and availability_ok(p)
        and _availability_chance(p) >= 100 and get_expected_minutes(p) >= 60
    ]
    best = None
    for blocker in squad:
        target_club = club(blocker)
        if counts[target_club] != 3 or player_key(blocker) in starters:
            continue
        pos = get_position_id(blocker)
        replacements = keepers if pos == 1 else ranked_incoming.get(pos, {}).values()
        for replacement in replacements:
            if club(replacement) == target_club or not transfer_is_legal(squad, blocker, replacement, bank):
                continue
            interim = apply_transfer(squad, blocker, replacement)
            available_bank = bank + get_cost_m(blocker) - get_cost_m(replacement)
            interim_score = _lineup_window_score(interim, [gw])
            for outgoing in squad:
                if club(outgoing) == target_club:
                    continue
                for incoming in ranked_incoming.get(get_position_id(outgoing), {}).values():
                    if club(incoming) != target_club or player_key(incoming) in owned:
                        continue
                    if not transfer_is_legal(interim, outgoing, incoming, available_bank):
                        continue
                    trial = apply_transfer(interim, outgoing, incoming)
                    score = _lineup_window_score(trial, [gw])
                    if score <= max(before, interim_score) + .25 + 1e-9:
                        continue
                    total = _lineup_window_score(trial, gws)
                    new_bank = available_bank + get_cost_m(outgoing) - get_cost_m(incoming)
                    key = (round(score, 8), round(total, 8), new_bank)
                    if best is None or key > best[0]:
                        best = (key, trial, new_bank, [(blocker, replacement), (outgoing, incoming)])
    return best


def _build_transfer_route_single_hit_legacy(
    starting_squad,
    pool,
    target_gws,
    starting_bank_m=0.0,
    starting_ft=1,
    saved_ft_cap=5,
    max_hits_per_gw=0,
    hit_cost_points=4.0,
    free_transfer_min_gain=0.40,
    paid_transfer_extra_margin=0.20,
    progress_callback=None,
    recent_purchases=None,
    recent_sales=None,
    prefer_two_week_value=False,
):
    """Unified transfer-route builder.

    There is ONE transfer-selection engine.

    * Hits disabled: run it with the manager's real FT count.
    * Hits allowed: create a no-hit route, then check paid upgrades against
      actual immediate-week XI gains and full downstream rotation.  A paid
      move is not treated as an extra free transfer.
    """
    common = dict(
        starting_squad=starting_squad,
        pool=pool,
        target_gws=target_gws,
        starting_bank_m=starting_bank_m,
        saved_ft_cap=saved_ft_cap,
        hit_cost_points=hit_cost_points,
        free_transfer_min_gain=free_transfer_min_gain,
        paid_transfer_extra_margin=paid_transfer_extra_margin,
        progress_callback=progress_callback,
        recent_purchases=recent_purchases,
        recent_sales=recent_sales,
    )

    hits = max(0, int(max_hits_per_gw or 0))
    if hits <= 0:
        # The two-free-transfer case must use the SAME starting-week package
        # search as one FT + one requested paid upgrade. Otherwise the free-FT
        # path favors horizon xP while the paid path favors immediate XI xP,
        # yielding contradictory recommendations for the same two purchases.
        # Use the exact hit route to choose the package, then remove its cost.
        if int(starting_ft) == 2 and target_gws:
            paired = _build_transfer_route_single_hit_legacy(
                starting_squad=starting_squad,
                pool=pool,
                target_gws=target_gws,
                starting_bank_m=starting_bank_m,
                starting_ft=1,
                saved_ft_cap=saved_ft_cap,
                max_hits_per_gw=1,
                hit_cost_points=hit_cost_points,
                free_transfer_min_gain=free_transfer_min_gain,
                paid_transfer_extra_margin=paid_transfer_extra_margin,
                progress_callback=progress_callback,
                recent_purchases=recent_purchases,
                recent_sales=recent_sales,
            )
            if paired and int(paired[0].get("hits_used", 0) or 0) == 1:
                import copy
                paired = copy.deepcopy(paired)
                first = paired[0]
                # Only the hit accounting changes: player choices, starting XI,
                # price and later weekly rotation remain identical.
                for transfer in first.get("transfers", []):
                    transfer["paid"] = False
                paid_cost = float(first.get("hit_cost", 0.0) or 0.0)
                first["hits_used"] = 0
                first["hit_cost"] = 0.0
                first["free_transfers_used"] = min(2, len(first["transfers"]))
                first["ft_remaining_after_moves"] = max(0, 2 - first["free_transfers_used"])
                first["ft_for_next_gw"] = min(int(saved_ft_cap), first["ft_remaining_after_moves"] + (1 if len(target_gws) > 1 else 0))
                first["gw_after_net"] = float(first["gw_after"])
                first["gain"] = float(first.get("gain", 0.0) or 0.0) + paid_cost
                first["action"] = "TRANSFERS" if len(first["transfers"]) > 1 else "TRANSFER"
                first["description"] = " | ".join(
                    f"{t['out'].get('web_name')} → {t['in'].get('web_name')}"
                    for t in first["transfers"]
                )
                return paired
            # If the paired search finds no legal paid XI upgrade, do not
            # fabricate a second purchase; fall back to the standard FT route.
        return _build_transfer_route_core(
            **common,
            starting_ft=starting_ft,
            first_week_only=True,
        )

    # A -4 is not a free transfer.  First compute the best REAL free-transfer
    # route, then compare the hit-enabled route against it.  The old virtual-FT
    # approach selected a second player (often only for bench / distant gain),
    # and merely deducted the hit cost afterwards.  That is not a valid buy.
    no_hit_route = _build_transfer_route_core(
        **common,
        starting_ft=starting_ft,
    )
    # The free transfer plans the horizon; a paid transfer is separately searched
    # for a genuinely useful immediate XI improvement. Do not borrow a virtual
    # FT: that engine can select a bench-only/distant-horizon second purchase.
    if not no_hit_route or not target_gws:
        return no_hit_route

    first = no_hit_route[0]
    gw = int(target_gws[0])
    eligible_pool = [
        p for p in pool if gw - (recent_sales or {}).get(player_key(p), gw - 3) >= 3
    ] if recent_sales else pool
    base_squad = first["squad"]
    base_score = float(best_gameweek_lineup(base_squad, gw, [gw])["total_xp"])
    next_gw = int(target_gws[1]) if prefer_two_week_value and len(target_gws) > 1 else None
    hit_weights = (_hit_week_weights(len(target_gws)) if prefer_two_week_value
                   else [1.0] * len(target_gws))
    next_base_score = (
        float(best_gameweek_lineup(base_squad, next_gw, [next_gw])["total_xp"])
        if next_gw is not None else 0.0
    )
    bank_after_free = float(starting_bank_m) + sum(
        get_cost_m(t["out"])
        - get_cost_m(t["in"])
        for t in first.get("transfers", [])
    )
    # Use the real pricing helper when available; new_bank is evaluated by
    # each candidate, so fallback bank is only used if no free move occurred.
    bank_after_free = float(first.get("bank_after", bank_after_free))
    already_bought = {player_key(t["in"]) for t in first.get("transfers", [])}
    already_sold = {player_key(t["out"]) for t in first.get("transfers", [])}
    min_required = float(hit_cost_points) + max(0.0, float(paid_transfer_extra_margin))
    best_route = None
    best_advantage = float("-inf")

    # When the manager explicitly enables a GW9 hit, select the strongest
    # legal paid GW9 XI upgrade, even if its net return is negative.
    # Never misrepresent a compulsory hit as value-positive.
    # A paid GW upgrade must be searched independently of the horizon shortlist.
    # In particular, do not let target-squad preferences, horizon gain filters,
    # or same-club rules hide an immediate high-xP upgrade (Hill, etc.).
    # Pre-rank *all* available incoming players using the same predictions.
    # Limit costly full-XI recomputations, not eligibility to a hand-picked team.
    ranked_incoming = {}
    for position in POS_LIMITS:
        choices = [p for p in eligible_pool if get_position_id(p) == position
                   and availability_ok(p)
                   and float(_availability_chance(p) or 100.0) >= 100.0]
        by_week = sorted(choices, key=lambda p: player_gw_xp(p, gw, optimizer=True), reverse=True)[:12]
        by_horizon = sorted(choices, key=lambda p: weighted_horizon_xp(p, target_gws), reverse=True)[:8]
        ranked_incoming[position] = {player_key(p): p for p in by_week + by_horizon}
    tested = set()
    immediate = []
    if progress_callback is not None:
        progress_callback(0, 1, gw, "hit_search")
    for outgoing in base_squad:
        out_key = player_key(outgoing)
        if out_key in already_bought or out_key in already_sold:
            continue
        fixture_hold = owned_transfer_evidence(outgoing, pool, [gw])["fixture_hold"]
        minimum_gain = CURRENT_GW_PROTECTION_TOLERANCE if fixture_hold else 0.25
        for incoming in ranked_incoming.get(get_position_id(outgoing), {}).values():
            in_key = player_key(incoming)
            if in_key in already_bought or in_key in already_sold:
                continue
            if get_position_id(outgoing) != get_position_id(incoming):
                continue
            if not availability_ok(incoming) or float(_availability_chance(incoming) or 100.0) < 100.0:
                continue
            if not transfer_is_legal(base_squad, outgoing, incoming, bank_after_free):
                continue
            pair = (out_key, in_key)
            if pair in tested:
                continue
            tested.add(pair)
            trial = apply_transfer(base_squad, outgoing, incoming)
            new_xi = float(best_gameweek_lineup(trial, gw, [gw])["total_xp"])
            immediate_gain = new_xi - base_score
            # GW gain is a filter for relevance, not a requirement to repay
            # an entire hit instantly: the subsequent route must still repay it.
            if immediate_gain <= minimum_gain + 1e-9:
                continue
            rec = {
                "out": outgoing, "in": incoming,
                "gain": float(immediate_gain),
                "new_bank": float(bank_after_free + get_cost_m(outgoing) - get_cost_m(incoming)),
            }
            rec['hit_priority'] = hit_weights[0] * immediate_gain
            if next_gw is not None:
                next_xi = best_gameweek_lineup(trial, next_gw, [next_gw])
                if not any(player_key(p) == in_key for p in next_xi['xi']):
                    continue
                rec['hit_priority'] += hit_weights[1] * (float(next_xi['total_xp']) - next_base_score)
            immediate.append((immediate_gain, rec, trial))

    def xi_route_total(route):
        return sum(weight * (float(step['gw_after']) - float(step.get('hit_cost', 0.0) or 0.0))
                   for weight, step in zip(hit_weights, route))

    no_hit_total = xi_route_total(no_hit_route)

    # Cross-path consistency: the exact two-FT package must also compete as
    # a paid package under 1 FT + 1 hit. Previously the paid path only tested
    # a second move AFTER its independently chosen first FT, omitting valid
    # paired packages such as Calafiori -> Gvardiol.
    if int(starting_ft) >= 1 and hits >= 1:
        two_ft_route = _build_transfer_route_core(
            **{k: v for k, v in common.items() if k != "progress_callback"},
            starting_ft=int(starting_ft) + 1,
            progress_callback=None,
            first_week_only=True,
        )
        # The single-move search cannot see a club-capped purchase until its
        # enabling sale is made. Evaluate both at the same deadline.
        if not first["transfers"]:
            unlocked = _paid_club_slot_package(base_squad, eligible_pool, ranked_incoming, target_gws, bank_after_free, base_score)
            if unlocked:
                key, unlocked_squad, bank, moves = unlocked
                if not two_ft_route or len(two_ft_route[0]["transfers"]) < 2 or key[0] > two_ft_route[0]["gw_after"] + 1e-8:
                    gross = _full_horizon_gain_for_move(base_squad, unlocked_squad, target_gws)
                    two_ft_route = [dict(
                        first, squad=unlocked_squad, bank_after=bank, gw_after=key[0],
                        transfer_count=2, gain=gross, gross_gain=gross,
                        transfers=[{"out": out, "in": inc, "paid": False, "gain": 0.0} for out, inc in moves],
                    )]
            if not two_ft_route or len(two_ft_route[0]["transfers"]) < 2:
                # If the free-transfer route rolled and no dependent package
                # qualified, try building on the best immediate single moves.
                strongest = sorted(immediate, key=lambda item: item[1]['hit_priority'], reverse=True)[:5]
                for _, move, trial in strongest:
                    second = _next_immediate_paid_upgrade(
                        trial, eligible_pool, gw, move["new_bank"],
                        {player_key(move["in"])}, {player_key(move["out"])}, target_gws,
                    )
                    if second is None:
                        continue
                    _, outgoing, incoming, upgraded, gain = second
                    gross = _full_horizon_gain_for_move(base_squad, upgraded, target_gws)
                    two_ft_route = [dict(
                        first, squad=upgraded, gw_after=_lineup_window_score(upgraded, [gw]),
                        bank_after=move["new_bank"] + get_cost_m(outgoing) - get_cost_m(incoming),
                        transfer_count=2, gain=gross, gross_gain=gross,
                        transfers=[
                            {"out": move["out"], "in": move["in"], "paid": False, "gain": move["gain"]},
                            {"out": outgoing, "in": incoming, "paid": False, "gain": gain},
                        ],
                    )]
                    break
        if two_ft_route and len(two_ft_route[0].get("transfers", [])) == int(starting_ft) + 1:
            virtual_first = two_ft_route[0]
            # A planned pair may have a different first move than the normal
            # 1-FT route. Check *the whole package*, not only a second move.
            package_xi = float(best_gameweek_lineup(virtual_first["squad"], gw, [gw])["total_xp"])
            package_gain = package_xi - base_score
            if package_gain > 0.25:
                trial_first = dict(virtual_first, transfers=[dict(t) for t in virtual_first["transfers"]])
                real_ft = int(starting_ft)
                paid_transfers = trial_first["transfers"]
                for i, tr in enumerate(paid_transfers):
                    tr["paid"] = i >= real_ft
                    if tr["paid"]:
                        tr["current_gw_gain"] = package_gain
                trial_first["hits_used"] = 1
                trial_first["hit_cost"] = float(hit_cost_points)
                trial_first["free_transfers_used"] = real_ft
                trial_first["ft_remaining_after_moves"] = 0
                trial_first["ft_for_next_gw"] = 1
                trial_first["gw_after_net"] = package_xi - float(hit_cost_points)
                trial_first["gain"] = float(trial_first.get("gain", 0.0)) - float(hit_cost_points)
                trial_first["action"] = "HIT"
                trial_first["description"] = " | ".join(
                    f"{t['out'].get('web_name')} → {t['in'].get('web_name')}" +
                    (" (-4)" if t.get('paid') else "")
                    for t in paid_transfers
                )
                # Rebuild later GWs with the ACTUAL FT count and post-package
                # bank; using virtual-route later weeks would create a free FT.
                tail = _build_transfer_route_core(
                    **{k: v for k, v in common.items()
                       if k not in ("starting_squad", "starting_bank_m", "target_gws", "progress_callback")},
                    starting_squad=trial_first["squad"],
                    starting_bank_m=float(trial_first["bank_after"]),
                    starting_ft=1,
                    target_gws=list(target_gws)[1:],
                    progress_callback=None,
                ) if len(target_gws) > 1 else []
                # Include this alternative in the exact same downstream
                # evaluation as every other paid candidate.
                package_candidate_route = [trial_first] + tail
            else:
                package_candidate_route = None
        else:
            package_candidate_route = None
    else:
        package_candidate_route = None

    # Limit expensive downstream reruns to true GW-upgrading candidates.
    # Future value is still compared on the same subsequent weekly-XI basis.
    immediate.sort(key=lambda item: item[1]['hit_priority'], reverse=True)
    # Replanning the full future route is far more expensive than weekly XI
    # scoring; reserve it for the strongest immediate GW candidates.
    paid_candidates = immediate[:5]
    for candidate_idx, (immediate_gain, rec, trial) in enumerate(paid_candidates):
        if progress_callback is not None:
            progress_callback(candidate_idx, len(paid_candidates), gw, "hit_rotation")
        candidate_first = dict(first, transfers=[dict(t) for t in first["transfers"]])
        hit_cost = float(hit_cost_points)
        candidate_first["squad"] = list(trial)
        candidate_first["bank_after"] = rec["new_bank"]
        candidate_first["transfers"].append({
            "out": rec["out"], "in": rec["in"],
            "gain": float(rec.get("gain", 0.0) or 0.0),
            "paid": True,
            "current_gw_gain": float(immediate_gain),
        })
        candidate_first["transfer_count"] += 1
        candidate_first["hits_used"] = 1
        candidate_first["hit_cost"] = hit_cost
        candidate_first["gw_after"] = base_score + immediate_gain
        candidate_first["gw_after_net"] = base_score + immediate_gain - hit_cost
        candidate_first["gross_gain"] += float(rec.get("gain", 0.0) or 0.0)
        candidate_first["gain"] += float(rec.get("gain", 0.0) or 0.0) - hit_cost
        candidate_first["action"] = "HIT"
        candidate_first["description"] = " | ".join(
            f"{t['out'].get('web_name')} → {t['in'].get('web_name')}" +
            (" (-4)" if t.get("paid") else "")
            for t in candidate_first["transfers"]
        )
        # Rerun remaining weeks from the paid-transfer squad, preserving the
        # genuine FT balance. Do not reuse the no-hit future route unchanged.
        tail = []
        if len(target_gws) > 1:
            tail = _build_transfer_route_core(
                **{k: v for k, v in common.items() if k not in ("starting_squad", "starting_bank_m", "progress_callback") and k != "target_gws"},
                starting_squad=trial,
                starting_bank_m=float(rec["new_bank"]),
                starting_ft=int(first.get("ft_for_next_gw", 1)),
                target_gws=list(target_gws)[1:],
                progress_callback=None,
            )
        candidate_route = [candidate_first] + tail
        if prefer_two_week_value and not _paid_players_start_in_both_weeks(candidate_first, tail[0] if tail else None):
            continue
        advantage = xi_route_total(candidate_route) - no_hit_total
        if advantage > best_advantage + 1e-8:
            best_route, best_advantage = candidate_route, advantage

    if package_candidate_route is not None and (
        not prefer_two_week_value or _paid_players_start_in_both_weeks(*package_candidate_route[:2])
    ):
        package_advantage = xi_route_total(package_candidate_route) - no_hit_total
        # Same objective, same hit accounting as the individual paid candidates.
        if best_route is None or len(package_candidate_route[0]["transfers"]) > len(best_route[0]["transfers"]) or package_advantage > best_advantage + 1e-8:
            best_route, best_advantage = package_candidate_route, package_advantage

    if progress_callback is not None:
        progress_callback(1, 1, gw, "hit_search_done")
    # The hit-enabled setting requests a paid transfer, not merely permission.
    # If no legal XI-improving paid candidate exists, retain the no-hit route
    # and expose the infeasibility rather than inventing an illegal transfer.
    return best_route if best_route is not None else no_hit_route



def _next_immediate_paid_upgrade(squad, pool, gw, bank_m, bought_keys, sold_keys, target_gws):
    """Select a legal GW XI improvement using the same player projections as the first hit.

    No fixed club/player rules; never reuse players already transferred in this GW.
    """
    start = float(best_gameweek_lineup(squad, gw, [gw])["total_xp"])
    ranked_incoming = {}
    for position in POS_LIMITS:
        viable = [p for p in pool if get_position_id(p) == position and availability_ok(p)
                  and float(_availability_chance(p) or 100.0) >= 100.0]
        weekly = sorted(viable, key=lambda p: player_gw_xp(p, gw, optimizer=True), reverse=True)[:12]
        horizon = sorted(viable, key=lambda p: weighted_horizon_xp(p, target_gws), reverse=True)[:8]
        ranked_incoming[position] = {player_key(p):p for p in weekly+horizon}
    best = None
    for out in squad:
        if player_key(out) in bought_keys or player_key(out) in sold_keys:
            continue
        fixture_hold = owned_transfer_evidence(out, pool, [gw])["fixture_hold"]
        minimum_gain = CURRENT_GW_PROTECTION_TOLERANCE if fixture_hold else 0.25
        for inc in ranked_incoming.get(get_position_id(out), {}).values():
            if player_key(inc) in bought_keys or player_key(inc) in sold_keys:
                continue
            if not transfer_is_legal(squad, out, inc, bank_m):
                continue
            trial = apply_transfer(squad, out, inc)
            gain = float(best_gameweek_lineup(trial, gw, [gw])["total_xp"]) - start
            if gain <= minimum_gain + 1e-9:
                continue
            # Primary priority: maximum immediate XI improvement. Price is a small tie break.
            key = (round(gain, 6), round(float(bank_m + get_cost_m(out) - get_cost_m(inc)), 6), str(player_key(inc)))
            if best is None or key > best[0]:
                best = (key, out, inc, trial, gain)
    return best


def _build_transfer_route_multi_hit_reference(
    starting_squad, pool, target_gws, starting_bank_m=0.0,
    starting_ft=1, saved_ft_cap=5, max_hits_per_gw=0,
    hit_cost_points=4.0, free_transfer_min_gain=0.40,
    paid_transfer_extra_margin=0.20, progress_callback=None,
    recent_purchases=None, recent_sales=None, prefer_two_week_value=False,
):
    """Extend the previously working one-hit algorithm up to five hits.

    This deliberately preserves the existing <=1-hit behavior, including 2 FT matching
    1 FT + 1 hit. Additional hits require additional positive current-XI upgrades.
    """
    ft = max(0, min(5, int(starting_ft)))
    hits = max(0, min(9, int(max_hits_per_gw)))
    kwargs = dict(starting_squad=starting_squad, pool=pool, target_gws=target_gws,
                  starting_bank_m=starting_bank_m, starting_ft=ft,
                  saved_ft_cap=saved_ft_cap, hit_cost_points=hit_cost_points,
                  free_transfer_min_gain=free_transfer_min_gain,
                  paid_transfer_extra_margin=paid_transfer_extra_margin,
                  progress_callback=progress_callback, recent_purchases=recent_purchases,
                  recent_sales=recent_sales, prefer_two_week_value=prefer_two_week_value)
    if hits <= 1:
        return _build_transfer_route_single_hit_legacy(**kwargs, max_hits_per_gw=hits)
    # Start from the established paid-route solver, then append paid upgrades
    # one at a time; no cross-GW hit is fabricated or treated as a free transfer.
    import copy
    route = _build_transfer_route_single_hit_legacy(**kwargs, max_hits_per_gw=1)
    if not route or not target_gws or int(route[0].get('hits_used', 0)) != 1:
        return route
    gw = int(target_gws[0]); first = copy.deepcopy(route[0]); squad = first['squad']
    eligible_pool = [
        p for p in pool if gw - (recent_sales or {}).get(player_key(p), gw - 3) >= 3
    ] if recent_sales else pool
    bank = float(first['bank_after'])
    bought = {player_key(t['in']) for t in first['transfers']}
    sold = {player_key(t['out']) for t in first['transfers']}
    added = 0
    for _ in range(hits-1):
        candidate = _next_immediate_paid_upgrade(squad,eligible_pool,gw,bank,bought,sold,target_gws)
        if candidate is None:
            break
        _, out, inc, squad, gain = candidate
        bank += get_cost_m(out) - get_cost_m(inc)
        bought.add(player_key(inc)); sold.add(player_key(out))
        first['transfers'].append(dict(out=out, **{'in':inc}, gain=gain,
                                      paid=True, current_gw_gain=gain))
        added += 1
    if not added:
        return route
    first['squad'] = [dict(p) for p in squad]
    first['bank_after'] = bank
    first['transfer_count'] = len(first['transfers'])
    first['hits_used'] = 1 + added
    first['hit_cost'] = float(hit_cost_points) * (1 + added)
    first['gw_after'] = float(best_gameweek_lineup(squad,gw,[gw])['total_xp'])
    first['gw_after_net'] = first['gw_after'] - first['hit_cost']
    first['gross_gain'] = float(first.get('gross_gain',0)) + sum(float(t.get('gain',0)) for t in first['transfers'][-added:])
    first['gain'] = float(first.get('gain',0)) + sum(float(t.get('gain',0)) for t in first['transfers'][-added:]) - float(hit_cost_points)*added
    first['action'] = 'HIT'
    first['description'] = ' | '.join(
        f"{t['out'].get('web_name')} → {t['in'].get('web_name')}" + (' (-4)' if t.get('paid') else '')
        for t in first['transfers'])
    return [first]


def _select_transfer_route_week(
    starting_squad, pool, target_gws, starting_bank_m=0.0,
    starting_ft=1, saved_ft_cap=5, max_hits_per_gw=0,
    hit_cost_points=4.0, free_transfer_min_gain=0.40,
    paid_transfer_extra_margin=0.20, progress_callback=None,
    recent_purchases=None, recent_sales=None, prefer_paid_opening=False,
):
    """Select a week's package by total capacity, then account for actual FTs."""
    import copy
    ft = min(5, max(1, int(starting_ft)))
    requested_hits = min(5, max(0, int(max_hits_per_gw)))
    horizon = list(target_gws)
    kw = dict(starting_squad=starting_squad, pool=pool, target_gws=horizon,
              starting_bank_m=starting_bank_m, saved_ft_cap=saved_ft_cap,
              hit_cost_points=hit_cost_points,
              free_transfer_min_gain=free_transfer_min_gain,
              paid_transfer_extra_margin=paid_transfer_extra_margin,
              progress_callback=progress_callback,
              recent_purchases=recent_purchases, recent_sales=recent_sales)

    # Equal immediate transfer capacity implies identical candidate ordering.
    # A reference route always starts with one actual FT; extra capacity is
    # selected by the established iterative immediate-XI upgrade search.
    capacity = ft + requested_hits
    reference = _build_transfer_route_multi_hit_reference(
        **kw, starting_ft=1, max_hits_per_gw=capacity-1,
        prefer_two_week_value=requested_hits > 0,
    )
    if not reference:
        return None
    # [KEYWORD: OWNED_SQUAD_REPAIR_BEFORE_TARGET_CHURN] A fresh optimal 15 is
    # context, not compulsory transfers for a manager with a strong existing
    # squad. Check weak form/role slots and funding pairs before selling a
    # proven asset or switching a fit keeper. No forecast xP is changed.
    eligible_pool = [
        p for p in pool if horizon[0] - (recent_sales or {}).get(player_key(p), horizon[0] - 3) >= 3
    ] if recent_sales else pool
    repair = owned_repair_package(
        starting_squad, eligible_pool, horizon, starting_bank_m, capacity,
        lambda squad, gw: float(best_gameweek_lineup(squad,gw,[gw])['total_xp']),
        transfer_is_legal, get_cost_m)
    if repair:
        existing = reference[0]
        preserves_opening_hit = (not prefer_paid_opening or len(existing.get('transfers', [])) <= ft
                                 or len(repair['moves']) > ft)
        evidence = repair['evidence']
        core_sale = any(evidence.get(str(t['out']['id']),{}).get('proven_core')
                        for t in existing.get('transfers',[]))
        fit_keepers = [p for p in starting_squad if get_position_id(p)==1
                       and availability_ok(p) and get_expected_minutes(p)>=70]
        keeper_churn = len(fit_keepers)==2 and any(get_position_id(t['out'])==1
                                                   for t in existing.get('transfers',[]))
        hold_scores = [float(best_gameweek_lineup(starting_squad,g,[g])['total_xp']) for g in horizon]
        ref_scores = [float(best_gameweek_lineup(existing['squad'],g,[g])['total_xp']) for g in horizon]
        ref_utility = ref_scores[0]-hold_scores[0] + .30*(sum(ref_scores)-sum(hold_scores))
        repair_utility = repair['current_gain'] + .30*repair['horizon_gain']
        # Proven players are a preference, never an ownership lock. A clearly
        # larger real XI upgrade can override retention; no season-rank quota.
        material_override = (ref_scores[0]-hold_scores[0] >= repair['current_gain']+1.5
                             or sum(ref_scores)-sum(hold_scores) >= repair['horizon_gain']+5.)
        if preserves_opening_hit and (
            ((core_sale or keeper_churn) and not material_override) or repair_utility > ref_utility+1e-8
        ):
            first = copy.deepcopy(existing)
            first['squad'] = repair['squad']
            first['bank_after'] = repair['bank']
            first['gw_before'] = hold_scores[0]
            first['gw_after'] = hold_scores[0]+repair['current_gain']
            first['gross_gain'] = _full_horizon_gain_for_move(starting_squad,repair['squad'],horizon)
            first['gain'] = first['gross_gain']
            first['hit_cost'] = 0.
            first['transfers'] = [{'out':a,'in':b,'paid':False,'gain':0.}
                                  for a,b in repair['moves']]
            first['decision_reason'] = 'Repair repeated role/form weakness; retain proven core and usable keepers.'
            first['owned_asset_evidence'] = evidence
            reference = [first]
    first = copy.deepcopy(reference[0])
    transfers = first.get('transfers', [])
    if len(transfers) == 2:
        alternative = _retain_starter_when_freeing_club_slot(
            starting_squad, first["squad"], transfers, eligible_pool, starting_bank_m,
            _execution_window(horizon), horizon, recent_sales or {},
        )
        if alternative is not None:
            _, first["squad"], first["bank_after"], transfers, gross = alternative
            first["transfers"] = transfers
            first["gross_gain"] = gross
            first["gain"] = gross
            first["hit_cost"] = 0.0
            first["gw_after"] = _lineup_window_score(first["squad"], horizon[:1])
    count = len(transfers)
    free_used = min(ft, count)
    paid_used = max(0, count-free_used)
    for index, transfer in enumerate(transfers):
        transfer['paid'] = index >= free_used
    old_hit_cost = float(first.get('hit_cost', 0) or 0)
    new_hit_cost = float(hit_cost_points)*paid_used
    first['free_transfers_used'] = free_used
    first['hits_used'] = paid_used
    first['hit_cost'] = new_hit_cost
    first['transfer_count'] = count
    first['ft_remaining_after_moves'] = ft-free_used
    first['ft_for_next_gw'] = min(int(saved_ft_cap), ft-free_used + (1 if len(horizon)>1 else 0))
    first['gw_after_net'] = float(first['gw_after']) - new_hit_cost
    first['gain'] = float(first.get('gain',0)) + old_hit_cost-new_hit_cost
    first['action'] = 'HIT' if paid_used else ('TRANSFERS' if count>1 else ('TRANSFER' if count else 'ROLL'))
    first['description'] = ' | '.join(
        f"{t['out'].get('web_name')} → {t['in'].get('web_name')}" +
        (f' (-{int(hit_cost_points)})' if t.get('paid') else '') for t in transfers
    ) if transfers else 'Roll free transfer'
    return first


def _build_transfer_route_candidate(
    starting_squad, pool, target_gws, starting_bank_m=0.0,
    starting_ft=1, saved_ft_cap=5, max_hits_per_gw=0,
    hit_cost_points=4.0, free_transfer_min_gain=0.40,
    paid_transfer_extra_margin=0.20, progress_callback=None, opening=None,
):
    """Reapply the same capacity-based selection to every Gameweek."""
    horizon = list(target_gws)
    route = []
    squad, bank, ft = starting_squad, starting_bank_m, starting_ft
    purchases, sales = {}, {}
    for i, gw in enumerate(horizon):
        if progress_callback is not None:
            progress_callback(i, len(horizon), gw, "optimizing")
        step = opening if i == 0 and opening is not None else _select_transfer_route_week(
            squad, pool, horizon[i:], starting_bank_m=bank, starting_ft=ft,
            saved_ft_cap=saved_ft_cap, max_hits_per_gw=max_hits_per_gw,
            hit_cost_points=hit_cost_points, free_transfer_min_gain=free_transfer_min_gain,
            paid_transfer_extra_margin=paid_transfer_extra_margin,
            recent_purchases=purchases, recent_sales=sales,
            prefer_paid_opening=(i == 0 and max_hits_per_gw > 0),
        )
        if step is None:
            break
        route.append(step)
        squad, bank, ft = step["squad"], step["bank_after"], step["ft_for_next_gw"]
        for transfer in step["transfers"]:
            purchases[player_key(transfer["in"])] = int(gw)
            sales[player_key(transfer["out"])] = int(gw)
        if progress_callback is not None:
            progress_callback(i + 1, len(horizon), gw, "completed")
    return route


def _one_free_transfer_openings(squad, pool, horizon, rolling_step, proposed, route_options):
    """Test one-move starts independently of how a multi-move package pairs its sales."""
    gw = horizon[0]
    bank = rolling_step['bank_after']
    ft = rolling_step['ft_remaining_after_moves']
    single = _select_transfer_route_week(
        squad, pool, horizon, starting_bank_m=bank, starting_ft=1, **route_options,
    )
    offers = {}
    package = proposed.get('transfers', [])
    pairs = [(sell['out'], buy['in']) for sell in package for buy in package]
    for out, incoming in pairs + [(t['out'], t['in']) for t in (single or {}).get('transfers', [])]:
        if transfer_is_legal(squad, out, incoming, bank):
            offers[player_key(out), player_key(incoming)] = (out, incoming)

    openings = []
    for out, incoming in offers.values():
        after = apply_transfer(squad, out, incoming)
        xp = best_gameweek_lineup(after, gw, [gw])['total_xp']
        if xp + 1e-8 < rolling_step['gw_before']:
            continue
        gain = xp - rolling_step['gw_before']
        openings.append(dict(
            rolling_step, squad=after, action='TRANSFER',
            description=f"{out['web_name']} → {incoming['web_name']}",
            transfers=[{'out': out, 'in': incoming, 'paid': False, 'gain': gain}],
            transfer_count=1, free_transfers_used=1, ft_remaining_after_moves=ft-1,
            ft_for_next_gw=min(route_options['saved_ft_cap'], ft),
            gain=gain, gross_gain=gain, gw_after=xp, gw_after_net=xp,
            bank_after=bank + get_cost_m(out) - get_cost_m(incoming),
        ))
    # Keep continuation work bounded even with five banked transfers.
    openings.sort(key=lambda step: (step['gw_after'], step['bank_after']), reverse=True)
    return openings[:3]


def _hit_package_useful(moves, before, after, gw, targets, cost):
    """Check every leg, including any free move used to finance the hit."""
    starters = {player_key(p) for p in before['xi']}
    active = {player_key(p) for p in after['xi']}
    arrivals = {player_key(m['in']) for m in moves}
    covers_cost = after['total_xp'] - before['total_xp'] >= cost
    if targets and not (arrivals & active & targets) and not covers_cost:
        return False
    for move in moves:
        old, new = move['out'], move['in']
        if player_key(old) not in starters:
            continue
        if player_key(new) not in active:
            return False
        fixture = (old.get('upcoming_fixtures') or {}).get(f'GW{gw}') or {}
        green = float(fixture.get('team_fdr') or fixture_fdr(old, gw)) <= 2
        if (green and float(old.get('form') or 0) >= 4 and not covers_cost
                and player_gw_xp(new, gw) < player_gw_xp(old, gw)):
            return False
    return True


def _alternative_paid_openings(squad, pool, horizon, rolling_step, free_step, free_next, route_options):
    """Search other affordable combinations when the first paid package fails."""
    gw = horizon[0]
    early = horizon[:2]
    weights = _hit_week_weights(len(horizon))[:len(early)]
    targets = [_current_gw_optimal_xi_keys(week, pool) for week in early]
    before = best_gameweek_lineup(squad, gw, [gw])
    starters = {player_key(p) for p in before['xi']}
    funding = {}
    free_next_ids = ({player_key(p) for p in best_gameweek_lineup(free_next['squad'], early[1], [early[1]])['xi']}
                     if free_next is not None else set())
    ranked = {}
    for position in POS_LIMITS:
        candidates = [p for p in pool if get_position_id(p) == position and availability_ok(p)
                      and float(_availability_chance(p) or 100.0) >= 100.0]
        candidates.sort(key=lambda p: sum(w * player_gw_xp(p, week, optimizer=False)
                                          for w, week in zip(weights, early)), reverse=True)
        ranked[position] = list(dict.fromkeys(player_key(p) for p in candidates[:6]))
        ranked[position].extend(player_key(p) for p in candidates[6:]
                                if any(player_key(p) in target for target in targets))
        # Include affordable bench replacements outside the top xP shortlist.
        funding[position] = [player_key(p) for p in sorted(
            (p for p in candidates if get_expected_minutes(p) >= 60), key=get_cost_m
        )[:3] if player_key(p) not in ranked[position]]
    players = {player_key(p): p for p in pool}
    ft = rolling_step['ft_remaining_after_moves']
    frontier = [(0., squad, rolling_step['bank_after'], [])]
    cost = float(route_options['hit_cost_points'])
    for index in range(ft + 1):
        paid = index == ft
        alternatives = {}
        for _, current, bank, moves in frontier:
            moved_ids = {player_key(p) for move in moves for p in (move['in'], move['out'])}
            for outgoing in current:
                if player_key(outgoing) in moved_ids:
                    continue
                position = get_position_id(outgoing)
                options = ranked[position]
                if not paid and player_key(outgoing) not in starters:
                    options = options + funding[position]
                for incoming_id in options:
                    if incoming_id in moved_ids or (paid and incoming_id in free_next_ids):
                        continue
                    incoming = players[incoming_id]
                    if not transfer_is_legal(current, outgoing, incoming, bank):
                        continue
                    trial = apply_transfer(current, outgoing, incoming)
                    lineups = [best_gameweek_lineup(trial, week, [week]) for week in early]
                    if paid and not all(incoming_id in {player_key(p) for p in xi['xi']} for xi in lineups):
                        continue
                    if paid and lineups[0]['total_xp'] <= max(rolling_step['gw_after'], free_step['gw_after']) + 1e-8:
                        continue
                    priority = sum(w * xi['total_xp'] for w, xi in zip(weights, lineups))
                    if paid:
                        priority += .12 * sum(incoming_id in target for target in targets)
                    key = (frozenset(player_key(p) for p in trial), incoming_id if paid else None)
                    new_bank = bank + get_cost_m(outgoing) - get_cost_m(incoming)
                    move = {'out': outgoing, 'in': incoming, 'paid': paid}
                    if paid and not _hit_package_useful(
                            [*moves, move], before, lineups[0], gw, set(), cost):
                        continue
                    if key not in alternatives or priority > alternatives[key][0]:
                        alternatives[key] = (priority, trial, new_bank, [*moves, move])
        # Keep a wider range of legal funding moves before ranking complete pairs.
        limit = 4 if paid else 16
        frontier = sorted(alternatives.values(), key=lambda candidate: (candidate[0], candidate[2]), reverse=True)[:limit]

    openings = []
    for _, trial, bank, moves in frontier:
        xp = best_gameweek_lineup(trial, gw, [gw])['total_xp']
        gain = _full_horizon_gain_for_move(squad, trial, horizon)
        openings.append(dict(
            rolling_step, squad=trial, bank_after=bank, action='HIT', transfers=moves,
            description=' | '.join(f"{m['out']['web_name']} → {m['in']['web_name']}"
                                   + (f' (-{cost:g})' if m['paid'] else '') for m in moves),
            transfer_count=len(moves), free_transfers_used=ft, ft_remaining_after_moves=0,
            ft_for_next_gw=min(int(route_options['saved_ft_cap']), int(len(horizon) > 1)),
            hits_used=1, hit_cost=cost, gw_after=xp, gw_after_net=xp-cost, gain=gain-cost, gross_gain=gain,
            alternative_paid_opening=True,
        ))
    return openings


def build_transfer_route(
    starting_squad, pool, target_gws, starting_bank_m=0.0,
    starting_ft=1, saved_ft_cap=5, max_hits_per_gw=0,
    hit_cost_points=4.0, free_transfer_min_gain=0.40,
    paid_transfer_extra_margin=0.20, progress_callback=None,
):
    """Prefer a requested opening hit when it improves the XI and beats rolling."""
    horizon = list(target_gws)
    if not horizon:
        return []

    rolling_route = []
    ft = starting_ft
    for index, gw in enumerate(horizon):
        xp = float(best_gameweek_lineup(starting_squad, gw, [gw])["total_xp"])
        next_ft = min(saved_ft_cap, ft + 1) if index + 1 < len(horizon) else ft
        rolling_route.append(dict(
            gw=gw, squad=starting_squad, action="ROLL", description="Roll free transfer",
            transfers=[], transfer_count=0, free_transfers_used=0,
            ft_remaining_after_moves=ft, ft_for_next_gw=next_ft,
            hits_used=0, hit_cost=0.0, gain=0.0, gross_gain=0.0,
            gw_before=xp, gw_after=xp, gw_after_net=xp, gw_rolling=xp,
            bank_before=starting_bank_m, bank_after=starting_bank_m,
        ))
        ft = next_ft
    rolling_points = sum(step["gw_rolling"] for step in rolling_route)
    best_route, best_points = rolling_route, rolling_points
    best_free_route, best_free_points = rolling_route, rolling_points
    opening_hit_routes = []

    route_options = dict(saved_ft_cap=saved_ft_cap, hit_cost_points=hit_cost_points,
                         free_transfer_min_gain=free_transfer_min_gain,
                         paid_transfer_extra_margin=paid_transfer_extra_margin)
    compare_banked_transfer = starting_ft >= 2 and len(horizon) > 1
    scenarios = [(0, None)]
    if max_hits_per_gw > 0:
        scenarios.append((max_hits_per_gw, None))
        if max_hits_per_gw > 1:
            scenarios.append((1, None))
    max_scenarios = len(scenarios) + (3 if compare_banked_transfer else 0)
    if max_hits_per_gw > 0 and len(horizon) > 1:
        max_scenarios += len(scenarios) - 1
    search_alternatives = bool(max_hits_per_gw > 0 and pool)
    if search_alternatives:
        max_scenarios += 4
    hit_weights = _hit_week_weights(len(horizon))

    def valid_hits(route, require_target=True):
        for i, step in enumerate(route):
            if not step['hit_cost']:
                continue
            if not _paid_players_start_in_both_weeks(*route[i:i+2]):
                return False
            gw = step['gw']
            previous = route[i-1]['squad'] if i else starting_squad
            if not _hit_package_useful(
                    step['transfers'], best_gameweek_lineup(previous, gw, [gw]),
                    best_gameweek_lineup(step['squad'], gw, [gw]), gw,
                    _current_gw_optimal_xi_keys(gw, pool) if i or require_target else set(), step['hit_cost']):
                return False
        return True

    def useful_opening(route, require_target=True):
        if route[0]['gw_after'] <= best_free_route[0]['gw_after'] + 1e-8:
            return False
        if not valid_hits(route, require_target):
            return False
        if len(horizon) == 1:
            return True
        next_gw = horizon[1]
        free_next = best_gameweek_lineup(best_free_route[1]['squad'], next_gw, [next_gw])
        free_ids = {player_key(p) for p in free_next['xi']}
        paid_ids = {player_key(move['in']) for move in route[0]['transfers'] if move.get('paid')}
        near_gain = sum(w * (paid['gw_after'] - free['gw_after'])
                        for w, paid, free in zip(hit_weights[:2], route, best_free_route))
        return (bool(paid_ids - free_ids) and near_gain > 1e-8
                and route[1]['gw_after'] >= rolling_route[1]['gw_after'] - 1e-8)

    scenario_index = 0
    best_transfer_count = 0
    while scenario_index < len(scenarios) or search_alternatives:
        if scenario_index == len(scenarios):
            search_alternatives = False
            if any(useful_opening(route) for route, _ in opening_hit_routes):
                break
            free_next = best_free_route[1] if len(horizon) > 1 else None
            scenarios.extend((0, opening) for opening in _alternative_paid_openings(
                starting_squad, pool, horizon, rolling_route[0], best_free_route[0], free_next, route_options,
            ))
            if scenario_index == len(scenarios):
                break
        hit_limit, opening = scenarios[scenario_index]
        offset = scenario_index * len(horizon)

        def report_progress(completed, total, gw, phase):
            progress_callback(offset + completed, max_scenarios * len(horizon), gw, phase)

        candidate = _build_transfer_route_candidate(
            starting_squad, pool, horizon, starting_bank_m=starting_bank_m,
            starting_ft=starting_ft, max_hits_per_gw=hit_limit, opening=opening,
            progress_callback=report_progress if progress_callback is not None else None,
            **route_options,
        )
        scenario_index += 1
        if (scenario_index == 1 and compare_banked_transfer and candidate
                and 'transfers' in candidate[0] and len(candidate[0]['transfers']) != 1):
            scenarios[1:1] = [(0, step) for step in _one_free_transfer_openings(
                starting_squad, pool, horizon, rolling_route[0], candidate[0], route_options,
            )]
        if [step["gw"] for step in candidate] != horizon:
            continue
        assessed = []
        for step, rolling_step in zip(candidate, rolling_route):
            gw = step["gw"]
            xp = float(best_gameweek_lineup(step["squad"], gw, [gw])["total_xp"])
            assessed.append(dict(
                step, gw_after=xp, gw_after_net=xp - float(step["hit_cost"]),
                gw_rolling=rolling_step["gw_rolling"],
            ))
        net_points = sum(step["gw_after_net"] for step in assessed)
        transfer_count = sum(step.get('transfer_count', 0) for step in assessed)
        if assessed[0]['hit_cost'] > 0:
            if hit_limit and len(horizon) > 1:
                # Rebuild with the same opening package, allowing only free
                # transfers thereafter. Compare it with the hit-enabled tail.
                scenarios.append((0, assessed[0]))
            if net_points > rolling_points + 1e-8:
                opening_hit_routes.append((assessed, net_points))
            continue

        no_hits = all(step['hit_cost'] == 0 for step in assessed)
        if not no_hits and not valid_hits(assessed):
            continue
        if no_hits and net_points > best_free_points + 1e-8:
            best_free_route, best_free_points = assessed, net_points
        # Later hits remain optional and must improve the complete route.
        free_tie = (no_hits and abs(net_points - best_points) <= 1e-8
                    and transfer_count < best_transfer_count)
        if net_points > best_points + 1e-8 or free_tie:
            best_route, best_points = assessed, net_points
            best_transfer_count = transfer_count
    eligible_hits = []
    for assessed, net_points in opening_hit_routes:
        preferred = useful_opening(assessed)
        if not preferred and not useful_opening(assessed, require_target=False):
            continue
        priority = sum(weight * (step['gw_after_net'] - step['gw_rolling'])
                       for weight, step in zip(hit_weights, assessed))
        eligible_hits.append((preferred, priority, net_points, assessed))
    if eligible_hits:
        preferred, _, net_points, route = max(eligible_hits, key=lambda candidate: candidate[:3])
        if route[0].get('alternative_paid_opening') and len(horizon) > 1:
            if progress_callback is not None:
                progress_callback(scenario_index * len(horizon), max_scenarios * len(horizon), horizon[0], "checking_later_hits")
            later = _build_transfer_route_candidate(
                starting_squad, pool, horizon, starting_bank_m=starting_bank_m,
                starting_ft=starting_ft, max_hits_per_gw=max_hits_per_gw,
                opening=route[0], **route_options,
            )
            if [step['gw'] for step in later] == horizon:
                for step, roll in zip(later, rolling_route):
                    xp = best_gameweek_lineup(step['squad'], step['gw'], [step['gw']])['total_xp']
                    step.update(gw_after=xp, gw_after_net=xp-step['hit_cost'], gw_rolling=roll['gw_rolling'])
                later_net = sum(step['gw_after_net'] for step in later)
                if later_net > net_points + 1e-8 and useful_opening(later, require_target=preferred):
                    net_points, route = later_net, later
        route[0]['opening_hit_gain_vs_free_route'] = net_points - best_free_points
        best_route = route
    if len(starting_squad) == 15 and pool and best_route:
        from utils.transfer_bench import refine_bench
        best_route = refine_bench(
            best_route, starting_squad, pool, best_gameweek_lineup,
            player_gw_xp, get_cost_m, get_expected_minutes, saved_ft_cap,
        )
    if progress_callback is not None:
        progress_callback(max_scenarios * len(horizon), max_scenarios * len(horizon), horizon[-1], "completed")
    return best_route


# ==============================================================================
# DISCOVERY TABLES
# ==============================================================================
def shortlist_popular(players, gws, n=12):
    candidates = [p for p in players if availability_ok(p) and get_expected_minutes(p) >= 55]
    candidates.sort(
        key=lambda p: (
            get_selected_percent(p),
            opportunity_score(p, gws),
        ),
        reverse=True,
    )
    return candidates[:n]


def shortlist_differentials(players, gws, n=12, max_ownership=10.0):
    candidates = [
        p for p in players
        if availability_ok(p)
        and get_expected_minutes(p) >= 60
        and get_selected_percent(p) <= max_ownership
    ]
    candidates.sort(
        key=lambda p: (
            opportunity_score(p, gws),
            weighted_horizon_xp(p, gws),
        ),
        reverse=True,
    )
    return candidates[:n]


def shortlist_enablers(players, gws, n=12):
    by_pos = {}
    for pos_id in POS_LIMITS:
        group = [
            p for p in players
            if get_position_id(p) == pos_id
            and availability_ok(p)
            and get_expected_minutes(p) >= 55
        ]
        if not group:
            continue

        costs = sorted(get_cost_m(p) for p in group)
        cutoff_idx = max(0, int(math.floor(0.35 * (len(costs) - 1))))
        cutoff = costs[cutoff_idx]

        cheap = [p for p in group if get_cost_m(p) <= cutoff + 0.5]
        cheap.sort(
            key=lambda p: (
                weighted_horizon_xp(p, gws) / max(get_cost_m(p), 0.1),
                opportunity_score(p, gws),
            ),
            reverse=True,
        )
        by_pos[pos_id] = cheap[: max(2, n // 4)]

    combined = []
    for pos_id in [1, 2, 3, 4]:
        combined.extend(by_pos.get(pos_id, []))
    return combined[:n]


def player_rows(players, gws):
    rows = []
    for p in players:
        rows.append({
            "Player": p.get("web_name", ""),
            "Pos": POS_MAP.get(get_position_id(p), "MID"),
            "Team": p.get("team_name", ""),
            "Cost": f"£{get_cost_m(p):.1f}M",

            # Put the actual recommendation signal up front.
            "Avg predicted xP": round(
                sum(player_gw_xp(p, gw, optimizer=False) for gw in gws) / max(len(gws), 1),
                2,
            ),

            "Expected mins": round(get_expected_minutes(p), 1),
            "26/27 xG/90": round(float(p.get("expected_goals_per_90", 0) or 0), 2),
            "26/27 xA/90": round(float(p.get("expected_assists_per_90", 0) or 0), 2),
            "Form": round(float(p.get("form", 0) or 0), 2),
            "Selected %": round(get_selected_percent(p), 1),

            # Availability stays visible, but after the performance/context
            # columns rather than occupying the prime xP position.
            "Availability": p.get("availability_label", "AVAILABLE"),
            "Avg FDR": round(avg_fdr(p, gws), 2),
        })
    return pd.DataFrame(rows)



# ==============================================================================
# TRANSFER INTELLIGENCE BRIEF
# ==============================================================================
def _median(values):
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return 0.0
    mid = len(vals) // 2
    if len(vals) % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def build_transfer_brief(players, target_gws):
    """
    Build a short, data-driven 'mini article' from the current model output.

    This is NOT hardcoded editorial content. Every statement is selected from:
      - next-GW decision xP
      - horizon xP
      - expected minutes
      - current form / GW points
      - ownership
      - FDR
      - availability

    The language stays conservative: these are model signals, not guarantees.
    """
    if not players or not target_gws:
        return []

    start_gw = target_gws[0]

    eligible = [
        p for p in players
        if availability_ok(p)
        and get_expected_minutes(p) >= 45.0
    ]
    if not eligible:
        return []

    # Precompute comparable signals once.
    enriched = []
    for p in eligible:
        next_xp = player_gw_xp(p, start_gw, optimizer=False)
        horizon_xp = weighted_horizon_xp(p, target_gws)
        fdr = fixture_fdr(p, start_gw)
        ownership = get_selected_percent(p)
        minutes = get_expected_minutes(p)
        form = float(p.get("form", 0) or 0)
        gw_pts = float(p.get("event_points", 0) or 0)
        cost = max(0.1, get_cost_m(p))

        enriched.append({
            "player": p,
            "next_xp": next_xp,
            "horizon_xp": horizon_xp,
            "fdr": fdr,
            "ownership": ownership,
            "minutes": minutes,
            "form": form,
            "gw_pts": gw_pts,
            "cost": cost,
            "value": horizon_xp / cost,
            "opportunity": opportunity_score(p, target_gws),
        })

    if not enriched:
        return []

    insights = []
    used_player_keys = set()

    def _brief_key(record):
        try:
            return str(player_key(record["player"]))
        except Exception:
            return str(record["player"].get("web_name", "")).strip().lower()

    def _first_unused(ranked_records):
        for record in ranked_records:
            if _brief_key(record) not in used_player_keys:
                return record
        return None

    def _mark_used(record):
        if record is not None:
            used_player_keys.add(_brief_key(record))

    # ----------------------------------------------------------------------
    # 1. UPSIDE WATCH
    # Strong next-GW projection + secure minutes + positive horizon.
    # ----------------------------------------------------------------------
    upside_pool = [
        r for r in enriched
        if r["minutes"] >= 70.0
    ]
    if upside_pool:
        upside_ranked = sorted(
            upside_pool,
            key=lambda r: (
                r["next_xp"]
                + 0.10 * r["form"]
                + 0.03 * r["gw_pts"]
                + 0.08 * r["horizon_xp"]
            ),
            reverse=True,
        )
        upside = _first_unused(upside_ranked)
        p = upside["player"]
        insights.append({
            "kind": "upside",
            "icon": "🚀",
            "title": "Best upside",
            "player": p.get("web_name", ""),
            "summary": "Strongest immediate attacking/points setup in the current model.",
            "metrics": [
                ("Next GW xP", f"{upside['next_xp']:.2f}"),
                ("Fixture", fixture_label(p, start_gw)),
                ("Exp mins", f"{upside['minutes']:.0f}"),
                ("Horizon xP", f"{upside['horizon_xp']:.2f}"),
            ],
        })
        _mark_used(upside)

    # ----------------------------------------------------------------------
    # 2. POPULAR BLANK / UNDERPERFORMANCE RISK
    # Look only at genuinely popular assets. Use relative xP + FDR + role risk.
    # ----------------------------------------------------------------------
    ownership_values = [r["ownership"] for r in enriched]
    ownership_cut = max(10.0, _median(ownership_values))

    popular_pool = [
        r for r in enriched
        if r["ownership"] >= ownership_cut
    ]

    if popular_pool:
        popular_median_xp = _median([r["next_xp"] for r in popular_pool])

        for r in popular_pool:
            r["risk_score"] = (
                max(0.0, popular_median_xp - r["next_xp"]) * 1.25
                + max(0.0, r["fdr"] - 3.0) * 0.55
                + max(0.0, 80.0 - r["minutes"]) * 0.025
                + max(0.0, 3.0 - r["form"]) * 0.05
            )

        risk_ranked = sorted(
            popular_pool,
            key=lambda r: r["risk_score"],
            reverse=True,
        )
        risk = next(
            (
                r for r in risk_ranked
                if _brief_key(r) not in used_player_keys
                and r["risk_score"] > 0.35
                and (
                    r["next_xp"] < popular_median_xp
                    or r["fdr"] >= 4
                    or r["minutes"] < 75
                )
            ),
            None,
        )

        if risk is not None:
            p = risk["player"]
            reasons = []
            if risk["next_xp"] < popular_median_xp:
                reasons.append(
                    f"only **{risk['next_xp']:.2f} xP** next GW"
                )
            if risk["fdr"] >= 4:
                reasons.append(
                    f"a tougher **FDR {risk['fdr']:.0f}** fixture"
                )
            if risk["minutes"] < 75:
                reasons.append(
                    f"just **{risk['minutes']:.0f} expected minutes**"
                )

            reason_text = ", ".join(reasons[:2])

            insights.append({
                "kind": "risk",
                "icon": "⚠️",
                "title": "Popular risk",
                "player": p.get("web_name", ""),
                "summary": (
                    "Highly owned, but the short-term setup is weaker than the "
                    "other popular options. Monitor rather than auto-sell."
                ),
                "metrics": [
                    ("Selected", f"{risk['ownership']:.1f}%"),
                    ("Next GW xP", f"{risk['next_xp']:.2f}"),
                    ("FDR", f"{risk['fdr']:.0f}"),
                    ("Exp mins", f"{risk['minutes']:.0f}"),
                ],
            })
            _mark_used(risk)

    # ----------------------------------------------------------------------
    # 3. DIFFERENTIAL WATCH
    # Low ownership, reliable role, strong projection.
    # ----------------------------------------------------------------------
    differential_pool = [
        r for r in enriched
        if r["ownership"] <= 10.0
        and r["minutes"] >= 70.0
    ]

    if differential_pool:
        differential_ranked = sorted(
            differential_pool,
            key=lambda r: (
                r["next_xp"]
                + 0.08 * r["horizon_xp"]
                + 0.08 * r["form"]
            ),
            reverse=True,
        )
        differential = _first_unused(differential_ranked)
        if differential is not None:
            p = differential["player"]
            insights.append({
                "kind": "differential",
                "icon": "🎯",
                "title": "Differential",
                "player": p.get("web_name", ""),
                "summary": "Low ownership with a strong projected role and next-GW return.",
                "metrics": [
                    ("Selected", f"{differential['ownership']:.1f}%"),
                    ("Next GW xP", f"{differential['next_xp']:.2f}"),
                    ("Exp mins", f"{differential['minutes']:.0f}"),
                    ("Horizon xP", f"{differential['horizon_xp']:.2f}"),
                ],
            })
            _mark_used(differential)

    # ----------------------------------------------------------------------
    # 4. VALUE / ENABLER
    # High horizon output per £ with a playable role.
    # ----------------------------------------------------------------------
    value_pool = [
        r for r in enriched
        if r["minutes"] >= 70.0
        and r["cost"] <= 7.0
    ]

    if value_pool:
        value_ranked = sorted(
            value_pool,
            key=lambda r: (
                r["value"]
                + 0.025 * r["form"]
            ),
            reverse=True,
        )
        value = _first_unused(value_ranked)
        if value is not None:
            p = value["player"]
            insights.append({
                "kind": "value",
                "icon": "💰",
                "title": "Best value",
                "player": p.get("web_name", ""),
                "summary": "Best balance of price, expected minutes and projected horizon output.",
                "metrics": [
                    ("Price", f"£{value['cost']:.1f}m"),
                    ("Next GW xP", f"{value['next_xp']:.2f}"),
                    ("Exp mins", f"{value['minutes']:.0f}"),
                    ("Horizon xP", f"{value['horizon_xp']:.2f}"),
                ],
            })
            _mark_used(value)

    # Safety dedupe only. Category selection above already prefers unused players.
    deduped = []
    seen = set()
    for item in insights:
        key = str(item.get("player", "")).strip().lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    return deduped[:4]


def _transfer_brief_mobile_html(insights):
    """Compact phone-only version of the model brief."""
    cards = []
    signal_text = {
        "upside": "Strong immediate return potential",
        "risk": "Popular asset with weaker short-term setup",
        "differential": "Low-owned option worth monitoring",
        "value": "Strong projected output for the price",
    }
    for item in insights:
        metrics = item.get("metrics", []) or []
        metric_html = "".join(
            '<div class="brief-mobile-metric">'
            f'<span>{html.escape(str(label))}</span>'
            f'<strong>{html.escape(str(value))}</strong>'
            '</div>'
            for label, value in metrics[:4]
        )
        kind = str(item.get("kind", ""))
        cards.append(
            f'<article class="brief-mobile-card brief-{html.escape(kind)}">'
            '<div class="brief-mobile-head">'
            f'<div class="brief-mobile-kicker">{html.escape(str(item.get("icon", "")))} '
            f'{html.escape(str(item.get("title", "")))}</div>'
            f'<div class="brief-mobile-player">{html.escape(str(item.get("player", "")))}</div>'
            '</div>'
            f'<div class="brief-mobile-summary">{html.escape(str(item.get("summary", "")))}</div>'
            f'<div class="brief-mobile-metrics">{metric_html}</div>'
            f'<div class="brief-mobile-signal">{html.escape(signal_text.get(kind, "Model signal"))}</div>'
            '</article>'
        )
    return '<div class="brief-mobile-list">' + "".join(cards) + '</div>'


def render_transfer_brief(insights, target_gws):
    if not insights:
        return

    st.markdown("### 🗞️ Transfer Intelligence Brief")
    st.caption(
        f"Quick model takeaways for GW{target_gws[0]}–GW{target_gws[-1]}. "
        "These are signals, not guarantees — use the tables below for the full comparison."
    )

    # Keep the existing desktop presentation exactly as before.
    with st.container(key="transfer_brief_desktop"):
        left_col, right_col = st.columns(2)

        for idx, item in enumerate(insights):
            host = left_col if idx % 2 == 0 else right_col

            with host:
                with st.container(border=True):
                    st.markdown(
                        f"#### {item.get('icon', '')} {item.get('title', '')}"
                    )
                    st.markdown(
                        f"### {item.get('player', '')}"
                    )
                    st.caption(item.get("summary", ""))

                    metrics = item.get("metrics", [])
                    if metrics:
                        for metric_start in range(0, len(metrics), 2):
                            pair = metrics[metric_start:metric_start + 2]
                            metric_cols = st.columns(len(pair))
                            for col, (label, value) in zip(metric_cols, pair):
                                with col:
                                    st.metric(label, value)

                    kind = item.get("kind")
                    if kind == "upside":
                        st.success("Model signal: strong immediate return potential.")
                    elif kind == "risk":
                        st.warning("Model signal: popular asset with a weaker short-term setup.")
                    elif kind == "differential":
                        st.info("Model signal: low-owned option worth monitoring.")
                    elif kind == "value":
                        st.info("Model signal: strong projected output for the price.")

    # Phone layout: dense full-width rows instead of two tall narrow columns.
    with st.container(key="transfer_brief_mobile"):
        st.markdown(
            _transfer_brief_mobile_html(insights),
            unsafe_allow_html=True,
        )

    st.markdown(
        """
<style>
.st-key-transfer_brief_mobile { display: none; }
@media (max-width: 640px) {
    .st-key-transfer_brief_desktop { display: none !important; }
    .st-key-transfer_brief_mobile { display: block !important; }
    .st-key-transfer_brief_mobile > div[data-testid="stVerticalBlock"] { gap: 0 !important; }
    .brief-mobile-list { display: grid; gap: 7px; }
    .brief-mobile-card {
        border: 2px solid var(--fpl-border);
        border-radius: 9px;
        box-shadow: 2px 2px 0 var(--fpl-border);
        background: var(--fpl-card);
        padding: 8px 9px;
    }
    .brief-mobile-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 8px;
        margin-bottom: 3px;
    }
    .brief-mobile-kicker {
        font-size: .69rem;
        line-height: 1.1;
        font-weight: 900;
        text-transform: uppercase;
    }
    .brief-mobile-player {
        font-size: .78rem;
        line-height: 1.1;
        font-weight: 900;
        text-align: right;
        overflow-wrap: anywhere;
    }
    .brief-mobile-summary {
        color: var(--fpl-muted);
        font-size: .60rem;
        line-height: 1.25;
        margin-bottom: 6px;
    }
    .brief-mobile-metrics {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 4px;
    }
    .brief-mobile-metric {
        min-width: 0;
        border-top: 1px solid var(--fpl-border-soft);
        padding-top: 4px;
    }
    .brief-mobile-metric span {
        display: block;
        color: var(--fpl-muted);
        font-size: .44rem;
        line-height: 1.05;
        font-weight: 900;
        text-transform: uppercase;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .brief-mobile-metric strong {
        display: block;
        color: var(--fpl-text);
        font-size: .66rem;
        line-height: 1.12;
        font-weight: 900;
        margin-top: 2px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .brief-mobile-signal {
        margin-top: 6px;
        padding: 4px 6px;
        border-radius: 5px;
        background: var(--fpl-positive-bg);
        color: var(--fpl-text);
        font-size: .52rem;
        line-height: 1.15;
        font-weight: 800;
    }
}
</style>
""",
        unsafe_allow_html=True,
    )



# ==============================================================================
# TRANSFER EVIDENCE — HISTORICAL MODEL VS ACTUAL
# ==============================================================================
PLAYER_PREDICTION_HISTORY_FILE = "player_prediction_history.json"


def _safe_float(value, default=None):
    try:
        if value is None:
            return default
        out = float(value)
        if math.isnan(out) or math.isinf(out):
            return default
        return out
    except (TypeError, ValueError):
        return default


def _load_player_prediction_history(path=PLAYER_PREDICTION_HISTORY_FILE):
    """Read the frozen per-GW player prediction archive without mutating it."""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _history_row_for_gw(player, gw):
    """Return the player's actual current-season history row for one GW."""
    rows = player.get("current_season_history", []) or []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            if int(row.get("round", 0) or 0) == int(gw):
                return row
        except (TypeError, ValueError):
            continue
    return None


def _actual_xg_from_history_row(row):
    """Official FPL history xG field, with defensive fallbacks for schema changes."""
    if not isinstance(row, dict):
        return None
    for key in ("expected_goals", "xG", "expected_goals_total"):
        value = _safe_float(row.get(key))
        if value is not None:
            return value
    return None


def _actual_defcon_from_history_row(row):
    """Official defensive-contribution count from FPL event/history data."""
    if not isinstance(row, dict):
        return None
    for key in (
        "defensive_contribution",
        "defensive_contributions",
        "defensive_contribution_total",
    ):
        value = _safe_float(row.get(key))
        if value is not None:
            return value
    return None


def build_historical_transfer_evidence(players):
    """
    Compare frozen pre-GW model predictions against actual completed-GW outcomes.

    Uses player_prediction_history.json (`latest` snapshot) so historical evidence
    is prospective rather than today's model rerun with hindsight.
    """
    archive = _load_player_prediction_history()
    if not archive:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), 0

    player_by_id = {}
    for p in players or []:
        pid = p.get("id")
        if pid is None:
            continue
        try:
            player_by_id[str(int(pid))] = p
        except (TypeError, ValueError):
            player_by_id[str(pid)] = p

    aggregates = {}
    matched_gws = set()

    for gw_key, gw_store in archive.items():
        try:
            gw = int(gw_key)
        except (TypeError, ValueError):
            continue
        if not isinstance(gw_store, dict):
            continue

        snapshot = gw_store.get("latest") or gw_store.get("canonical")
        if not isinstance(snapshot, dict):
            continue
        predicted_players = snapshot.get("players", {}) or {}
        if not isinstance(predicted_players, dict):
            continue

        any_actual = False

        for archive_pid, pred in predicted_players.items():
            if not isinstance(pred, dict):
                continue

            raw_pid = pred.get("id", archive_pid)
            try:
                pid = str(int(raw_pid))
            except (TypeError, ValueError):
                pid = str(raw_pid)

            current = player_by_id.get(pid)
            if not current:
                continue

            actual = _history_row_for_gw(current, gw)
            if not isinstance(actual, dict):
                continue

            actual_points = _safe_float(actual.get("total_points"))
            if actual_points is None:
                continue

            predicted_xp = _safe_float(pred.get("predicted_xp"))
            if predicted_xp is None:
                continue

            predicted_xg = _safe_float(pred.get("predicted_xg"), 0.0) or 0.0
            actual_xg = _actual_xg_from_history_row(actual)
            if actual_xg is None:
                actual_xg = 0.0

            minutes = _safe_float(actual.get("minutes"), 0.0) or 0.0
            any_actual = True

            bucket = aggregates.setdefault(
                pid,
                {
                    "Player": current.get("web_name", pred.get("web_name", "")),
                    "Pos": POS_MAP.get(get_position_id(current), pred.get("position", "")),
                    "Team": current.get("team_name", pred.get("team_name", "")),
                    "GWs": 0,
                    "Pred xP": 0.0,
                    "Actual Pts": 0.0,
                    "Pred xG": 0.0,
                    "Actual xG": 0.0,
                    "Minutes": 0.0,
                },
            )
            bucket["GWs"] += 1
            bucket["Pred xP"] += predicted_xp
            bucket["Actual Pts"] += actual_points
            bucket["Pred xG"] += predicted_xg
            bucket["Actual xG"] += actual_xg
            bucket["Minutes"] += minutes

        if any_actual:
            matched_gws.add(gw)

    rows = []
    for item in aggregates.values():
        if int(item.get("GWs", 0) or 0) <= 0:
            continue
        row = dict(item)
        row["Δ Pts"] = row["Actual Pts"] - row["Pred xP"]
        row["Δ xG"] = row["Actual xG"] - row["Pred xG"]

        for col in ("Pred xP", "Actual Pts", "Δ Pts"):
            row[col] = round(float(row[col]), 2)
        for col in ("Pred xG", "Actual xG", "Δ xG"):
            row[col] = round(float(row[col]), 3)
        row["Minutes"] = round(float(row["Minutes"]), 0)
        rows.append(row)

    evidence_df = pd.DataFrame(rows)
    if evidence_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), len(matched_gws)

    over = evidence_df.sort_values(
        ["Δ Pts", "Actual Pts", "Pred xP"],
        ascending=[False, False, False],
    ).head(12).reset_index(drop=True)

    under = evidence_df.sort_values(
        ["Δ Pts", "Pred xP", "Actual Pts"],
        ascending=[True, False, True],
    ).head(12).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Actual DefCon reliability from official completed-GW player history.
    # Thresholds are the FPL defensive-contribution thresholds:
    # DEF 10, MID/FWD 12. Goalkeepers do not use this DefCon route.
    # Denominator shown to the user is completed GWs, with Apps alongside it.
    # ------------------------------------------------------------------
    completed_gws = sorted(matched_gws)
    defcon_rows = []

    for p in players or []:
        pos_id = get_position_id(p)
        threshold = 10 if pos_id == 2 else (12 if pos_id in (3, 4) else None)
        if threshold is None:
            continue

        hits = 0
        apps = 0
        total_dc = 0.0
        last_dc = None

        for gw in completed_gws:
            actual = _history_row_for_gw(p, gw)
            if not isinstance(actual, dict):
                continue
            minutes = _safe_float(actual.get("minutes"), 0.0) or 0.0
            dc = _actual_defcon_from_history_row(actual)
            if dc is None:
                continue

            if minutes > 0:
                apps += 1
                total_dc += dc
                last_dc = dc
                if dc >= threshold:
                    hits += 1

        if apps <= 0:
            continue

        gw_den = max(len(completed_gws), 1)
        defcon_rows.append(
            {
                "Player": p.get("web_name", ""),
                "Pos": POS_MAP.get(pos_id, ""),
                "Team": p.get("team_name", ""),
                "Hits / GWs": f"{hits}/{gw_den}",
                "Apps": apps,
                "Hit rate": round(100.0 * hits / gw_den, 1),
                "Avg DC": round(total_dc / apps, 2),
                "Last DC": round(last_dc or 0.0, 1),
                "Threshold": threshold,
            }
        )

    defcon = pd.DataFrame(defcon_rows)
    if not defcon.empty:
        defcon = defcon.sort_values(
            ["Hit rate", "Avg DC", "Apps"],
            ascending=[False, False, False],
        ).head(16).reset_index(drop=True)

    return over, under, defcon, len(matched_gws)



def market_watch_rows(players_subset, target_gws):
    """
    Market Watch rows tied directly to the currently selected horizon.

    Avg xP = average per GW across the selected horizon.
    Horizon xP = total projected xP across the selected horizon.
    """
    subset = list(players_subset or [])
    gws = list(target_gws or [])
    df = player_rows(subset, gws)
    if df.empty:
        return df

    horizon_totals = [
        round(
            sum(player_gw_xp(p, gw, optimizer=False) for gw in gws),
            2,
        )
        for p in subset
    ]
    df["Horizon xP"] = horizon_totals

    # Put horizon-sensitive outputs next to each other.
    preferred = [
        "Player",
        "Pos",
        "Team",
        "Cost",
        "Avg predicted xP",
        "Horizon xP",
        "Expected mins",
        "26/27 xG/90",
        "26/27 xA/90",
        "Form",
        "Selected %",
        "Availability",
        "Avg FDR",
    ]
    cols = [c for c in preferred if c in df.columns]
    extras = [c for c in df.columns if c not in cols]
    return df[cols + extras]



def _fmt_card_value(value, digits=2, suffix=""):
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "—"
        if isinstance(value, (int, float)):
            return f"{value:.{digits}f}{suffix}"
        return f"{value}{suffix}"
    except Exception:
        return "—"


def render_market_watch_mobile_table(df, mode="popular", limit=12):
    """Compact phone table: still a table, but only decision-useful columns."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        st.info("No Market Watch players available.")
        return

    compact = df.head(int(limit)).copy()

    # Keep the phone table readable without forcing a huge 12-column canvas.
    if mode == "popular":
        wanted = [
            "Player",
            "Pos",
            "Cost",
            "Avg predicted xP",
            "Horizon xP",
            "Selected %",
        ]
    else:
        wanted = [
            "Player",
            "Pos",
            "Cost",
            "Avg predicted xP",
            "Horizon xP",
            "Avg FDR",
        ]

    cols = [c for c in wanted if c in compact.columns]
    compact = compact[cols]

    # Shorter headers only for the phone rendering.
    compact = compact.rename(
        columns={
            "Avg predicted xP": "Avg xP",
            "Horizon xP": "Horizon",
            "Selected %": "Owned %",
            "Avg FDR": "FDR",
        }
    )

    st.markdown(
        '<div class="mw-phone-table">'
        + _desktop_transfer_table_html(compact)
        + '</div>',
        unsafe_allow_html=True,
    )



def render_evidence_mobile_table(df, mode, limit=12):
    """Compact evidence table for phones; no card conversion."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        st.info("No matching historical evidence is available yet.")
        return

    compact = df.head(int(limit)).copy()

    if mode == "defcon":
        wanted = [
            "Player",
            "Hits / GWs",
            "Hit rate",
            "Avg DC",
            "Last DC",
        ]
        compact = compact[[c for c in wanted if c in compact.columns]]
        compact = compact.rename(
            columns={
                "Hits / GWs": "Hits/GW",
                "Hit rate": "Hit %",
                "Avg DC": "Avg DC",
                "Last DC": "Last DC",
            }
        )
    else:
        wanted = [
            "Player",
            "Pred xP",
            "Actual Pts",
            "Δ Pts",
            "Pred xG",
            "Actual xG",
        ]
        compact = compact[[c for c in wanted if c in compact.columns]]
        compact = compact.rename(
            columns={
                "Actual Pts": "Actual",
                "Pred xG": "P xG",
                "Actual xG": "A xG",
            }
        )

    st.markdown(
        '<div class="evidence-phone-table">'
        + _desktop_transfer_table_html(compact)
        + '</div>',
        unsafe_allow_html=True,
    )



def render_transfer_evidence(players):
    """Historical evidence: desktop tables, phone-first compact cards."""
    over, under, defcon, completed_gw_count = build_historical_transfer_evidence(players)

    with st.container(key="transfer_evidence"):
        st.markdown("#### 📊 Transfer Evidence")

        if completed_gw_count:
            st.caption(
                f"Frozen pre-deadline predictions versus official actuals across "
                f"{completed_gw_count} completed Gameweeks."
            )
        else:
            st.caption(
                "Historical evidence appears once frozen predictions can be matched "
                "to completed-GW actuals."
            )

        evidence_mode = st.radio(
            "Transfer evidence view",
            ["📈 Over", "📉 Under", "🛡️ DefCon"],
            horizontal=True,
            label_visibility="collapsed",
            key="transfer_evidence_mode",
        )

        common_cols = [
            "Player", "Pos", "Team", "GWs",
            "Pred xP", "Actual Pts", "Δ Pts",
            "Pred xG", "Actual xG", "Δ xG",
        ]

        if evidence_mode == "📈 Over":
            st.caption(
                "Actual points exceeded the model's frozen xP by the largest margin."
            )
            selected_df = over
            mode_key = "over"
            sort_col = "Δ Pts"
            sort_desc = True

        elif evidence_mode == "📉 Under":
            st.caption(
                "Actual points trailed the model's frozen xP by the largest margin."
            )
            selected_df = under
            mode_key = "under"
            sort_col = "Δ Pts"
            sort_desc = False

        else:
            st.caption(
                "Official DefCon reliability. DEF threshold 10; MID/FWD threshold 12."
            )
            selected_df = defcon
            mode_key = "defcon"
            sort_col = "Hit rate"
            sort_desc = True

        if selected_df is None or selected_df.empty:
            st.info("No matching historical evidence is available yet.")
        else:
            display_df = (
                selected_df[[c for c in common_cols if c in selected_df.columns]]
                if mode_key != "defcon"
                else selected_df
            )

            with st.container(key="transfer_evidence_desktop"):
                render_sortable_transfer_table(
                    display_df,
                    height=390,
                    default_sort=sort_col,
                    default_desc=sort_desc,
                )

            with st.container(key="transfer_evidence_mobile"):
                render_evidence_mobile_table(
                    selected_df,
                    mode_key,
                    limit=12,
                )



def _model_signal_grid_html(insights):
    """One coherent Neumorphic signal grid for desktop and mobile."""
    cards = []
    title_override = {
        "risk": "Trap / Risk",
        "upside": "Best Upside",
        "differential": "Differential",
        "value": "Best Value",
    }

    for item in insights or []:
        kind = str(item.get("kind", ""))
        title = title_override.get(kind, str(item.get("title", "")))
        metrics = item.get("metrics", []) or []

        metric_html = "".join(
            '<div class="transfer-signal-metric">'
            f'<span>{html.escape(str(label))}</span>'
            f'<strong>{html.escape(str(value))}</strong>'
            '</div>'
            for label, value in metrics[:4]
        )

        cards.append(
            '<article class="transfer-signal-card">'
            '<div class="transfer-signal-head">'
            f'<span>{html.escape(str(item.get("icon", "")))} '
            f'{html.escape(title)}</span>'
            f'<strong>{html.escape(str(item.get("player", "")))}</strong>'
            '</div>'
            f'<div class="transfer-signal-summary">{html.escape(str(item.get("summary", "")))}</div>'
            f'<div class="transfer-signal-metrics">{metric_html}</div>'
            '</article>'
        )

    return '<div class="transfer-signal-grid">' + "".join(cards) + '</div>'


def render_model_signals(players, target_gws):
    insights = build_transfer_brief(players, target_gws)
    if not insights:
        return

    with st.container(key="transfer_model_signals"):
        st.markdown("#### 🎯 Model Signals")
        st.caption(
            "Compact forward-looking signals from the same transfer model used by the planner."
        )
        st.markdown(
            _model_signal_grid_html(insights),
            unsafe_allow_html=True,
        )


# ==============================================================================
# PUBLIC FPL SQUAD IMPORT
# ==============================================================================
FPL_API_BASE = "https://fantasy.premierleague.com/api"
TOTAL_GAMEWEEKS = 38


def normalize_fpl_entry_id(value):
    """Return a positive integer FPL Entry ID, or None for invalid input."""
    try:
        entry_id = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return entry_id if entry_id > 0 else None


def estimate_public_free_transfers(history, last_public_gw, first_gw=None):
    """Replay 2026/27 transfer allowances through the last public deadline."""
    if not isinstance(history, dict):
        return None
    weeks = history.get("current")
    chips = history.get("chips")
    if not isinstance(weeks, list) or not isinstance(chips, list):
        return None

    try:
        by_week = {int(row["event"]): row for row in weeks}
        first_gw = int(first_gw) if first_gw is not None else min(by_week)
        unlimited = {int(chip["event"]) for chip in chips
                     if chip["name"] in {"wildcard", "freehit"}}
        if len(by_week) != len(weeks) or not 1 <= first_gw <= last_public_gw:
            return None
        if any(gw not in by_week for gw in range(first_gw, last_public_gw + 1)):
            return None

        free = 1  # No transfer usage from building the initial squad carries forward.
        for gw in range(first_gw + 1, last_public_gw + 1):
            if gw in unlimited:
                continue  # Wildcard and Free Hit preserve the bank without adding one.
            used = int(by_week[gw]["event_transfers"])
            cost = by_week[gw].get("event_transfers_cost")
            if used < 0 or (cost is not None and int(cost) != 4 * max(0, used - free)):
                return None
            free = min(5, max(0, free - used) + 1)
        return free
    except (KeyError, TypeError, ValueError):
        return None


def fetch_public_fpl_squad(entry_id, preferred_gw=None):
    """Load the latest publicly published 15-player squad for an FPL Entry ID."""
    entry_id = normalize_fpl_entry_id(entry_id)
    if entry_id is None:
        return None, "Enter a valid positive FPL Team ID / Entry ID."

    try:
        entry_response = requests.get(f"{FPL_API_BASE}/entry/{entry_id}/", timeout=10)
    except requests.RequestException as exc:
        return None, f"Could not connect to the FPL API: {exc}"

    if entry_response.status_code == 404:
        return None, "That FPL Team ID / Entry ID was not found."
    if entry_response.status_code != 200:
        return None, f"FPL API returned HTTP {entry_response.status_code} while checking that Entry ID."

    try:
        entry_data = entry_response.json()
    except ValueError:
        return None, "FPL API returned an unreadable response for that Entry ID."

    try:
        start_gw = int(preferred_gw) if preferred_gw is not None else TOTAL_GAMEWEEKS
    except (TypeError, ValueError):
        start_gw = TOTAL_GAMEWEEKS
    start_gw = max(1, min(TOTAL_GAMEWEEKS, start_gw))

    for gw in range(start_gw, 0, -1):
        try:
            picks_response = requests.get(
                f"{FPL_API_BASE}/entry/{entry_id}/event/{gw}/picks/", timeout=10
            )
        except requests.RequestException as exc:
            return None, f"Could not connect to the FPL API: {exc}"

        if picks_response.status_code != 200:
            continue
        try:
            picks_data = picks_response.json()
        except ValueError:
            continue

        picks = picks_data.get("picks", []) if isinstance(picks_data, dict) else []
        element_ids = [
            p.get("element") for p in picks
            if isinstance(p, dict) and p.get("element") is not None
        ]
        unique_ids = list(dict.fromkeys(element_ids))
        if len(unique_ids) != 15:
            continue

        entry_history = picks_data.get("entry_history", {}) if isinstance(picks_data, dict) else {}
        try:
            bank_m = float(entry_history.get("bank", 0) or 0) / 10.0
        except (TypeError, ValueError):
            bank_m = 0.0

        history = None
        try:
            history_response = requests.get(f"{FPL_API_BASE}/entry/{entry_id}/history/", timeout=10)
            if history_response.status_code == 200:
                history = history_response.json()
        except (requests.RequestException, ValueError):
            pass  # Public history is optional. Keep the squad import usable.

        return {
            "entry_id": entry_id,
            "entry_name": entry_data.get("name") or "",
            "gameweek": gw,
            "element_ids": unique_ids,
            "pricing": load_prices(FPL_API_BASE, entry_id, unique_ids, gw,
                                   entry_data.get("started_event"), history),
            "bank_m": bank_m,
            "estimated_free_transfers": estimate_public_free_transfers(
                history, gw, entry_data.get("started_event"),
            ),
        }, None

    return None, (
        "No publicly available 15-player squad was found for this entry yet. "
        "This can happen before a deadline when the newest picks are not public."
    )


def reset_transfer_prices(pricing):
    st.session_state["transfer_pricing"] = pricing or {}
    st.session_state["transfer_sell_values"] = {}
    for key in list(st.session_state):
        if key.startswith("sell_amount_") or key in ("transfer_chip_budget", "persisted_transfer_chip_budget"):
            st.session_state.pop(key, None)


def apply_transfer_fpl_squad(import_result, all_players):
    """Validate an imported FPL squad and make it the Transfers-page owned squad."""
    imported_ids = list((import_result or {}).get("element_ids", []) or [])
    if len(imported_ids) != 15:
        return False, "The imported FPL squad does not contain exactly 15 players."

    available_ids = {str(p.get("id")) for p in (all_players or []) if p.get("id") is not None}
    missing = [pid for pid in imported_ids if str(pid) not in available_ids]
    if missing:
        return False, (
            "The FPL squad was found, but one or more players are missing from the "
            "current prediction dataset. Run the normal pipeline and try again."
        )

    st.session_state["persisted_transfer_squad_ids"] = list(imported_ids)
    reset_transfer_prices(import_result.get("pricing"))
    st.session_state["last_transfer_fpl_entry_id"] = import_result.get("entry_id")
    imported_bank_m = float(import_result.get("bank_m", 0.0) or 0.0)
    st.session_state["transfer_fpl_import_info"] = {
        "entry_id": import_result.get("entry_id"),
        "entry_name": import_result.get("entry_name", ""),
        "gameweek": import_result.get("gameweek"),
        "bank_m": imported_bank_m,
        "estimated_free_transfers": import_result.get("estimated_free_transfers"),
    }
    # Keep the imported official bank in a durable non-widget key. Streamlit
    # may remove widget state when navigating to another page, but this value
    # survives and can repopulate the sidebar when the user returns.
    st.session_state["persisted_transfer_starting_itb"] = imported_bank_m

    # Apply on the next rerun, before the sidebar number_input is instantiated.
    st.session_state["_pending_transfer_starting_itb"] = imported_bank_m
    if import_result.get("estimated_free_transfers") is not None:
        st.session_state["_pending_transfer_starting_ft"] = import_result["estimated_free_transfers"]
    for pos_id in [1, 2, 3, 4]:
        st.session_state.pop(f"transfer_team_pos_{pos_id}", None)
    return True, None


# ==============================================================================
# UI
# ==============================================================================

# Transfers page vertical start — presentation only.
st.markdown(
    r"""
<style>
div[data-testid="stMainBlockContainer"] {
    padding-top: 1.0rem !important;
}
@media (max-width: 640px) {
    div[data-testid="stMainBlockContainer"] {
        padding-top: 0.55rem !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

players, source_file = load_players()
if not players:
    st.error(
        "Could not load `fpl_predictions_latest.json`. Run the prediction pipeline "
        "before opening the Transfers page."
    )
    st.stop()

gws = available_gameweeks(players)
if not gws:
    st.error("No Gameweek prediction maps were found.")
    st.stop()

# --------------------------------------------------------------------------
# TRANSFER SUB-VIEW NAVIGATION
# Mirrors Predictions-page internal navigation while keeping the bottom dock
# unchanged. The existing Transfer Planner remains the default/main view.
# --------------------------------------------------------------------------
st.sidebar.header("🔁 Transfer Views")
transfer_view = st.sidebar.radio(
    "Transfer view",
    ["Transfer Planner", "Buy, Monitor, Sell, Avoid", "Player Comparison", "FDR"],
    key="transfers_subview",
    label_visibility="collapsed",
)

if transfer_view == "Buy, Monitor, Sell, Avoid":
    from transfer_views.buy_monitor_sell_avoid import render_buy_monitor_sell_avoid

    transfer_sidebar_view_host = st.sidebar.empty()
    transfer_main_view_host = st.empty()
    transfer_sidebar_view_host.empty()
    transfer_main_view_host.empty()

    with transfer_main_view_host.container():
        render_buy_monitor_sell_avoid(
            players=players,
            gameweeks=gws,
            render_table=render_sortable_transfer_table,
            sidebar_host=transfer_sidebar_view_host,
            planner_classifier=squad_decision_classification,
            planner_candidates=_single_transfer_candidates,
            planner_weighted_xp=weighted_horizon_xp,
            planner_opportunity=opportunity_score,
            planner_sell_priority=transfer_out_priority_score,
            planner_hold_quality=owned_hold_quality_score,
            planner_recent_profile=recent_points_profile,
            planner_team_target_keys=_active_team_target_keys,
        )
    # Stop here so none of the existing Transfer Planner controls/body are drawn
    # underneath the selected internal view.
    st.stop()

if transfer_view == "FDR":
    from transfer_views.fdr import render_fdr_page
    render_fdr_page(gws)
    st.stop()

if transfer_view == "Player Comparison":
    from transfer_views.player_comparison import render_player_comparison_page
    render_player_comparison_page(players, gws)
    st.stop()

# Default/main Transfers view. Keep the existing page unchanged below this point.
st.markdown("## 🔁 Transfer Planner")
st.caption(
    "Find popular picks, differentials and enablers, compare direct replacements, "
    "or enter your full squad and generate a week-by-week transfer route."
)

# --------------------------------------------------------------------------
# TEAM PAGE IMPORT
# --------------------------------------------------------------------------
team_import_payload = st.session_state.get("team_to_transfers_payload")
imported_team_players = resolve_team_handoff_players(
    team_import_payload,
    players,
)

if team_import_payload and imported_team_players:
    imported_start = int(
        team_import_payload.get("start_gw", gws[0]) or gws[0]
    )
    imported_end = int(
        team_import_payload.get("end_gw", imported_start) or imported_start
    )

    valid_start = imported_start if imported_start in gws else gws[0]
    valid_end_candidates = [gw for gw in gws if gw >= valid_start]
    valid_end = (
        imported_end
        if imported_end in valid_end_candidates
        else valid_end_candidates[min(2, len(valid_end_candidates) - 1)]
    )

    # Seed only on a fresh handoff. Widget state then remains user-editable.
    import_token = (
        tuple(sorted(player_key(p) for p in imported_team_players)),
        valid_start,
        valid_end,
    )
    if st.session_state.get("_team_import_token") != import_token:
        st.session_state["_team_import_token"] = import_token
        info = st.session_state.get("fpl_import_info") or {}
        pricing = None
        if info.get("entry_id") and set(map(str, info["element_ids"])) == set(map(str, team_import_payload["player_ids"])):
            imported, _ = fetch_public_fpl_squad(info["entry_id"], info["gameweek"])
            if imported:
                pricing = imported["pricing"]
        reset_transfer_prices(pricing)

        # Durable squad state, independent of page widget lifecycle.
        st.session_state["persisted_transfer_squad_ids"] = [
            p.get("id")
            for p in imported_team_players
            if p.get("id") is not None
        ]

        st.session_state["transfer_start_gw"] = valid_start
        st.session_state["transfer_end_gw"] = valid_end
        # Shared durable horizon keeps Team + Transfers synchronized.
        st.session_state["persisted_horizon_start_gw"] = valid_start
        st.session_state["persisted_horizon_end_gw"] = valid_end
        handoff_bank_m = float(
            team_import_payload.get("bank_m", 0.0) or 0.0
        )
        st.session_state["transfer_starting_itb"] = handoff_bank_m
        st.session_state["persisted_transfer_starting_itb"] = handoff_bank_m
        if team_import_payload.get("starting_ft") is not None:
            st.session_state["transfer_starting_ft"] = int(team_import_payload["starting_ft"])

# If an FPL-ID import just loaded, sync its official bank value before the
# sidebar widget is instantiated. This keeps manual Transfers and imported
# Transfers on the same effective budget automatically.
if "_pending_transfer_starting_itb" in st.session_state:
    imported_itb = float(
        st.session_state.pop("_pending_transfer_starting_itb") or 0.0
    )
    st.session_state["transfer_starting_itb"] = imported_itb
    st.session_state["persisted_transfer_starting_itb"] = imported_itb

if "_pending_transfer_starting_ft" in st.session_state:
    st.session_state["transfer_starting_ft"] = st.session_state.pop("_pending_transfer_starting_ft")
elif "transfer_starting_ft" not in st.session_state and "persisted_transfer_starting_ft" in st.session_state:
    st.session_state["transfer_starting_ft"] = st.session_state["persisted_transfer_starting_ft"]

# Streamlit can remove page-widget keys while navigating between pages.
# Restore Money in the bank from our durable copy whenever Transfers is opened.
if (
    "transfer_starting_itb" not in st.session_state
    and "persisted_transfer_starting_itb" in st.session_state
):
    st.session_state["transfer_starting_itb"] = float(
        st.session_state.get("persisted_transfer_starting_itb", 0.0) or 0.0
    )

# Restore page-specific horizon widgets from the shared durable copy before
# Streamlit instantiates them. This prevents GW4→GW4 becoming GW4→GW8 merely
# because the user navigated away and back.
if (
    "transfer_start_gw" not in st.session_state
    and st.session_state.get("persisted_horizon_start_gw") in gws
):
    st.session_state["transfer_start_gw"] = int(
        st.session_state["persisted_horizon_start_gw"]
    )

# If the FPL deadline has advanced the prediction range, an old Streamlit
# session can still hold the now-closed GW. Force the planner onto the first
# actionable GW instead of retaining the stale value.
if st.session_state.get("transfer_start_gw") not in gws:
    st.session_state["transfer_start_gw"] = int(gws[0])
    st.session_state["persisted_horizon_start_gw"] = int(gws[0])

with st.sidebar:
    st.markdown("### 📅 Transfer horizon")
    start_gw = st.selectbox(
        "Start Gameweek",
        gws,
        index=0,
        format_func=lambda x: f"Gameweek {x}",
        key="transfer_start_gw",
    )
    possible_end = [gw for gw in gws if gw >= start_gw]
    default_end_idx = min(2, len(possible_end) - 1)

    # Restore the shared end-GW when this page's widget key was discarded.
    if (
        "transfer_end_gw" not in st.session_state
        and st.session_state.get("persisted_horizon_end_gw") in possible_end
    ):
        st.session_state["transfer_end_gw"] = int(
            st.session_state["persisted_horizon_end_gw"]
        )

    # If the user changes Start GW, keep End GW legal.
    if st.session_state.get("transfer_end_gw") not in possible_end:
        st.session_state["transfer_end_gw"] = possible_end[default_end_idx]

    end_gw = st.selectbox(
        "End Gameweek",
        possible_end,
        index=default_end_idx,
        format_func=lambda x: f"Gameweek {x}",
        key="transfer_end_gw",
    )

    # Persist every user horizon change independently of page widget lifecycle.
    st.session_state["persisted_horizon_start_gw"] = int(start_gw)
    st.session_state["persisted_horizon_end_gw"] = int(end_gw)

    target_gws = [gw for gw in gws if start_gw <= gw <= end_gw]

    st.info(
        f"**ACTIVE TRANSFER HORIZON:** "
        f"GW{target_gws[0]} - GW{target_gws[-1]}"
    )

    st.markdown("### 💰 Transfer state")
    # [KEYWORD: TRANSFER_CHIP_MODE] Explicit previews only; never overwrite the
    # uploaded owned squad, spend FTs, or carry a Free Hit squad into later GWs.
    if 'transfer_chip_mode' not in st.session_state:
        st.session_state['transfer_chip_mode'] = st.session_state.get('persisted_transfer_chip_mode', 'Normal transfers')
    transfer_chip_mode = st.radio(
        'Transfer mode', ['Normal transfers', 'Free Hit', 'Wildcard'],
        key='transfer_chip_mode',
        help='The chip is activated in the start Gameweek. Free Hit targets that week; Wildcard targets the selected horizon.',
    )
    st.session_state['persisted_transfer_chip_mode'] = transfer_chip_mode
    starting_itb = st.number_input(
        "Money in the bank (£m)",
        min_value=0.0,
        max_value=20.0,
        value=0.0,
        step=0.1,
        key="transfer_starting_itb",
    )
    st.session_state["persisted_transfer_starting_itb"] = float(
        starting_itb or 0.0
    )

    starting_ft = st.number_input(
        "Free transfers available now",
        min_value=1,
        max_value=5,
        value=1,
        step=1,
        key="transfer_starting_ft",
        help="Public FPL imports estimate this from published gameweeks. Adjust it if you have made transfers since the last public deadline.",
    )
    st.session_state["persisted_transfer_starting_ft"] = int(starting_ft)
    saved_ft_cap = st.number_input(
        "Saved FT cap",
        min_value=1,
        max_value=5,
        value=5,
        step=1,
        help=(
            "The route earns one new free transfer each Gameweek and rolls unused "
            "transfers up to this cap."
        ),
    )

    st.markdown("### 🩹 Paid transfers / hits")
    allow_hits = st.checkbox(
        "Request a hit in the opening gameweek",
        value=False,
        help=(
            "Request a hit for a player who strengthens the opening XI and is useful again next week. "
            "Weekly optimal XI players are preferred. Other starters can qualify when no preferred hit works. "
            "The full route must stay ahead of rolling after deductions."
        ),
        key="transfer_allow_hits",
    )

    max_hits_per_gw = st.number_input(
        "Maximum hits in one Gameweek",
        min_value=1,
        max_value=5,
        value=1,
        step=1,
        disabled=not allow_hits,
        help=(
            "For example, 2 allows up to two paid transfers (-8) per Gameweek."
        ),
        key="transfer_max_hits_per_gw",
    )

    effective_max_hits = int(max_hits_per_gw) if allow_hits else 0

# Transfer Intelligence Brief removed from the main page flow.
# Market Watch is rendered responsively after the two transfer tools.

st.markdown("### 🔄 Direct Transfer Finder")
st.caption(
    "Choose a player you own and compare the best same-position replacements "
    "for the selected horizon."
)

player_options = sorted(
    players,
    key=lambda p: (
        get_position_id(p),
        -get_selected_percent(p),
        p.get("web_name", ""),
    ),
)

player_lookup = {
    f"{p.get('web_name')} — {POS_MAP.get(get_position_id(p))} — "
    f"{p.get('team_name')} — £{get_cost_m(p):.1f}M": p
    for p in player_options
}

selected_out_label = st.selectbox(
    "Player A (transfer out)",
    ["Select a player..."] + list(player_lookup.keys()),
)

if selected_out_label != "Select a player...":
    player_out = player_lookup[selected_out_label]
    direct_budget = st.number_input(
        "Extra money available for this transfer (£m)",
        min_value=0.0,
        max_value=20.0,
        value=float(starting_itb),
        step=0.1,
        key="direct_transfer_budget",
    )

    # For a direct finder without a known full squad, use a temporary one-player
    # squad so budget/position filtering still works; club max-3 is handled once
    # the full team is entered below.
    owned_stub = [player_out]
    recs = best_replacement_for_player(
        player_out,
        owned_stub,
        players,
        direct_budget,
        target_gws,
        # Direct Finder is an exploration tool, so do not arbitrarily hide
        # valid same-position replacements. The recommendation engine still
        # ranks every candidate by projected gain/opportunity score.
        top_n=max(1, len(players)),
    )

    # ----------------------------------------------------------------------
    # DIRECT FINDER RANKING
    # ----------------------------------------------------------------------
    # Rank the selected/current player in the SAME comparison universe as the
    # suggested replacements. This makes "hold vs sell" immediately visible.
    #
    # Rank PLAYER QUALITY consistently for every row. Previously replacements
    # were ranked by "gain vs current + candidate bonus", while the owned player
    # had zero gain. That made "Current player rank" look much worse than the
    # player's actual projected standing.
    current_horizon_xp = weighted_horizon_xp(player_out, target_gws)

    ranked_entries = [
        {
            "player": player_out,
            "gain": 0.0,
            "in_xp": current_horizon_xp,
            "rank_score": (
                team_aligned_horizon_score(player_out, target_gws)
                + 0.02 * opportunity_score(player_out, target_gws)
            ),
            "is_current": True,
        }
    ]

    for rec in recs:
        p = rec["player"]
        ranked_entries.append({
            **rec,
            "rank_score": (
                team_aligned_horizon_score(p, target_gws)
                + 0.02 * opportunity_score(p, target_gws)
            ),
            "is_current": False,
        })

    ranked_entries.sort(
        key=lambda item: item.get("rank_score", float("-inf")),
        reverse=True,
    )

    rows = []
    current_rank = None

    for rank, item in enumerate(ranked_entries, start=1):
        p = item["player"]
        is_current = bool(item.get("is_current", False))

        if is_current:
            current_rank = rank

        rows.append({
            "Rank": rank,
            "Player": (
                f"{p.get('web_name', '')}  ★ CURRENT"
                if is_current
                else p.get("web_name", "")
            ),
            "Cost": f"£{get_cost_m(p):.1f}M",
            "Status": transfer_availability_display(p),
            "GW Score": int(float(p.get("event_points", 0) or 0)),
            "Form": round(float(p.get("form", 0) or 0), 1),
            "Team": p.get("team_name", ""),
            f"GW{start_gw} Opp": fixture_label(p, start_gw),
            f"GW{start_gw} xP": round(
                player_gw_xp(p, start_gw, optimizer=False),
                2,
            ),
            "Horizon xP": round(item["in_xp"], 2),
            "Gain vs out": round(item["gain"], 2),
            "Exp mins": round(get_expected_minutes(p), 1),
            "Selected %": round(get_selected_percent(p), 1),
        })

    if rows:
        players_above = max(0, (current_rank or 1) - 1)
        total_ranked = len(rows)

        current_status, current_status_group, current_chance, current_news = (
            transfer_availability_detail(player_out)
        )

        # Desktop keeps the existing four-column summary.
        with st.container(key="direct_finder_summary_desktop"):
            r1, r2, r3, r4 = st.columns(4)

            r1.metric(
                "Current player rank",
                f"#{current_rank} / {total_ranked}",
            )

            # Use the exact same Streamlit metric component as the neighbouring
            # cards so Current Status has identical background, radius and shadow
            # in both Light and Dark mode.
            r2.metric("Current status", current_status)
            r3.metric("Players ranked above", players_above)
            r4.metric("Current horizon xP", f"{current_horizon_xp:.2f}")

        # Phone summary is one compact information strip. It explains the state
        # without consuming half a screen with four large Streamlit metric cards.
        with st.container(key="direct_finder_summary_mobile"):
            status_class = (
                "available" if current_status_group == "available"
                else "out" if current_status_group == "out"
                else "flagged"
            )
            st.markdown(
                f"""
<div class="direct-mobile-summary">
  <div><span>Rank</span><strong>#{current_rank}/{total_ranked}</strong></div>
  <div><span>Status</span><strong class="direct-status-{status_class}">{html.escape(str(current_status))}</strong></div>
  <div><span>Above</span><strong>{players_above}</strong></div>
  <div><span>Horizon xP</span><strong>{current_horizon_xp:.2f}</strong></div>
</div>
""",
                unsafe_allow_html=True,
            )

        st.markdown(
            """
<style>
.st-key-direct_finder_summary_mobile { display: none; }
@media (max-width: 640px) {
    .st-key-direct_finder_summary_desktop { display: none !important; }
    .st-key-direct_finder_summary_mobile { display: block !important; }
    .direct-mobile-summary {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0;
        border: 2px solid var(--fpl-border);
        border-radius: 9px;
        box-shadow: 2px 2px 0 var(--fpl-border);
        background: var(--fpl-card);
        overflow: hidden;
        margin: 4px 0 7px;
    }
    .direct-mobile-summary > div {
        min-width: 0;
        padding: 6px 5px;
        border-right: 1px solid var(--fpl-border-soft);
    }
    .direct-mobile-summary > div:last-child { border-right: 0; }
    .direct-mobile-summary span {
        display: block;
        color: var(--fpl-muted);
        font-size: .43rem;
        font-weight: 900;
        line-height: 1.05;
        text-transform: uppercase;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .direct-mobile-summary strong {
        display: block;
        margin-top: 2px;
        color: var(--fpl-text);
        font-size: .66rem;
        line-height: 1.1;
        font-weight: 900;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .direct-mobile-summary .direct-status-available { color: var(--fpl-text) !important; }
    .direct-mobile-summary .direct-status-flagged { color: #d9a928 !important; }
    .direct-mobile-summary .direct-status-out { color: #ff6b6b !important; }
}
</style>
""",
            unsafe_allow_html=True,
        )

        if current_news:
            st.caption(f"🩺 **{player_out.get('web_name', '')}:** {current_news}")

        if current_rank == 1:
            with st.container(key="direct_finder_note_desktop"):
                st.markdown(
                    '<div class="direct-neutral-note">'
                    'Your selected player ranks first in this affordable same-position '
                    'comparison — the model currently favours a <b>HOLD</b>.'
                    '</div>',
                    unsafe_allow_html=True,
                )
            with st.container(key="direct_finder_note_mobile"):
                st.markdown(
                    '<div class="direct-neutral-note">✅ <b>HOLD:</b> your player ranks first among affordable same-position options.</div>',
                    unsafe_allow_html=True,
                )
        elif players_above <= 3:
            position_noun = {
                1: "goalkeeper",
                2: "defender",
                3: "midfielder",
                4: "forward",
            }.get(get_position_id(player_out), "same-position player")
            position_label = (
                position_noun if players_above == 1 else f"{position_noun}s"
            )
            comparison_note = (
                f"{players_above} affordable {position_label} project above "
                f"{player_out.get('web_name', 'your player')} for the selected horizon."
            )
            with st.container(key="direct_finder_note_desktop"):
                st.info(comparison_note)
            with st.container(key="direct_finder_note_mobile"):
                st.markdown(
                    f'<div class="direct-mobile-note">ℹ️ {html.escape(comparison_note)}</div>',
                    unsafe_allow_html=True,
                )

        st.markdown(
            """
<style>
.st-key-direct_finder_note_mobile { display: none; }
@media (max-width: 640px) {
    .st-key-direct_finder_note_desktop { display: none !important; }
    .st-key-direct_finder_note_mobile { display: block !important; }
    .direct-mobile-note {
        margin: 3px 0 7px;
        padding: 6px 8px;
        border: 1.5px solid var(--fpl-border);
        border-radius: 7px;
        background: var(--fpl-positive-bg);
        color: var(--fpl-positive-text);
        font-size: .60rem;
        line-height: 1.25;
    }
}
</style>
""",
            unsafe_allow_html=True,
        )

        st.caption(
            f"Showing the selected player plus all {len(recs)} eligible "
            "same-position replacements. Default rank uses projected decision "
            "gain plus the same opportunity context as the recommendation engine. "
            "Click any header to re-sort."
        )

        render_sortable_transfer_table(
            pd.DataFrame(rows),
            height=480,
            default_sort="Rank",
            default_desc=False,
        )
    else:
        st.info("No affordable same-position upgrades found for this horizon.")


st.divider()
with st.expander("🧠 My Squad → Strategised Transfer Route", expanded=False):
    st.caption(
        "Load or enter your current 15-player squad, then build the week-by-week "
        "transfer route. Your selected squad remains saved between pages."
    )
    with st.container(key="transfer_fpl_import_card"):
        st.markdown("#### 🔗 Load My FPL Squad")
        fpl_id_col, fpl_load_col = st.columns([3, 1])
        with fpl_id_col:
            transfer_fpl_entry = st.text_input(
                "FPL Team ID / Entry ID",
                value=str(st.session_state.get("last_transfer_fpl_entry_id", "") or ""),
                placeholder="e.g. 1234567",
                key="transfer_fpl_entry_input",
                help="The numeric ID from your FPL team/profile URL — not a footballer's player ID.",
            )
        with fpl_load_col:
            st.write("")
            st.write("")
            transfer_load_fpl = st.button(
                "Load FPL Team",
                type="primary",
                width="stretch",
                key="transfer_load_fpl_team_button",
            )

        if transfer_load_fpl:
            normalized_entry = normalize_fpl_entry_id(transfer_fpl_entry)
            if normalized_entry is None:
                st.error("Enter a valid positive FPL Team ID / Entry ID.")
            else:
                with st.spinner("Loading the latest public FPL squad..."):
                    imported_squad, import_error = fetch_public_fpl_squad(
                        normalized_entry, preferred_gw=gws[0]
                    )
                if import_error or not imported_squad:
                    st.error(import_error or "Could not load that FPL squad.")
                else:
                    imported_ok, validation_error = apply_transfer_fpl_squad(imported_squad, players)
                    if not imported_ok:
                        st.error(validation_error)
                    else:
                        st.session_state["transfer_fpl_import_flash"] = (
                            f"Loaded 15 players from FPL Team ID {normalized_entry} "
                            f"(latest public squad: GW{imported_squad['gameweek']}) "
                            f"with £{float(imported_squad.get('bank_m', 0.0) or 0.0):.1f}m in the bank."
                        )
                        st.rerun()

        transfer_import_flash = st.session_state.pop("transfer_fpl_import_flash", None)
        if transfer_import_flash:
            st.success(f"✅ {transfer_import_flash}")

        transfer_import_info = st.session_state.get("transfer_fpl_import_info")
        if isinstance(transfer_import_info, dict) and transfer_import_info.get("entry_id"):
            import_label = (
                f"FPL Team ID **{transfer_import_info['entry_id']}** · "
                f"Imported from **GW{transfer_import_info.get('gameweek', '?')}**"
            )
            if transfer_import_info.get("entry_name"):
                import_label += f" · **{transfer_import_info['entry_name']}**"
            import_label += (
                f" · Bank **£{float(transfer_import_info.get('bank_m', 0.0) or 0.0):.1f}m**"
            )
            estimate = transfer_import_info.get("estimated_free_transfers")
            if estimate is None:
                import_label += " · Free transfers could not be estimated. Check the sidebar count."
            else:
                import_label += f" · Estimated free transfers after GW{transfer_import_info['gameweek']}: **{estimate}**"
            st.caption(import_label)

    # --------------------------------------------------------------------------
    # PERSISTED TRANSFER SQUAD
    # --------------------------------------------------------------------------
    # Page widget keys can be cleaned by Streamlit when navigating away. Keep the
    # selected squad in a separate ordinary session-state key and rebuild widget
    # defaults whenever the Transfers page is opened again.
    persisted_transfer_ids = {
        str(pid)
        for pid in (st.session_state.get("persisted_transfer_squad_ids", []) or [])
    }

    # A Team-page import is authoritative on first arrival.
    if imported_team_players and not persisted_transfer_ids:
        persisted_transfer_ids = {
            str(p.get("id"))
            for p in imported_team_players
            if p.get("id") is not None
        }
        st.session_state["persisted_transfer_squad_ids"] = list(
            persisted_transfer_ids
        )

    if persisted_transfer_ids:
        st.success(
            f"✅ Squad loaded: {len(persisted_transfer_ids)}/15 players. "
            "It will stay filled while you move between pages."
        )

    pricing = st.session_state.get("transfer_pricing") or {}
    market = pricing.get("market", {})
    if market:
        players = [dict(p, now_cost=market[str(p["id"])], now_cost_m=market[str(p["id"])] / 10)
                   if str(p["id"]) in market else p for p in players]
    with st.container(key="transfer_squad_position_grid"):
        position_columns = st.columns(4)
    selected_by_pos = {}

    for col, pos_id in zip(position_columns, [1, 2, 3, 4]):
        pos_players = [
            p for p in players
            if get_position_id(p) == pos_id
        ]
        labels = {
            f"{p.get('web_name')} ({p.get('team_name')} · £{get_cost_m(p):.1f}M)": p
            for p in sorted(pos_players, key=lambda x: x.get("web_name", ""))
        }

        widget_key = f"transfer_team_pos_{pos_id}"
        desired_labels = [
            label
            for label, p in labels.items()
            if str(p.get("id")) in persisted_transfer_ids
        ]

        # When returning from another page the widget key may have been removed.
        # Re-seed it from the durable squad state every time it is missing.
        if widget_key not in st.session_state:
            st.session_state[widget_key] = desired_labels

        with col:
            chosen = st.multiselect(
                f"{POS_MAP[pos_id]} — choose {POS_LIMITS[pos_id]}",
                list(labels.keys()),
                max_selections=POS_LIMITS[pos_id],
                key=widget_key,
            )
            selected_by_pos[pos_id] = [labels[label] for label in chosen]

    # Persist user edits to the non-widget squad store on every rerun. This is what
    # makes an edited Transfer squad survive Team/App/History navigation as well.
    current_transfer_squad = [
        p
        for pos_id in [1, 2, 3, 4]
        for p in selected_by_pos.get(pos_id, [])
    ]
    if current_transfer_squad:
        st.session_state["persisted_transfer_squad_ids"] = [
            p.get("id")
            for p in current_transfer_squad
            if p.get("id") is not None
        ]

    my_squad = []
    if current_transfer_squad:
        saved = st.session_state.setdefault("transfer_sell_values", {})
        uncertain = []
        with st.expander("Selling prices · check or edit (£m)"):
            st.caption("Enter the selling price shown in FPL. Purchases use market prices. Reloading your squad resets edits.")
            columns = st.columns(3)
            for i, player in enumerate(current_transfer_squad):
                pid = str(player["id"])
                price = round(get_cost_m(player) * 10)
                paid = pricing.get("purchases", {}).get(pid)
                estimated = paid is None or pid in pricing.get("estimates", []) or pid not in market
                if estimated:
                    uncertain.append(player["web_name"])
                default = selling_price(paid if paid is not None else price, price)
                label = f"{player['web_name']} · market £{price/10:.1f}m"
                if paid is not None:
                    label += f" · bought £{paid/10:.1f}m"
                if estimated:
                    label += " (estimate)"
                amount = columns[i % 3].number_input(
                    label, min_value=0.0, max_value=price/10, step=0.1,
                    value=min(price, saved.get(pid, default))/10, key=f"sell_amount_{pid}",
                )
                saved[pid] = round(amount * 10)
                my_squad.append(dict(player, _sell_tenths=saved[pid]))
        if uncertain:
            st.caption("Check estimated selling prices before planning for " + ", ".join(uncertain) + ".")
        if pricing and not market:
            st.warning("Live prices unavailable. Reload your squad to refresh market prices.")

    if my_squad:
        total_cost = sum(get_cost_m(p) for p in my_squad)
        c1, c2, c3 = st.columns(3)
        c1.metric("Players selected", f"{len(my_squad)}/15")
        c2.metric("Squad selling value", f"£{total_cost:.1f}M")
        c3.metric("Money in bank", f"£{starting_itb:.1f}M")

    chip_budget_m = None
    chip_signature = None
    if transfer_chip_mode != 'Normal transfers':
        budget_basis = (round(starting_itb, 1), tuple(sorted((player_key(p), get_cost_m(p)) for p in my_squad)))
        if st.session_state.get("chip_budget_basis") != budget_basis:
            st.session_state["chip_budget_basis"] = budget_basis
            st.session_state.pop("transfer_chip_budget", None)
            st.session_state.pop("persisted_transfer_chip_budget", None)
        # Official sell values may differ; the user supplies the available total.
        if 'transfer_chip_budget' not in st.session_state and 'persisted_transfer_chip_budget' in st.session_state:
            st.session_state['transfer_chip_budget'] = st.session_state['persisted_transfer_chip_budget']
        chip_budget_m = st.number_input(
            'Total chip budget (£m)', min_value=1.0, max_value=150.0,
            value=round(sum(get_cost_m(p) for p in my_squad) + starting_itb, 1) if len(my_squad) == 15 else 100.0,
            step=0.1, key='transfer_chip_budget',
            help='Total available after selling the squad plus money in the bank. Enter 100.6 for £100.6m; do not add the bank twice.',
        )
        st.session_state['persisted_transfer_chip_budget'] = float(chip_budget_m)
        st.caption(
            f'{transfer_chip_mode} in GW{target_gws[0]} · Unlimited transfers · No points deducted. '
            + ('The original squad returns the following week.' if transfer_chip_mode == 'Free Hit'
               else 'Buy the new permanent squad now; optimize weekly lineups through the selected end Gameweek.')
        )
        chip_signature = (
            tuple(sorted((player_key(p), get_cost_m(p)) for p in my_squad)), tuple(sorted(market.items())), tuple(target_gws),
            transfer_chip_mode, int(round(chip_budget_m * 10)),
            os.path.getmtime('fpl_predictions_latest.json'),
        )

    # ----------------------------------------------------------------------
    # SQUAD DECISION BOARD + PLAYER COMPARISON
    # These are presentation/decision-support layers only. They do not alter
    # the route optimizer, prediction model, or transfer-state calculations.
    # ----------------------------------------------------------------------
    if len(my_squad) == 15:
        st.markdown("### 🧭 Squad Decision Board")
        st.caption(
            f"GW{target_gws[0]}–GW{target_gws[-1]} · xP, form, minutes and fixtures. "
            "Starting-XI repairs take priority over bench-only sales."
        )

        board = [
            squad_decision_classification(
                p, my_squad, players, starting_itb, target_gws
            )
            for p in my_squad
        ]

        decision_order = {"KEEP": 0, "HOLD": 1, "SELL": 2}
        board.sort(
            key=lambda r: (
                decision_order.get(r.get("decision"), 9),
                -float(r.get("horizon_xp", 0.0) or 0.0),
            )
        )

        def _decision_df(decision):
            rows = []
            for item in board:
                if item.get("decision") != decision:
                    continue
                p = item["player"]
                next_gw = target_gws[0]
                row = {
                    "Player": p.get("web_name", "—"),
                    "Pos": POS_MAP.get(get_position_id(p), "—"),
                    "Role": item.get("squad_role", "—"),
                    "Horizon xP": round(float(item.get("horizon_xp", 0.0) or 0.0), 2),
                    "Form": round(float(p.get("form", 0.0) or 0.0), 1),
                    "Exp mins": round(float(get_expected_minutes(p) or 0.0), 1),
                    "Next opp": fixture_label(p, next_gw),
                    "Reason": item.get("reason", ""),
                }
                if decision == "SELL":
                    row["Best replacement"] = item.get("replacement", "—")
                rows.append(row)
            return pd.DataFrame(rows)

        keep_df = _decision_df("KEEP")
        hold_df = _decision_df("HOLD")
        sell_df = _decision_df("SELL")

        # [KEYWORD: COMPACT_MOBILE_DECISION_BOARD] One category-filtered board on
        # every device; never render a second desktop copy below the same data.
        with st.container(key="transfer_decision_board"):
            selected = st.segmented_control(
                "Squad decisions", ["All", "Keep", "Hold", "Sell"], default="All",
                required=True, key="transfer_decision_mobile_filter",
                format_func=lambda value: f"{value} ({len(board) if value=='All' else sum(item.get('decision')==value.upper() for item in board)})",
                label_visibility="collapsed", width="stretch", wrap=False,
            )
            frames = [frame.assign(Decision=label) for frame,label in
                      ((keep_df,"Keep"),(hold_df,"Hold"),(sell_df,"Sell")) if not frame.empty]
            mobile_board = pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
            if not mobile_board.empty:
                if selected and selected != "All":
                    mobile_board = mobile_board[mobile_board["Decision"]==selected]
                compact_board = mobile_board.rename(columns={"Horizon xP":"xP","Next opp":"Next"})
                render_neo_table(compact_board[["Player","Decision","xP","Next"]],
                                 max_height=320, compact=False, extra_class="transfer-decision-mobile-table")
                with st.expander("Reasons, minutes and replacements"):
                    render_neo_table(mobile_board,max_height=330,compact=True)
            else:
                st.caption("No players in this category.")

        st.divider()

    # Decision-board tables: keep the shared neumorphic page language and avoid
    # the heavy boxed/grid-table appearance. Presentation only.
    st.markdown(
        r"""
        <style>
        [class*="st-key-transfer_decision_"] .neo-table-scroll {
            background: var(--fpl-card) !important;
            border: 1px solid color-mix(in srgb, var(--fpl-text) 10%, transparent) !important;
            border-radius: 16px !important;
            box-shadow: none !important;
            overflow: auto !important;
        }
        [class*="st-key-transfer_decision_"] table.neo-table {
            width: 100% !important;
            border: 0 !important;
            border-collapse: separate !important;
            border-spacing: 0 !important;
            background: transparent !important;
            box-shadow: none !important;
        }
        [class*="st-key-transfer_decision_"] table.neo-table th {
            background: color-mix(in srgb, var(--fpl-accent) 8%, var(--fpl-card)) !important;
            color: var(--text-color) !important;
            border: 0 !important;
            border-bottom: 1px solid color-mix(in srgb, var(--text-color) 12%, transparent) !important;
            box-shadow: none !important;
        }
        [class*="st-key-transfer_decision_"] table.neo-table td {
            background: transparent !important;
            color: var(--text-color) !important;
            border: 0 !important;
            border-bottom: 1px solid color-mix(in srgb, var(--text-color) 7%, transparent) !important;
            box-shadow: none !important;
        }

        /* Use Streamlit's live theme text colour for every table descendant.
           This keeps Decision Board text readable in both light and dark mode
           on desktop and mobile. */
        [class*="st-key-transfer_decision_"] table.neo-table th *,
        [class*="st-key-transfer_decision_"] table.neo-table td * {
            color: var(--text-color) !important;
        }
        [class*="st-key-transfer_decision_"] table.neo-table tbody tr:last-child td {
            border-bottom: 0 !important;
        }
        /* Match the hover treatment used by the Recommended Transfer Route table.
           Prefix with the decision container so this rule outranks the normal
           decision-cell background rule above. */
        [class*="st-key-transfer_decision_"] table.neo-table.transfer-decision-table tbody tr:hover,
        [class*="st-key-transfer_decision_"] table.neo-table.transfer-decision-table tbody tr:hover td,
        [class*="st-key-transfer_decision_"] table.neo-table.transfer-decision-table tbody tr:hover td:first-child {
            background:
                color-mix(in srgb, var(--fpl-card) 95%, var(--fpl-accent) 5%) !important;
            color: var(--fpl-text) !important;
            -webkit-text-fill-color: var(--fpl-text) !important;
        }
        [class*="st-key-transfer_decision_"] table.neo-table.transfer-decision-table tbody tr:hover td * {
            color: var(--fpl-text) !important;
            -webkit-text-fill-color: var(--fpl-text) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


    # Decision Board live theme contrast.
    # CSS variables can be stale during Streamlit theme changes, so detect the
    # actual rendered page background and explicitly set only these table cells.
    components.html(
        """
        <script>
        (() => {
            const pdoc = window.parent.document;

            function rgbFrom(value) {
                const m = String(value || "").match(
                    /rgba?\\(\\s*([\\d.]+)[,\\s]+([\\d.]+)[,\\s]+([\\d.]+)/
                );
                return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : null;
            }

            function isDark(rgb) {
                if (!rgb) return false;
                const lin = rgb.map(v => {
                    const c = v / 255;
                    return c <= 0.03928
                        ? c / 12.92
                        : Math.pow((c + 0.055) / 1.055, 2.4);
                });
                return (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]) < 0.38;
            }

            function applyDecisionBoardContrast() {
                const app =
                    pdoc.querySelector('[data-testid="stAppViewContainer"]') ||
                    pdoc.body;
                const bg = pdoc.defaultView.getComputedStyle(app).backgroundColor;
                const dark = isDark(rgbFrom(bg));
                const fg = dark ? "#f7f8fb" : "#111111";
                const muted = dark ? "#d9dde6" : "#242424";

                pdoc.querySelectorAll(
                    '[class*="st-key-transfer_decision_"] table.neo-table th'
                ).forEach(el => {
                    el.style.setProperty("color", fg, "important");
                    el.style.setProperty("-webkit-text-fill-color", fg, "important");
                });

                pdoc.querySelectorAll(
                    '[class*="st-key-transfer_decision_"] table.neo-table td'
                ).forEach(el => {
                    el.style.setProperty("color", muted, "important");
                    el.style.setProperty("-webkit-text-fill-color", muted, "important");
                });

                pdoc.querySelectorAll(
                    '[class*="st-key-transfer_decision_"] table.neo-table th *, ' +
                    '[class*="st-key-transfer_decision_"] table.neo-table td *'
                ).forEach(el => {
                    el.style.setProperty("color", fg, "important");
                    el.style.setProperty("-webkit-text-fill-color", fg, "important");
                });
            }

            applyDecisionBoardContrast();
            setTimeout(applyDecisionBoardContrast, 120);
            setTimeout(applyDecisionBoardContrast, 450);

            const observer = new MutationObserver(() => {
                clearTimeout(window.__fp2DecisionThemeTimer);
                window.__fp2DecisionThemeTimer =
                    setTimeout(applyDecisionBoardContrast, 60);
            });

            observer.observe(pdoc.documentElement, {
                attributes: true,
                attributeFilter: ["style", "class", "data-theme"],
                subtree: false
            });
        })();
        </script>
        """,
        height=0,
        width=0,
    )

    def save_current_transfer_route(show_progress=False):
        valid, error = validate_squad(my_squad)
        if not valid:
            return False, error

        if transfer_chip_mode != 'Normal transfers':
            try:
                with st.spinner('Optimizing unlimited-transfer chip squad…', show_time=True):
                    plan = build_chip_transfer_plan(my_squad, target_gws, transfer_chip_mode, chip_budget_m)
                st.session_state['transfer_chip_plan'] = plan
                st.session_state['transfer_chip_signature'] = chip_signature
                return True, None
            except ValueError as exc:
                return False, str(exc)

        progress_bar = None
        progress_text = None
        progress_callback = None
        if show_progress:
            progress_text = st.empty()
            progress_bar = st.progress(0)

            def progress_callback(completed, total, gw, phase):
                total = max(1, int(total))
                completed = max(0, min(int(completed), total))
                pct = int(round(100.0 * completed / total))
                if phase == "completed":
                    label = f"GW{gw} complete ({completed}/{total})"
                else:
                    label = f"Optimizing GW{gw} ({completed + 1}/{total})"
                progress_text.caption(label)
                progress_bar.progress(pct)

        with st.spinner(f'Planning transfers across {len(target_gws)} gameweeks…', show_time=True), reuse_weekly_lineup_signals():
            route = build_transfer_route(
                my_squad,
                players,
                target_gws,
                starting_bank_m=starting_itb,
                starting_ft=starting_ft,
                saved_ft_cap=saved_ft_cap,
                max_hits_per_gw=effective_max_hits,
                progress_callback=progress_callback,
            )

        if progress_bar is not None:
            progress_bar.progress(100)
            progress_text.caption("Transfer route complete")
        st.session_state["transfer_route"] = route
        st.session_state["transfer_route_signature"] = (
            OPTIMIZER_POLICY_VERSION,
            TRANSFER_ROUTE_POLICY_VERSION,
            os.path.getmtime("fpl_predictions_latest.json"),
            tuple(sorted((player_key(p), get_cost_m(p)) for p in my_squad)), tuple(sorted(market.items())),
            tuple(target_gws),
            float(starting_itb),
            int(starting_ft),
            int(saved_ft_cap),
            int(effective_max_hits),
        )
        return True, None


    # Team exports request one automatic route build so the page is immediately
    # useful after navigation. This runs only once for each exported squad.
    if (
        team_import_payload
        and transfer_chip_mode == 'Normal transfers'
        and team_import_payload.get("auto_build_route")
        and len(my_squad) == 15
        and st.session_state.get("_auto_route_import_token")
            != st.session_state.get("_team_import_token")
    ):
        ok, auto_error = save_current_transfer_route()
        if ok:
            st.session_state["_auto_route_import_token"] = st.session_state.get(
                "_team_import_token"
            )
            st.session_state["team_to_transfers_payload"]["auto_build_route"] = False
            st.success("Transfer route generated automatically from your Team squad.")
        elif auto_error:
            st.warning(
                "The Team squad was imported, but the route could not be generated: "
                + str(auto_error)
            )


    if st.button(
        "🚀 Build / Refresh My Transfer Route" if transfer_chip_mode == 'Normal transfers' else f'🚀 Generate {transfer_chip_mode} Squad',
        type="primary",
        width="stretch",
    ):
        ok, error = save_current_transfer_route(show_progress=True)
        if not ok:
            st.error(error)
        else:
            st.success('Transfer route generated.' if transfer_chip_mode == 'Normal transfers' else f'{transfer_chip_mode} squad generated.')

    chip_plan = st.session_state.get('transfer_chip_plan')
    if (transfer_chip_mode != 'Normal transfers' and chip_plan
            and st.session_state.get('transfer_chip_signature') == chip_signature):
        result = chip_plan['result']
        st.markdown(f"### {transfer_chip_mode} · GW{chip_plan['gws'][0]}" )
        st.write(
            f"**{len(chip_plan['changes'])} transfers now** · Squad £{result['squad_cost']:.1f}m · "
            f"Remaining £{chip_plan['remaining_m']:.1f}m · "
            f"Projected {result['captain_adjusted_total_xp']:.2f} xP including captaincy"
        )
        if chip_plan['changes']:
            render_neo_table(pd.DataFrame([
                {'Out': sold.get('web_name'), 'In': bought.get('web_name'),
                 'Buy price': f"£{get_cost_m(bought):.1f}m"}
                for sold, bought in chip_plan['changes']
            ]), max_height=520, compact=True)
        else:
            st.info('Your selected squad already matches the optimized chip squad.')
        st.markdown('#### Full chip squad')
        render_neo_table(pd.DataFrame([
            {'Player': p.get('web_name'), 'Team': p.get('team_name'),
             'Pos': POS_MAP.get(get_position_id(p), '—'), 'Price': f"£{get_cost_m(p):.1f}m"}
            for p in result['squad']
        ]), max_height=650, compact=True)
        by_id = {str(p['id']): p.get('web_name', '—') for p in result['squad']}
        render_neo_table(pd.DataFrame([
            {'GW': gw, 'Captain': by_id.get(str(result['weekly_captain_ids'].get(f'GW{gw}')), '—'),
             'Starting XI': ', '.join(by_id[str(pid)] for pid in result['weekly_xi_ids'].get(f'GW{gw}', []))}
            for gw in chip_plan['gws']
        ]), max_height=520, compact=True)



# --------------------------------------------------------------------------
# OPTIONAL HIT ANALYSIS
# --------------------------------------------------------------------------
# Do NOT build shadow routes automatically on every Streamlit rerun.
# A page refresh, sidebar interaction, sort change, or any other widget action
# reruns this script; rebuilding two full multi-GW routes here made Transfers
# appear frozen even when the user had not requested a new route.
#
# When hits are enabled, the main route itself is already hit-aware. With hits
# disabled we simply show the saved no-hit route and avoid any hidden expensive
# optimisation work. This keeps refresh/sidebar interactions immediate and does
# not alter transfer recommendations or xP calculations.
shadow_hit_route = None
shadow_hit_advantage = 0.0

route = st.session_state.get("transfer_route") if transfer_chip_mode == 'Normal transfers' else None
signature = st.session_state.get("transfer_route_signature")
current_signature = (
    OPTIMIZER_POLICY_VERSION,
    TRANSFER_ROUTE_POLICY_VERSION,
    os.path.getmtime("fpl_predictions_latest.json"),
    tuple(sorted((player_key(p), get_cost_m(p)) for p in my_squad)), tuple(sorted(market.items())),
    tuple(target_gws),
    float(starting_itb),
    int(starting_ft),
    int(saved_ft_cap),
    int(effective_max_hits),
)

if route and signature == current_signature:
    st.markdown("### 🗺️ Recommended Transfer Route")

    route_rows = []
    total_net_gain = 0.0
    total_hits = 0
    total_hit_cost = 0.0

    for step in route:
        week_net_gain = step["gw_after_net"] - step["gw_rolling"]
        total_net_gain += week_net_gain
        total_hits += int(step.get("hits_used", 0) or 0)
        total_hit_cost += float(step.get("hit_cost", 0.0) or 0.0)

        route_rows.append({
            "GW": f"GW{step['gw']}",
            "Action": step["action"],
            "Recommendation": step["description"],
            "Transfers": int(step.get("transfer_count", 0) or 0),
            "Free used": int(step.get("free_transfers_used", 0) or 0),
            "FT after moves": int(step.get("ft_remaining_after_moves", 0) or 0),
            "Hits": int(step.get("hits_used", 0) or 0),
            "Hit cost": (
                f"-{float(step.get('hit_cost', 0.0) or 0.0):.0f}"
                if float(step.get("hit_cost", 0.0) or 0.0) > 0
                else "0"
            ),
            "GW net gain vs rolling": round(week_net_gain, 2),
            "GW score before": round(step["gw_before"], 2),
            "GW score after": round(step["gw_after"], 2),
            "GW score after hit": round(
                float(step.get("gw_after_net", step["gw_after"]) or 0.0),
                2,
            ),
            "Bank after": f"£{step['bank_after']:.1f}M",
            "FT available next GW": step["ft_for_next_gw"],
        })

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Transfers planned",
        sum(int(s.get("transfer_count", 0) or 0) for s in route),
    )
    c2.metric(
        "Hits / deductions",
        f"{total_hits} / -{total_hit_cost:.0f}",
    )
    c3.metric(
        "Projected net gain vs rolling",
        f"{total_net_gain:+.2f} xP",
    )
    c4.metric("Horizon", f"GW{target_gws[0]} - GW{target_gws[-1]}")

    # Keep the route table in a disposable placeholder. When the user sends the
    # final squad to Team, clear this before switching pages so Streamlit does not
    # leave the previous page's sortable controls/table visible as faded stale UI.
    route_table_placeholder = st.empty()
    with route_table_placeholder.container():
        route_table_height = min(540, max(220, 92 + (len(route_rows) * 42)))
        mobile_route_table_height = min(330, max(150, 42 + (len(route_rows) * 27)))
        st.markdown(
            f"""
            <style>
            @media (max-width: 640px) {{
                .st-key-transfer_route_table_shell iframe {{
                    height: {mobile_route_table_height}px !important;
                    min-height: {mobile_route_table_height}px !important;
                }}
                .st-key-transfer_route_table_shell {{
                    min-height: 0 !important;
                    margin-bottom: 0 !important;
                    padding-bottom: 0 !important;
                }}
            }}
            </style>
            """,
            unsafe_allow_html=True,
        )
        with st.container(key="transfer_route_table_shell"):
            render_sortable_transfer_table(
                pd.DataFrame(route_rows),
                height=route_table_height,
                default_sort="GW",
                default_desc=False,
            )

    st.caption(
        "With multiple free transfers, the planner can compare using one now and banking "
        "the rest. Weekly XIs maximize projected points. Captains use the model’s close-call rules. Net gain compares "
        "the full route after any hits with keeping your starting squad."
    )
    if route[0].get("keeper_funding"):
        st.info(route[0]["keeper_funding"])
    if effective_max_hits:
        hit_vs_free = route[0].get('opening_hit_gain_vs_free_route')
        if hit_vs_free is None:
            st.caption("No opening hit found that protects starters, improves the opening XI and beats rolling after deductions.")
        elif round(hit_vs_free, 2) < 0:
            st.info(
                f"The best free route found projects **{-hit_vs_free:.2f} more points** over this horizon "
                "after hit deductions. To view it, turn off **Request a hit in the opening gameweek** "
                "and select **Build / Refresh My Transfer Route**."
            )
        else:
            st.caption(f"Requested opening hit. Full route after deductions vs best free route found {hit_vs_free:+.2f} xP.")

    # ----------------------------------------------------------------------
    # TRANSFERS -> TEAM HANDOFF
    # ----------------------------------------------------------------------
    # Send the final 15-player squad after the LAST Gameweek in the selected
    # transfer horizon back to Team. Team then evaluates that exact squad using
    # its normal lineup/captain/player-card functionality over the same horizon.
    final_route_squad = list(route[-1].get("squad", []) or []) if route else []
    final_route_ids = [
        p.get("id") for p in final_route_squad if p.get("id") is not None
    ]

    if len(final_route_ids) == 15:
        # Match the subtle Team -> Transfers handoff style: compact, secondary,
        # and tucked into the left side rather than spanning the whole page.
        send_team_col, _send_team_spacer = st.columns([0.22, 0.78])
        with send_team_col:
            send_final_squad = st.button(
                "↩ ⚽ Send to Team",
                key="send_final_transfer_squad_to_team",
                help=(
                    f"Send the squad after GW{target_gws[-1]} to Team and evaluate "
                    f"it across GW{target_gws[0]}–GW{target_gws[-1]}."
                ),
            )

        if send_final_squad:
            # The Team page already treats these durable IDs as an explicit user
            # squad, so it will optimize XI/captain/bench without replacing players.
            st.session_state["team_squad_mode"] = "user"
            st.session_state["persisted_user_team_squad_ids"] = list(final_route_ids)
            st.session_state["persisted_team_squad_ids"] = list(final_route_ids)

            # Pass the horizon explicitly. Team consumes this once on arrival.
            st.session_state["transfers_to_team_payload"] = {
                "player_ids": list(final_route_ids),
                "start_gw": int(target_gws[0]),
                "end_gw": int(target_gws[-1]),
                "source": "Transfers page",
                "final_route_gw": int(route[-1].get("gw", target_gws[-1])),
            }

            # Force Team to rebuild its squad/lineup for the incoming final squad.
            st.session_state.pop("squad_data", None)
            st.session_state.pop("active_gw_key", None)
            st.session_state.pop("custom_starting_xi", None)
            st.session_state.pop("custom_bench", None)
            st.session_state.pop("custom_lineup_active", None)

            # Prevent an older Team -> Transfers handoff from being re-applied later.
            st.session_state.pop("team_to_transfers_payload", None)
            st.session_state.pop("_team_import_token", None)
            st.session_state.pop("_auto_route_import_token", None)

            # Remove the route table/sort controls immediately before navigation.
            # Otherwise Streamlit can briefly carry them into Team as disabled,
            # faded "stale" elements while the Team optimizer renders.
            route_table_placeholder.empty()

            st.switch_page("pages/1_Team.py")

    with st.expander("View squad after each Gameweek", expanded=False):
        for idx, step in enumerate(route):
            gw = int(step["gw"])
            lineup = best_gameweek_lineup(step["squad"], gw, [gw])
            captain = lineup["captain"]

            st.markdown(f"#### GW{gw} — {step['description']}")

            # One clean lineup block on every screen size. Keeping desktop and mobile
            # identical makes the post-transfer squad easier to scan consistently.
            with st.container(key=f"transfer_lineup_card_{gw}"):
                cap_name = captain.get("web_name", "—") if captain else "—"
                pos_rows = []
                for pos_id in [1, 2, 3, 4]:
                    pos_players = [p for p in lineup["xi"] if get_position_id(p) == pos_id]
                    names = ", ".join(
                        f"{html.escape(str(p.get('web_name', '')))} ({player_gw_xp(p, gw, optimizer=False):.1f})"
                        for p in pos_players
                    ) or "—"
                    pos_rows.append(
                        f'<div class="transfer-mobile-lineup-row"><strong>{POS_MAP[pos_id]}:</strong> {names}</div>'
                    )

                bench_line = ", ".join(
                    f"{html.escape(str(p.get('web_name', '')))} ({player_gw_xp(p, gw, optimizer=False):.1f})"
                    for p in lineup["bench"]
                ) or "—"
                captain_bonus = lineup['total_xp'] - lineup['base_xp']

                st.markdown(
                    '<div class="transfer-mobile-lineup-card">'
                    f'<div class="transfer-mobile-lineup-summary"><strong>{html.escape(str(lineup["formation"]))}</strong>'
                    f'<span>Captain: <strong>{html.escape(str(cap_name))}</strong></span>'
                    f'<span>Total: <strong>{lineup["total_xp"]:.2f} xP</strong></span></div>'
                    '<div class="transfer-mobile-lineup-label">Starting XI</div>'
                    + ''.join(pos_rows)
                    + f'<div class="transfer-mobile-lineup-bench"><strong>Bench:</strong> {bench_line}</div>'
                    + f'<div class="transfer-mobile-lineup-foot">Base XI: {lineup["base_xp"]:.2f} xP · Captain bonus: +{captain_bonus:.2f} xP</div>'
                    + '</div>',
                    unsafe_allow_html=True,
                )
                if lineup.get("selection_reason"):
                    st.caption(lineup["selection_reason"])

            if idx < len(route) - 1:
                st.divider()




# Player-comparison position filters: compact neumorphic segmented controls.
st.markdown(
    r"""
<style>
.st-key-transfer_compare_position_a div[role="radiogroup"],
.st-key-transfer_compare_position_b div[role="radiogroup"] {
    display:grid !important;
    grid-template-columns:repeat(4,minmax(0,1fr)) !important;
    gap:.22rem !important;
    padding:.24rem !important;
    width:min(100%,360px) !important;
    border-radius:.9rem !important;
    background:color-mix(in srgb,var(--fpl-card) 95%,var(--fpl-bg)) !important;
    border:1px solid color-mix(in srgb,var(--fpl-border) 16%,transparent) !important;
    box-shadow:4px 4px 10px color-mix(in srgb,var(--fpl-text) 7%,transparent),
               -4px -4px 10px color-mix(in srgb,white 48%,transparent) !important;
}
.st-key-transfer_compare_position_a div[role="radiogroup"] > label,
.st-key-transfer_compare_position_b div[role="radiogroup"] > label {
    display:flex !important;align-items:center !important;justify-content:center !important;
    min-height:2.1rem !important;margin:0 !important;padding:.28rem .36rem !important;
    border-radius:.66rem !important;background:transparent !important;cursor:pointer !important;
}
.st-key-transfer_compare_position_a div[role="radiogroup"] > label > div:first-child,
.st-key-transfer_compare_position_b div[role="radiogroup"] > label > div:first-child {display:none !important;}
.st-key-transfer_compare_position_a div[role="radiogroup"] > label p,
.st-key-transfer_compare_position_b div[role="radiogroup"] > label p {margin:0 !important;font-weight:800 !important;text-align:center !important;}
.st-key-transfer_compare_position_a div[role="radiogroup"] > label:has(input:checked),
.st-key-transfer_compare_position_b div[role="radiogroup"] > label:has(input:checked) {
    background:color-mix(in srgb,var(--fpl-accent) 18%,var(--fpl-card)) !important;
    box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--fpl-accent) 55%,transparent),
               0 3px 8px color-mix(in srgb,var(--fpl-accent) 10%,transparent) !important;
}
@media(max-width:640px){
    .st-key-transfer_compare_position_a div[role="radiogroup"],
    .st-key-transfer_compare_position_b div[role="radiogroup"] {width:100% !important;}
    .st-key-transfer_compare_position_a div[role="radiogroup"] > label,
    .st-key-transfer_compare_position_b div[role="radiogroup"] > label {min-height:1.95rem !important;padding:.22rem .12rem !important;}
    .st-key-transfer_compare_position_a div[role="radiogroup"] > label p,
    .st-key-transfer_compare_position_b div[role="radiogroup"] > label p {font-size:.68rem !important;}
}
</style>
""",
    unsafe_allow_html=True,
)

# ==============================================================================
# COLLAPSED MARKET WATCH
# Keeps Market Watch available without adding permanent scroll length.
# ==============================================================================



st.markdown(
    """
<style>

/* v10 — transfer tables on phone: balanced table typography */
@media (max-width: 640px) {
    [class*="st-key-transfer_desktop_table_"] table.neo-table {
        font-family: 'Space Grotesk', -apple-system, BlinkMacSystemFont,
                     "Segoe UI", Roboto, sans-serif !important;
    }

    [class*="st-key-transfer_desktop_table_"] table.neo-table th {
        font-weight: 800 !important;
        letter-spacing: 0 !important;
    }

    [class*="st-key-transfer_desktop_table_"] table.neo-table td {
        font-weight: 500 !important;
    }

    [class*="st-key-transfer_desktop_table_"] table.neo-table td:first-child {
        font-weight: 700 !important;
    }
}

</style>
""",
    unsafe_allow_html=True,
)

# v7 mobile transfer readability — presentation only
st.markdown(
    """
<style>
@media (max-width: 640px) {
    /* Explanatory text was too dim in Dark mode. */
    .st-key-transfer_brief_mobile [data-testid="stCaptionContainer"],
    .st-key-transfer_brief_mobile [data-testid="stCaptionContainer"] *,
    .st-key-direct_finder_note_mobile + div [data-testid="stCaptionContainer"],
    .st-key-direct_finder_note_mobile + div [data-testid="stCaptionContainer"] *,
    [class*="st-key-transfer_mobile_table_"] [data-testid="stCaptionContainer"],
    [class*="st-key-transfer_mobile_table_"] [data-testid="stCaptionContainer"] * {
        color: color-mix(in srgb, var(--fpl-text) 74%, var(--fpl-bg)) !important;
        -webkit-text-fill-color: color-mix(in srgb, var(--fpl-text) 74%, var(--fpl-bg)) !important;
    }

    /* Direct Transfer Finder intro + long ranking explanation. */
    .st-key-direct_finder_summary_mobile ~ div [data-testid="stCaptionContainer"],
    .st-key-direct_finder_summary_mobile ~ div [data-testid="stCaptionContainer"] * {
        color: color-mix(in srgb, var(--fpl-text) 74%, var(--fpl-bg)) !important;
        -webkit-text-fill-color: color-mix(in srgb, var(--fpl-text) 74%, var(--fpl-bg)) !important;
    }

    .direct-mobile-summary {
        border-color: var(--fpl-border) !important;
        background: color-mix(in srgb, var(--fpl-card) 58%, var(--fpl-bg)) !important;
        box-shadow: 2px 2px 0 var(--fpl-border) !important;
    }
    .direct-mobile-summary span {
        color: var(--fpl-muted) !important;
    }
    .direct-mobile-summary strong {
        color: var(--fpl-text) !important;
    }

    .brief-mobile-card {
        border-color: var(--fpl-border) !important;
        background: color-mix(in srgb, var(--fpl-card) 58%, var(--fpl-bg)) !important;
        box-shadow: 2px 2px 0 var(--fpl-border) !important;
    }
    .brief-mobile-kicker,
    .brief-mobile-player,
    .brief-mobile-metric strong {
        color: var(--fpl-text) !important;
        -webkit-text-fill-color: var(--fpl-text) !important;
    }
    .brief-mobile-summary,
    .brief-mobile-metric span {
        color: var(--fpl-muted) !important;
        -webkit-text-fill-color: var(--fpl-muted) !important;
    }

    .direct-mobile-note {
        border-color: var(--fpl-border) !important;
        background: var(--fpl-positive-bg) !important;
        color: var(--fpl-positive-text) !important;
        -webkit-text-fill-color: var(--fpl-positive-text) !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)



# v11 — darker Transfers dark-mode surfaces + neutral HOLD notice
st.markdown(
    """
<style>
/* Direct Finder status message: deliberately neutral, no green success fill. */
.direct-neutral-note {
    background: color-mix(in srgb, var(--fpl-card) 56%, var(--fpl-bg));
    color: var(--fpl-text);
    border: 1.5px solid var(--fpl-border);
    border-left: 4px solid var(--fpl-accent);
    box-shadow: 2px 2px 0 color-mix(in srgb, var(--fpl-border) 55%, transparent);
    padding: 10px 12px;
    line-height: 1.35;
    box-sizing: border-box;
}

/* The four Direct Finder metric cards were brighter than the surrounding page. */
.st-key-direct_finder_metrics [data-testid="stMetric"],
.st-key-direct_finder_summary_desktop [data-testid="stMetric"] {
    background: color-mix(in srgb, var(--fpl-card) 58%, var(--fpl-bg)) !important;
}

/* Restored transfer tables: deeper charcoal while retaining row separation. */
[class*="st-key-transfer_desktop_table_"] table.neo-table {
    background: color-mix(in srgb, var(--fpl-card) 58%, var(--fpl-bg)) !important;
}

[class*="st-key-transfer_desktop_table_"] table.neo-table th {
    background: color-mix(in srgb, var(--fpl-table-head) 68%, var(--fpl-bg)) !important;
}

[class*="st-key-transfer_desktop_table_"] table.neo-table td {
    background: color-mix(in srgb, var(--fpl-card) 58%, var(--fpl-bg)) !important;
}

/* Alternate rows stay subtle instead of becoming bright grey. */
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr:nth-child(even) td {
    background: color-mix(in srgb, var(--fpl-card) 64%, var(--fpl-bg)) !important;
}

/* Current-player row: subdued accent, not a bright block. */
[class*="st-key-transfer_desktop_table_"] table.neo-table tr.current-player-row td {
    background: color-mix(in srgb, var(--fpl-bg) 86%, var(--fpl-accent)) !important;
}

/* Keep the status text neutral for AVAILABLE. */
[class*="st-key-transfer_desktop_table_"] table.neo-table td.status-available {
    color: var(--fpl-text) !important;
}
</style>
""",
    unsafe_allow_html=True,
)



# v13 — status-cell contrast
st.markdown(
    """
<style>
/* Transfer table status colours: coloured background = high-contrast text. */
table.neo-table td.status-available,
[class*="st-key-transfer_desktop_table_"] table.neo-table td.status-available {
    background: inherit !important;
    color: var(--fpl-text) !important;
    -webkit-text-fill-color: var(--fpl-text) !important;
    font-weight: inherit !important;
}

table.neo-table td.status-flagged,
[class*="st-key-transfer_desktop_table_"] table.neo-table td.status-flagged {
    background: #ffd84d !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
    font-weight: 800 !important;
}

table.neo-table td.status-out,
[class*="st-key-transfer_desktop_table_"] table.neo-table td.status-out {
    background: #ff4b4b !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
    font-weight: 800 !important;
}

/* Direct Finder current-status pill follows the same rule. */
.transfer-status-pill {
    font-weight: 800 !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# v14b — table status rules: AVAILABLE stays neutral; warnings/errors are coloured
st.markdown(
    """
<style>
/* AVAILABLE in tables should look like ordinary table content. */
[class*="st-key-transfer_desktop_table_"] table.neo-table td.status-available,
table.neo-table td.status-available {
    background: transparent !important;
    color: var(--fpl-text) !important;
    -webkit-text-fill-color: var(--fpl-text) !important;
}

/* Partial availability / probability warning. */
[class*="st-key-transfer_desktop_table_"] table.neo-table td.status-flagged,
table.neo-table td.status-flagged {
    background: #ffd84d !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
}

/* Unavailable / out. */
[class*="st-key-transfer_desktop_table_"] table.neo-table td.status-out,
table.neo-table td.status-out {
    background: #ff4b4b !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# v15 — uniform transfer-table row surfaces
st.markdown(
    """
<style>
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr td,
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr:nth-child(odd) td,
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr:nth-child(even) td,
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr td:first-child,
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr:nth-child(odd) td:first-child,
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr:nth-child(even) td:first-child {
    background: var(--fpl-card) !important;
}

/* Do not tint the selected/current row; keep it on the same body surface. */
[class*="st-key-transfer_desktop_table_"] table.neo-table tr.current-player-row td {
    background: var(--fpl-card) !important;
}

/* Header stays distinct. */
[class*="st-key-transfer_desktop_table_"] table.neo-table thead th {
    background: var(--fpl-table-head) !important;
}

/* Status exceptions: AVAILABLE stays normal; flagged/out keep their warning colours. */
[class*="st-key-transfer_desktop_table_"] table.neo-table td.status-available {
    background: var(--fpl-card) !important;
}
[class*="st-key-transfer_desktop_table_"] table.neo-table td.status-flagged {
    background: #ffd84d !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
}
[class*="st-key-transfer_desktop_table_"] table.neo-table td.status-out {
    background: #ff4b4b !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# v15b — final availability colour override.
# The uniform odd/even row rules above have high selector specificity, so this
# block deliberately comes afterwards and is even more specific. This keeps
# warning colours visible for EVERY row, not only the selected/current player.
st.markdown(
    """
<style>
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr td.status-flagged,
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr:nth-child(odd) td.status-flagged,
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr:nth-child(even) td.status-flagged,
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr.current-player-row td.status-flagged {
    background: #ffd84d !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
    font-weight: 900 !important;
}

[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr td.status-orange,
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr:nth-child(odd) td.status-orange,
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr:nth-child(even) td.status-orange,
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr.current-player-row td.status-orange {
    background: #ff9f1c !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
    font-weight: 900 !important;
}

[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr td.status-out,
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr:nth-child(odd) td.status-out,
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr:nth-child(even) td.status-out,
[class*="st-key-transfer_desktop_table_"] table.neo-table tbody tr.current-player-row td.status-out {
    background: #ff4b4b !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
    font-weight: 900 !important;
}

/* Any coloured status badge/pill always uses black text, including dark mode. */
.transfer-status-badge,
.transfer-status-pill {
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# v13 transfer squad/lineup compactness — same clean format on desktop and mobile
st.markdown(
    """
<style>
.transfer-mobile-lineup-card {
    display: block !important;
    width: 100% !important;
    margin: 0.15rem 0 0.45rem 0 !important;
    font-size: 0.86rem !important;
    line-height: 1.45 !important;
    color: var(--fpl-text) !important;
}
.transfer-mobile-lineup-summary {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 0.3rem 1rem !important;
    margin-bottom: 0.5rem !important;
}
.transfer-mobile-lineup-label {
    display: block !important;
    font-weight: 800 !important;
    margin: 0 0 0.2rem 0 !important;
}
.transfer-mobile-lineup-row,
.transfer-mobile-lineup-bench,
.transfer-mobile-lineup-foot {
    display: block !important;
    position: static !important;
    clear: both !important;
    margin: 0.18rem 0 !important;
    padding: 0 !important;
    line-height: 1.45 !important;
    white-space: normal !important;
    overflow-wrap: anywhere !important;
}
.transfer-mobile-lineup-bench {
    margin-top: 0.45rem !important;
}
.transfer-mobile-lineup-foot {
    margin-top: 0.5rem !important;
    color: var(--fpl-muted) !important;
    font-size: 0.78rem !important;
}

@media (min-width: 900px) {
    .transfer-mobile-lineup-card {
        display: grid !important;
        grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) !important;
        column-gap: 2.4rem !important;
        row-gap: 0.12rem !important;
        align-items: start !important;
    }
    .transfer-mobile-lineup-summary,
    .transfer-mobile-lineup-label,
    .transfer-mobile-lineup-bench,
    .transfer-mobile-lineup-foot {
        grid-column: 1 / -1 !important;
    }
    .transfer-mobile-lineup-row {
        margin: 0.12rem 0 !important;
    }
    .transfer-mobile-lineup-bench {
        margin-top: 0.55rem !important;
    }
}

@media (max-width: 640px) {
    .transfer-mobile-lineup-card {
        font-size: 0.78rem !important;
        line-height: 1.38 !important;
    }
    .transfer-mobile-lineup-summary {
        gap: 0.25rem 0.7rem !important;
        margin-bottom: 0.45rem !important;
    }
    .transfer-mobile-lineup-row,
    .transfer-mobile-lineup-bench,
    .transfer-mobile-lineup-foot {
        line-height: 1.38 !important;
    }
    .transfer-mobile-lineup-foot {
        font-size: 0.72rem !important;
    }
    .st-key-transfer_fpl_import_card [data-testid="stHorizontalBlock"] {
        gap: 0.4rem !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


# v23 — Market Watch / Evidence responsive TABLE design
st.markdown(
    r"""
<style>

/* =========================================================
   SEGMENTED SELECTORS
   ========================================================= */
.st-key-market_watch_views div[role="radiogroup"],
.st-key-transfer_evidence div[role="radiogroup"] {
    display: grid !important;
    grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    width: min(100%, 560px) !important;
    gap: 0.28rem !important;
    padding: 0.28rem !important;
    margin: 0.28rem 0 0.55rem !important;
    border-radius: 1rem !important;
    background: color-mix(in srgb, var(--fpl-card) 95%, var(--fpl-bg)) !important;
    border: 1px solid color-mix(in srgb, var(--fpl-border) 17%, transparent) !important;
    box-shadow:
        5px 5px 12px color-mix(in srgb, var(--fpl-text) 7%, transparent),
        -5px -5px 12px color-mix(in srgb, white 50%, transparent) !important;
}

.st-key-market_watch_views div[role="radiogroup"] > label,
.st-key-transfer_evidence div[role="radiogroup"] > label {
    width: 100% !important;
    min-width: 0 !important;
    min-height: 2.40rem !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    padding: 0.40rem 0.68rem !important;
    margin: 0 !important;
    border-radius: 0.76rem !important;
    background: transparent !important;
    box-sizing: border-box !important;
    cursor: pointer !important;
}

.st-key-market_watch_views div[role="radiogroup"] > label > div:first-child,
.st-key-transfer_evidence div[role="radiogroup"] > label > div:first-child {
    display: none !important;
}

.st-key-market_watch_views div[role="radiogroup"] > label p,
.st-key-transfer_evidence div[role="radiogroup"] > label p {
    margin: 0 !important;
    font-weight: 800 !important;
    text-align: center !important;
    white-space: nowrap !important;
}

.st-key-market_watch_views div[role="radiogroup"] > label:has(input:checked),
.st-key-transfer_evidence div[role="radiogroup"] > label:has(input:checked) {
    background: color-mix(in srgb, var(--fpl-accent) 18%, var(--fpl-card)) !important;
    box-shadow:
        inset 0 0 0 1px color-mix(in srgb, var(--fpl-accent) 52%, transparent),
        0 3px 8px color-mix(in srgb, var(--fpl-accent) 10%, transparent) !important;
}


/* =========================================================
   DESKTOP
   ========================================================= */
.st-key-market_watch_desktop,
.st-key-transfer_evidence_desktop {
    display: block !important;
}

.st-key-market_watch_mobile,
.st-key-transfer_evidence_mobile {
    display: none !important;
}

.st-key-market_watch_desktop .transfer-table-scroll,
.st-key-transfer_evidence_desktop .transfer-table-scroll {
    border-radius: 0.92rem !important;
    border: 1px solid color-mix(in srgb, var(--fpl-border) 17%, transparent) !important;
    background: var(--fpl-card) !important;
    box-shadow:
        6px 6px 14px color-mix(in srgb, var(--fpl-text) 6%, transparent),
        -6px -6px 14px color-mix(in srgb, white 48%, transparent) !important;
}


/* =========================================================
   MOBILE — TABLE, NOT CARDS
   ========================================================= */
@media (max-width: 640px) {

    .st-key-market_watch_views div[role="radiogroup"],
    .st-key-transfer_evidence div[role="radiogroup"] {
        width: 100% !important;
        gap: 0.18rem !important;
        padding: 0.22rem !important;
        border-radius: 0.86rem !important;
    }

    .st-key-market_watch_views div[role="radiogroup"] > label,
    .st-key-transfer_evidence div[role="radiogroup"] > label {
        min-height: 2.18rem !important;
        padding: 0.30rem 0.16rem !important;
        border-radius: 0.64rem !important;
    }

    .st-key-market_watch_views div[role="radiogroup"] > label p,
    .st-key-transfer_evidence div[role="radiogroup"] > label p {
        font-size: 0.60rem !important;
        line-height: 1.05 !important;
    }

    .st-key-market_watch_desktop,
    .st-key-transfer_evidence_desktop {
        display: none !important;
    }

    .st-key-market_watch_mobile,
    .st-key-transfer_evidence_mobile {
        display: block !important;
        width: 100% !important;
    }

    /* Compact native Neumorphic table shell */
    .mw-phone-table,
    .evidence-phone-table {
        width: 100% !important;
        max-height: 420px !important;
        overflow: auto !important;
        border-radius: 0.82rem !important;
        border: 1px solid color-mix(in srgb, var(--fpl-border) 17%, transparent) !important;
        background: var(--fpl-card) !important;
        box-shadow:
            4px 4px 10px color-mix(in srgb, var(--fpl-text) 7%, transparent),
            -4px -4px 10px color-mix(in srgb, white 48%, transparent) !important;
        -webkit-overflow-scrolling: touch !important;
        scrollbar-width: thin !important;
        isolation: isolate !important;
    }

    .mw-phone-table table.neo-table,
    .evidence-phone-table table.neo-table {
        width: 100% !important;
        min-width: 0 !important;
        table-layout: fixed !important;
        margin: 0 !important;
        border: 0 !important;
        box-shadow: none !important;
        background: transparent !important;
    }

    .mw-phone-table table.neo-table th,
    .mw-phone-table table.neo-table td,
    .evidence-phone-table table.neo-table th,
    .evidence-phone-table table.neo-table td {
        padding: 0.42rem 0.30rem !important;
        font-size: 0.56rem !important;
        line-height: 1.10 !important;
        vertical-align: middle !important;
        border-right: 1px solid var(--fpl-border-soft) !important;
        border-bottom: 1px solid var(--fpl-border-soft) !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        white-space: nowrap !important;
    }

    .mw-phone-table table.neo-table th,
    .evidence-phone-table table.neo-table th {
        background: color-mix(in srgb, var(--fpl-table-head) 38%, var(--fpl-card)) !important;
        font-size: 0.50rem !important;
        font-weight: 900 !important;
        text-transform: uppercase !important;
    }

    /* Player gets more width; remaining columns share the rest. */
    .mw-phone-table table.neo-table th:first-child,
    .mw-phone-table table.neo-table td:first-child,
    .evidence-phone-table table.neo-table th:first-child,
    .evidence-phone-table table.neo-table td:first-child {
        width: 28% !important;
        font-weight: 800 !important;
        text-align: left !important;
    }

    .mw-phone-table table.neo-table th:not(:first-child),
    .mw-phone-table table.neo-table td:not(:first-child),
    .evidence-phone-table table.neo-table th:not(:first-child),
    .evidence-phone-table table.neo-table td:not(:first-child) {
        text-align: center !important;
    }

    /* Six-column tables need slightly tighter secondary columns. */
    .mw-phone-table table.neo-table th:nth-child(2),
    .mw-phone-table table.neo-table td:nth-child(2) {
        width: 10% !important;
    }

    /* No nested horizontal-scroll trickery; the compact mobile tables fit
       the phone viewport by design. */
}
</style>
""",
    unsafe_allow_html=True,
)


# Final Direct Finder status-card theme alignment.
st.markdown(
    """
<style>
/* AVAILABLE should read like a normal metric value, not a separate coloured pill. */
.st-key-direct_finder_summary_desktop .transfer-status-pill.transfer-status-available {
    background: transparent !important;
    color: var(--fpl-text) !important;
    -webkit-text-fill-color: var(--fpl-text) !important;
    box-shadow: none !important;
    border: 0 !important;
}

/* Keep warning states intentional and legible in both colour modes. */
.st-key-direct_finder_summary_desktop .transfer-status-pill.transfer-status-flagged {
    background: #ffd84d !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
}
.st-key-direct_finder_summary_desktop .transfer-status-pill.transfer-status-out {
    background: #ff4b4b !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
}
</style>
    """,
    unsafe_allow_html=True,
)
