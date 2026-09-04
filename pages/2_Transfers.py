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
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from utils.ui import load_css, render_neo_table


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


# Page-specific Transfer Planner styling lives outside the Python logic.
load_css(
    "styles/transfers.css",
    missing_warning=(
        "⚠️ External stylesheet '{file_name}' not found. "
        "Using Streamlit defaults."
    ),
)


# Mobile-only layout refinements. Desktop remains unchanged.
st.markdown(
    """
<style>
@media (max-width: 640px) {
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
[class*="st-key-transfer_mobile_table_"] { display: none !important; }

@media (max-width: 640px) {
    [class*="st-key-transfer_desktop_table_"] { display: none !important; }
    [class*="st-key-transfer_mobile_table_"] {
        display: block !important;
        width: 100% !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    [class*="st-key-transfer_mobile_table_"] > div[data-testid="stVerticalBlock"] {
        gap: 0.45rem !important;
    }

    [class*="st-key-transfer_mobile_table_"] .mobile-native-sort-row {
        margin-bottom: 0.35rem;
    }

    [class*="st-key-transfer_mobile_table_"] .mobile-transfer-card-scroll {
        width: 100%;
        max-height: min(320px, 46dvh);
        overflow-y: auto;
        overflow-x: hidden;
        -webkit-overflow-scrolling: touch;
        overscroll-behavior: contain;
        padding: 0 3px 4px 0;
        box-sizing: border-box;
    }

    [class*="st-key-transfer_mobile_table_"] .mobile-transfer-card {
        background: #ffffff;
        border: 2px solid #111111;
        border-radius: 8px;
        box-shadow: 2px 2px 0 #111111;
        padding: 7px 8px;
        margin: 0 3px 6px 0;
        box-sizing: border-box;
    }

    [class*="st-key-transfer_mobile_table_"] .mobile-transfer-card-title {
        font-size: 0.82rem;
        line-height: 1.15;
        font-weight: 900;
        margin-bottom: 5px;
        overflow-wrap: anywhere;
    }

    [class*="st-key-transfer_mobile_table_"] .mobile-transfer-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 5px 10px;
    }

    [class*="st-key-transfer_mobile_table_"] .mobile-transfer-field { min-width: 0; }
    [class*="st-key-transfer_mobile_table_"] .mobile-transfer-label {
        color: #66665f;
        font-size: 0.50rem;
        line-height: 1.05;
        font-weight: 900;
        text-transform: uppercase;
        margin-bottom: 1px;
    }
    [class*="st-key-transfer_mobile_table_"] .mobile-transfer-value {
        color: #111111;
        font-size: 0.68rem;
        line-height: 1.16;
        font-weight: 800;
        overflow-wrap: anywhere;
    }
    [class*="st-key-transfer_mobile_table_"] .mobile-value-available { color: #08783e !important; }
    [class*="st-key-transfer_mobile_table_"] .mobile-value-flagged { color: #8a6200 !important; }
    [class*="st-key-transfer_mobile_table_"] .mobile-value-out { color: #c32222 !important; }
}
</style>
""",
    unsafe_allow_html=True,
)


nav1, nav2, nav3 = st.columns(3)
with nav1:
    try:
        st.page_link("predictions.py", label="Back to Main Dashboard", icon="🏠")
    except Exception:
        pass
with nav2:
    try:
        st.page_link("pages/1_Team.py", label="Open Team Optimizer", icon="⚽")
    except Exception:
        pass
with nav3:
    try:
        st.page_link("pages/3_History.py", label="Model History", icon="📚")
    except Exception:
        pass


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


def player_gw_xp(player, gw, optimizer=True):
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


def fixture_fdr(player, gw):
    fix = (player.get("upcoming_fixtures", {}) or {}).get(f"GW{int(gw)}", {}) or {}
    raw = fix.get("team_fdr", fix.get("fdr", player.get("team_fdr", player.get("fdr", 3.0))))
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



def horizon_weights(gws):
    gws = list(gws)
    if not gws:
        return {}
    if len(gws) == 1:
        return {gws[0]: 1.0}

    # Transfer decisions should care most about the next few weeks without
    # ignoring the rest of the selected route.
    terminal_retention = 0.78 if len(gws) >= 8 else (0.84 if len(gws) >= 5 else 0.92)
    decay = terminal_retention ** (1.0 / max(len(gws) - 1, 1))
    raw = {gw: decay ** i for i, gw in enumerate(gws)}
    mean = sum(raw.values()) / len(raw)
    return {gw: w / mean for gw, w in raw.items()}


def weighted_horizon_xp(player, gws):
    weights = horizon_weights(gws)
    return sum(player_gw_xp(player, gw) * weights.get(gw, 1.0) for gw in gws)


def avg_fdr(player, gws):
    vals = [fixture_fdr(player, gw) for gw in gws]
    return sum(vals) / max(len(vals), 1)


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
    if not gws:
        return 0.0

    avg_xp = sum(player_gw_xp(player, gw) for gw in gws) / len(gws)
    fdr = avg_fdr(player, gws)
    fixture_bonus = (3.0 - fdr) * 0.18
    minutes_bonus = (min(90.0, get_expected_minutes(player)) / 90.0) * 0.25
    return avg_xp + 0.18 * form_score(player) + fixture_bonus + minutes_bonus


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
            "Rank", "Player", "Team", "Cost", "Status",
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
                if v == "AVAILABLE":
                    status_class = " mobile-value-available"
                elif v in {"OUT", "I", "S", "U", "N"}:
                    status_class = " mobile-value-out"
                else:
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
                if v == "AVAILABLE":
                    status_class = " mobile-value-available"
                elif v in {"OUT", "I", "S", "U", "N"}:
                    status_class = " mobile-value-out"
                else:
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


def render_sortable_transfer_table(
    df,
    *,
    height=520,
    empty_message="No data available.",
):
    """
    Desktop keeps the original sortable HTML table. Phones use native Streamlit
    cards so the component has natural page height and never leaves iframe whitespace.
    """
    global _TRANSFER_TABLE_INSTANCE

    if df is None:
        st.info(empty_message)
        return
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    if df.empty:
        st.info(empty_message)
        return

    _TRANSFER_TABLE_INSTANCE += 1
    instance = _TRANSFER_TABLE_INSTANCE
    display_df = df.copy().where(pd.notna(df), "—")

    # ----------------------------- DESKTOP ---------------------------------
    # Keep the proven desktop iframe/table untouched. The entire host container
    # is display:none on phones, so its fixed component height cannot reserve
    # blank space in the mobile page.
    html_table = display_df.to_html(
        escape=True,
        index=False,
        classes="neo-table",
        border=0,
    )

    try:
        with open("style.css", "r", encoding="utf-8") as f:
            css_styles = f.read()
    except FileNotFoundError:
        css_styles = ""

    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
            {css_styles}
            html, body {{ margin:0; padding:0; background:transparent !important; overflow:hidden; }}
            .transfer-table-scroll {{
                width:100%; max-width:100%; max-height:{int(height - 20)}px;
                overflow:auto; -webkit-overflow-scrolling:touch; scrollbar-gutter:stable;
            }}
            table.neo-table {{
                margin:0 !important; width:max-content !important; min-width:100% !important;
                table-layout:auto !important; border-collapse:separate !important; border-spacing:0 !important;
                border:2.5px solid #111111 !important; box-shadow:4px 4px 0 #111111 !important;
                background:#ffffff !important;
            }}
            table.neo-table th {{
                cursor:pointer; user-select:none; position:sticky; top:0; z-index:10; white-space:nowrap;
                background:#e0e0d8 !important; color:#111111 !important; font-weight:900 !important;
                text-transform:uppercase !important; border-right:1px solid #bdbdb6 !important;
                border-bottom:2.5px solid #111111 !important; padding:9px 11px !important;
            }}
            table.neo-table th:last-child {{ border-right:0 !important; }}
            table.neo-table th:hover {{ background-color:#ffd700 !important; }}
            table.neo-table td {{
                white-space:nowrap; background:#ffffff !important; color:#111111 !important; font-weight:700 !important;
                border-right:1px solid #d4d4cc !important; border-bottom:1px solid #d4d4cc !important;
                padding:8px 11px !important;
            }}
            table.neo-table td:last-child {{ border-right:0 !important; }}
            table.neo-table tbody tr:last-child td {{ border-bottom:0 !important; }}
            table.neo-table tbody tr:nth-child(even) td {{ background:#fafaf7 !important; }}
            table.neo-table tbody tr:hover td {{ background:#fff3e8 !important; }}
            table.neo-table th:first-child, table.neo-table td:first-child {{ position:sticky; left:0; }}
            table.neo-table th:first-child {{ z-index:14; background-color:#e0e0d8 !important; }}
            table.neo-table td:first-child {{
                z-index:5; background-color:#ffffff !important; font-weight:900 !important;
                border-right:2px solid #111111 !important;
            }}
            table.neo-table tbody tr:nth-child(even) td:first-child {{ background:#fafaf7 !important; }}
            table.neo-table tbody tr:hover td:first-child {{ background:#fff3e8 !important; }}
            .sort-icon {{ display:inline-block; margin-left:6px; font-size:0.85em; }}
            table.neo-table td.status-available {{ background:#9ff7c8 !important; color:#111111 !important; font-weight:900 !important; }}
            table.neo-table td.status-flagged {{ background:#ffd84d !important; color:#111111 !important; font-weight:900 !important; }}
            table.neo-table td.status-out {{ background:#ff4b4b !important; color:#ffffff !important; font-weight:900 !important; }}
            table.neo-table tr.current-player-row td {{
                background:#fff1c7 !important; border-top:2px solid #111111 !important; border-bottom:2px solid #111111 !important;
            }}
            table.neo-table tr.current-player-row td:first-child {{ box-shadow:inset 5px 0 0 #ff6b00; }}
        </style>
    </head>
    <body>
        <div class="transfer-table-scroll">{html_table}</div>
        <script>
            document.addEventListener("DOMContentLoaded", () => {{
                const table = document.querySelector("table.neo-table");
                if (!table) return;
                const tbody = table.querySelector("tbody") || table;
                const rows = Array.from(tbody.querySelectorAll("tr")).filter(row => !row.querySelector("th"));
                rows.forEach((row, idx) => row.setAttribute("data-orig-index", idx));
                const headers = table.querySelectorAll("th");
                const headerLabels = Array.from(headers).map(h => h.innerText.trim());
                const statusIndex = headerLabels.indexOf("Status");
                const playerIndex = headerLabels.indexOf("Player");
                rows.forEach(row => {{
                    if (statusIndex >= 0 && row.children[statusIndex]) {{
                        const statusText = row.children[statusIndex].innerText.trim().toUpperCase();
                        if (statusText === "AVAILABLE") row.children[statusIndex].classList.add("status-available");
                        else if (["OUT","I","S","U","N"].includes(statusText)) row.children[statusIndex].classList.add("status-out");
                        else row.children[statusIndex].classList.add("status-flagged");
                    }}
                    if (playerIndex >= 0 && row.children[playerIndex] && row.children[playerIndex].innerText.includes("★ CURRENT"))
                        row.classList.add("current-player-row");
                }});
                headers.forEach((headerCell, columnIndex) => {{
                    const originalLabel = headerCell.innerText.trim();
                    headerCell.dataset.label = originalLabel; headerCell.dataset.sortState = "0";
                    headerCell.addEventListener("click", () => {{
                        const nextState = (parseInt(headerCell.dataset.sortState || "0", 10) + 1) % 3;
                        headers.forEach(h => {{ h.dataset.sortState="0"; h.innerText=h.dataset.label; }});
                        headerCell.dataset.sortState = String(nextState);
                        const baseLabel = headerCell.dataset.label;
                        headerCell.innerHTML = nextState === 1 ? `${{baseLabel}} <span class="sort-icon">▼</span>`
                            : nextState === 2 ? `${{baseLabel}} <span class="sort-icon">▲</span>` : baseLabel;
                        const currentRows = Array.from(tbody.querySelectorAll("tr")).filter(row => !row.querySelector("th"));
                        currentRows.sort((a,b) => {{
                            if (nextState === 0) return parseInt(a.dataset.origIndex)-parseInt(b.dataset.origIndex);
                            const av=a.children[columnIndex].innerText.trim(), bv=b.children[columnIndex].innerText.trim();
                            const an=parseFloat(av.replace(/[^0-9.-]+/g,"")), bn=parseFloat(bv.replace(/[^0-9.-]+/g,""));
                            let cmp=(!isNaN(an)&&!isNaN(bn)) ? an-bn : av.localeCompare(bv,undefined,{{numeric:true,sensitivity:"base"}});
                            return nextState === 1 ? -cmp : cmp;
                        }});
                        currentRows.forEach(row => tbody.appendChild(row));
                    }});
                }});
            }});
        </script>
    </body>
    </html>
    """

    with st.container(key=f"transfer_desktop_table_{instance}"):
        components.html(full_html, height=height, scrolling=False)

    # ------------------------------ MOBILE ---------------------------------
    # Native Streamlit/HTML cards: no iframe, no fixed component height, no
    # desktop-to-mobile layout switch after load.
    with st.container(key=f"transfer_mobile_table_{instance}"):
        sort_cols = list(display_df.columns)
        sort_key = f"transfer_mobile_sort_col_{instance}"
        dir_key = f"transfer_mobile_sort_desc_{instance}"
        if dir_key not in st.session_state:
            st.session_state[dir_key] = True

        c1, c2 = st.columns([5, 1], gap="small")
        with c1:
            selected_sort = st.selectbox(
                "Sort",
                sort_cols,
                index=0,
                key=sort_key,
                label_visibility="collapsed",
            )
        with c2:
            arrow = "↓" if st.session_state[dir_key] else "↑"
            if st.button(arrow, key=f"transfer_mobile_sort_button_{instance}", width="stretch"):
                st.session_state[dir_key] = not st.session_state[dir_key]
                st.rerun()

        mobile_df = _sort_transfer_mobile_df(
            display_df, selected_sort, st.session_state[dir_key]
        )
        st.markdown(
            _mobile_native_cards_html(mobile_df),
            unsafe_allow_html=True,
        )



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
def best_replacement_for_player(player_out, squad, pool, bank_m, gws, top_n=8):
    owned = {player_key(p) for p in squad}
    candidates = []

    out_xp = weighted_horizon_xp(player_out, gws)
    out_cost = get_cost_m(player_out)

    for p in pool:
        if player_key(p) in owned:
            continue
        if not availability_ok(p):
            continue
        if get_position_id(p) != get_position_id(player_out):
            continue
        if not transfer_is_legal(squad, player_out, p, bank_m):
            continue

        in_xp = weighted_horizon_xp(p, gws)
        gain = in_xp - out_xp
        new_bank = bank_m + out_cost - get_cost_m(p)

        candidates.append({
            "player": p,
            "gain": gain,
            "in_xp": in_xp,
            "out_xp": out_xp,
            "new_bank": new_bank,
            "score": gain + 0.08 * opportunity_score(p, gws),
        })

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:top_n]


def best_one_transfer(squad, pool, bank_m, gws, min_gain=0.35):
    best = None

    for player_out in squad:
        replacements = best_replacement_for_player(
            player_out,
            squad,
            pool,
            bank_m,
            gws,
            top_n=5,
        )

        for rec in replacements:
            if rec["gain"] < min_gain:
                continue
            if best is None or rec["score"] > best["score"]:
                best = {
                    "out": player_out,
                    "in": rec["player"],
                    **rec,
                }

    return best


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


def build_transfer_route(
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
):
    """
    Stateful transfer route with optional paid transfers ("hits").

    Rules modelled:
      - one new FT is earned for the following Gameweek;
      - unused FTs roll up to `saved_ft_cap`;
      - multiple banked free transfers can be used in one GW;
      - up to `max_hits_per_gw` extra paid transfers may be used in one GW;
      - every paid transfer costs `hit_cost_points` FPL points;
      - squad and bank persist from one GW to the next.

    A paid transfer is only accepted when its remaining-horizon gain clears the
    4-point hit cost plus a small safety margin.
    """
    squad = [dict(p) for p in starting_squad]
    bank_m = float(starting_bank_m)
    ft_bank = max(0, int(starting_ft))
    max_hits_per_gw = max(0, int(max_hits_per_gw))
    hit_cost_points = max(0.0, float(hit_cost_points))
    route = []

    for idx, gw in enumerate(target_gws):
        remaining = list(target_gws[idx:])
        before_score = sum(player_gw_xp(p, gw) for p in squad)

        transfers = []
        hits_used = 0
        gross_horizon_gain = 0.0
        bank_before_gw = bank_m

        free_slots_at_start = ft_bank
        max_moves_this_gw = free_slots_at_start + max_hits_per_gw

        for move_idx in range(max_moves_this_gw):
            paid = move_idx >= free_slots_at_start

            min_gain = (
                hit_cost_points + paid_transfer_extra_margin
                if paid
                else free_transfer_min_gain
            )

            rec = best_one_transfer(
                squad,
                pool,
                bank_m,
                remaining,
                min_gain=min_gain,
            )

            if rec is None:
                break

            if paid and hits_used >= max_hits_per_gw:
                break

            out_p = rec["out"]
            in_p = rec["in"]

            bank_m = rec["new_bank"]
            squad = apply_transfer(squad, out_p, in_p)

            if paid:
                hits_used += 1

            gross_horizon_gain += float(rec["gain"])
            transfers.append({
                "out": out_p,
                "in": in_p,
                "gain": float(rec["gain"]),
                "paid": paid,
            })

        free_transfers_used = min(len(transfers), free_slots_at_start)
        ft_bank = max(0, ft_bank - free_transfers_used)

        hit_cost = hits_used * hit_cost_points
        net_horizon_gain = gross_horizon_gain - hit_cost

        after_score = sum(player_gw_xp(p, gw) for p in squad)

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
            "hits_used": hits_used,
            "hit_cost": hit_cost,
            "gross_gain": gross_horizon_gain,
            "gain": net_horizon_gain,
            "gw_before": before_score,
            "gw_after": after_score,
            "gw_after_net": after_score - hit_cost,
            "bank_before": bank_before_gw,
            "bank_after": bank_m,
            "ft_for_next_gw": ft_bank,
            "squad": [dict(p) for p in squad],
        })

    return route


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
            "Avg decision xP": round(
                sum(player_gw_xp(p, gw, optimizer=True) for gw in gws) / max(len(gws), 1),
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
        next_xp = player_gw_xp(p, start_gw, optimizer=True)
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

    # ----------------------------------------------------------------------
    # 1. UPSIDE WATCH
    # Strong next-GW projection + secure minutes + positive horizon.
    # ----------------------------------------------------------------------
    upside_pool = [
        r for r in enriched
        if r["minutes"] >= 70.0
    ]
    if upside_pool:
        upside = max(
            upside_pool,
            key=lambda r: (
                r["next_xp"]
                + 0.10 * r["form"]
                + 0.03 * r["gw_pts"]
                + 0.08 * r["horizon_xp"]
            ),
        )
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

        risk = max(popular_pool, key=lambda r: r["risk_score"])

        if (
            risk["risk_score"] > 0.35
            and (
                risk["next_xp"] < popular_median_xp
                or risk["fdr"] >= 4
                or risk["minutes"] < 75
            )
        ):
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
        differential = max(
            differential_pool,
            key=lambda r: (
                r["next_xp"]
                + 0.08 * r["horizon_xp"]
                + 0.08 * r["form"]
            ),
        )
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
        value = max(
            value_pool,
            key=lambda r: (
                r["value"]
                + 0.025 * r["form"]
            ),
        )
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

    # Avoid repeating the same player in multiple editorial slots where possible.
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
        border: 2px solid #111;
        border-radius: 9px;
        box-shadow: 2px 2px 0 #111;
        background: #fff;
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
        color: #66665f;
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
        border-top: 1px solid #d1d1c9;
        padding-top: 4px;
    }
    .brief-mobile-metric span {
        display: block;
        color: #686861;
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
        color: #111;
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
        background: #edf0e9;
        color: #333;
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
# UI
# ==============================================================================
st.markdown("## 🔁 Transfer Planner")
st.caption(
    "Find popular picks, differentials and enablers, compare direct replacements, "
    "or enter your full squad and generate a week-by-week transfer route."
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
        else valid_end_candidates[min(4, len(valid_end_candidates) - 1)]
    )

    # Seed only on a fresh handoff. Widget state then remains user-editable.
    import_token = (
        tuple(sorted(player_key(p) for p in imported_team_players)),
        valid_start,
        valid_end,
    )
    if st.session_state.get("_team_import_token") != import_token:
        st.session_state["_team_import_token"] = import_token

        # Durable squad state, independent of page widget lifecycle.
        st.session_state["persisted_transfer_squad_ids"] = [
            p.get("id")
            for p in imported_team_players
            if p.get("id") is not None
        ]

        st.session_state["transfer_start_gw"] = valid_start
        st.session_state["transfer_end_gw"] = valid_end
        st.session_state["transfer_starting_itb"] = float(
            team_import_payload.get("bank_m", 0.0) or 0.0
        )
        st.session_state["transfer_starting_ft"] = int(
            team_import_payload.get("starting_ft", 1) or 1
        )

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
    default_end_idx = min(4, len(possible_end) - 1)

    # If the user changes Start GW after an import, keep End GW legal.
    if st.session_state.get("transfer_end_gw") not in possible_end:
        st.session_state["transfer_end_gw"] = possible_end[default_end_idx]

    end_gw = st.selectbox(
        "End Gameweek",
        possible_end,
        index=default_end_idx,
        format_func=lambda x: f"Gameweek {x}",
        key="transfer_end_gw",
    )

    target_gws = [gw for gw in gws if start_gw <= gw <= end_gw]

    st.info(
        f"**ACTIVE TRANSFER HORIZON:** "
        f"GW{target_gws[0]} - GW{target_gws[-1]}"
    )

    st.markdown("### 💰 Transfer state")
    starting_itb = st.number_input(
        "Money in the bank (£m)",
        min_value=0.0,
        max_value=20.0,
        value=0.0,
        step=0.1,
        key="transfer_starting_itb",
    )
    starting_ft = st.number_input(
        "Free transfers available now",
        min_value=1,
        max_value=5,
        value=1,
        step=1,
        key="transfer_starting_ft",
    )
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
        "Allow the route to take hits",
        value=False,
        help=(
            "When enabled, the model may make extra transfers after all available "
            "free transfers are used. Each extra transfer costs 4 FPL points."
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
            "For example, 2 allows up to two paid transfers (-8) in the same "
            "Gameweek, but only if the projected remaining-horizon improvement "
            "clears the hit cost."
        ),
        key="transfer_max_hits_per_gw",
    )

    effective_max_hits = int(max_hits_per_gw) if allow_hits else 0

transfer_brief = build_transfer_brief(
    players,
    target_gws,
)
render_transfer_brief(
    transfer_brief,
    target_gws,
)

st.divider()

st.markdown("### 🔎 Market Watch")
tab_popular, tab_diff, tab_enable = st.tabs(
    ["🔥 Most Selected", "🎯 Differentials", "💰 Enablers"]
)

with tab_popular:
    popular = shortlist_popular(players, target_gws)
    st.caption(
        "Highest ownership first, with projected xP/form/fixtures used as quality context."
    )
    render_sortable_transfer_table(
        player_rows(popular, target_gws),
        height=500,
    )

with tab_diff:
    diff_max = st.slider(
        "Maximum ownership for differential",
        min_value=2,
        max_value=20,
        value=10,
        step=1,
    )
    differentials = shortlist_differentials(
        players,
        target_gws,
        max_ownership=float(diff_max),
    )
    st.caption(
        "Low-ownership players ranked by projected xP, form, minutes and fixture difficulty."
    )
    render_sortable_transfer_table(
        player_rows(differentials, target_gws),
        height=500,
    )

with tab_enable:
    enablers = shortlist_enablers(players, target_gws)
    st.caption(
        "Lower-cost players with strong projected xP per £m and playable minutes."
    )
    render_sortable_transfer_table(
        player_rows(enablers, target_gws),
        height=500,
    )


st.divider()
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
    # Candidate score in best_replacement_for_player:
    #   gain vs current + 0.08 * opportunity_score(candidate)
    #
    # Current-player score therefore has zero gain plus its own opportunity
    # context. No separate player-specific rule is introduced.
    current_horizon_xp = weighted_horizon_xp(player_out, target_gws)
    current_rank_score = 0.08 * opportunity_score(player_out, target_gws)

    ranked_entries = [
        {
            "player": player_out,
            "gain": 0.0,
            "in_xp": current_horizon_xp,
            "score": current_rank_score,
            "is_current": True,
        }
    ]

    for rec in recs:
        ranked_entries.append({
            **rec,
            "is_current": False,
        })

    ranked_entries.sort(
        key=lambda item: item.get("score", float("-inf")),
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
            "Team": p.get("team_name", ""),
            "Cost": f"£{get_cost_m(p):.1f}M",
            "Status": transfer_availability_display(p),
            "Current GW pts": int(float(p.get("event_points", 0) or 0)),
            "Form": round(float(p.get("form", 0) or 0), 1),
            f"GW{start_gw} fixture": fixture_label(p, start_gw),
            f"GW{start_gw} xP": round(
                player_gw_xp(p, start_gw, optimizer=True),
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

            status_bg = {
                "available": "#9ff7c8",
                "flagged": "#ffd84d",
                "out": "#ff4b4b",
            }.get(current_status_group, "#f7f7f2")
            status_fg = "#ffffff" if current_status_group == "out" else "#111111"

            r2.markdown(
                f"""
                <div class="transfer-status-card">
                    <div class="transfer-status-label">CURRENT STATUS</div>
                    <div class="transfer-status-pill"
                         style="background:{status_bg}; color:{status_fg};">
                        {current_status}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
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
        border: 2px solid #111;
        border-radius: 9px;
        box-shadow: 2px 2px 0 #111;
        background: #fff;
        overflow: hidden;
        margin: 4px 0 7px;
    }
    .direct-mobile-summary > div {
        min-width: 0;
        padding: 6px 5px;
        border-right: 1px solid #d5d5cd;
    }
    .direct-mobile-summary > div:last-child { border-right: 0; }
    .direct-mobile-summary span {
        display: block;
        color: #6a6a63;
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
        color: #111;
        font-size: .66rem;
        line-height: 1.1;
        font-weight: 900;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .direct-mobile-summary .direct-status-available { color: #08783e !important; }
    .direct-mobile-summary .direct-status-flagged { color: #8a6200 !important; }
    .direct-mobile-summary .direct-status-out { color: #c32222 !important; }
}
</style>
""",
            unsafe_allow_html=True,
        )

        if current_news:
            st.caption(f"🩺 **{player_out.get('web_name', '')}:** {current_news}")

        if current_rank == 1:
            with st.container(key="direct_finder_note_desktop"):
                st.success(
                    "Your selected player ranks first in this affordable same-position "
                    "comparison — the model currently favours a HOLD."
                )
            with st.container(key="direct_finder_note_mobile"):
                st.markdown(
                    '<div class="direct-mobile-note">✅ <b>HOLD:</b> your player ranks first among affordable same-position options.</div>',
                    unsafe_allow_html=True,
                )
        elif players_above <= 3:
            with st.container(key="direct_finder_note_desktop"):
                st.info(
                    f"Only {players_above} affordable same-position option"
                    f"{'s' if players_above != 1 else ''} rank above your player."
                )
            with st.container(key="direct_finder_note_mobile"):
                st.markdown(
                    f'<div class="direct-mobile-note">ℹ️ Only <b>{players_above}</b> affordable same-position option'
                    f'{"s" if players_above != 1 else ""} rank above your player.</div>',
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
        border: 1.5px solid #111;
        border-radius: 7px;
        background: #e7f2e5;
        color: #222;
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
        )
    else:
        st.info("No affordable same-position upgrades found for this horizon.")


st.divider()
st.markdown("### 🧠 My Squad → Strategised Transfer Route")
st.caption(
    "Enter your current 15-player squad. The route keeps squad and bank state from "
    "one Gameweek to the next, rolls unused free transfers, can use multiple banked "
    "FTs in one week, and can optionally take paid -4 transfers when their projected "
    "net value justifies the hit."
)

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

my_squad = list(current_transfer_squad)

if my_squad:
    total_cost = sum(get_cost_m(p) for p in my_squad)
    c1, c2, c3 = st.columns(3)
    c1.metric("Players selected", f"{len(my_squad)}/15")
    c2.metric("Squad value", f"£{total_cost:.1f}M")
    c3.metric("Money in bank", f"£{starting_itb:.1f}M")

def save_current_transfer_route():
    valid, error = validate_squad(my_squad)
    if not valid:
        return False, error

    route = build_transfer_route(
        my_squad,
        players,
        target_gws,
        starting_bank_m=starting_itb,
        starting_ft=starting_ft,
        saved_ft_cap=saved_ft_cap,
        max_hits_per_gw=effective_max_hits,
    )
    st.session_state["transfer_route"] = route
    st.session_state["transfer_route_signature"] = (
        tuple(sorted(player_key(p) for p in my_squad)),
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
    "🚀 Build / Refresh My Transfer Route",
    type="primary",
    width="stretch",
):
    ok, error = save_current_transfer_route()
    if not ok:
        st.error(error)
    else:
        st.success("Transfer route generated.")

# --------------------------------------------------------------------------
# AUTOMATIC "WOULD A HIT HELP?" SHADOW ANALYSIS
# --------------------------------------------------------------------------
# Even with hits disabled, compare against a shadow route that may take ONE
# paid transfer in a Gameweek. The comparison is made on NET projected FPL
# points after every -4 deduction.
shadow_hit_route = None
shadow_hit_advantage = 0.0

if len(my_squad) == 15 and effective_max_hits == 0:
    no_hit_comparison_route = build_transfer_route(
        my_squad,
        players,
        target_gws,
        starting_bank_m=starting_itb,
        starting_ft=starting_ft,
        saved_ft_cap=saved_ft_cap,
        max_hits_per_gw=0,
    )

    shadow_hit_route = build_transfer_route(
        my_squad,
        players,
        target_gws,
        starting_bank_m=starting_itb,
        starting_ft=starting_ft,
        saved_ft_cap=saved_ft_cap,
        max_hits_per_gw=1,
    )

    shadow_hit_advantage = (
        route_projected_total(shadow_hit_route)
        - route_projected_total(no_hit_comparison_route)
    )

    hit_steps = [
        step
        for step in shadow_hit_route
        if int(step.get("hits_used", 0) or 0) > 0
    ]

    if shadow_hit_advantage > 0.25 and hit_steps:
        first_hit = hit_steps[0]
        st.info(
            "💡 **Optional hit identified:** allowing one paid transfer per "
            f"Gameweek improves the projected NET horizon by "
            f"**{shadow_hit_advantage:+.2f} xP** after hit deductions. "
            f"First hit opportunity: **GW{first_hit['gw']} — "
            f"{first_hit['description']}**. Enable **Allow the route to take hits** "
            "in the sidebar to build the full hit-aware route."
        )

route = st.session_state.get("transfer_route")
signature = st.session_state.get("transfer_route_signature")
current_signature = (
    tuple(sorted(player_key(p) for p in my_squad)),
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
        total_net_gain += float(step.get("gain", 0.0) or 0.0)
        total_hits += int(step.get("hits_used", 0) or 0)
        total_hit_cost += float(step.get("hit_cost", 0.0) or 0.0)

        route_rows.append({
            "GW": f"GW{step['gw']}",
            "Action": step["action"],
            "Recommendation": step["description"],
            "Transfers": int(step.get("transfer_count", 0) or 0),
            "Free used": int(step.get("free_transfers_used", 0) or 0),
            "Hits": int(step.get("hits_used", 0) or 0),
            "Hit cost": (
                f"-{float(step.get('hit_cost', 0.0) or 0.0):.0f}"
                if float(step.get("hit_cost", 0.0) or 0.0) > 0
                else "0"
            ),
            "Projected net horizon gain": round(
                float(step.get("gain", 0.0) or 0.0),
                2,
            ),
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
        "Projected route gain",
        f"{total_net_gain:+.2f} xP",
    )
    c4.metric("Horizon", f"GW{target_gws[0]} - GW{target_gws[-1]}")

    render_sortable_transfer_table(
        pd.DataFrame(route_rows),
        height=540,
    )

    st.caption(
        "Transfer decisions are horizon-aware. A move may slightly reduce the "
        "current Gameweek score if it creates a larger projected gain across the "
        "selected future Gameweeks. Paid transfers must clear the 4-point hit cost "
        "plus an additional safety margin; unused free transfers still roll."
    )

    with st.expander("View squad after each Gameweek", expanded=False):
        for step in route:
            st.markdown(f"#### GW{step['gw']} — {step['description']}")
            squad_rows = []
            for p in step["squad"]:
                squad_rows.append({
                    "Player": p.get("web_name", ""),
                    "Pos": POS_MAP.get(get_position_id(p), "MID"),
                    "Team": p.get("team_name", ""),
                    "Cost": f"£{get_cost_m(p):.1f}M",
                    f"GW{step['gw']} xP": round(player_gw_xp(p, step["gw"]), 2),
                })
            render_sortable_transfer_table(
                pd.DataFrame(squad_rows),
                height=480,
            )
