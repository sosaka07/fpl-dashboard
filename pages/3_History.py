"""Streamlit model-history and audit page.

Shows archived model predictions, actual FPL outcomes, fixture-score history and
legal perfect-hindsight benchmarks. Perfect hindsight is an evaluation benchmark,
not a training target for the prediction model."""

# MODEL_HISTORY_PAGE_V1
import json
import os
import unicodedata
import html
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
import requests
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack as sparse_vstack
from utils.ui import load_css, render_mobile_bottom_dock, render_page_logo


st.set_page_config(
    page_title="FPL Model History",
    page_icon="📚",
    layout="wide",
)

render_page_logo()


load_css("style.css")
render_mobile_bottom_dock("history")


# Mobile-only History layout. Desktop presentation is intentionally unchanged.
st.markdown(
    """
<style>
.history-mobile-card-view { display: none; }
.history-mobile-direct-table { display: none; }

@media (max-width: 640px) {
    div[data-testid="stMainBlockContainer"] {
        padding-left: 0.65rem !important;
        padding-right: 0.65rem !important;
    }

    /* Four/three metric rows become compact two-column grids. */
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
    div[data-testid="stMetric"] { padding: 0.45rem 0.55rem !important; }
    div[data-testid="stMetricLabel"] { font-size: 0.70rem !important; }
    div[data-testid="stMetricValue"] { font-size: 1.05rem !important; }

    /* Default view is a compact vertical card list, so the user does not have
       to drag a very wide audit table sideways. Full columns remain available
       inside the optional 'Full table' disclosure below each card list. */
    .history-desktop-table { display: none !important; }
    .history-mobile-card-view { display: block !important; }
    .history-mobile-direct-table { display: block !important; width: 100% !important; overflow-x: auto; -webkit-overflow-scrolling: touch; }
    .history-mobile-direct-table table.neo-table { width: max-content !important; min-width: 100% !important; font-size: 0.62rem !important; }
    .history-mobile-direct-table table.neo-table th,
    .history-mobile-direct-table table.neo-table td { padding: 5px 6px !important; white-space: nowrap !important; }
    .history-mobile-card-scroll {
        width: 100%;
        max-height: min(var(--history-mobile-max-height, 430px), 56dvh);
        overflow-y: auto;
        overflow-x: hidden;
        overscroll-behavior: contain;
        -webkit-overflow-scrolling: touch;
        padding: 0 3px 4px 0;
    }
    .history-mobile-card {
        background: #ffffff;
        border: 2px solid #111111;
        border-radius: 8px;
        box-shadow: 2px 2px 0 #111111;
        padding: 7px 8px;
        margin: 0 3px 7px 0;
    }
    .history-mobile-card-title {
        font-size: 0.78rem;
        line-height: 1.15;
        font-weight: 900;
        margin-bottom: 6px;
        overflow-wrap: anywhere;
    }
    .history-mobile-card-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 5px 9px;
    }
    .history-mobile-card-field { min-width: 0; }
    .history-mobile-card-label {
        color: #66665f;
        font-size: 0.49rem;
        line-height: 1.05;
        font-weight: 900;
        text-transform: uppercase;
        margin-bottom: 1px;
    }
    .history-mobile-card-value {
        color: #111111;
        font-size: 0.66rem;
        line-height: 1.15;
        font-weight: 800;
        overflow-wrap: anywhere;
    }
    .history-mobile-full-table {
        margin-top: 7px;
        border: 2px solid #111111;
        border-radius: 8px;
        background: #f4f3ee;
    }
    .history-mobile-full-table summary {
        cursor: pointer;
        padding: 7px 9px;
        font-size: 0.68rem;
        font-weight: 900;
    }
    .history-mobile-full-scroll {
        max-height: 48dvh;
        overflow: auto;
        -webkit-overflow-scrolling: touch;
        border-top: 1px solid #c9c9c2;
    }
    .history-mobile-full-scroll table.neo-table {
        min-width: max-content !important;
        width: max-content !important;
        font-size: 0.62rem !important;
    }
    .history-mobile-full-scroll table.neo-table th,
    .history-mobile-full-scroll table.neo-table td {
        padding: 5px 6px !important;
        white-space: nowrap !important;
    }

    /* Keep the mobile-only Clear FPL Team ID action from sitting against the table. */
    .st-key-clear_history_fpl_entry_id_button {
        margin-top: 0.75rem !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


# History table surfaces must follow the active Streamlit light/dark palette.
# Keep this local to History so the rest of the app remains untouched.
st.markdown(
    """
<style>
/* Desktop + direct-mobile History tables.  These selectors intentionally beat
   the older shared .neo-table-scroll rules that hard-coded black body text. */
.history-responsive-table .neo-table-scroll table.neo-table.unified-page-table thead th,
.history-responsive-table .history-mobile-full-scroll table.neo-table.unified-page-table thead th {
    background: var(--fpl-table-head) !important;
    color: var(--fpl-text) !important;
    -webkit-text-fill-color: var(--fpl-text) !important;
    border-color: var(--fpl-border) !important;
}

.history-responsive-table .neo-table-scroll table.neo-table.unified-page-table tbody td,
.history-responsive-table .history-mobile-full-scroll table.neo-table.unified-page-table tbody td,
.history-responsive-table .neo-table-scroll table.neo-table.unified-page-table tbody tr:nth-child(even) td,
.history-responsive-table .history-mobile-full-scroll table.neo-table.unified-page-table tbody tr:nth-child(even) td {
    background: var(--fpl-card) !important;
    color: var(--fpl-text) !important;
    -webkit-text-fill-color: var(--fpl-text) !important;
    border-color: var(--fpl-border-soft) !important;
}

.history-responsive-table .neo-table-scroll table.neo-table.unified-page-table tbody tr:hover td,
.history-responsive-table .history-mobile-full-scroll table.neo-table.unified-page-table tbody tr:hover td {
    background: color-mix(in srgb, var(--fpl-card) 92%, var(--fpl-accent)) !important;
    color: var(--fpl-text) !important;
    -webkit-text-fill-color: var(--fpl-text) !important;
}

/* The outer table frame follows the same theme as its cells. */
.history-responsive-table .neo-table-scroll,
.history-responsive-table .history-mobile-full-scroll {
    background: var(--fpl-card) !important;
    border-color: var(--fpl-border) !important;
}

/* Mobile audit cards also inherit the active palette instead of being fixed white. */
.history-mobile-card {
    background: var(--fpl-card) !important;
    color: var(--fpl-text) !important;
    border-color: var(--fpl-border) !important;
    box-shadow: 2px 2px 0 var(--fpl-border) !important;
}
.history-mobile-card-title,
.history-mobile-card-value {
    color: var(--fpl-text) !important;
}
.history-mobile-card-label {
    color: var(--fpl-muted) !important;
}
.history-mobile-full-table {
    background: var(--fpl-card) !important;
    border-color: var(--fpl-border) !important;
}
.history-mobile-full-table summary {
    color: var(--fpl-text) !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# Mobile-only: the season audit metric cards need the full phone width so the
# long accuracy label + help icon + audited-fixture delta do not truncate.
st.markdown(
    """
<style>
@media (max-width: 640px) {
    .st-key-history_fixture_audit_metrics div[data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        flex-wrap: nowrap !important;
        gap: 0.55rem !important;
    }

    .st-key-history_fixture_audit_metrics div[data-testid="stHorizontalBlock"]
    > div[data-testid="stColumn"] {
        flex: 1 1 100% !important;
        width: 100% !important;
        min-width: 100% !important;
        max-width: 100% !important;
    }

    .st-key-history_fixture_audit_metrics div[data-testid="stMetric"] {
        width: 100% !important;
        min-width: 0 !important;
        padding: 0.55rem 0.65rem !important;
    }

    .st-key-history_fixture_audit_metrics div[data-testid="stMetricLabel"] {
        font-size: 0.72rem !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        line-height: 1.2 !important;
    }

    .st-key-history_fixture_audit_metrics div[data-testid="stMetricValue"] {
        font-size: 1.12rem !important;
    }

    .st-key-history_fixture_audit_metrics div[data-testid="stMetricDelta"] {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)



def _history_mobile_columns(df):
    """Pick the most useful audit fields for the default phone card view."""
    columns = list(df.columns)

    groups = [
        ["C", "Player", "Pos", "Team", "Price", "Predicted xP", "Pred xP", "Actual pts", "Actual points", "xP error"],
        ["GW", "Fixture", "Prediction", "Predicted", "Actual", "Result", "Outcome", "Exact", "Exact?", "Outcome correct"],
        ["Position", "Team", "N", "Pred Avg", "Actual Avg", "MAE", "RMSE", "Bias"],
        ["Group", "N", "xG Pred", "xG Actual", "xG Bias", "xA Pred", "xA Actual", "xA Bias"],
    ]

    selected = []
    for preferred in groups:
        overlap = [c for c in preferred if c in columns]
        if len(overlap) >= 2:
            selected = overlap
            break

    if not selected:
        # Preserve the first identifying column, then favour common audit metrics.
        preferred = [
            columns[0] if columns else None,
            "Player", "Team", "N", "Predicted xP", "Pred xP", "Actual pts",
            "Actual points", "MAE", "RMSE", "Bias", "Score", "Result",
        ]
        selected = [c for c in preferred if c in columns]

    # Fill remaining slots in source order so no table becomes context-free.
    for col in columns:
        if col not in selected:
            selected.append(col)
        if len(selected) >= 8:
            break

    return selected[:8]


def _history_mobile_cards_html(display_df, max_height):
    if display_df is None or display_df.empty:
        return ""

    visible_cols = _history_mobile_columns(display_df)
    title_col = next(
        (c for c in ("Player", "Fixture", "GW", "Position", "Team") if c in visible_cols),
        visible_cols[0],
    )

    cards = []
    for _, row in display_df.iterrows():
        title = html.escape(str(row[title_col]))
        fields = []
        for col in visible_cols:
            if col == title_col:
                continue
            fields.append(
                '<div class="history-mobile-card-field">'
                f'<div class="history-mobile-card-label">{html.escape(str(col))}</div>'
                f'<div class="history-mobile-card-value">{html.escape(str(row[col]))}</div>'
                '</div>'
            )

        cards.append(
            '<article class="history-mobile-card">'
            f'<div class="history-mobile-card-title">{title}</div>'
            f'<div class="history-mobile-card-grid">{"".join(fields)}</div>'
            '</article>'
        )

    return (
        '<div class="history-mobile-card-view" '
        f'style="--history-mobile-max-height:{int(max_height)}px;">'
        '<div class="history-mobile-card-scroll">'
        + "".join(cards)
        + '</div>'
        '</div>'
    )


def render_neo_table(
    df,
    *,
    show_index=False,
    max_height=520,
    compact=False,
    empty_message="No data available.",
    mobile_direct_table=False,
):
    """
    Render a responsive table using the shared predictions.py `neo-table` design.

    Why not st.dataframe?
    Streamlit's interactive dataframe is largely canvas-rendered, so most of
    the app's CSS cannot style its cells consistently. HTML tables let every
    page use the exact same visual language as the main dashboard.

    Mobile/tablet behavior:
    - horizontal scrolling rather than dropping columns;
    - sticky header;
    - sticky first column;
    - bounded vertical height for long audit/optimizer tables.
    """
    if df is None:
        st.info(empty_message)
        return

    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    if df.empty:
        st.info(empty_message)
        return

    display_df = df.copy()

    # Keep pandas' existing formatted strings/numbers; only normalize missing
    # values so the HTML table never displays "nan".
    display_df = display_df.where(pd.notna(display_df), "—")

    classes = "neo-table unified-page-table"
    if compact:
        classes += " unified-page-table-compact history-compact-table"

    table_html = display_df.to_html(
        index=show_index,
        border=0,
        classes=classes,
        escape=True,
        na_rep="—",
    )

    mobile_cards_html = _history_mobile_cards_html(display_df, max_height)

    if compact:
        # IMPORTANT: keep this HTML flush-left. Indented triple-quoted HTML can
        # be interpreted by Markdown as a code block, which is why the raw
        # <div>/<table> tags were appearing on the History page.
        st.markdown(
            """<style>
table.history-compact-table {
    width: max-content !important;
    min-width: 760px !important;
    table-layout: auto !important;
}
table.history-compact-table th:first-child,
table.history-compact-table td:first-child {
    width: 44px !important;
    min-width: 44px !important;
    max-width: 44px !important;
    text-align: center !important;
    padding-left: 6px !important;
    padding-right: 6px !important;
}
table.history-compact-table th:nth-child(2),
table.history-compact-table td:nth-child(2) {
    min-width: 150px !important;
}
</style>""",
            unsafe_allow_html=True,
        )

    if mobile_direct_table:
        mobile_view_html = (
            '<div class="history-mobile-direct-table">'
            '<div class="history-mobile-full-scroll">'
            f'{table_html}'
            '</div></div>'
        )
    else:
        mobile_view_html = (
            f'{mobile_cards_html}'
            '<details class="history-mobile-card-view history-mobile-full-table">'
            '<summary>↔ Full table</summary>'
            '<div class="history-mobile-full-scroll">'
            f'{table_html}'
            '</div></details>'
        )

    table_wrapper = (
        '<div class="history-responsive-table">'
        '<div class="history-desktop-table">'
        '<div class="neo-table-scroll" '
        f'style="--neo-table-max-height:{int(max_height)}px;">'
        f'{table_html}'
        '</div></div>'
        f'{mobile_view_html}'
        '</div>'
    )

    st.markdown(
        table_wrapper,
        unsafe_allow_html=True,
    )



# HISTORY_PITCH_VISUALIZER_V1 — presentation only; no optimizer or scoring changes.
# Scope: render the exact archived/official XI and bench as a responsive pitch.
# Dependencies: the existing snapshot, model autosub, manager-pick and hindsight
# functions remain the sole source of actual scores, multipliers and formations.
# Effect: HTML/CSS output only; no session-state, prediction or history writes.
st.markdown("""<style>
/* History-only visual changes: preserve Team, prediction and history logic. */
.history-pitch-layout {max-width:920px;width:100%;margin:0 auto 1rem;color:var(--fpl-text,#171717);}
.history-pitch-summary {
 display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.35fr) minmax(0,1fr);
 align-items:stretch;gap:0;max-width:920px;width:100%;margin:12px auto;
 border:1px solid var(--fpl-border,#888);border-radius:13px;
 background:var(--fpl-card,#fff);color:var(--fpl-text,#171717);
 box-shadow:0 5px 14px rgba(0,0,0,.09);padding:7px 12px;
}
.history-pitch-summary-panel {
 min-width:0;padding:7px 10px;text-align:center;display:flex;
 flex-direction:column;align-items:center;justify-content:center;gap:2px;
 color:var(--fpl-text,#111);
}
.history-pitch-summary-panel--main {
 background:color-mix(in srgb, var(--fpl-accent,#ff9959) 19%, var(--fpl-card,#fff));
 border-radius:12px;
}
.history-pitch-summary-label {
 font-size:clamp(.58rem,.76vw,.71rem);line-height:1.2;font-weight:900;
 text-transform:uppercase;letter-spacing:.015em;
 color:var(--fpl-text,#111) !important;
 -webkit-text-fill-color:var(--fpl-text,#111) !important;
}
.history-pitch-summary-value {
 font-size:clamp(1.05rem,1.7vw,1.55rem);font-weight:900;line-height:1.1;
 overflow-wrap:anywhere;color:var(--fpl-text,#111) !important;
 -webkit-text-fill-color:var(--fpl-text,#111) !important;
}
.history-pitch-summary-panel--main .history-pitch-summary-value {
 font-size:clamp(1.65rem,2.7vw,2.35rem);letter-spacing:-.04em;
}
.history-pitch-summary-detail {
 font-size:clamp(.6rem,.78vw,.75rem);font-weight:700;line-height:1.25;
 overflow-wrap:anywhere;color:var(--fpl-text,#111) !important;
 -webkit-text-fill-color:var(--fpl-text,#111) !important;
}
.history-pitch-ground {background:#11682c;border:2px solid #111;border-radius:12px;
 padding:20px 12px;min-height:300px;display:flex;flex-direction:column;justify-content:space-around;
 gap:14px;position:relative;overflow:hidden;}
.history-pitch-ground:before {content:'';position:absolute;inset:9px;border:1px solid #ffffff45;border-radius:2px;pointer-events:none;}
.history-pitch-ground:after {content:'';position:absolute;left:50%;top:50%;width:22%;aspect-ratio:1;
 border:1px solid #ffffff45;border-radius:50%;transform:translate(-50%,-50%);pointer-events:none;}
.history-pitch-line {display:flex;justify-content:space-evenly;align-items:center;gap:clamp(3px,1.2vw,15px);
 position:relative;z-index:1;width:100%;}
.history-pitch-player {background:var(--fpl-card,#fff);border:2px solid #111;border-radius:12px;
 box-shadow:2px 3px 0 #111;min-width:0;width:clamp(65px,16vw,120px);max-width:24%;
 text-align:center;padding:6px 3px 4px;position:relative;color:var(--fpl-text,#111);}
.history-pitch-name {font-weight:900;font-size:clamp(.57rem,.95vw,.77rem);line-height:1.2;
 white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.history-pitch-club {font-size:clamp(.42rem,.7vw,.57rem);opacity:.75;font-weight:700;white-space:nowrap;
 overflow:hidden;text-overflow:ellipsis;}
/* Global Streamlit light-theme rules can override span text colours:
   force visible white point labels in both themes, including WebKit. */
.history-pitch-layout .history-pitch-score {
 display:block;margin-top:4px;font-size:clamp(.63rem,.95vw,.78rem);font-weight:900;
 color:#fff !important;-webkit-text-fill-color:#fff !important;
 background:#111 !important;opacity:1 !important;
 text-shadow:none !important;border-radius:20px;padding:2px 5px;line-height:1.4;
}
.history-pitch-badge {position:absolute;top:-10px;left:-6px;background:var(--fpl-card,#fff);
 color:var(--fpl-text,#111);border:1px solid #111;border-radius:100%;font-weight:900;font-size:.62rem;
 width:22px;height:22px;line-height:20px;}
.history-pitch-bench-title {font-weight:900;font-size:1rem;margin:18px 0 8px;}
.history-pitch-bench {border:2px solid var(--fpl-border,#111);border-radius:12px;
 background:var(--fpl-card,#fff);padding:12px 8px;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));
 gap:8px;justify-items:center;}
.history-pitch-bench .history-pitch-player {width:100%;max-width:125px;}
.history-pitch-note {font-size:.75rem;color:var(--fpl-muted,#777);margin:7px 2px 2px;}
@media(max-width:680px) {
 .history-pitch-layout {width:100%;}
 .history-pitch-summary {padding:5px;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr) minmax(0,1fr);}
 .history-pitch-summary-panel {padding:7px 3px;gap:3px;}
 .history-pitch-summary-label {font-size:clamp(.48rem,1.9vw,.64rem);}
 .history-pitch-summary-value {font-size:clamp(.77rem,2.8vw,1rem);}
 .history-pitch-summary-panel--main .history-pitch-summary-value {font-size:clamp(1.25rem,4vw,1.7rem);}
 .history-pitch-summary-detail {font-size:clamp(.48rem,1.8vw,.67rem);}
 .history-pitch-ground {padding:16px 4px;min-height:330px;gap:18px;}
 .history-pitch-line {gap:2px;}
 .history-pitch-player {width:calc(100% / 5 - 3px);max-width:24%;padding:6px 1px 3px;border-width:1px;border-radius:7px;box-shadow:1px 2px 0 #111;}
 .history-pitch-name {font-size:clamp(.48rem,2vw,.67rem);}
 .history-pitch-club {font-size:clamp(.39rem,1.6vw,.52rem);}
 .history-pitch-layout .history-pitch-score {font-size:clamp(.52rem,1.8vw,.68rem);padding:2px 1px;}
 .history-pitch-badge {top:-8px;left:-4px;width:17px;height:17px;line-height:15px;font-size:.49rem;}
 .history-pitch-bench {gap:4px;padding:10px 3px;}
 .history-pitch-bench .history-pitch-player {width:100%;max-width:100%;}
}
</style>""", unsafe_allow_html=True)


def history_pitch_row(name, pos, team, points, marker="", status=""):
    """Normalize a display-only row; never calculate actual totals here."""
    return {"name": str(name or "—"), "pos": str(pos or "MID").upper(),
            "team": str(team or ""), "points": points, "marker": str(marker or ""),
            "status": str(status or "")}


def render_history_pitch(starters, bench, *, formation="", actual_total=None,
                         predicted_total=None, supplementary=None, note=""):
    """Render a responsive History pitch with no effect on archived data.

    Input cards carry final per-player actual points; captain badges are display
    labels and must not be applied again to score totals. Totals are supplied by
    the existing manager/model/hindsight scoring functions, not recalculated.
    Goalkeeper, defenders, midfielders and forwards are kept in their proper
    rows, while bench input ordering is preserved exactly.
    """
    grouped = {pos: [] for pos in ("GKP", "DEF", "MID", "FWD")}
    for card in starters:
        pos = card.get("pos", "MID")
        grouped.setdefault(pos, []).append(card)

    def card_html(card):
        esc = lambda value: html.escape(str(value if value is not None else ""), quote=True)
        points = card.get("points")
        label = "—" if points is None else str(points)
        status = card.get("status") or ""
        marker = card.get("marker") or ""
        badge = f'<span class="history-pitch-badge">{esc(marker)}</span>' if marker else ""
        return (f'<div class="history-pitch-player" title="{esc(status)}">{badge}'
                f'<div class="history-pitch-name" title="{esc(card.get("name", ""))}">{esc(card.get("name", ""))}</div>'
                f'<div class="history-pitch-club">{esc(card.get("team", ""))}</div>'
                f'<span class="history-pitch-score">{esc(label)} pts</span></div>')

    # One Team-page-style 3-part summary rather than independent small boxes.
    # Inputs are the existing precomputed scores: display only, never rescore.
    extras = list(supplementary or [])
    extra_map = {str(title).casefold(): str(value) for title, value in extras}
    caption = "ACTUAL POINTS" if actual_total is not None else "TOTAL POINTS"
    main_value = f"{actual_total:g} pts" if actual_total is not None else "—"
    main_details = []
    if predicted_total is not None:
        main_details.append(f"Predicted {predicted_total:.2f} xP")
    if "prediction error" in extra_map:
        main_details.append(f"{extra_map['prediction error']} vs predicted")
    right_title, right_value = ("CAPTAIN", extra_map["captain"]) if "captain" in extra_map else (
        ("SQUAD COST", extra_map["squad cost"]) if "squad cost" in extra_map else
        ("CHIP", extra_map["chip"]) if "chip" in extra_map else ("TEAM", "History")
    )
    esc_summary = lambda v: html.escape(str(v), quote=True)

    def summary_panel(title, value, *, main=False, detail=""):
        """Theme-aware summary panel, with only escaped display strings."""
        modifier = " history-pitch-summary-panel--main" if main else ""
        extra = (f'<div class="history-pitch-summary-detail">{esc_summary(detail)}</div>'
                 if detail else "")
        return (f'<div class="history-pitch-summary-panel{modifier}">'
                f'<div class="history-pitch-summary-label">{esc_summary(title)}</div>'
                f'<div class="history-pitch-summary-value">{esc_summary(value)}</div>'
                f'{extra}</div>')

    metrics_html = (
        summary_panel("FORMATION", formation or "—")
        + summary_panel(caption, main_value, main=True,
                        detail=" · ".join(main_details))
        + summary_panel(right_title, right_value)
    )
    lines = ''.join(
        '<div class="history-pitch-line">' + ''.join(card_html(c) for c in grouped[pos]) + '</div>'
        for pos in ("GKP", "DEF", "MID", "FWD") if grouped.get(pos)
    )
    reserves = '<div class="history-pitch-bench-title">🪑 BENCH</div><div class="history-pitch-bench">' + ''.join(
        card_html(c) for c in bench
    ) + '</div>' if bench else ''
    annotation = f'<div class="history-pitch-note">{html.escape(note)}</div>' if note else ''
    st.markdown('<div class="history-pitch-layout"><div class="history-pitch-summary">'
                + metrics_html + '</div><div class="history-pitch-ground">' + lines + '</div>'
                + reserves + annotation + '</div>', unsafe_allow_html=True)


def history_model_pitch_cards(snapshot, rows, bench_players, actual_rows, statuses):
    """Map scored effective-model XI and archived reserves to pitch cards.

    The caller supplies snapshot_actual_score rows, which already incorporate
    official autosubs and points. This function never reruns substitution logic.
    """
    vice_id = str(snapshot.get("vice_captain_id"))
    vice = next((p for p in (snapshot.get("starting_xi", []) or []) +
                 (snapshot.get("bench", []) or [])
                 if str(p.get("id")) == vice_id), None)
    cards = []
    for row in rows:
        is_vice = (vice is not None and
                   str(row.get("Player")) == str(vice.get("web_name")) and
                   str(row.get("Team")) == str(vice.get("team_name")))
        cards.append(history_pitch_row(row.get("Player"), row.get("Pos"),
                      row.get("Team"), row.get("Actual points"),
                      row.get("Captain") or ("VC" if is_vice else ""),
                      row.get("Status")))
    actual_by_id = actual_lookup(actual_rows)
    active_names = {(str(row.get("Player", "")), str(row.get("Team", ""))) for row in rows}
    bench_cards = []
    for p in bench_players:
        identifier = str(p.get("id"))
        if (str(p.get("web_name", "")), str(p.get("team_name", ""))) in active_names:
            continue
        official = actual_by_id.get(identifier, {})
        bench_cards.append(history_pitch_row(p.get("web_name"), _model_position(p),
            p.get("team_name"), int(float(official.get("total_points", 0) or 0)),
            "VC" if identifier == vice_id else "", statuses.get(identifier, "Bench")))
    for p in snapshot.get("starting_xi", []) or []:
        identifier = str(p.get("id"))
        if identifier not in statuses or not statuses[identifier].startswith("Did not play — moved"):
            continue
        official = actual_by_id.get(identifier, {})
        bench_cards.append(history_pitch_row(p.get("web_name"), _model_position(p),
            p.get("team_name"), int(float(official.get("total_points", 0) or 0)),
            "", statuses[identifier]))
    return cards, bench_cards


POS_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
POS_SQUAD = {1: 2, 2: 5, 3: 5, 4: 3}
FPL_API_BASE = "https://fantasy.premierleague.com/api"


def normalize_fpl_entry_id(value):
    """Return a positive integer FPL Entry ID, or None for invalid input."""
    try:
        entry_id = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return entry_id if entry_id > 0 else None


@st.cache_data(ttl=300, show_spinner=False)
def fetch_historical_fpl_picks(entry_id, gw):
    """Fetch one manager's published picks for one exact historical Gameweek."""
    entry_id = normalize_fpl_entry_id(entry_id)
    try:
        gw = int(gw)
    except (TypeError, ValueError):
        return None, "Invalid Gameweek."

    if entry_id is None:
        return None, "Enter a valid positive FPL Team ID / Entry ID."
    if gw < 1:
        return None, "Invalid Gameweek."

    try:
        entry_response = requests.get(
            f"{FPL_API_BASE}/entry/{entry_id}/",
            timeout=10,
        )
    except requests.RequestException as exc:
        return None, f"Could not connect to the FPL API: {exc}"

    if entry_response.status_code == 404:
        return None, "That FPL Team ID / Entry ID was not found."
    if entry_response.status_code != 200:
        return None, (
            f"FPL API returned HTTP {entry_response.status_code} while "
            "checking that Entry ID."
        )

    try:
        entry_data = entry_response.json()
    except ValueError:
        return None, "FPL API returned an unreadable response for that Entry ID."

    try:
        picks_response = requests.get(
            f"{FPL_API_BASE}/entry/{entry_id}/event/{gw}/picks/",
            timeout=10,
        )
    except requests.RequestException as exc:
        return None, f"Could not connect to the FPL API: {exc}"

    if picks_response.status_code == 404:
        return None, f"No published FPL squad was found for GW{gw}."
    if picks_response.status_code != 200:
        return None, (
            f"FPL API returned HTTP {picks_response.status_code} while loading GW{gw}."
        )

    try:
        picks_data = picks_response.json()
    except ValueError:
        return None, f"FPL API returned an unreadable GW{gw} picks response."

    picks = picks_data.get("picks", []) if isinstance(picks_data, dict) else []
    if len(picks) != 15:
        return None, f"No complete 15-player squad is publicly available for GW{gw}."

    return {
        "entry_id": entry_id,
        "entry_name": entry_data.get("name") or "",
        "player_first_name": entry_data.get("player_first_name") or "",
        "player_last_name": entry_data.get("player_last_name") or "",
        "gameweek": gw,
        "active_chip": picks_data.get("active_chip"),
        "automatic_subs": picks_data.get("automatic_subs", []) or [],
        "entry_history": picks_data.get("entry_history", {}) or {},
        "picks": picks,
    }, None


def build_manager_history_comparison(imported, actual_rows, player_snapshot, gw):
    """Join a manager's exact GW picks to frozen model xP and actual FPL points."""
    if not imported:
        return pd.DataFrame(), {}

    actual_by_id = actual_lookup(actual_rows)
    predicted_lookup = build_historical_prediction_lookup(player_snapshot, gw)
    pred_by_id = predicted_lookup.get("by_id", {})
    pred_by_name_team = predicted_lookup.get("by_name_team", {})
    opponent_by_id = predicted_lookup.get("opponent_by_id", {})
    opponent_by_name_team = predicted_lookup.get("opponent_by_name_team", {})

    rows = []
    predicted_total = 0.0
    actual_total = 0.0
    missing_active_predictions = 0

    for pick in imported.get("picks", []) or []:
        if not isinstance(pick, dict):
            continue

        pid_raw = pick.get("element")
        pid = str(pid_raw)
        actual = actual_by_id.get(pid, {})

        # Historical player snapshots from early GWs can have missing IDs, so
        # resolve xP by ID first and then by the archived player name + club.
        match_player = {
            "web_name": actual.get("web_name", ""),
            "team_name": actual.get("team_name", ""),
        }
        match_key = _prediction_match_key(match_player)

        pred_xp = pred_by_id.get(pid)
        if pred_xp is None:
            pred_xp = pred_by_name_team.get(match_key)

        opponent = opponent_by_id.get(pid)
        if not opponent:
            opponent = opponent_by_name_team.get(match_key)
        if not opponent and actual:
            opponent = historical_opponent_label(actual, gw)
        if not opponent:
            opponent = "—"

        try:
            multiplier = int(pick.get("multiplier", 0) or 0)
        except (TypeError, ValueError):
            multiplier = 0

        actual_points = int(float(actual.get("total_points", 0) or 0))
        predicted_contribution = (
            float(pred_xp) * multiplier if pred_xp is not None else None
        )
        actual_contribution = actual_points * multiplier

        if predicted_contribution is not None:
            predicted_total += predicted_contribution
        elif multiplier > 0:
            missing_active_predictions += 1
        actual_total += actual_contribution

        is_captain = bool(pick.get("is_captain"))
        is_vice = bool(pick.get("is_vice_captain"))
        if is_captain:
            status = "Captain"
        elif multiplier > 0:
            status = "Starting XI"
        else:
            status = "Bench"

        marker = "C" if is_captain else ("VC" if is_vice else "")
        position = pick.get("position")
        try:
            position = int(position)
        except (TypeError, ValueError):
            position = 99

        rows.append({
            "_pick_position": position,
            "Player": actual.get("web_name") or f"Player {pid_raw}",
            "Status": status,
            "C": marker,
            "Pos": actual.get("position", POS_MAP.get(actual.get("element_type"), "")),
            "Team": actual.get("team_name", ""),
            "Opponent": opponent,
            "Model xP": round(float(pred_xp), 2) if pred_xp is not None else "—",
            "Actual pts": actual_points,
            "Multiplier": f"×{multiplier}",
            "Predicted contribution": (
                round(predicted_contribution, 2)
                if predicted_contribution is not None else "—"
            ),
            "Actual contribution": int(actual_contribution),
            "Difference": (
                round(actual_contribution - predicted_contribution, 2)
                if predicted_contribution is not None else "—"
            ),
        })

    if rows:
        rows = sorted(rows, key=lambda r: r.get("_pick_position", 99))
        for row in rows:
            row.pop("_pick_position", None)

    entry_history = imported.get("entry_history", {}) or {}
    official_points = entry_history.get("points")
    transfer_cost = entry_history.get("event_transfers_cost", 0)
    try:
        official_points = int(official_points) if official_points is not None else None
    except (TypeError, ValueError):
        official_points = None
    try:
        transfer_cost = int(transfer_cost or 0)
    except (TypeError, ValueError):
        transfer_cost = 0

    summary = {
        "predicted_total": predicted_total,
        "actual_player_total": actual_total,
        "official_points": official_points,
        "transfer_cost": transfer_cost,
        "active_chip": imported.get("active_chip"),
        "missing_active_predictions": missing_active_predictions,
    }
    return pd.DataFrame(rows), summary


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except Exception:
        return default


def calibration_metric_table(group_dict, label_name):
    """
    Convert calibration metric blocks into a compact display table.

    Bias convention is inherited from update_model_calibration.py:
    predicted xP minus actual points.
    """
    rows = []

    for label, block in (group_dict or {}).items():
        if not isinstance(block, dict):
            continue

        xp = block.get("xp", {}) or {}
        rows.append({
            label_name: label,
            "N": int(block.get("sample_size", 0) or 0),
            "Pred Avg": round(float(xp.get("mean_predicted", 0.0) or 0.0), 2),
            "Actual Avg": round(float(xp.get("mean_actual", 0.0) or 0.0), 2),
            "MAE": round(float(xp.get("mae", 0.0) or 0.0), 2),
            "RMSE": round(float(xp.get("rmse", 0.0) or 0.0), 2),
            "Bias": round(
                float(xp.get("bias_predicted_minus_actual", 0.0) or 0.0),
                2,
            ),
        })

    return pd.DataFrame(rows)


def attacking_metric_table(group_dict, label_name):
    """Display xG/xA calibration for groups that actually have archived data."""
    rows = []

    for label, block in (group_dict or {}).items():
        if not isinstance(block, dict):
            continue

        xg = block.get("xg", {}) or {}
        xa = block.get("xa", {}) or {}

        rows.append({
            label_name: label,
            "N": int(block.get("sample_size", 0) or 0),
            "xG Pred": round(float(xg.get("mean_predicted", 0.0) or 0.0), 3),
            "xG Actual": round(float(xg.get("mean_actual", 0.0) or 0.0), 3),
            "xG Bias": round(
                float(xg.get("bias_predicted_minus_actual", 0.0) or 0.0),
                3,
            ),
            "xA Pred": round(float(xa.get("mean_predicted", 0.0) or 0.0), 3),
            "xA Actual": round(float(xa.get("mean_actual", 0.0) or 0.0), 3),
            "xA Bias": round(
                float(xa.get("bias_predicted_minus_actual", 0.0) or 0.0),
                3,
            ),
        })

    return pd.DataFrame(rows)


def actual_rows_for_gw(actual_history, gw):
    bucket = actual_history.get(str(gw), {})
    if isinstance(bucket, dict):
        return list(bucket.values())
    if isinstance(bucket, list):
        return bucket
    return []


def actual_lookup(actual_rows):
    return {str(p.get("id")): p for p in actual_rows}


def _model_position(player):
    raw = player.get("position") or POS_MAP.get(player.get("element_type"), "")
    value = str(raw).upper()
    return {"1": "GKP", "2": "DEF", "3": "MID", "4": "FWD", "GK": "GKP"}.get(value, value)


def completed_player_teams(gw):
    """Teams whose fixture is officially finished for the given GW.

    A zero-minute player is not a DNP until their club's match is completed.
    Use the already-loaded official fixture results; if that feed is missing,
    conservatively leave autosubs pending rather than inventing absences.
    This is display/scoring logic only; the archived XI is never rewritten.
    """
    teams = set()
    for (event, home, away), result in official_fixture_results.items():
        if int(event) != int(gw):
            continue
        # Only explicit completion flags confirm a player did not appear.
        if result.get("finished") or result.get("finished_provisional"):
            teams.update((team_key(home), team_key(away)))
    return teams


def player_fixture_completed(player, completed_teams):
    """Check a saved player's club against completed fixture team names."""
    return team_key(player.get("team_name") or player.get("team_id")) in completed_teams


def model_auto_substitutions(snapshot, actual_rows, completed_teams=None):
    """Reconstruct normal FPL automatic substitutions without altering the frozen XI.

    Bench order comes from the saved pre-deadline squad. A replacement must have
    played minutes AND leave a legal 1 GKP, 3-5 DEF, 2-5 MID, 1-3 FWD XI.
    FPL requires at least one FWD, not two: 4-5-1 and 5-4-1 are legal.
    No retrospective substitution is inferred for a player missing actual data.
    """
    lookup = actual_lookup(actual_rows)
    completed_teams = completed_teams or set()
    original = list(snapshot.get("starting_xi", []) or [])
    bench = list(snapshot.get("bench", []) or [])
    active = list(original)
    moves = []
    bench_status = {}

    def minutes(p):
        rec = lookup.get(str(p.get("id")))
        if not isinstance(rec, dict) or rec.get("minutes") is None:
            return None
        try:
            return int(float(rec["minutes"]))
        except (ValueError, TypeError):
            return None

    def legal(players):
        from collections import Counter
        counts = Counter(_model_position(p) for p in players)
        return (len(players) == 11 and counts["GKP"] == 1 and
                3 <= counts["DEF"] <= 5 and 2 <= counts["MID"] <= 5 and
                1 <= counts["FWD"] <= 3)

    used = set()
    for missing in original:
        # FPL data returns 0 minutes before kickoff as well as after a DNP.
        # Never execute an autosub for a match that has not completed.
        if minutes(missing) != 0 or not player_fixture_completed(missing, completed_teams):
            continue
        missing_pos = _model_position(missing)
        substitute = None
        for reserve in bench:
            rid = str(reserve.get("id"))
            if (rid in used or not player_fixture_completed(reserve, completed_teams)
                    or minutes(reserve) is None or minutes(reserve) <= 0):
                continue
            reserve_pos = _model_position(reserve)
            if (missing_pos == "GKP") != (reserve_pos == "GKP"):
                continue
            tentative = [reserve if str(p.get("id")) == str(missing.get("id")) else p
                         for p in active]
            if legal(tentative):
                substitute = reserve
                break
        if substitute is None:
            bench_status[str(missing.get("id"))] = "Did not play — no eligible bench substitute"
            continue
        active = [substitute if str(p.get("id")) == str(missing.get("id")) else p
                  for p in active]
        used.add(str(substitute.get("id")))
        moves.append((missing, substitute))
        bench_status[str(missing.get("id"))] = "Did not play — moved to bench"
        bench_status[str(substitute.get("id"))] = "Subbed in"

    return active, moves, bench_status


def snapshot_actual_score(snapshot, actual_rows, opponent_lookup=None, gw=None, completed_teams=None):
    """Score effective XI, preserving archived predicted XI/xP and bench order."""
    lookup = actual_lookup(actual_rows)
    xi, moves, statuses = model_auto_substitutions(snapshot, actual_rows, completed_teams)
    captain_id = str(snapshot.get("captain_id"))
    vice_id = str(snapshot.get("vice_captain_id"))
    opponent_lookup = opponent_lookup or {}
    opponent_by_id = opponent_lookup.get("opponent_by_id", {})
    opponent_by_name_team = opponent_lookup.get("opponent_by_name_team", {})
    base = 0.0
    rows = []
    effective_ids = {str(p.get("id")) for p in xi}

    # A captain who plays 0 minutes transfers captaincy to the nominated vice
    # only if the vice played and remains in the effective XI.
    def played(pid):
        actual = lookup.get(pid, {})
        try:
            return float(actual.get("minutes", 0) or 0) > 0
        except (TypeError, ValueError):
            return False
    effective_captain_id = captain_id
    captain_player = next((p for p in snapshot.get("starting_xi", []) or []
                           if str(p.get("id")) == captain_id), None)
    captain_confirmed_dnp = (captain_player is not None
                             and player_fixture_completed(captain_player, completed_teams or set())
                             and not played(captain_id))
    if captain_confirmed_dnp and vice_id in effective_ids and played(vice_id):
        effective_captain_id = vice_id

    for p in xi:
        pid = str(p.get("id"))
        actual = lookup.get(pid, {})
        pts = float(actual.get("total_points", 0) or 0)
        base += pts
        opponent = opponent_by_id.get(pid) or opponent_by_name_team.get(_prediction_match_key(p))
        if not opponent and gw is not None:
            opponent = historical_opponent_label(p, gw)
        status = statuses.get(pid, "")
        if not status and not player_fixture_completed(p, completed_teams or set()):
            status = "Fixture pending — provisional points"
        rows.append({
            "Player": p.get("web_name", ""),
            "Pos": _model_position(p),
            "Team": p.get("team_name", ""),
            "Opponent": opponent or "—",
            "Predicted xP": round(float(p.get("predicted_xp", 0) or 0), 2),
            "Actual points": int(pts),
            "Captain": "C" if pid == effective_captain_id else "",
            "Status": status,
        })
    cap_actual = float(lookup.get(effective_captain_id, {}).get("total_points", 0) or 0)
    return base, base + cap_actual, rows


def optimize_best_possible_actual_team(actual_rows, budget=1000):
    """
    Perfect-hindsight legal FPL squad for one GW, with normal captaincy and no chip.

    Objective:
      starting-XI actual points + one extra captain copy.
    Bench points do not score, but a full legal 15-player £100m squad is required.
    """
    players = [
        p for p in actual_rows
        if p.get("element_type") in (1, 2, 3, 4)
        and p.get("id") is not None
    ]
    if len(players) < 15:
        return None

    n = len(players)
    squad_offset = 0
    starter_offset = n
    captain_offset = 2 * n
    total_vars = 3 * n

    points = np.array(
        [float(p.get("total_points", 0) or 0) for p in players],
        dtype=float,
    )
    cost = np.array(
        [float(p.get("value", 50) or 50) for p in players],
        dtype=float,
    )

    c = np.zeros(total_vars)
    # milp minimizes.
    c[starter_offset:starter_offset+n] = -points
    c[captain_offset:captain_offset+n] = -points

    # Tiny preference for cheaper bench/squad when scoring is identical.
    c[squad_offset:squad_offset+n] += cost * 1e-7

    rows, lbs, ubs = [], [], []

    def add(coeff, lb, ub):
        rows.append(csr_matrix(np.asarray(coeff).reshape(1, -1)))
        lbs.append(lb)
        ubs.append(ub)

    # 15-man squad.
    coeff = np.zeros(total_vars)
    coeff[:n] = 1
    add(coeff, 15, 15)

    # Budget.
    coeff = np.zeros(total_vars)
    coeff[:n] = cost
    add(coeff, -np.inf, budget)

    # Exact squad positions.
    for pos_id, required in POS_SQUAD.items():
        mask = np.array(
            [1.0 if int(p.get("element_type")) == pos_id else 0.0 for p in players]
        )
        coeff = np.zeros(total_vars)
        coeff[:n] = mask
        add(coeff, required, required)

    # Max 3 per team.
    team_ids = sorted({str(p.get("team_id", p.get("team_name"))) for p in players})
    for team_id in team_ids:
        mask = np.array([
            1.0
            if str(p.get("team_id", p.get("team_name"))) == team_id
            else 0.0
            for p in players
        ])
        coeff = np.zeros(total_vars)
        coeff[:n] = mask
        add(coeff, 0, 3)

    # XI.
    coeff = np.zeros(total_vars)
    coeff[starter_offset:starter_offset+n] = 1
    add(coeff, 11, 11)

    for pos_id, lb, ub in [(1, 1, 1), (2, 3, 5), (3, 2, 5), (4, 1, 3)]:
        mask = np.array(
            [1.0 if int(p.get("element_type")) == pos_id else 0.0 for p in players]
        )
        coeff = np.zeros(total_vars)
        coeff[starter_offset:starter_offset+n] = mask
        add(coeff, lb, ub)

    # Exactly one captain.
    coeff = np.zeros(total_vars)
    coeff[captain_offset:captain_offset+n] = 1
    add(coeff, 1, 1)

    for i in range(n):
        # starter <= squad
        coeff = np.zeros(total_vars)
        coeff[starter_offset+i] = 1
        coeff[squad_offset+i] = -1
        add(coeff, -np.inf, 0)

        # captain <= starter
        coeff = np.zeros(total_vars)
        coeff[captain_offset+i] = 1
        coeff[starter_offset+i] = -1
        add(coeff, -np.inf, 0)

    constraints = LinearConstraint(
        sparse_vstack(rows, format="csr"),
        np.array(lbs),
        np.array(ubs),
    )

    res = milp(
        c=c,
        integrality=np.ones(total_vars),
        bounds=Bounds(np.zeros(total_vars), np.ones(total_vars)),
        constraints=constraints,
        options={"time_limit": 20},
    )

    if not res.success or res.x is None:
        return None

    squad_idx = np.where(res.x[:n] > 0.5)[0]
    xi_idx = np.where(res.x[starter_offset:starter_offset+n] > 0.5)[0]
    cap_idx = np.where(res.x[captain_offset:captain_offset+n] > 0.5)[0]

    squad = [players[i] for i in squad_idx]
    xi = [players[i] for i in xi_idx]
    bench = [p for p in squad if p not in xi]
    captain = players[int(cap_idx[0])] if len(cap_idx) else None

    base = sum(float(p.get("total_points", 0) or 0) for p in xi)
    cap_pts = float(captain.get("total_points", 0) or 0) if captain else 0.0

    def formation():
        counts = Counter(POS_MAP.get(int(p.get("element_type")), "MID") for p in xi)
        return f"{counts.get('DEF',0)}-{counts.get('MID',0)}-{counts.get('FWD',0)}"

    return {
        "squad": squad,
        "starting_xi": xi,
        "bench": bench,
        "captain": captain,
        "base_points": base,
        "captain_adjusted_points": base + cap_pts,
        "formation": formation(),
        "cost": sum(float(p.get("value", 0) or 0) for p in squad) / 10.0,
    }


def _prediction_match_key(player):
    """Stable fallback key for History joins when archived IDs do not line up."""
    return (
        _history_name_key(player.get("web_name")),
        _history_name_key(player.get("team_name")),
    )


def build_historical_prediction_lookup(player_snapshot, gw=None):
    """
    Build ID and name+team lookups from the frozen all-player snapshot.

    Alongside archived xP, this also keeps the archived opponent label so every
    player-history table can show the fixture context for the selected Gameweek.
    """
    by_id = {}
    by_name_team = {}
    opponent_by_id = {}
    opponent_by_name_team = {}

    for p in player_snapshot_rows(player_snapshot):
        try:
            xp = float(p.get("predicted_xp", 0) or 0)
        except Exception:
            xp = 0.0

        pid = p.get("id")
        key = _prediction_match_key(p)

        if pid is not None:
            by_id[str(pid)] = xp

        if any(key):
            by_name_team[key] = xp

        if gw is not None:
            opponent = historical_opponent_label(p, gw)
            if pid is not None:
                opponent_by_id[str(pid)] = opponent
            if any(key):
                opponent_by_name_team[key] = opponent

    return {
        "by_id": by_id,
        "by_name_team": by_name_team,
        "opponent_by_id": opponent_by_id,
        "opponent_by_name_team": opponent_by_name_team,
    }


def player_table(players, captain_id=None, predicted_lookup=None, gw=None):
    predicted_lookup = predicted_lookup or {}
    by_id = predicted_lookup.get("by_id", predicted_lookup)
    by_name_team = predicted_lookup.get("by_name_team", {})
    opponent_by_id = predicted_lookup.get("opponent_by_id", {})
    opponent_by_name_team = predicted_lookup.get("opponent_by_name_team", {})

    rows = []
    for p in players:
        pid = str(p.get("id"))
        match_key = _prediction_match_key(p)

        pred_xp = None
        if pid in by_id:
            pred_xp = by_id[pid]
        else:
            pred_xp = by_name_team.get(match_key)

        opponent = opponent_by_id.get(pid)
        if not opponent:
            opponent = opponent_by_name_team.get(match_key)
        if not opponent and gw is not None:
            opponent = historical_opponent_label(p, gw)
        if not opponent:
            opponent = "—"

        rows.append({
            "C": "C" if captain_id is not None and pid == str(captain_id) else "",
            "Player": p.get("web_name", ""),
            "Pos": p.get("position", POS_MAP.get(p.get("element_type"), "MID")),
            "Team": p.get("team_name", ""),
            "Opponent": opponent,
            "Price": f"£{float(p.get('value', p.get('now_cost', 0)) or 0)/10.0:.1f}M",
            "Predicted xP": (
                round(float(pred_xp), 2)
                if pred_xp is not None else "—"
            ),
            "Actual pts": int(p.get("total_points", 0) or 0),
        })
    return pd.DataFrame(rows)



@st.cache_data(ttl=300)
def load_official_fpl_results():
    """Authoritative completed scorelines from the official FPL API."""
    try:
        boot = requests.get(
            "https://fantasy.premierleague.com/api/bootstrap-static/",
            timeout=(10, 30),
        )
        boot.raise_for_status()
        team_map = {
            int(t["id"]): str(t.get("name", ""))
            for t in boot.json().get("teams", [])
            if t.get("id") is not None
        }

        resp = requests.get(
            "https://fantasy.premierleague.com/api/fixtures/",
            timeout=(10, 30),
        )
        resp.raise_for_status()
        fixtures = resp.json()
    except Exception:
        return {}

    results = {}
    for f in fixtures if isinstance(fixtures, list) else []:
        event = f.get("event")
        hg = f.get("team_h_score")
        ag = f.get("team_a_score")
        if event is None or hg is None or ag is None:
            continue

        finished = bool(f.get("finished", False))
        provisional = bool(f.get("finished_provisional", False))
        started = bool(f.get("started", False))
        try:
            mins = float(f.get("minutes", 0) or 0)
        except Exception:
            mins = 0.0

        if not (finished or provisional or (started and mins >= 90.0)):
            continue

        home = team_map.get(f.get("team_h"), "")
        away = team_map.get(f.get("team_a"), "")
        if not home or not away:
            continue

        results[(int(event), team_key(home), team_key(away))] = {
            "home_team": home,
            "away_team": away,
            "home_goals": int(hg),
            "away_goals": int(ag),
            "score": f"{int(hg)}-{int(ag)}",
            "finished": finished,
            "finished_provisional": provisional,
            "started": started,
            "minutes": mins,
        }

    return results


def team_key(value):
    value = str(value or "").strip().lower()
    aliases = {
        "manchester city": "man city",
        "manchester united": "man utd",
        "tottenham hotspur": "spurs",
        "nottingham forest": "nott'm forest",
        "brighton and hove albion": "brighton",
        "newcastle united": "newcastle",
        "leeds united": "leeds",
    }
    return aliases.get(value, value)


def resolve_fixture_actual(gw, home, away, local_actual=None):
    actual = official_fixture_results.get(
        (int(gw), team_key(home), team_key(away))
    )
    if actual:
        return actual

    local_actual = local_actual or {}
    if (
        isinstance(local_actual, dict)
        and local_actual.get("home_goals") is not None
        and local_actual.get("away_goals") is not None
    ):
        return local_actual

    return {}


def load_current_fixture_predictions():
    """Exact current fixture rows used by predictions.py."""
    raw = load_json("fpl_fixture_predictions.json", [])
    if isinstance(raw, dict):
        raw = raw.get("predictions", raw.get("fixtures", []))

    mapping = {}
    if isinstance(raw, list):
        for row in raw:
            if not isinstance(row, dict):
                continue
            event = row.get("event")
            home = row.get("home_team")
            away = row.get("away_team")
            if event is None or not home or not away:
                continue
            mapping[(int(event), team_key(home), team_key(away))] = row
    return mapping


def latest_fixture_prediction(record):
    """
    Return the most recent archived prediction for a fixture.

    fixture_prediction_history.json keeps the first prediction immutable in
    `prediction` and every later pre-match model refresh in `prediction_reruns`.
    For completed Gameweeks the audit must evaluate the last archived pre-match
    model opinion, not the first very-early snapshot.
    """
    reruns = record.get("prediction_reruns") or []
    if isinstance(reruns, list):
        for item in reversed(reruns):
            if isinstance(item, dict):
                return item
    pred = record.get("prediction") or {}
    return pred if isinstance(pred, dict) else {}


def gameweek_is_complete(gw, fixture_history):
    records = fixture_history.get(str(gw), {}) or {}
    if not isinstance(records, dict) or not records:
        return False

    total = 0
    done = 0
    for record in records.values():
        if not isinstance(record, dict):
            continue
        total += 1
        pred = record.get("prediction") or {}
        home = record.get("home_team", pred.get("home_team"))
        away = record.get("away_team", pred.get("away_team"))
        if resolve_fixture_actual(
            gw, home, away, record.get("actual") or {}
        ):
            done += 1

    return total > 0 and done == total


def choose_history_snapshot(container, completed):
    """Show the frozen, actually displayed pre-deadline XI when available.

    Old `official` refers to optimizer type, not necessarily the latest team
    shown on the screen. Player histories have no `displayed_final` field.
    """
    if not isinstance(container, dict):
        return None, "missing"
    if container.get("frozen") and isinstance(container.get("canonical"), dict):
        return container["canonical"], "frozen pre-deadline Team snapshot"
    if isinstance(container.get("displayed_final"), dict):
        snap = container["displayed_final"]
        source = snap.get('snapshot_source')
        if source == 'recovered_from_user_predeadline_screenshot':
            return snap, 'recovered from pre-deadline screenshot'
        return snap, 'exact Team-page displayed XI'
    if isinstance(container.get('latest'), dict):
        return container['latest'], 'latest archived pre-deadline solver XI (display not verified)'
    if isinstance(container.get('official'), dict):
        return container['official'], 'legacy official optimizer XI (display not verified)'
    if isinstance(container.get('canonical'), dict):
        return container['canonical'], 'legacy canonical XI (display not verified)'
    return None, 'missing'


def player_snapshot_rows(snapshot):
    if not isinstance(snapshot, dict):
        return []
    players = snapshot.get("players", {}) or {}
    if isinstance(players, dict):
        return [p for p in players.values() if isinstance(p, dict)]
    if isinstance(players, list):
        return [p for p in players if isinstance(p, dict)]
    return []


def historical_opponent_label(player, gw):
    """Best-effort archived opponent label for one player/Gameweek.

    Uses only fields already present in the frozen player/team snapshots. It does
    not query future data or recalculate predictions.
    """
    if not isinstance(player, dict):
        return "—"

    gw_key = f"GW{int(gw)}"

    # Preferred source: the archived upcoming-fixture block saved with player predictions.
    upcoming = player.get("upcoming_fixtures", {}) or {}
    fixture = upcoming.get(gw_key, upcoming.get(str(gw), {})) if isinstance(upcoming, dict) else {}
    if not isinstance(fixture, dict):
        fixture = {}

    opponent = (
        fixture.get("opponent_display")
        or fixture.get("opponent_name")
        or fixture.get("opponent_team")
        or fixture.get("opponent")
        or player.get("opponent_display")
        or player.get("opponent_name")
        or player.get("opponent_team")
        or player.get("opponent")
    )

    if not opponent:
        return "—"

    # Preserve an existing venue suffix if the archive already contains one.
    text = str(opponent).strip()
    if text.endswith("(H)") or text.endswith("(A)"):
        return text

    is_home = fixture.get("is_home")
    if is_home is None:
        is_home = player.get("is_home")

    if isinstance(is_home, bool):
        return f"{text} ({'H' if is_home else 'A'})"

    return text


def _history_name_key(value):
    """Accent/punctuation-insensitive historical player-name key."""
    value = unicodedata.normalize("NFD", str(value or ""))
    value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
    return "".join(ch.lower() for ch in value if ch.isalnum())


def recover_legacy_gw1_team_snapshot(player_snapshot):
    """
    Recover the known GW1 model recommendation when the Team snapshot file was
    not yet being archived correctly.

    This is HISTORY-ONLY recovery metadata, not prediction logic and not a
    player-selection rule for future Gameweeks. The XI/bench and summary values
    are the original GW1 recommendation supplied from the Team page:
        formation 3-4-3
        base XI 56.70 xP
        captain-adjusted 62.87 xP
        cost £100.0m

    Player IDs/xP are resolved from the frozen GW1 all-player snapshot so the
    recovered table remains linked to the archived prediction data.
    """
    rows = player_snapshot_rows(player_snapshot)
    if not rows:
        return None

    by_name = {
        _history_name_key(p.get("web_name")): p
        for p in rows
        if p.get("web_name")
    }

    xi_names = [
        "Lammens",
        "Gabriel",
        "Calafiori",
        "Tarkowski",
        "Mbeumo",
        "Schade",
        "Tzolis",
        "E.Le Fée",
        "Haaland",
        "João Pedro",
        "Thiago",
    ]
    bench_names = [
        "Dubravka",
        "Keane",
        "M.França",
        "Ouattara",
    ]

    def resolve(names):
        resolved = []
        for name in names:
            p = by_name.get(_history_name_key(name))
            if p is None:
                return None
            resolved.append(p)
        return resolved

    xi_rows = resolve(xi_names)
    bench_rows = resolve(bench_names)
    if xi_rows is None or bench_rows is None:
        return None

    def compact_player(p):
        pos_id = p.get("element_type")
        try:
            pos_id = int(pos_id)
        except Exception:
            pass

        cost_raw = p.get("now_cost", p.get("value", 0))
        try:
            cost_raw = float(cost_raw or 0)
        except Exception:
            cost_raw = 0.0

        return {
            "id": p.get("id"),
            "web_name": p.get("web_name", ""),
            "team_name": p.get("team_name", ""),
            "team_id": p.get("team_id", p.get("team")),
            "element_type": pos_id,
            "position": p.get("position", POS_MAP.get(pos_id, "MID")),
            "now_cost": cost_raw,
            "predicted_xp": round(float(p.get("predicted_xp", 0) or 0), 3),
        }

    xi = [compact_player(p) for p in xi_rows]
    bench = [compact_player(p) for p in bench_rows]
    squad = xi + bench

    captain = next(
        (p for p in xi if _history_name_key(p.get("web_name")) == _history_name_key("Haaland")),
        None,
    )

    return {
        "gw": 1,
        "saved_at_utc": None,
        "model_version": "legacy_gw1_recovered_from_player_snapshot",
        "formation": "3-4-3",
        "squad_cost": 100.0,
        "base_xi_xp": 56.70,
        "captain_id": captain.get("id") if captain else None,
        "captain_name": captain.get("web_name") if captain else "Haaland",
        "captain_xp": 6.17,
        "captain_adjusted_xp": 62.87,
        "starting_xi": xi,
        "bench": bench,
        "squad": squad,
        "_recovered_legacy": True,
    }


st.markdown("## 📚 Model Prediction History")
st.caption(
    "A permanent audit of what the model recommended before each deadline, "
    "how that exact XI actually scored, and the perfect-hindsight best legal team."
)

pred_history = load_json("fpl_prediction_history.json", {})
player_pred_history = load_json("player_prediction_history.json", {})
actual_history = load_json("fpl_actual_history_26_27.json", {})
fixture_history = load_json("fixture_prediction_history.json", {})
official_fixture_results = load_official_fpl_results()
current_fixture_predictions = load_current_fixture_predictions()

pred_gws = {int(k) for k in pred_history.keys() if str(k).isdigit()}
player_pred_gws = {int(k) for k in player_pred_history.keys() if str(k).isdigit()}
actual_gws = {int(k) for k in actual_history.keys() if str(k).isdigit()}
all_gws = sorted(pred_gws | player_pred_gws | actual_gws)

# History should stop at the latest genuinely relevant Gameweek.  Team/player
# archives can contain future test snapshots (for example GW13), which should
# not make the page open on a future Gameweek or clutter the normal selector.
# Once actual results exist, the only unfinished Gameweek we expose is the
# immediate next one.  This preserves the normal completed-GW history while
# still allowing the current/upcoming GW to be audited live.
if actual_gws:
    latest_relevant_gw = max(actual_gws) + 1
    all_gws = [gw for gw in all_gws if gw <= latest_relevant_gw]

if not all_gws:
    st.info(
        "No archived Gameweeks yet. Generate an unlocked single-GW team on the "
        "Team page to save the model prediction. After matches, run "
        "`python fetch_fpl_data.py` to archive actual FPL points."
    )
    st.stop()

selected_gw = st.selectbox(
    "Gameweek",
    all_gws,
    index=len(all_gws)-1,
    format_func=lambda x: f"Gameweek {x}",
)

gw_complete = gameweek_is_complete(selected_gw, fixture_history)

snapshot_container = pred_history.get(str(selected_gw), {})
snapshot, team_snapshot_kind = choose_history_snapshot(
    snapshot_container,
    gw_complete,
)

player_snapshot_container = player_pred_history.get(str(selected_gw), {})
player_snapshot, player_snapshot_kind = choose_history_snapshot(
    player_snapshot_container,
    gw_complete,
)

# GW1 happened before the Team-page snapshot archive was reliably populated.
# The all-player canonical snapshot DOES exist, so reconstruct the original
# known GW1 recommendation from that frozen player data rather than displaying
# "No Team-model snapshot".
if snapshot is None and selected_gw == 1 and player_snapshot:
    recovered = recover_legacy_gw1_team_snapshot(player_snapshot)
    if recovered:
        snapshot = recovered
        team_snapshot_kind = "recovered legacy GW1"

        # --------------------------------------------------------------
        # PERMANENT BACKFILL — SAME IDEA AS FIXTURE/SCORELINE HISTORY
        # --------------------------------------------------------------
        # Do not rely on a one-off UI reconstruction forever. Write the recovered
        # Team snapshot into fpl_prediction_history.json so every later History
        # run reads GW1 exactly like GW2+.
        try:
            history_store = load_json("fpl_prediction_history.json", {})
            gw_store = history_store.setdefault("1", {})

            if "canonical" not in gw_store:
                clean_snapshot = {
                    k: v
                    for k, v in recovered.items()
                    if k != "_recovered_legacy"
                }
                gw_store["canonical"] = clean_snapshot

            if "latest" not in gw_store:
                gw_store["latest"] = gw_store["canonical"]

            gw_store["run_count"] = max(
                1,
                int(gw_store.get("run_count", 0) or 0),
            )

            with open("fpl_prediction_history.json", "w", encoding="utf-8") as f:
                json.dump(history_store, f, indent=2, ensure_ascii=False)

            # Use the exact persisted structure immediately.
            snapshot = gw_store["canonical"]
            team_snapshot_kind = "canonical (GW1 backfilled)"
        except Exception:
            # History can still display the reconstructed snapshot even if the
            # local deployment is temporarily read-only.
            pass

actual_rows = actual_rows_for_gw(actual_history, selected_gw)

# Ensure all-player prediction history is treated as a permanent archive too.
# This does NOT recalculate anything: it only preserves the already-frozen
# canonical player snapshot in the existing JSON structure.
if player_snapshot and selected_gw == 1:
    try:
        player_hist_store = load_json("player_prediction_history.json", {})
        pstore = player_hist_store.setdefault("1", {})
        if "canonical" not in pstore:
            pstore["canonical"] = player_snapshot
        if "latest" not in pstore:
            pstore["latest"] = pstore["canonical"]

        with open("player_prediction_history.json", "w", encoding="utf-8") as f:
            json.dump(player_hist_store, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

model_calibration_data = load_json("model_calibration.json", {})

# Calibration on the History page follows the selected Gameweek.
# Do not show season-to-date/GW1 diagnostics when the user selects an
# unfinished future Gameweek such as GW2.
selected_gw_calibration = {}
if isinstance(model_calibration_data, dict):
    # update_model_calibration.py stores individual Gameweeks under
    # "per_gameweek", keyed as "1", "2", ...
    per_gw = model_calibration_data.get("per_gameweek", {}) or {}

    candidate = (
        per_gw.get(str(selected_gw))
        or per_gw.get(f"GW{selected_gw}")
        or per_gw.get(selected_gw)
        or {}
    )

    # Only completed/evaluated Gameweeks should show calibration diagnostics.
    # Future/unplayed GWs may exist in the archive with an awaiting status, but
    # they must not display older or partial calibration data.
    if isinstance(candidate, dict) and candidate.get("status") == "evaluated":
        selected_gw_calibration = candidate

def build_calibration_diagnostic_summary(gw_calibration, model_calibration_data):
    """
    Convert existing calibration metrics into a plain-English diagnostic summary.

    This function is DISPLAY ONLY:
    - it does not change xP;
    - it does not change calibration factors;
    - it does not change expected minutes, xG or xA;
    - it does not create player-specific corrections.
    """
    result = {
        "primary_watch": "NO CLEAR PRIMARY ISSUE",
        "primary_detail": "No strong diagnostic signal is available yet.",
        "attack_status": "INSUFFICIENT DATA",
        "attack_detail": "Not enough attacking calibration data is available.",
        "overall_status": "COLLECT MORE DATA",
        "overall_detail": "More completed Gameweeks are required before model changes should be considered.",
        "completed_gws": 0,
        "required_gws": 6,
    }

    if not isinstance(gw_calibration, dict):
        return result

    # --------------------------------------------------------------
    # Global evidence gate comes from season-to-date calibration state.
    # --------------------------------------------------------------
    season = (
        model_calibration_data.get("season_to_date", {})
        if isinstance(model_calibration_data, dict)
        else {}
    ) or {}
    readiness = season.get("readiness", {}) or {}

    completed = readiness.get(
        "completed_gameweeks",
        len(season.get("completed_gameweeks_used", []) or []),
    )
    required = readiness.get(
        "full_bounded_gate_gameweeks",
        6,
    )

    try:
        completed = int(completed or 0)
    except (TypeError, ValueError):
        completed = 0

    try:
        required = int(required or 6)
    except (TypeError, ValueError):
        required = 6

    result["completed_gws"] = completed
    result["required_gws"] = required

    # --------------------------------------------------------------
    # Role/minutes diagnostic.
    # --------------------------------------------------------------
    role_split = gw_calibration.get("role_vs_football", {}) or {}
    close = role_split.get("minutes_close", {}) or {}
    miss = role_split.get("minutes_miss", {}) or {}

    close_xp = close.get("xp", {}) or {}
    miss_xp = miss.get("xp", {}) or {}

    close_mae = float(close_xp.get("mae", 0.0) or 0.0)
    miss_mae = float(miss_xp.get("mae", 0.0) or 0.0)
    close_bias = float(
        close_xp.get("bias_predicted_minus_actual", 0.0) or 0.0
    )
    miss_bias = float(
        miss_xp.get("bias_predicted_minus_actual", 0.0) or 0.0
    )

    # Use broad, conservative thresholds so a tiny one-week difference
    # does not get described as a confirmed model flaw.
    mae_gap = miss_mae - close_mae

    by_minute_error = gw_calibration.get("by_minute_error", {}) or {}
    extreme = by_minute_error.get("46+", {}) or {}
    extreme_xp = extreme.get("xp", {}) or {}
    extreme_bias = float(
        extreme_xp.get("bias_predicted_minus_actual", 0.0) or 0.0
    )

    if mae_gap >= 0.25 or abs(miss_bias) >= 0.50 or abs(extreme_bias) >= 0.75:
        result["primary_watch"] = "ROLE / MINUTES"
        result["primary_detail"] = (
            f"Players with larger minutes misses had xP MAE {miss_mae:.2f} "
            f"versus {close_mae:.2f} when minutes were close. "
            f"The minutes-miss xP bias was {miss_bias:+.2f}; "
            f"the 46+ minute-error group bias was {extreme_bias:+.2f}."
        )
    else:
        result["primary_watch"] = "FOOTBALL-EVENT / GENERAL VARIANCE"
        result["primary_detail"] = (
            f"Minutes-close xP MAE was {close_mae:.2f} and minutes-miss xP MAE "
            f"was {miss_mae:.2f}. The gap is not large enough yet to make minutes "
            "the clear primary watch area."
        )

    # --------------------------------------------------------------
    # Attacking calibration diagnostic.
    # --------------------------------------------------------------
    played = gw_calibration.get("players_who_played", {}) or {}
    xg = played.get("xg", {}) or {}
    xa = played.get("xa", {}) or {}

    xg_bias = float(xg.get("bias_predicted_minus_actual", 0.0) or 0.0)
    xa_bias = float(xa.get("bias_predicted_minus_actual", 0.0) or 0.0)
    played_n = int(played.get("sample_size", 0) or 0)

    if played_n > 0:
        max_attack_bias = max(abs(xg_bias), abs(xa_bias))

        if max_attack_bias <= 0.02:
            result["attack_status"] = "WELL CALIBRATED"
        elif max_attack_bias <= 0.05:
            result["attack_status"] = "WATCH"
        else:
            result["attack_status"] = "NEEDS REVIEW"

        result["attack_detail"] = (
            f"For players who appeared, xG bias was {xg_bias:+.3f} and "
            f"xA bias was {xa_bias:+.3f}. Smaller absolute bias is better."
        )

    # --------------------------------------------------------------
    # Evidence / action status.
    # --------------------------------------------------------------
    if completed <= 0:
        result["overall_status"] = "NO RESIDUAL LEARNING YET"
        result["overall_detail"] = (
            "No completed Gameweek is available, so residual calibration is neutral."
        )
    elif completed < required:
        result["overall_status"] = "EARLY LEARNING ACTIVE — HIGH SHRINKAGE"
        result["overall_detail"] = (
            f"{completed} completed Gameweek(s) are available. Residual calibration "
            "is already allowed to influence the next predictions, but only with "
            "very small caps and strong sample-size shrinkage. "
            f"The normal bounded authority is reached at {required} completed Gameweeks."
        )
    else:
        result["overall_status"] = "NORMAL BOUNDED LEARNING ACTIVE"
        result["overall_detail"] = (
            f"{completed} completed Gameweeks are available, meeting the "
            f"{required}-Gameweek full bounded-calibration gate. Corrections remain "
            "generic, population-level and capped."
        )

    return result



def active_calibration_factor_table(model_calibration_data):
    """Return the currently active position-level residual calibration factors."""
    if not isinstance(model_calibration_data, dict):
        return pd.DataFrame()

    season = model_calibration_data.get("season_to_date", {}) or {}
    bounded = season.get("bounded_calibration", {}) or {}
    by_position = bounded.get("by_position", {}) or {}

    if not isinstance(by_position, dict):
        return pd.DataFrame()

    rows = []
    for pos in ["GKP", "DEF", "MID", "FWD"]:
        block = by_position.get(pos, {}) or {}
        if not isinstance(block, dict):
            continue

        xp = block.get("xp", {}) or {}
        xg = block.get("xg", {}) or {}
        xa = block.get("xa", {}) or {}

        xp_factor = float(xp.get("factor", 1.0) or 1.0)
        xg_factor = float(xg.get("factor", 1.0) or 1.0)
        xa_factor = float(xa.get("factor", 1.0) or 1.0)

        rows.append({
            "Pos": pos,
            "Played N": int(block.get("played_sample_size", 0) or 0),
            "xP Factor": round(xp_factor, 4),
            "xP Δ%": round((xp_factor - 1.0) * 100.0, 2),
            "xG Factor": round(xg_factor, 4),
            "xG Δ%": round((xg_factor - 1.0) * 100.0, 2),
            "xA Factor": round(xa_factor, 4),
            "xA Δ%": round((xa_factor - 1.0) * 100.0, 2),
        })

    return pd.DataFrame(rows)


st.divider()

# ==============================================================================
# PERSONAL FPL TEAM HISTORY — EXACT MANAGER SQUAD VS FROZEN MODEL xP
# ==============================================================================
with st.expander(f"👤 My FPL team — GW{selected_gw}", expanded=False):
    st.caption(
        "Enter your public FPL Team ID once. History then uses the exact 15-player "
        "squad, captaincy and scoring multipliers published for the selected Gameweek, "
        "and compares them with this app's frozen pre-deadline player xP snapshot."
    )

    history_id_col, history_button_col = st.columns([3, 1])
    with history_id_col:
        history_fpl_entry_input = st.text_input(
            "FPL Team ID / Entry ID",
            value=str(
                st.session_state.get(
                    "history_fpl_entry_id",
                    st.session_state.get("last_fpl_entry_id", ""),
                )
                or ""
            ),
            placeholder="e.g. 1234567",
            key="history_fpl_entry_id_input",
            help=(
                "The numeric ID from your public FPL team URL/profile. "
                "It is not a footballer's player ID."
            ),
        )

    with history_button_col:
        st.write("")
        st.write("")
        load_history_team_clicked = st.button(
            "Load Team History",
            type="primary",
            width="stretch",
            key="load_history_fpl_team_button",
        )

    if load_history_team_clicked:
        normalized_history_entry = normalize_fpl_entry_id(history_fpl_entry_input)
        if normalized_history_entry is None:
            st.error("Enter a valid positive FPL Team ID / Entry ID.")
        else:
            st.session_state["history_fpl_entry_id"] = normalized_history_entry
            # Reuse the same ID on the Team page without changing any Team-page logic.
            st.session_state["last_fpl_entry_id"] = normalized_history_entry
            st.rerun()

    loaded_history_entry = normalize_fpl_entry_id(
        st.session_state.get("history_fpl_entry_id")
    )

    if loaded_history_entry is not None:
        if not player_snapshot:
            st.info(
                f"No frozen all-player prediction snapshot is available for GW{selected_gw}, "
                "so this team comparison cannot be built for that week."
            )
        elif not actual_rows:
            st.info(
                f"Actual FPL player points are not archived for GW{selected_gw} yet. "
                "The personalised comparison will appear once that Gameweek has actual data."
            )
        else:
            with st.spinner(f"Loading FPL Team ID {loaded_history_entry} for GW{selected_gw}..."):
                imported_history_team, history_import_error = fetch_historical_fpl_picks(
                    loaded_history_entry,
                    selected_gw,
                )

            if history_import_error or not imported_history_team:
                st.error(
                    history_import_error
                    or f"Could not load FPL Team ID {loaded_history_entry} for GW{selected_gw}."
                )
            else:
                manager_table, manager_summary = build_manager_history_comparison(
                    imported_history_team,
                    actual_rows,
                    player_snapshot,
                    selected_gw,
                )

                entry_name = imported_history_team.get("entry_name") or ""
                manager_name = " ".join(
                    x
                    for x in [
                        imported_history_team.get("player_first_name") or "",
                        imported_history_team.get("player_last_name") or "",
                    ]
                    if x
                ).strip()

                loaded_label = f"FPL Team ID **{loaded_history_entry}**"
                if entry_name:
                    loaded_label += f" · **{entry_name}**"
                if manager_name:
                    loaded_label += f" · {manager_name}"
                st.success(f"✅ {loaded_label} · GW{selected_gw}")

                predicted_total = float(manager_summary.get("predicted_total", 0.0) or 0.0)
                actual_player_total = int(manager_summary.get("actual_player_total", 0) or 0)
                official_points = manager_summary.get("official_points")
                # Use the live sum of the manager's exact published picks × their
                # FPL multipliers as the primary score.  The manager-history
                # entry_history.points field can lag behind updated player totals,
                # which can otherwise make the headline disagree with the rows.
                comparison_actual = actual_player_total
                difference = comparison_actual - predicted_total

                active_chip = manager_summary.get("active_chip")
                chip_labels = {
                    "bboost": "Bench Boost",
                    "3xc": "Triple Captain",
                    "freehit": "Free Hit",
                    "wildcard": "Wildcard",
                }

                if (
                    official_points is not None
                    and int(official_points) != actual_player_total
                ):
                    st.caption(
                        f"FPL manager summary currently reports {int(official_points)} pts; "
                        f"current player contributions total {actual_player_total} pts. "
                        "The contribution total is used here because manager-history summaries "
                        "can update later than player scores."
                    )

                missing_active = int(
                    manager_summary.get("missing_active_predictions", 0) or 0
                )
                if missing_active:
                    st.warning(
                        f"{missing_active} scoring player(s) could not be matched to the "
                        "frozen model snapshot, so the predicted team total is incomplete."
                    )

                transfer_cost = int(manager_summary.get("transfer_cost", 0) or 0)
                if transfer_cost:
                    st.caption(
                        f"FPL recorded a {transfer_cost}-point transfer cost in GW{selected_gw}. "
                        "The table shows player contributions; the headline Actual FPL score "
                        "uses the official Gameweek score returned by FPL."
                    )
                else:
                    st.caption(
                        "Predicted and actual contributions use the exact FPL multiplier for "
                        "each pick, so captaincy, Triple Captain and Bench Boost are respected."
                    )

                # Pitch uses official picks order (1–11 starting; 12–15 bench).
                # Existing multipliers determine point totals; cards display each
                # player's raw actual points so captain/chips are not double counted.
                manager_records = manager_table.to_dict("records")
                manager_cards = [history_pitch_row(
                    row.get("Player"), row.get("Pos"), row.get("Team"),
                    row.get("Actual pts"), row.get("C"), row.get("Status"))
                    for row in manager_records]
                manager_xi = manager_cards[:11]
                manager_bench = manager_cards[11:]
                manager_pos_counts = Counter(card["pos"] for card in manager_xi)
                manager_formation = (
                    f'{manager_pos_counts["DEF"]}-{manager_pos_counts["MID"]}-'
                    f'{manager_pos_counts["FWD"]}'
                )
                render_history_pitch(
                    manager_xi, manager_bench,
                    formation=manager_formation,
                    actual_total=comparison_actual,
                    supplementary=[("Chip", chip_labels.get(active_chip, active_chip or "None"))],
                    note="Player cards show actual points before captain/vice-captain/chip multipliers; the total uses official pick multipliers.",
                )

                if st.button(
                    "Clear FPL Team ID",
                    key="clear_history_fpl_entry_id_button",
                ):
                    st.session_state.pop("history_fpl_entry_id", None)
                    st.session_state.pop("history_fpl_entry_id_input", None)
                    st.rerun()
st.divider()

with st.expander(f"🤖 Model prediction — GW{selected_gw}", expanded=False):
    if snapshot:
        if snapshot.get("_recovered_legacy"):
            st.caption(
                "Snapshot: **recovered legacy GW1** — the Team snapshot archive was "
                "missing for GW1, so History reconstructs the original recommendation "
                "from the frozen GW1 all-player prediction snapshot and the recorded "
                "Team-page summary."
            )
        else:
            st.caption(
                f"Snapshot: **{team_snapshot_kind}** — "
                + (
                    "Gameweek complete; showing frozen pre-deadline audit."
                    if gw_complete
                    else "Gameweek not complete; showing latest current model run."
                )
            )

        predicted_lookup = build_historical_prediction_lookup(player_snapshot, selected_gw)

        if actual_rows:
            # Fixture-level confirmation prevents premature autosubs for pending games.
            completed_teams = completed_player_teams(selected_gw)
            actual_base, actual_captain, comparison_rows = snapshot_actual_score(
                snapshot,
                actual_rows,
                predicted_lookup,
                selected_gw,
                completed_teams=completed_teams,
            )

            if any(r.get("Status") for r in comparison_rows):
                st.caption("Automatic substitutions applied according to FPL formation and bench order. "
                           "The original pre-deadline prediction remains unchanged.")
            # Display the scored XI from snapshot_actual_score, preserving
            # both its substitutions and historical scoring unchanged.
            _, _, history_auto_status = model_auto_substitutions(
                snapshot, actual_rows, completed_teams
            )
            model_cards, model_bench_cards = history_model_pitch_cards(
                snapshot, comparison_rows, snapshot.get("bench", []) or [],
                actual_rows, history_auto_status,
            )
            render_history_pitch(
                model_cards, model_bench_cards,
                formation=snapshot.get("formation", ""),
                actual_total=actual_captain,
                predicted_total=float(snapshot.get("captain_adjusted_xp", 0) or 0),
                supplementary=[("Captain", snapshot.get("captain_name") or "N/A"),
                               ("Prediction error", f'{actual_captain-float(snapshot.get("captain_adjusted_xp", 0) or 0):+.2f} pts')],
                note="Actual points and eligible substitutions are evaluated from completed fixtures; archived predicted xP and the original snapshot are not modified.",
            )

        else:
            st.info(
                "Actual GW points are not archived yet. After this Gameweek has data "
                "in the FPL API, run `python fetch_fpl_data.py`."
            )
    else:
        st.warning(
            f"No Team-model snapshot was archived for GW{selected_gw}. "
            "The History page can still show the perfect-hindsight team if actual data exists."
        )


if actual_rows:
    st.divider()
    with st.expander(f"🥇 Best possible legal team — GW{selected_gw}", expanded=False):
        st.caption(
            "Perfect hindsight using the actual FPL points from that Gameweek: £100m "
            "budget, 2 GKP / 5 DEF / 5 MID / 3 FWD, max 3 per club, legal XI, normal captaincy, no chip."
        )

        best = optimize_best_possible_actual_team(actual_rows)

        if best:
            captain = best.get("captain")
            if captain:
                st.success(
                    f"Best captain: **{captain.get('web_name')}** — "
                    f"{int(captain.get('total_points', 0) or 0)} actual points "
                    f"({int(captain.get('total_points', 0) or 0) * 2} with captaincy)."
                )

            model_actual = None
            if snapshot:
                _, model_actual, _ = snapshot_actual_score(snapshot, actual_rows, build_historical_prediction_lookup(player_snapshot, selected_gw), selected_gw)

            if model_actual is not None and best["captain_adjusted_points"] > 0:
                efficiency = 100.0 * model_actual / best["captain_adjusted_points"]
                gap = best["captain_adjusted_points"] - model_actual

                c1, c2 = st.columns(2)
                c1.metric(
                    "Model vs perfect score",
                    f"{efficiency:.1f}%",
                )
                c2.metric(
                    "Points left vs hindsight optimum",
                    f"{gap:.0f} pts",
                )

            best_cap_id = str(best["captain"].get("id")) if best.get("captain") else None
            def hindsight_card(player):
                return history_pitch_row(
                    player.get("web_name"), _model_position(player),
                    player.get("team_name"),
                    int(float(player.get("total_points", 0) or 0)),
                    "C" if str(player.get("id")) == best_cap_id else "",
                )
            best_xi_cards = [hindsight_card(p) for p in best["starting_xi"]]
            best_bench_cards = [hindsight_card(p) for p in best["bench"]]
            # Perfect hindsight uses its existing optimizer totals; presentation
            # does not re-select the captain, squad, XI or reserve ordering.
            render_history_pitch(
                best_xi_cards, best_bench_cards,
                formation=best["formation"],
                actual_total=best["captain_adjusted_points"],
                supplementary=[("Squad cost", f'£{best["cost"]:.1f}M')],
                note="Perfect-hindsight benchmark only — no future results are used to train the prediction model.",
            )
        else:
            st.warning("Could not solve a legal best-possible squad from the archived actual data.")


# ==============================================================================
# ALL-PLAYER PREDICTION SNAPSHOT — COLLAPSED BY DEFAULT
# ==============================================================================
st.divider()
with st.expander(f"📊 All-player prediction audit — GW{selected_gw}", expanded=False):
    if player_snapshot:
        st.caption(
            f"Player snapshot: **{player_snapshot_kind}**. "
            + (
                "This is frozen pre-deadline data because the Gameweek is complete."
                if gw_complete
                else "This is the latest prediction snapshot and should match the current App page."
            )
        )

        actual_by_id = actual_lookup(actual_rows)
        player_rows = []

        for p in player_snapshot_rows(player_snapshot):
            pid = str(p.get("id"))
            actual = actual_by_id.get(pid)
            pred_xp = float(p.get("predicted_xp", 0) or 0)

            # QoL ordering: prediction and actual sit side-by-side for each metric
            # so model accuracy can be visually audited without scanning across the
            # whole table.
            row = {
                "Player": p.get("web_name", ""),
                "Pos": p.get("position", POS_MAP.get(p.get("element_type"), "")),
                "Team": p.get("team_name", ""),
                "Opponent": historical_opponent_label(p, selected_gw),

                "Pred xP": round(pred_xp, 2),
                "Actual pts": "—",
                "xP error": "—",

                "Pred xG": p.get("predicted_xg"),
                "Actual xG": "—",

                "Pred xA": p.get("predicted_xa"),
                "Actual xA": "—",

                "Pred xDC": p.get("predicted_xdc"),

                "Expected mins": p.get("expected_minutes"),
                "Actual mins": "—",

                "Availability": p.get("availability_label", ""),
            }

            if actual is not None:
                actual_pts = float(actual.get("total_points", 0) or 0)
                row.update({
                    "Actual pts": int(actual_pts),
                    "xP error": round(pred_xp - actual_pts, 2),
                    "Actual xG": actual.get("expected_goals"),
                    "Actual xA": actual.get("expected_assists"),
                    "Actual mins": int(actual.get("minutes", 0) or 0),
                })

            player_rows.append(row)

        audit_df = pd.DataFrame(player_rows)
        if not audit_df.empty:
            if actual_rows:
                matched = audit_df[audit_df["Actual pts"] != "—"].copy()
                if not matched.empty:
                    numeric_err = pd.to_numeric(matched["xP error"], errors="coerce").dropna()
                    if not numeric_err.empty:
                        a1, a2, a3 = st.columns(3)
                        a1.metric("Players matched", f"{len(matched)}/{len(audit_df)}")
                        a2.metric("Player xP MAE", f"{numeric_err.abs().mean():.2f}")
                        a3.metric("Player xP bias", f"{numeric_err.mean():+.2f}")

            render_neo_table(
                audit_df.sort_values("Pred xP", ascending=False),
                max_height=600,
                mobile_direct_table=True,
            )

    else:
        st.info(f"No all-player prediction snapshot is archived for GW{selected_gw}.")


# ==============================================================================
# FIXTURE / SCORELINE MODEL HISTORY
# ==============================================================================
if fixture_history:
    st.divider()
    st.markdown("## ⚽ Fixture Prediction History")
    st.caption(
        "Actual scores come directly from the official FPL API. For an unfinished "
        "Gameweek, predictions come from the same live `fpl_fixture_predictions.json` "
        "used by the main App; once the Gameweek is fully complete, History freezes "
        "to the final archived pre-match prediction."
    )

    fixture_gws = sorted(
        int(k) for k in fixture_history.keys() if str(k).isdigit()
    )

    fixture_gw = st.selectbox(
        "Fixture history Gameweek",
        fixture_gws,
        index=len(fixture_gws) - 1,
        format_func=lambda x: f"Gameweek {x}",
        key="fixture_history_gw",
    )

    fixture_records = fixture_history.get(str(fixture_gw), {}) or {}
    gw_complete = gameweek_is_complete(fixture_gw, fixture_history)

    st.caption(
        "Snapshot mode: **FINAL PRE-MATCH ARCHIVE**"
        if gw_complete
        else "Snapshot mode: **LIVE/LATEST — synced with App where available**"
    )

    rows = []
    exact_hits = 0
    outcome_hits = 0
    completed = 0
    total_goal_abs_error = []
    goal_diff_abs_error = []

    for _, record in fixture_records.items():
        if not isinstance(record, dict):
            continue

        first_archive = record.get("prediction") or {}
        home = record.get("home_team", first_archive.get("home_team", "Home"))
        away = record.get("away_team", first_archive.get("away_team", "Away"))

        if gw_complete:
            # Completed-GW history must match the fixture calibration audit:
            # use the final archived pre-match opinion, not the first early run.
            pred = latest_fixture_prediction(record)
            reruns = record.get("prediction_reruns") or []
            pred_source = (
                "Final pre-match archive"
                if isinstance(reruns, list) and any(isinstance(x, dict) for x in reruns)
                else "Initial archive"
            )
        else:
            pred = current_fixture_predictions.get(
                (int(fixture_gw), team_key(home), team_key(away))
            )
            if isinstance(pred, dict):
                pred_source = "Current App"
            else:
                pred = latest_fixture_prediction(record)
                pred_source = "Latest archive"

        actual = resolve_fixture_actual(
            fixture_gw,
            home,
            away,
            record.get("actual") or {},
        )

        pred_score = str(pred.get("final_predicted_score", "—"))
        actual_score = str(actual.get("score", "Pending")) if actual else "Pending"

        exact = None
        outcome_correct = None
        total_err = None
        diff_err = None

        if actual and pred_score not in {"", "—", "None"}:
            try:
                ph, pa = [int(x.strip()) for x in pred_score.split("-", 1)]
                ah = int(actual["home_goals"])
                aa = int(actual["away_goals"])

                exact = (ph == ah and pa == aa)

                def _outcome(h, a):
                    return "H" if h > a else ("A" if h < a else "D")

                outcome_correct = _outcome(ph, pa) == _outcome(ah, aa)
                total_err = abs((ph + pa) - (ah + aa))
                diff_err = abs((ph - pa) - (ah - aa))

                completed += 1
                exact_hits += int(exact)
                outcome_hits += int(outcome_correct)
                total_goal_abs_error.append(total_err)
                goal_diff_abs_error.append(diff_err)
            except Exception:
                pass

        phxg = pred.get("predicted_home_xg")
        paxg = pred.get("predicted_away_xg")
        pred_xg_display = (
            "—"
            if phxg is None or paxg is None
            else f"{float(phxg):.2f} - {float(paxg):.2f}"
        )

        def optional(value):
            return "—" if value is None else value

        rows.append({
            "Fixture": f"{home} vs {away}",
            "Predicted score": pred_score,
            "Actual score": actual_score,
            "Pred xG": pred_xg_display,
            "Exact score %": optional(pred.get("final_confidence")),
            "H win %": optional(pred.get("home_win_prob")),
            "Draw %": optional(pred.get("draw_prob")),
            "A win %": optional(pred.get("away_win_prob")),
            "Exact": "✅" if exact is True else ("❌" if exact is False else "—"),
            "Outcome": (
                "✅" if outcome_correct is True
                else ("❌" if outcome_correct is False else "—")
            ),
            "Total-goal error": total_err if total_err is not None else "—",
            "Goal-diff error": diff_err if diff_err is not None else "—",
        })

    if completed:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Exact score accuracy",
            f"{100.0 * exact_hits / completed:.1f}%",
            delta=f"{exact_hits}/{completed}",
            delta_color="off",
        )
        c2.metric(
            "Outcome accuracy",
            f"{100.0 * outcome_hits / completed:.1f}%",
            delta=f"{outcome_hits}/{completed}",
            delta_color="off",
        )
        c3.metric(
            "Avg total-goal error",
            f"{sum(total_goal_abs_error) / len(total_goal_abs_error):.2f}",
        )
        c4.metric(
            "Avg goal-diff error",
            f"{sum(goal_diff_abs_error) / len(goal_diff_abs_error):.2f}",
        )

    if rows:
        render_neo_table(
            pd.DataFrame(rows),
            max_height=560,
            mobile_direct_table=True,
        )

    # Season-to-date probability audit: canonical predictions only.
    season_pred = []
    for gw_key, gw_records in fixture_history.items():
        if not str(gw_key).isdigit():
            continue

        for _, record in (gw_records or {}).items():
            if not isinstance(record, dict):
                continue

            pred = record.get("prediction") or {}
            home = record.get("home_team", pred.get("home_team"))
            away = record.get("away_team", pred.get("away_team"))

            actual = resolve_fixture_actual(
                int(gw_key),
                home,
                away,
                record.get("actual") or {},
            )

            if not pred or not actual:
                continue

            raw_probs = [
                pred.get("home_win_prob"),
                pred.get("draw_prob"),
                pred.get("away_win_prob"),
            ]
            if any(v is None for v in raw_probs):
                continue

            ah = int(actual["home_goals"])
            aa = int(actual["away_goals"])
            actual_outcome = "H" if ah > aa else ("A" if ah < aa else "D")

            probs = {
                "H": float(raw_probs[0]) / 100.0,
                "D": float(raw_probs[1]) / 100.0,
                "A": float(raw_probs[2]) / 100.0,
            }
            predicted_outcome = max(probs, key=probs.get)

            season_pred.append({
                "actual_outcome": actual_outcome,
                "predicted_outcome": predicted_outcome,
                **probs,
            })

    if season_pred:
        correct = sum(
            r["actual_outcome"] == r["predicted_outcome"]
            for r in season_pred
        )
        n = len(season_pred)
        brier_values = []

        for r in season_pred:
            targets = {
                "H": 1.0 if r["actual_outcome"] == "H" else 0.0,
                "D": 1.0 if r["actual_outcome"] == "D" else 0.0,
                "A": 1.0 if r["actual_outcome"] == "A" else 0.0,
            }
            brier_values.append(
                sum((r[k] - targets[k]) ** 2 for k in ("H", "D", "A")) / 3.0
            )

        st.markdown("#### Season-to-date fixture model audit")
        with st.container(key="history_fixture_audit_metrics"):
            s1, s2 = st.columns(2)
            s1.metric(
                "Outcome accuracy",
                f"{100.0 * correct / n:.1f}%",
                delta=f"{correct}/{n} audited fixtures",
                delta_color="off",
                help=(
                    "Most-likely 1X2 outcome accuracy. Counts only completed fixtures "
                    "that have a saved full H/D/A (1X2) probability prediction and an "
                    "official final result. GW1 is excluded because its historical "
                    "screenshot backfill did not contain the full 1X2 probability "
                    "split. The denominator increases automatically as later fixtures "
                    "finish and their archived pre-match probabilities can be audited."
                ),
            )
            s2.metric(
                "1X2 Brier score",
                f"{sum(brier_values) / len(brier_values):.3f}",
                help="Lower is better. Uses the final archived pre-match probabilities for each completed fixture.",
            )



# ==============================================================================
# PLAYER MODEL CALIBRATION — LAST AND COLLAPSED BY DEFAULT
# ==============================================================================
st.divider()
with st.expander(f"📐 Player Model Calibration — GW{selected_gw}", expanded=False):
    if selected_gw_calibration:
        with st.expander("ℹ️ How to read these metrics", expanded=False):
            st.markdown(
                """
**Abbreviations**

- **xP** = Expected Points — the model's predicted FPL points.
- **xG** = Expected Goals — expected scoring value.
- **xA** = Expected Assists — expected assist value.
- **MAE** = Mean Absolute Error — average size of the prediction error.
- **RMSE** = Root Mean Squared Error — similar to MAE, but large misses count more.
- **Bias** = Predicted value − Actual value.
  - Positive bias = the model **overpredicted**.
  - Negative bias = the model **underpredicted**.
- **N** = Number of player observations in that group.
- **Exp Mins** = Expected Minutes.
- **Actual Mins** = Minutes actually played.

These tables diagnose where the model is weak. Residual learning is always
population-level: early Gameweeks have very small authority and strong shrinkage,
and no player-specific correction is created.
"""
            )

        st.caption(
            "Season-to-date frozen pre-deadline xP versus official FPL points. "
            "Bias = predicted xP − actual points: positive means overprediction, "
            "negative means underprediction. Diagnostic only."
        )

        diagnostic_summary = build_calibration_diagnostic_summary(
            selected_gw_calibration,
            model_calibration_data,
        )

        st.markdown("### 🧭 Diagnostic Summary")
        st.caption(
            "Automatic interpretation of the tables below. It highlights what to watch, "
            "but it does not change the model."
        )

        s1, s2, s3 = st.columns(3)
        s1.metric(
            "Primary watch area",
            diagnostic_summary["primary_watch"],
        )
        s2.metric(
            "Attacking calibration",
            diagnostic_summary["attack_status"],
        )
        s3.metric(
            "Action status",
            diagnostic_summary["overall_status"],
        )

        with st.expander("Why is the model saying this?", expanded=True):
            st.markdown(
                f"""
**Primary watch area — {diagnostic_summary["primary_watch"]}**

{diagnostic_summary["primary_detail"]}

**Attacking calibration — {diagnostic_summary["attack_status"]}**

{diagnostic_summary["attack_detail"]}

**Action status — {diagnostic_summary["overall_status"]}**

{diagnostic_summary["overall_detail"]}

The evidence gate currently uses **{diagnostic_summary["required_gws"]} completed Gameweeks**.
"""
            )

        st.markdown("### ⚙️ Active Calibration Factors")
        st.caption(
            "These are the current residual multipliers applied after the raw football model. "
            "A factor of 1.0000 is neutral. For example, xP Factor 1.0050 means +0.50% xP. "
            "They are position-level population adjustments, not individual-player boosts."
        )

        factor_df = active_calibration_factor_table(model_calibration_data)
        if not factor_df.empty:
            render_neo_table(
                factor_df,
                max_height=280,
            )
        else:
            st.info("No active calibration factors are available yet.")

        overall = selected_gw_calibration.get("all_matched_players", {}) or {}
        xp = overall.get("xp", {}) or {}

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Players evaluated", int(overall.get("sample_size", 0) or 0))
        c2.metric("MAE", f"{float(xp.get('mae', 0.0) or 0.0):.2f}")
        c3.metric("RMSE", f"{float(xp.get('rmse', 0.0) or 0.0):.2f}")
        c4.metric(
            "Bias",
            f"{float(xp.get('bias_predicted_minus_actual', 0.0) or 0.0):+.2f}",
        )

        st.caption(
            "Overall: MAE tells you the average miss size, RMSE highlights larger misses, "
            "and Bias tells you the direction of the error."
        )

        # --------------------------------------------------------------------------
        # PASS 5L — BEFORE VS AFTER CALIBRATION VALIDATION
        # --------------------------------------------------------------------------
        impact = selected_gw_calibration.get("calibration_impact", {}) or {}
        impact_overall = impact.get("overall", {}) or {}

        st.markdown("#### 🧪 Raw model vs calibrated model")
        st.caption(
            "RAW = xP before residual calibration. CALIBRATED = xP after the "
            "position-level calibration factor. MAE/RMSE are better when lower; "
            "|Bias| is better when closer to zero. Both predictions were frozen "
            "before the Gameweek finished."
        )

        if (
            int(impact_overall.get("sample_size", 0) or 0) > 0
            and int(impact_overall.get("changed_prediction_count", 0) or 0) > 0
        ):
            raw = impact_overall.get("raw", {}) or {}
            calibrated = impact_overall.get("calibrated", {}) or {}
            change = impact_overall.get("change", {}) or {}

            comparison_df = pd.DataFrame([
                {
                    "Model": "Raw",
                    "N": int(impact_overall.get("sample_size", 0) or 0),
                    "MAE": round(float(raw.get("mae", 0.0) or 0.0), 3),
                    "RMSE": round(float(raw.get("rmse", 0.0) or 0.0), 3),
                    "Bias": round(float(raw.get("bias_predicted_minus_actual", 0.0) or 0.0), 3),
                },
                {
                    "Model": "Calibrated",
                    "N": int(impact_overall.get("sample_size", 0) or 0),
                    "MAE": round(float(calibrated.get("mae", 0.0) or 0.0), 3),
                    "RMSE": round(float(calibrated.get("rmse", 0.0) or 0.0), 3),
                    "Bias": round(float(calibrated.get("bias_predicted_minus_actual", 0.0) or 0.0), 3),
                },
            ])
            render_neo_table(comparison_df, max_height=210)

            mae_delta = float(change.get("mae_delta_calibrated_minus_raw", 0.0) or 0.0)
            rmse_delta = float(change.get("rmse_delta_calibrated_minus_raw", 0.0) or 0.0)
            bias_delta = float(change.get("absolute_bias_delta", 0.0) or 0.0)

            v1, v2, v3 = st.columns(3)
            v1.metric("MAE change", f"{mae_delta:+.3f}",
                      help="Calibrated MAE minus Raw MAE. Negative = improvement.")
            v2.metric("RMSE change", f"{rmse_delta:+.3f}",
                      help="Calibrated RMSE minus Raw RMSE. Negative = improvement.")
            v3.metric("|Bias| change", f"{bias_delta:+.3f}",
                      help="Change in absolute bias. Negative = improvement.")

            if mae_delta < 0:
                st.success("Residual calibration improved MAE for this completed Gameweek.")
            elif mae_delta > 0:
                st.warning(
                    "Residual calibration worsened MAE for this Gameweek. One week is "
                    "not enough to retune aggressively; keep evaluating the rolling evidence."
                )
            else:
                st.info("Residual calibration was effectively neutral on MAE.")

            def _impact_table(blocks, label):
                rows = []
                for key, block in (blocks or {}).items():
                    if not isinstance(block, dict):
                        continue
                    if int(block.get("changed_prediction_count", 0) or 0) <= 0:
                        continue
                    rb = block.get("raw", {}) or {}
                    cb = block.get("calibrated", {}) or {}
                    ch = block.get("change", {}) or {}
                    rows.append({
                        label: key,
                        "N": int(block.get("sample_size", 0) or 0),
                        "Raw MAE": round(float(rb.get("mae", 0.0) or 0.0), 3),
                        "Cal MAE": round(float(cb.get("mae", 0.0) or 0.0), 3),
                        "MAE Δ": round(float(ch.get("mae_delta_calibrated_minus_raw", 0.0) or 0.0), 3),
                        "Raw Bias": round(float(rb.get("bias_predicted_minus_actual", 0.0) or 0.0), 3),
                        "Cal Bias": round(float(cb.get("bias_predicted_minus_actual", 0.0) or 0.0), 3),
                    })
                return pd.DataFrame(rows)

            by_pos = _impact_table(impact.get("by_position", {}), "Pos")
            if not by_pos.empty:
                st.markdown("##### Before/after by position")
                render_neo_table(by_pos, max_height=300)

            with st.expander("More before/after breakdowns — xP band and expected minutes"):
                by_xp = _impact_table(impact.get("by_predicted_xp", {}), "Raw xP band")
                if not by_xp.empty:
                    st.markdown("**By raw predicted xP**")
                    render_neo_table(by_xp, max_height=300)

                by_mins = _impact_table(impact.get("by_expected_minutes", {}), "Expected mins")
                if not by_mins.empty:
                    st.markdown("**By expected minutes**")
                    render_neo_table(by_mins, max_height=300)
        else:
            st.info(
                "No genuine before/after calibration test exists for this Gameweek yet. "
                "GW1 was predicted before progressive residual learning was active. "
                "From this update onward, upcoming snapshots archive both RAW and "
                "CALIBRATED xP. Once that Gameweek finishes, this section will show "
                "whether the prior-week learning actually helped."
            )

        # Secondary cohort: players who actually appeared.
        # This separates football-performance error from non-appearance/minutes misses.
        played = selected_gw_calibration.get("players_who_played", {}) or {}
        played_xp = played.get("xp", {}) or {}

        st.markdown("#### Players who actually played")
        p1, p2, p3, p4 = st.columns(4)
        p1.metric(
            "Players who played",
            int(played.get("sample_size", 0) or 0),
        )
        p2.metric(
            "Played MAE",
            f"{float(played_xp.get('mae', 0.0) or 0.0):.2f}",
        )
        p3.metric(
            "Played RMSE",
            f"{float(played_xp.get('rmse', 0.0) or 0.0):.2f}",
        )
        p4.metric(
            "Played Bias",
            f"{float(played_xp.get('bias_predicted_minus_actual', 0.0) or 0.0):+.2f}",
        )

        completed = selected_gw_calibration.get("completed_gameweeks_used", []) or []
        if completed:
            st.caption(
                "Completed Gameweeks used: "
                + ", ".join(f"GW{int(gw)}" for gw in completed)
            )

        by_position = calibration_metric_table(
            selected_gw_calibration.get("by_position", {}),
            "Position",
        )
        if not by_position.empty:
            st.markdown("#### By position")
            st.caption(
                "Compares calibration separately for goalkeepers (GKP), defenders (DEF), "
                "midfielders (MID) and forwards (FWD). Use this to spot position-specific bias."
            )
            render_neo_table(by_position, max_height=300)

        by_xp = calibration_metric_table(
            selected_gw_calibration.get("by_predicted_xp", {}),
            "Pred xP band",
        )
        if not by_xp.empty:
            st.markdown("#### By predicted xP")
            st.caption(
                "Groups players by the xP range the model assigned before the deadline. "
                "This shows whether low-, medium- or high-xP predictions are systematically too optimistic or pessimistic."
            )
            render_neo_table(by_xp, max_height=300)

        by_minutes = calibration_metric_table(
            selected_gw_calibration.get("by_expected_minutes", {}),
            "Expected mins",
        )
        if not by_minutes.empty:
            st.markdown("#### By expected minutes")
            st.caption(
                "Groups players by expected playing time. This helps reveal whether uncertain starters "
                "or near-90-minute players are being valued correctly."
            )
            render_neo_table(by_minutes, max_height=300)

        # --------------------------------------------------------------------------
        # PASS 5F — WHERE IS THE ERROR COMING FROM?
        # --------------------------------------------------------------------------
        role_split = selected_gw_calibration.get("role_vs_football", {}) or {}

        if role_split:
            st.markdown("#### Role/minutes error vs football-event error")
            st.caption(
                "Minutes close = expected minutes were within 15 of actual minutes. "
                "Minutes miss = expected minutes differed by more than 15. "
                "Compare xP MAE and xP Bias between the two rows: if the Minutes miss row "
                "is much worse, role/minutes forecasting is a major source of xP error."
            )

            split_rows = []
            labels = {
                "minutes_close": "Minutes close (≤15)",
                "minutes_miss": "Minutes miss (>15)",
            }

            for key in ["minutes_close", "minutes_miss"]:
                block = role_split.get(key, {}) or {}
                xp_block = block.get("xp", {}) or {}
                mins_block = block.get("minutes", {}) or {}

                split_rows.append({
                    "Cohort": labels[key],
                    "N": int(block.get("sample_size", 0) or 0),
                    "xP MAE": round(float(xp_block.get("mae", 0.0) or 0.0), 2),
                    "xP RMSE": round(float(xp_block.get("rmse", 0.0) or 0.0), 2),
                    "xP Bias": round(
                        float(
                            xp_block.get("bias_predicted_minus_actual", 0.0)
                            or 0.0
                        ),
                        2,
                    ),
                    "Mins MAE": round(float(mins_block.get("mae", 0.0) or 0.0), 1),
                })

            render_neo_table(
                pd.DataFrame(split_rows),
                max_height=250,
            )

        by_minute_error = calibration_metric_table(
            selected_gw_calibration.get("by_minute_error", {}),
            "Minute error",
        )
        if not by_minute_error.empty:
            st.markdown("#### xP error by minutes-prediction accuracy")
            st.caption(
                "Players are grouped by the absolute difference between expected minutes and actual minutes. "
                "If MAE or Bias gets worse as the minute-error band increases, xP accuracy is strongly tied to minutes accuracy."
            )
            render_neo_table(
                by_minute_error,
                max_height=300,
            )

        # xG/xA are already archived and evaluated by the calibration engine.
        # Display them for players who actually played, where attacking-rate comparison
        # is meaningful and non-appearances do not dominate the sample.
        played_block = selected_gw_calibration.get("players_who_played", {}) or {}
        played_xg = played_block.get("xg", {}) or {}
        played_xa = played_block.get("xa", {}) or {}

        if played_xg or played_xa:
            st.markdown("#### Attacking forecast calibration — players who played")
            st.caption(
                "xG = Expected Goals and xA = Expected Assists. This section uses only players who actually appeared, "
                "so non-appearances do not distort attacking-rate calibration. Positive bias means the model forecast "
                "more xG/xA than was recorded; negative bias means it forecast less."
            )

            attack_df = pd.DataFrame([{
                "N": int(played_block.get("sample_size", 0) or 0),
                "xG Pred": round(float(played_xg.get("mean_predicted", 0.0) or 0.0), 3),
                "xG Actual": round(float(played_xg.get("mean_actual", 0.0) or 0.0), 3),
                "xG MAE": round(float(played_xg.get("mae", 0.0) or 0.0), 3),
                "xG Bias": round(
                    float(played_xg.get("bias_predicted_minus_actual", 0.0) or 0.0),
                    3,
                ),
                "xA Pred": round(float(played_xa.get("mean_predicted", 0.0) or 0.0), 3),
                "xA Actual": round(float(played_xa.get("mean_actual", 0.0) or 0.0), 3),
                "xA MAE": round(float(played_xa.get("mae", 0.0) or 0.0), 3),
                "xA Bias": round(
                    float(played_xa.get("bias_predicted_minus_actual", 0.0) or 0.0),
                    3,
                ),
            }])

            render_neo_table(
                attack_df,
                max_height=220,
            )

        # Directional audit tables keep two different failure modes separate:
        # overprediction (strong forecast, weak return) and underprediction
        # (modest forecast, large haul). Neither table changes the model directly.
        def _miss_table(rows):
            display_rows = []
            for row in (rows or [])[:10]:
                if not isinstance(row, dict):
                    continue
                _miss_context_key = (
                    _history_name_key(row.get("player", "")),
                    _history_name_key(row.get("team", "")),
                )
                _miss_opponent = (
                    build_historical_prediction_lookup(player_snapshot, selected_gw)
                    .get("opponent_by_name_team", {})
                    .get(_miss_context_key, "—")
                )
                display_rows.append({
                    "Player": row.get("player", ""),
                    "Pos": row.get("position", ""),
                    "Team": row.get("team", ""),
                    "Opponent": _miss_opponent,
                    "Pred xP": round(float(row.get("predicted_xp", 0.0) or 0.0), 2),
                    "Actual": round(float(row.get("actual_points", 0.0) or 0.0), 2),
                    "Error": round(
                        float(row.get("error_predicted_minus_actual", 0.0) or 0.0),
                        2,
                    ),
                    "Exp Mins": round(float(row.get("expected_minutes", 0.0) or 0.0), 1),
                    "Actual Mins": round(float(row.get("actual_minutes", 0.0) or 0.0), 1),
                })
            return pd.DataFrame(display_rows)

        largest_over = selected_gw_calibration.get("largest_overpredictions", []) or []
        largest_under = selected_gw_calibration.get("largest_underpredictions", []) or []

        if largest_over or largest_under:
            st.markdown("#### Largest directional xP misses")
            st.caption(
                "Overpredicted = predicted xP was higher than the player's actual FPL points. "
                "Underpredicted = actual FPL points were higher than predicted xP. "
                "These are shown separately so one direction cannot crowd out the other."
            )

            st.info(
                "Use these rows as case studies, not automatic fixes. Check Expected Minutes vs Actual Minutes first; "
                "a large minutes gap suggests a role/selection miss, while similar minutes suggest the miss came from "
                "football events such as goals, assists, clean sheets, bonus, cards or saves."
            )

            if largest_over:
                st.markdown("##### 🔻 Overpredicted — expected well, returned less")
                render_neo_table(
                    _miss_table(largest_over),
                    max_height=390,
                )

            if largest_under:
                st.markdown("##### 🔺 Underpredicted — expected less, returned more")
                render_neo_table(
                    _miss_table(largest_under),
                    max_height=390,
                )

        readiness = selected_gw_calibration.get("readiness", {}) or {}
        if readiness:
            st.caption(
                "Calibration stage: "
                f"**{readiness.get('stage', 'UNKNOWN')}** · automatic adjustments: "
                f"**{'ENABLED' if readiness.get('automatic_adjustments_enabled') else 'DISABLED'}**"
            )


    else:
        st.info(
            f"GW{selected_gw} has no completed calibration data yet. "
            "This section will populate after the Gameweek is completed and "
            "the pipeline archives official actual points."
        )


st.divider()
st.caption(
    "History files: `fpl_prediction_history.json` stores Team snapshots; "
    "`player_prediction_history.json` stores all-player prediction snapshots; "
    "`fpl_actual_history_26_27.json` stores official per-GW player outcomes; "
    "`fixture_prediction_history.json` stores fixture predictions and official scorelines."
)
