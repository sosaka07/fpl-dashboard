"""Shared Streamlit presentation helpers.

Contains reusable CSS/table rendering only. Prediction, optimizer and transfer
logic must remain outside this module."""


from __future__ import annotations

import base64
import html
from pathlib import Path

import pandas as pd
import streamlit as st

from utils.theme import install_theme_bridge, visual_theme_stylesheet


def load_css(file_name="style.css", *, missing_warning=None):
    """Load existing CSS, then re-apply the active visual-theme override.

    Re-applying the visual override after every stylesheet is intentional:
    page-specific CSS (Team/Transfers) can keep all of its structural/layout
    fixes, while the selected visual theme remains the final presentation layer.

    This function changes presentation only; page logic is untouched.
    """
    if str(file_name).replace("\\", "/").endswith("style.css"):
        install_theme_bridge()

    try:
        with open(file_name, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        if missing_warning:
            st.warning(str(missing_warning).format(file_name=file_name))
        return

    theme_file = visual_theme_stylesheet()
    try:
        with open(theme_file, "r", encoding="utf-8") as f:
            theme_css = f.read()
        if theme_css.strip():
            st.markdown(
                f'<style data-fpl-visual-theme="{theme_file.stem}">{theme_css}</style>',
                unsafe_allow_html=True,
            )
    except FileNotFoundError:
        # Safe fallback: missing optional theme override must never stop the app.
        pass

    # [KEYWORD: COMPONENT_STYLESHEET_OWNER] Load one component contract for every
    # page after its structural sheet/theme. Namespacing avoids legacy cascades.
    from utils.components import component_styles
    st.markdown('<style data-fpl-components="shared">'+component_styles()+'</style>',unsafe_allow_html=True)


def render_page_logo():
    """Render the FP2 logo at the top-right and follow live Light/Dark mode."""
    assets_dir = Path(__file__).resolve().parents[1] / "assets"
    light_logo_path = assets_dir / "fp2_logo.png"
    dark_logo_path = assets_dir / "fp2_logo_dark.png"

    if not light_logo_path.exists():
        return

    light_encoded = base64.b64encode(light_logo_path.read_bytes()).decode("ascii")
    dark_encoded = (
        base64.b64encode(dark_logo_path.read_bytes()).decode("ascii")
        if dark_logo_path.exists()
        else light_encoded
    )

    st.markdown(
        """
        <style>
        .st-key-fp2_page_logo_slot {
            width: 100% !important;
            min-height: 64px !important;
            overflow: visible !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        .fp2-page-logo-row {
            width: 100%;
            min-height: 60px;
            display: flex;
            justify-content: flex-end;
            align-items: center;
            overflow: visible;
            margin: 0 0 0.35rem 0;
            box-sizing: border-box;
        }
        .fp2-page-logo {
            display: block;
            width: 104px;
            height: 52px;
            max-width: 18vw;
            object-fit: contain;
        }

        /* Light is the safe default until the live theme bridge runs. */
        .fp2-page-logo-dark {
            display: none;
        }
        html[data-fpl-color-mode="dark"] .fp2-page-logo-light {
            display: none !important;
        }
        html[data-fpl-color-mode="dark"] .fp2-page-logo-dark {
            display: block !important;
        }
        html[data-fpl-color-mode="light"] .fp2-page-logo-light {
            display: block !important;
        }
        html[data-fpl-color-mode="light"] .fp2-page-logo-dark {
            display: none !important;
        }

        @media (max-width: 640px) {
            .st-key-fp2_page_logo_slot {
                min-height: 84px !important;
                padding-top: 38px !important;
                box-sizing: border-box !important;
            }
            .fp2-page-logo-row {
                min-height: 42px;
                margin-bottom: 0.25rem;
                padding-right: 0.15rem;
            }
            .fp2-page-logo {
                width: 78px;
                height: 40px;
                max-width: 24vw;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="fp2_page_logo_slot"):
        st.markdown(
            (
                '<div class="fp2-page-logo-row">'
                f'<img class="fp2-page-logo fp2-page-logo-light" src="data:image/png;base64,{light_encoded}" alt="FP2 logo">'
                f'<img class="fp2-page-logo fp2-page-logo-dark" src="data:image/png;base64,{dark_encoded}" alt="FP2 logo">'
                '</div>'
            ),
            unsafe_allow_html=True,
        )


def render_mobile_bottom_dock(active_page):
    """Render the mobile bottom dock using Streamlit buttons + st.switch_page.

    Buttons avoid browser-native links entirely, so navigation stays in the same
    Streamlit session/tab and the current appearance/theme is preserved.
    """
    active_page = str(active_page or "").strip().lower()
    items = [
        ("predictions", "predictions.py", "📊", "Predictions"),
        ("team", "pages/1_Team.py", "⚽", "Team"),
        ("transfers", "pages/2_Transfers.py", "🔁", "Transfers"),
        ("history", "pages/3_History.py", "📚", "History"),
    ]

    with st.container(key="fpl_mobile_bottom_dock"):
        cols = st.columns(4, gap="small")
        for col, (key, page, icon, label) in zip(cols, items):
            is_active = key == active_page
            with col:
                clicked = st.button(
                    label,
                    key=f"fpl_mobile_dock_{key}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                )
                if clicked and not is_active:
                    st.switch_page(page)


# ==============================================================================
# [KEYWORD: SHARED_RESPONSIVE_TABLE]
# One table/card renderer for Team, Transfers and History. Formatting and source
# data are preserved; the live theme bridge installs opt-in keyboard sorting.
# ==============================================================================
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
    for row_number, (_, row) in enumerate(display_df.iterrows()):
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
            f'<article class="history-mobile-card" data-fpl-row="{row_number}">'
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
    mobile_direct_table=True,
    target=None,
    extra_class=None,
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
    target = target or st
    if df is None:
        target.info(empty_message)
        return

    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    if df.empty:
        target.info(empty_message)
        return

    display_df = df.astype(object).copy()

    # Keep pandas' existing formatted strings/numbers; only normalize missing
    # values so the HTML table never displays "nan".
    display_df = display_df.where(pd.notna(display_df), "—")

    classes = "neo-table unified-page-table fpl-data-table"
    if compact:
        classes += " unified-page-table-compact"

    if extra_class:
        classes += " " + html.escape(str(extra_class),quote=True)
    table_html = display_df.to_html(
        index=show_index,
        border=0,
        classes=classes,
        escape=True,
        na_rep="—",
    )

    # [KEYWORD: SHARED_TABLE_SORTING] Opt in only shared tables; existing
    # searchable/advanced iframe tables keep their own interaction handlers.
    table_html = table_html.replace('<table ', '<table data-fpl-shared-table="true" ',1)
    import re
    table_html = re.sub(r'<thead>[\s\S]*?</thead>',
                        lambda match: re.sub(r'<th(?!ead)([^>]*)>',
                            r'<th\1 tabindex="0" aria-sort="none">',match.group()),table_html,count=1)
    if mobile_direct_table:
        mobile_view_html = (
            '<div class="history-mobile-direct-table">'
            '<div class="history-mobile-full-scroll">'
            f'{table_html}'
            '</div></div>'
        )
    else:
        mobile_cards_html = _history_mobile_cards_html(display_df, max_height)
        mobile_view_html = (
            f'{mobile_cards_html}'
            '<details class="history-mobile-card-view history-mobile-full-table">'
            '<summary>↔ Full table</summary>'
            '<div class="history-mobile-full-scroll">'
            f'{table_html}'
            '</div></details>'
        )

    table_wrapper = (
        '<div class="history-responsive-table fpl-responsive-table" '
        f'style="--neo-table-max-height:{int(max_height)}px;">'
        '<div class="history-desktop-table">'
        '<div class="neo-table-scroll" '
        f'style="--neo-table-max-height:{int(max_height)}px;">'
        f'{table_html}'
        '</div></div>'
        f'{mobile_view_html}'
        '</div>'
    )

    target.markdown(
        table_wrapper,
        unsafe_allow_html=True,
    )
