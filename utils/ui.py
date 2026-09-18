"""Shared Streamlit presentation helpers.

Contains reusable CSS/table rendering only. Prediction, optimizer and transfer
logic must remain outside this module."""


from __future__ import annotations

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


def render_neo_table(
    df,
    *,
    show_index=False,
    max_height=520,
    compact=False,
    empty_message="No data available.",
    target=None,
):
    """Render the shared responsive neo-brutalist HTML table.

    This is the exact common behavior previously duplicated in Team and
    Transfers. `target` preserves Team's ability to render inside a container;
    Transfers simply uses the default Streamlit target.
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

    display_df = df.copy()
    display_df = display_df.where(pd.notna(display_df), "—")

    classes = "neo-table unified-page-table"
    if compact:
        classes += " unified-page-table-compact"

    table_html = display_df.to_html(
        index=show_index,
        border=0,
        classes=classes,
        escape=True,
        na_rep="—",
    )

    target.markdown(
        (
            '<div class="neo-table-scroll" '
            f'style="--neo-table-max-height:{int(max_height)}px;">'
            f"{table_html}</div>"
        ),
        unsafe_allow_html=True,
    )
