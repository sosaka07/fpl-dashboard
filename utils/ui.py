"""Shared Streamlit presentation helpers.

Contains reusable CSS/table rendering only. Prediction, optimizer and transfer
logic must remain outside this module."""


from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.theme import install_theme_bridge


def load_css(file_name="style.css", *, missing_warning=None):
    """Load the external stylesheet while preserving each page's old fallback."""
    if str(file_name).replace("\\", "/").endswith("style.css"):
        install_theme_bridge()

    try:
        with open(file_name, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        if missing_warning:
            st.warning(str(missing_warning).format(file_name=file_name))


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
