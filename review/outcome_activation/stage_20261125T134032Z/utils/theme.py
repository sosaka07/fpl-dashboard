"""Theme infrastructure for the FPL dashboard.

Presentation only.

There are deliberately TWO independent layers:

1) Streamlit colour mode (Light / Dark / System)
   - still controlled by Streamlit/config.toml and the user's Streamlit setting.
   - the live bridge below copies Streamlit's active colours into --fpl-* CSS
     variables, so custom HTML follows Light/Dark without a Python rerun.

2) Visual style (Neo Brutalism / Neumorphism / Claymorphism / Cybercore)
   - controlled only by ACTIVE_VISUAL_THEME below.
   - not exposed to users and not persisted anywhere.
   - each visual style is a CSS override in styles/themes/.
   - it must never contain prediction, optimizer, transfer, API, or state logic.

Keeping these layers separate means a visual redesign can be swapped without
changing application functionality or breaking Light/Dark mode.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st


# ---------------------------------------------------------------------------
# VISUAL THEME SWITCH
# ---------------------------------------------------------------------------
# Developer-controlled visual style.
#
# This is intentionally NOT exposed to users, NOT stored in session_state,
# NOT persisted, and NOT read from an environment variable. When the site
# needs a redesign, change this constant in code and redeploy.
ACTIVE_VISUAL_THEME = "neumorphism"

SUPPORTED_VISUAL_THEMES = (
    "neo_brutalism",
    "neumorphism",
    "claymorphism",
    "cybercore",
)

_THEME_DIR = Path(__file__).resolve().parents[1] / "styles" / "themes"


def get_visual_theme() -> str:
    """Return the developer-selected visual-theme slug.

    There is deliberately no user setting or persistence layer here.
    """
    requested = str(ACTIVE_VISUAL_THEME or "").strip().lower().replace("-", "_").replace(" ", "_")
    if requested not in SUPPORTED_VISUAL_THEMES:
        return "neo_brutalism"
    return requested


def visual_theme_stylesheet() -> Path:
    """Return the CSS override file for the active visual style."""
    return _THEME_DIR / f"{get_visual_theme()}.css"


def visual_theme_page_stylesheet(page_slug: str) -> Path:
    """Return an optional page-specific visual-theme override.

    Page files remain responsible for their structural layout. This path is only
    for aesthetic refinements unique to a page under the current visual style.
    """
    safe_slug = str(page_slug or "").strip().lower().replace("-", "_").replace(" ", "_")
    return _THEME_DIR / "pages" / f"{get_visual_theme()}_{safe_slug}.css"


# ---------------------------------------------------------------------------
# LIVE LIGHT/DARK VARIABLE BRIDGE
# ---------------------------------------------------------------------------
_THEME_JS = r"""
export default function(component) {
    const { parentElement } = component;
    // CCv2 scopes its document event API to the component. Shared table events
    // originate elsewhere in the page, so bind to the owning page document.
    const pageDocument = parentElement.ownerDocument;
    const root = pageDocument.documentElement;

    const mappings = [
        ["--st-background-color", "--fpl-bg"],
        ["--st-secondary-background-color", "--fpl-card"],
        ["--st-text-color", "--fpl-text"],
        ["--st-border-color", "--fpl-border"],
        ["--st-dataframe-border-color", "--fpl-border-soft"],
        ["--st-dataframe-header-background-color", "--fpl-table-head"],
        ["--st-primary-color", "--fpl-accent"],
        ["--st-green-color", "--fpl-green"],
        ["--st-green-background-color", "--fpl-positive-bg"],
        ["--st-green-text-color", "--fpl-positive-text"],
        ["--st-gray-background-color", "--fpl-fdr3-bg"],
    ];

    function read(name) {
        return getComputedStyle(parentElement).getPropertyValue(name).trim();
    }

    function parseColor(value) {
        const raw = String(value || "").trim();
        if (!raw) return null;

        const rgbMatch = raw.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i);
        if (rgbMatch) {
            return [Number(rgbMatch[1]), Number(rgbMatch[2]), Number(rgbMatch[3])];
        }

        const hexMatch = raw.match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i);
        if (hexMatch) {
            let hex = hexMatch[1];
            if (hex.length === 3) hex = hex.split("").map(ch => ch + ch).join("");
            return [
                parseInt(hex.slice(0, 2), 16),
                parseInt(hex.slice(2, 4), 16),
                parseInt(hex.slice(4, 6), 16),
            ];
        }
        return null;
    }

    function isDarkColor(value) {
        const rgb = parseColor(value);
        if (!rgb) return false;
        const [r, g, b] = rgb.map(channel => {
            const c = channel / 255;
            return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
        });
        const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        return luminance < 0.36;
    }

    function sync() {
        for (const [source, target] of mappings) {
            const value = read(source);
            if (value) root.style.setProperty(target, value);
        }

        const text = read("--st-text-color");
        const bg = read("--st-background-color");
        const secondary = read("--st-secondary-background-color");

        // Expose Streamlit's live Light/Dark state to ordinary CSS. This lets
        // shared presentation elements such as the FP2 logo switch instantly
        // without a Python rerun or page-specific logic.
        const modeSource = bg || getComputedStyle(document.body).backgroundColor;
        root.dataset.fplColorMode = isDarkColor(modeSource) ? "dark" : "light";

        if (text) {
            root.style.setProperty(
                "--fpl-muted",
                `color-mix(in srgb, ${text} 72%, ${bg || secondary})`
            );
        }
        if (!root.style.getPropertyValue("--fpl-positive-bg")) {
            root.style.setProperty("--fpl-positive-bg", secondary || bg);
        }
        if (!root.style.getPropertyValue("--fpl-positive-text")) {
            root.style.setProperty("--fpl-positive-text", text);
        }
        if (!root.style.getPropertyValue("--fpl-fdr3-bg")) {
            root.style.setProperty("--fpl-fdr3-bg", secondary || bg);
        }
    }

    // [KEYWORD: SHARED_TABLE_KEYBOARD_SORTING]
    // Opt-in presentation-only sorting. Never touch advanced tables' own event
    // handlers, Python data, archived predictions or Streamlit session state.
    function sortTable(event) {
        const heading = event.target.closest?.('table[data-fpl-shared-table] thead th');
        if (!heading || (event.type === 'keydown' && !['Enter',' '].includes(event.key))) return;
        event.preventDefault();
        const table = heading.closest('table');
        const body = table.tBodies[0];
        if (!body) return;
        const column = Array.from(heading.parentNode.children).indexOf(heading);
        const state = (Number(heading.dataset.fplSort || 0)+1)%3;
        table.querySelectorAll('thead th').forEach(th => {
            th.dataset.fplSort = '0'; th.setAttribute('aria-sort','none');
        });
        heading.dataset.fplSort = String(state);
        heading.setAttribute('aria-sort',state===1?'descending':state===2?'ascending':'none');
        const rows = Array.from(body.rows);
        rows.forEach((row,index) => { if (!row.dataset.fplOriginal) row.dataset.fplOriginal=String(index+1); });
        function value(row) {
            const text = row.cells[column]?.innerText.trim() || '';
            if (!text || ['—','-','N/A'].includes(text)) return null;
            const number = Number(text.replace(/[£$,%\s]/g,'').replace(/\s*(xP|pts)$/i,''));
            return Number.isFinite(number)?number:text;
        }
        rows.sort((a,b) => {
            if (!state) return Number(a.dataset.fplOriginal)-Number(b.dataset.fplOriginal);
            const x=value(a), y=value(b);
            if (x===null || y===null) return x===y?0:x===null?1:-1;
            const comparison = typeof x==='number' && typeof y==='number'?x-y:String(x).localeCompare(String(y),undefined,{numeric:true});
            return state===1?-comparison:comparison;
        });
        rows.forEach(row => body.appendChild(row));
        const cards = table.closest('.fpl-responsive-table')?.querySelector('.history-mobile-card-scroll');
        if (cards) rows.forEach(row => {
            const card=cards.querySelector(`[data-fpl-row="${Number(row.dataset.fplOriginal)-1}"]`);
            if (card) cards.appendChild(card);
        });
    }
    pageDocument.addEventListener('click',sortTable);
    pageDocument.addEventListener('keydown',sortTable);
    sync();
    const timer = window.setInterval(sync, 100);
    return () => {
        window.clearInterval(timer);
        pageDocument.removeEventListener('click',sortTable);
        pageDocument.removeEventListener('keydown',sortTable);
    };
}
"""

_theme_probe = st.components.v2.component(
    "fpl_theme_variable_probe",
    js=_THEME_JS,
    isolate_styles=False,
)


def install_theme_bridge() -> None:
    """Install the live Streamlit Light/Dark -> --fpl-* variable bridge."""
    _theme_probe(key="fpl_theme_variable_probe")
