"""Live theme-variable bridge for the FPL dashboard.

Presentation only. Native Streamlit widgets are themed by config.toml.
Custom HTML/CSS uses --fpl-* variables copied live from Streamlit's current
theme variables. This updates for Light, Dark, and System without a rerun.
"""

import streamlit as st

_THEME_JS = r"""
export default function(component) {
    const { parentElement } = component;
    const root = document.documentElement;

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

    function sync() {
        for (const [source, target] of mappings) {
            const value = read(source);
            if (value) root.style.setProperty(target, value);
        }

        const text = read("--st-text-color");
        const bg = read("--st-background-color");
        const secondary = read("--st-secondary-background-color");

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

    sync();
    const timer = window.setInterval(sync, 100);
    return () => window.clearInterval(timer);
}
"""

_theme_probe = st.components.v2.component(
    "fpl_theme_variable_probe",
    js=_THEME_JS,
    isolate_styles=False,
)

def install_theme_bridge() -> None:
    _theme_probe(key="fpl_theme_variable_probe")
