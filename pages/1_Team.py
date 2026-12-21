"""Streamlit Team page for squad optimization, captaincy, bench order and chip planning.

The page consumes generated player xP and applies legal FPL optimization rules.
User-confirmed squads are persisted separately from the model-default squad so
changing the planning horizon cannot silently replace the user's 15 players."""

# PREDICTION_HISTORY_ARCHIVE_FIX_V19
import base64
import json
import os
import re
from inspect import signature
from pathlib import Path
import html
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import requests
import time
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack as sparse_vstack
from utils.ui import load_css, render_neo_table, render_mobile_bottom_dock, render_page_logo
from utils.common import normalize_position, extract_cost
from utils.model_target_registry import save_model_optimal_target
from utils.shared_team_optimizer import (
    solve_joint_squad_and_xi as shared_solve_joint_squad_and_xi,
    load_all_players as shared_load_all_players,
    OPTIMIZER_POLICY_VERSION,
)

# Premier League season boundary. The actual selectable range is detected
# dynamically from predicted_xp_by_gw in fpl_predictions_latest.json.
TOTAL_GAMEWEEKS = 38

# Page Setup
st.set_page_config(
    page_title="Optimal Team | Fantasy Premier League Predictor",
    page_icon="⚽",
    layout="wide"
)

render_page_logo()

# --- Dynamic External CSS Loader & Pitch Styles ---
load_css("style.css")

if "team_screenshot_mode" not in st.session_state:
    st.session_state["team_screenshot_mode"] = False
if "team_capture_requested" not in st.session_state:
    st.session_state["team_capture_requested"] = False

TEAM_SCREENSHOT_MODE = bool(st.session_state.get("team_screenshot_mode", False))

TEAM_SCREENSHOT_WEBSITE = "fplplayer2-dashboard.streamlit.app"

# Rendering-only compatibility guard for Streamlit 1.64 stale Team containers.
# Retain the newest complete Team frame; never mutate squad or screenshot export.
components.html(r"""
<script>
(() => {
  const doc = window.parent.document;
  const STATE_KEY = '__fplTeamFrameCleanupV1';
  const previous = doc.body[STATE_KEY];
  if (previous?.onClick) return;
  previous?.observer?.disconnect();
  const state = {observer: null, pending: false, feedback: null, onClick: null};
  doc.body[STATE_KEY] = state;
  const realPanelSelector = '.st-key-team_player_overlay:not(.fpl-team-player-loading)';
  const clearFeedback = () => {
    if (!state.feedback) return;
    const {shell, preview, timeout} = state.feedback;
    window.parent.clearTimeout(timeout);
    state.feedback = null;
    preview?.remove();
    shell.classList.remove('fpl-team-actions-closing');
  };
  state.onClick = (event) => {
    const button = event.target.closest?.('button');
    const shell = button?.closest('.st-key-team_visualiser_shell');
    if (!shell || button.disabled) return;
    const card = button.closest('[class*="st-key-oldlook_action_"]');
    const dismiss = button.closest('[class*="st-key-overlay_close_"], .st-key-team_overlay_backdrop');
    if (!card && !dismiss) return;
    clearFeedback();
    let preview = null;
    const panel = shell.querySelector(realPanelSelector);
    if (dismiss && panel) {
      shell.classList.add('fpl-team-actions-closing');
    } else if (card && !panel) {
      preview = doc.createElement('div');
      preview.className = 'st-key-team_player_overlay fpl-team-player-loading';
      preview.setAttribute('role', 'status');
      const name = doc.createElement('h3');
      name.textContent = button.textContent.trim();
      const message = doc.createElement('p');
      message.textContent = 'Loading player actions…';
      preview.append(name, message);
      shell.append(preview);
    } else {
      return;
    }
    state.feedback = {
      shell, preview, panel, timeout: window.parent.setTimeout(clearFeedback, 4000),
    };
  };
  // Give immediate visual feedback while the native buttons update Streamlit.
  doc.addEventListener('click', state.onClick, true);
  const update = () => {
    state.pending = false;
    if (state.feedback) {
      const {shell, preview, panel} = state.feedback;
      if (!shell.isConnected || (preview && shell.querySelector(realPanelSelector)) ||
          (panel && !panel.isConnected)) {
        clearFeedback();
      }
    }
    const frames = [...doc.querySelectorAll('.st-key-team_capture_frame')];
    if (!frames.length) return;
    if (frames.length === 1 && frames[0].getAttribute('data-fpl-old-preview') !== '1') return;
    const complete = frames.filter(node =>
      node.querySelectorAll('.st-key-oldlook_pitch_surface .player-card').length >= 11 &&
      node.querySelectorAll('.st-key-oldlook_bench_surface .player-card-bench').length >= 4
    );
    // During replacement, do not hide an existing complete frame in favor
    // of the new incomplete frame. Only one complete Team view is displayed.
    const keep = complete.length ? complete[complete.length - 1] : frames[frames.length - 1];
    for (const frame of frames) {
      const old = frame !== keep;
      const prior = frame.getAttribute('data-fpl-old-preview');
      if (prior !== (old ? '1' : '0')) {
        frame.setAttribute('data-fpl-old-preview', old ? '1' : '0');
        frame.style.setProperty('display', old ? 'none' : '', old ? 'important' : '');
      }
    }
  };
  const schedule = () => {
    if (state.pending) return;
    state.pending = true;
    window.parent.requestAnimationFrame(update);
  };
  state.observer = new MutationObserver(schedule);
  state.observer.observe(doc.body, {subtree: true, childList: true});
  schedule();
})();
</script>
""", height=0)



def _team_local_png_base64(rel_path: str) -> str:
    try:
        asset_path = Path(__file__).resolve().parents[1] / rel_path
        if asset_path.exists():
            return base64.b64encode(asset_path.read_bytes()).decode("ascii")
    except Exception:
        pass
    return ""


TEAM_LOGO_LIGHT_B64 = _team_local_png_base64("assets/fp2_logo.png")
TEAM_LOGO_DARK_B64 = _team_local_png_base64("assets/fp2_logo_dark.png") or TEAM_LOGO_LIGHT_B64

# Keep the fixed bottom dock away from the bench during normal use.
st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"] {
        padding-bottom: 8.5rem !important;
    }

    /* Match Screenshot to the existing Send to Transfers button without
       modifying the Transfers button itself. */
    .st-key-enter_team_screenshot_mode button {
        width: 136px !important;
        min-width: 136px !important;
        max-width: 136px !important;
        justify-content: center !important;
        white-space: nowrap !important;
    }

    .st-key-team_summary_status {
        margin-top: 0.65rem !important;
    }

    @media (max-width: 760px) {
        .st-key-enter_team_screenshot_mode button {
            width: 130px !important;
            min-width: 130px !important;
            max-width: 130px !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not TEAM_SCREENSHOT_MODE:
    render_mobile_bottom_dock("team")


# Page-specific pitch / bench styling lives outside the Python logic.
load_css("styles/team.css")

# Mobile pitch readability override.
# Keep PC/tablet untouched. On phones, use narrower cards inside their existing
# spacer-column tracks plus larger row separation, similar to established FPL apps.
st.markdown(
    """
    <style>
    @media (max-width: 640px) {
        /* More vertical field space: rows should read as four distinct lines. */
        .st-key-oldlook_pitch_surface {
            padding-top: 14px !important;
            padding-bottom: 18px !important;
        }

        .st-key-oldlook_pitch_surface > div[data-testid="stVerticalBlock"] {
            gap: 20px !important;
        }

        /* The Streamlit spacer-column system already gives symmetric positions.
           Make the cards narrower INSIDE those tracks to create visible gaps. */
        .st-key-oldlook_pitch_surface [class*="st-key-spacedrow_"] .player-card {
            width: 84% !important;
            max-width: 84% !important;
            min-width: 0 !important;
            margin-left: auto !important;
            margin-right: auto !important;
            min-height: 64px !important;
            padding: 5px 2px !important;
            box-sizing: border-box !important;
        }

        /* Remove legacy extra row margins; the 20px parent gap owns vertical rhythm. */
        .st-key-oldlook_pitch_surface [class*="st-key-spacedrow_"] {
            margin-top: 0 !important;
            margin-bottom: 0 !important;
        }

        /* Bench gets the same clean separation between four cards. */
        .st-key-oldlook_bench_surface [class*="st-key-spacedrow_"] .player-card-bench {
            width: 84% !important;
            max-width: 84% !important;
            min-width: 0 !important;
            margin-left: auto !important;
            margin-right: auto !important;
            min-height: 58px !important;
            padding: 5px 2px !important;
            box-sizing: border-box !important;
        }

        /* Keep the badge completely inside the narrower card. */
        .st-key-oldlook_pitch_surface .player-badge,
        .st-key-oldlook_bench_surface .player-badge {
            width: 100% !important;
            max-width: 100% !important;
            min-width: 0 !important;
            box-sizing: border-box !important;
            overflow: hidden !important;
            padding: 2px 2px !important;
            gap: 1px !important;
        }

        .st-key-oldlook_pitch_surface .badge-cost,
        .st-key-oldlook_pitch_surface .badge-xp,
        .st-key-oldlook_bench_surface .badge-cost,
        .st-key-oldlook_bench_surface .badge-xp {
            min-width: 0 !important;
            max-width: 50% !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: clip !important;
            font-size: 0.43rem !important;
        }

        .st-key-oldlook_pitch_surface .player-name {
            font-size: 0.58rem !important;
        }
        .st-key-oldlook_pitch_surface .player-pos-team {
            font-size: 0.43rem !important;
        }

        .st-key-oldlook_bench_surface .player-name {
            font-size: 0.55rem !important;
        }
        .st-key-oldlook_bench_surface .player-pos-team {
            font-size: 0.41rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

POS_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

def goalkeeper_first_bench(bench):
    """Put the reserve goalkeeper first; preserve model outfield substitution priority."""
    return sorted(list(bench or []), key=lambda p: 0 if str(p.get("element_type")) == "1" else 1)


# Match the normal Team UI and the screenshot preview to the clean exported
# screenshot: no heavy surface drop-shadows, and bench cards should read the
# same as the pitch cards in both light and dark themes.
st.markdown(
    """
    <style>
    .st-key-oldlook_pitch_surface,
    .st-key-oldlook_bench_surface,
    .st-key-oldlook_pitch_surface > div,
    .st-key-oldlook_bench_surface > div,
    .st-key-oldlook_pitch_surface [data-testid="stVerticalBlock"],
    .st-key-oldlook_bench_surface [data-testid="stVerticalBlock"] {
        box-shadow: none !important;
        filter: none !important;
    }

    .st-key-oldlook_bench_surface .player-card-bench {
        box-shadow: none !important;
        filter: none !important;
    }

    /* Mobile only: Streamlit wraps each bench card in its own element/column
       container. The remaining shadow is coming from those wrappers rather
       than the card itself, so remove it only around bench cards. */
    @media (max-width: 640px) {
        .st-key-oldlook_bench_surface .player-card-bench,
        .st-key-oldlook_bench_surface .player-card-bench::before,
        .st-key-oldlook_bench_surface .player-card-bench::after,
        .st-key-oldlook_bench_surface [data-testid="stElementContainer"]:has(.player-card-bench),
        .st-key-oldlook_bench_surface [data-testid="stColumn"]:has(.player-card-bench),
        .st-key-oldlook_bench_surface [data-testid="stColumn"] > div:has(.player-card-bench) {
            box-shadow: none !important;
            filter: none !important;
            text-shadow: none !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if TEAM_SCREENSHOT_MODE:
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stExpander"],
        footer,
        .mobile-bottom-dock,
        .bottom-dock,
        [class*="bottom-dock"],
        [class*="mobile-bottom"] {
            display: none !important;
        }

        body > div[data-testid="stAppViewContainer"] div[style*="position: fixed"][style*="bottom: 0"] {
            display: none !important;
        }

        /* Exit control floats over the frame and does not consume vertical
           capture space. Chrome supports :has(), which Streamlit runs in. */
        [data-testid="stHorizontalBlock"]:has(.st-key-exit_team_screenshot_mode) {
            position: absolute !important;
            height: 0 !important;
            min-height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: visible !important;
            z-index: 1000 !important;
            width: 100% !important;
        }
        .st-key-exit_team_screenshot_mode {
            position: fixed !important;
            top: 0.8rem !important;
            right: 1.0rem !important;
            z-index: 1001 !important;
        }

        .st-key-capture_team_screenshot_mode {
            position: fixed !important;
            right: 1.0rem !important;
            bottom: 1.0rem !important;
            z-index: 1001 !important;
        }

        /* Streamlit Community Cloud adds a fixed "Manage app" control at the
           bottom-right on desktop. Keep Save Screenshot above that host chrome
           without changing mobile screenshot geometry. */
        @media (min-width: 761px) {
            .st-key-capture_team_screenshot_mode {
                bottom: 4.75rem !important;
            }
        }

        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        .main {
            /* Follow the active Streamlit theme:
               light mode stays light; dark mode becomes dark. */
            background: var(--background-color) !important;
        }

        [data-testid="stMainBlockContainer"] {
            max-width: 1120px !important;
            width: min(1120px, 94vw) !important;
            margin: 0.75rem auto 0.95rem auto !important;
            padding: 0 !important;
            background: transparent !important;
            border: 0 !important;
            border-radius: 0 !important;
            box-shadow: none !important;
            box-sizing: border-box !important;
            min-height: 0 !important;
            height: auto !important;
            flex: 0 0 auto !important;
            align-self: flex-start !important;
        }

        .st-key-team_capture_frame {
            width: 100% !important;
            margin: 0 auto !important;
            padding: 22px !important;
            /* Theme-aware screenshot canvas. This is the important fix:
               no hard-coded light background when Streamlit is in Dark mode. */
            background: var(--background-color) !important;
            border: 1px solid color-mix(
                in srgb,
                var(--text-color) 18%,
                transparent
            ) !important;
            border-radius: 22px !important;
            box-shadow:
                10px 10px 22px color-mix(
                    in srgb,
                    var(--text-color) 16%,
                    transparent
                ),
                -8px -8px 18px color-mix(
                    in srgb,
                    var(--background-color) 74%,
                    white 26%
                ) !important;
            box-sizing: border-box !important;
            min-height: 0 !important;
            height: auto !important;
            overflow: hidden !important;
        }

        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
            min-height: 0 !important;
            height: auto !important;
            flex: 0 0 auto !important;
        }

        [data-testid="stVerticalBlock"] {
            gap: 0.50rem !important;
        }

        /* In screenshot mode, give the real player cards breathing room
           without changing the optimizer or underlying Team-page structure. */
        .st-key-oldlook_pitch_surface .player-card {
            transform: scale(0.94) !important;
            transform-origin: center center !important;
        }

        .st-key-oldlook_pitch_surface [class*="st-key-spacedrow_"] {
            margin-top: 0.18rem !important;
            margin-bottom: 0.18rem !important;
        }

        /* Remove separators / leftover chrome from the clean capture frame. */
        [data-testid="stMainBlockContainer"] hr {
            display: none !important;
        }

        /* Give the status/caption breathing room below the points summary. */
        .st-key-team_summary_status {
            margin-top: 0.85rem !important;
            margin-bottom: 0.55rem !important;
        }

        /* Keep section headings visibly above their surfaces instead of
           visually merging into the pitch / bench borders. */
        .st-key-team_pitch_heading {
            margin-top: 0.35rem !important;
            margin-bottom: 0.55rem !important;
            padding-bottom: 0.12rem !important;
            position: relative !important;
            z-index: 3 !important;
        }

        .st-key-team_bench_heading {
            margin-top: 0.75rem !important;
            margin-bottom: 0.55rem !important;
            padding-bottom: 0.12rem !important;
            position: relative !important;
            z-index: 3 !important;
        }

        .st-key-team_pitch_heading h2,
        .st-key-team_bench_heading h2 {
            line-height: 1.22 !important;
            margin: 0 !important;
        }

        /* Desktop capture: fit the complete framed card into one normal
           browser viewport while keeping equal left/right margins. */
        @media (min-width: 1101px) {
            [data-testid="stMainBlockContainer"] {
                zoom: 0.86 !important;
                max-width: 1280px !important;
                width: min(1280px, 96vw) !important;
                margin: 0.35rem auto 0.45rem auto !important;
            }

            .st-key-team_capture_frame {
                padding: 24px !important;
            }

            .st-key-team_summary_status {
                margin-top: 0.55rem !important;
                margin-bottom: 0.35rem !important;
            }
            .st-key-team_pitch_heading {
                margin-top: 0.18rem !important;
                margin-bottom: 0.30rem !important;
            }
            .st-key-team_bench_heading {
                margin-top: 0.45rem !important;
                margin-bottom: 0.32rem !important;
            }
        }

        /* Desktop/tablet screenshot mode keeps the real UI at native scale. */
        @media (max-width: 1100px) and (min-width: 761px) {
            [data-testid="stMainBlockContainer"] {
                max-width: 980px !important;
                width: 96vw !important;
            }
            .st-key-team_capture_frame {
                padding: 20px !important;
            }
        }

        /* Mobile: preserve the app's real responsive cards, but give the
           screenshot frame equal side margins and clear section-title gaps. */
        @media (max-width: 760px) {
            [data-testid="stMainBlockContainer"] {
                width: calc(100% - 24px) !important;
                max-width: 420px !important;
                margin: 12px auto 18px auto !important;
                zoom: 1 !important;
                overflow: visible !important;
            }

            .st-key-team_capture_frame {
                /* Keep the screenshot border, but preserve almost the same usable
                   width as the normal mobile Team page. The previous 16px inset
                   made every st.columns card track materially narrower. */
                padding: 4px !important;
                border-radius: 18px !important;
            }

            [data-testid="stVerticalBlock"] {
                gap: 0.42rem !important;
            }

            .st-key-team_summary_status {
                margin-top: 0.72rem !important;
                margin-bottom: 0.60rem !important;
            }

            .st-key-team_pitch_heading {
                margin-top: 0.55rem !important;
                margin-bottom: 0.70rem !important;
                padding-bottom: 0.20rem !important;
            }

            .st-key-team_bench_heading {
                margin-top: 0.90rem !important;
                margin-bottom: 0.70rem !important;
                padding-bottom: 0.20rem !important;
            }

            .st-key-team_pitch_heading h2,
            .st-key-team_bench_heading h2 {
                line-height: 1.25 !important;
                margin: 0 !important;
            }

            /* Screenshot Mode deliberately reuses the SAME mobile card geometry
               as the normal Team page. No additional scaling/width overrides here. */
            .st-key-oldlook_pitch_surface .player-card,
            .st-key-oldlook_bench_surface .player-card-bench {
                transform: none !important;
            }

            /* The price and horizon xP must remain on one line inside the pill,
               exactly like the normal mobile Team cards. */
            .st-key-oldlook_pitch_surface .player-badge,
            .st-key-oldlook_bench_surface .player-badge {
                flex-wrap: nowrap !important;
                min-width: 0 !important;
                overflow: hidden !important;
            }
            .st-key-oldlook_pitch_surface .badge-cost,
            .st-key-oldlook_pitch_surface .badge-xp,
            .st-key-oldlook_bench_surface .badge-cost,
            .st-key-oldlook_bench_surface .badge-xp {
                white-space: nowrap !important;
                flex-shrink: 0 !important;
            }

            /* Keep the player surfaces from rising underneath the headings. */
            .st-key-team_visualiser_shell,
            .st-key-oldlook_pitch_surface,
            .st-key-oldlook_bench_surface {
                position: relative !important;
                z-index: 1 !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    shot_spacer, shot_col, exit_col = st.columns([6.6, 1.5, 1.9])
    with shot_col:
        if st.button(
            "📸 Save Screenshot",
            key="capture_team_screenshot_mode",
            width="content",
            help="Capture exactly the bordered Team frame as a PNG.",
        ):
            st.session_state["team_capture_requested"] = True
            st.rerun()

    with exit_col:
        if st.button(
            "✕ Exit Screenshot Mode",
            key="exit_team_screenshot_mode",
            width="content",
        ):
            st.session_state["team_capture_requested"] = False
            st.session_state["team_screenshot_mode"] = False
            # Screenshot Mode is presentation-only. Preserve the already-solved
            # squad and active horizon so entering/exiting it does not trigger
            # another expensive optimization. Horizon changes, squad imports,
            # and explicit squad edits already invalidate/rebuild state through
            # their own existing code paths.
            st.rerun()
else:
    st.title("⚽ Interactive Squad Builder & Optimizer")
    st.markdown(
        "Automated squad optimization using Mixed-Integer Linear Programming (MILP) "
        "balanced against budget, position, and multi-gameweek horizons."
    )

# Mobile-only final geometry tune.
# Keep the improved spacing from the latest version, but restore the previous
# card proportions and text sizes that were more readable.
st.markdown(
    """
    <style>
    @media (max-width: 640px) {
        /* Keep the improved pitch symmetry / row spacing. */
        .st-key-oldlook_pitch_surface {
            padding-top: 14px !important;
            padding-bottom: 24px !important;
        }

        .st-key-oldlook_pitch_surface [class*="st-key-spacedrow_gkp_"],
        .st-key-oldlook_pitch_surface [class*="st-key-spacedrow_def_"],
        .st-key-oldlook_pitch_surface [class*="st-key-spacedrow_mid_"] {
            padding-bottom: 10px !important;
            box-sizing: border-box !important;
        }

        .st-key-oldlook_pitch_surface [class*="st-key-spacedrow_fwd_"] {
            padding-bottom: 0 !important;
            box-sizing: border-box !important;
        }

        /* Restore the previous preferred row-specific card widths.
           This prevents the five MID cards from touching each other. */
        .st-key-oldlook_pitch_surface [class*="st-key-spacedrow_gkp_"] .player-card {
            width: 128% !important;
            max-width: 128% !important;
        }

        .st-key-oldlook_pitch_surface [class*="st-key-spacedrow_def_"] .player-card {
            width: 132% !important;
            max-width: 132% !important;
        }

        .st-key-oldlook_pitch_surface [class*="st-key-spacedrow_mid_"] .player-card {
            width: 114% !important;
            max-width: 114% !important;
        }

        .st-key-oldlook_pitch_surface [class*="st-key-spacedrow_fwd_"] .player-card {
            width: 128% !important;
            max-width: 128% !important;
        }

        .st-key-oldlook_pitch_surface [class*="st-key-spacedrow_"] .player-card {
            min-width: 0 !important;
            min-height: 54px !important;
            padding: 4px 4px !important;
            margin-left: auto !important;
            margin-right: auto !important;
            border-radius: 12px !important;
            box-sizing: border-box !important;
        }

        /* Restore the larger, more readable text. */
        .st-key-oldlook_pitch_surface .player-name {
            font-size: 0.58rem !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
        }

        .st-key-oldlook_pitch_surface [class*="st-key-spacedrow_mid_"] .player-name {
            font-size: 0.55rem !important;
        }

        /* Keep C / VC badges fully above the player name on mobile.
           The base team.css already centres them horizontally; only lift them
           a few pixels more so Mbeumo/Saka remain completely unobstructed. */
        .st-key-oldlook_pitch_surface .player-card .captain-marker,
        .st-key-oldlook_pitch_surface .player-card .vice-marker {
            top: -11px !important;
        }

        /* Keep enough clearance for the badge without wasting card space. */
        .st-key-oldlook_pitch_surface .player-card:has(.captain-marker),
        .st-key-oldlook_pitch_surface .player-card:has(.vice-marker) {
            padding-top: 9px !important;
        }

        .st-key-oldlook_pitch_surface .player-pos-team {
            font-size: 0.43rem !important;
        }

        /* Keep the latest bench spacing/centering, but remove excess white
           space inside each card and restore the previous readable text. */
        .st-key-oldlook_bench_surface [class*="st-key-spacedrow_bench_"] .player-card-bench {
            width: 126% !important;
            max-width: 126% !important;
            min-width: 0 !important;
            min-height: 58px !important;
            padding: 4px 4px !important;
            margin-left: auto !important;
            margin-right: auto !important;
            border-radius: 12px !important;
            box-sizing: border-box !important;
        }

        /* Bench name size adapts to the actual player-name length.
           Short names use the available white space; only genuinely long
           names step down enough to fit cleanly. */
        .st-key-oldlook_bench_surface .player-name {
            line-height: 1.04 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: normal !important;
            word-break: normal !important;
            min-height: 1.9em !important;
            display: block !important;
        }

        .st-key-oldlook_bench_surface .player-name.bench-name-short {
            font-size: 0.60rem !important;
        }

        .st-key-oldlook_bench_surface .player-name.bench-name-medium {
            font-size: 0.53rem !important;
        }

        .st-key-oldlook_bench_surface .player-name.bench-name-long {
            font-size: 0.48rem !important;
        }

        .st-key-oldlook_bench_surface .player-pos-team {
            font-size: 0.39rem !important;
        }

        .st-key-oldlook_pitch_surface .player-badge,
        .st-key-oldlook_bench_surface .player-badge {
            width: 100% !important;
            max-width: 100% !important;
            min-width: 0 !important;
            box-sizing: border-box !important;
            overflow: hidden !important;
            padding: 2px 3px !important;
            gap: 2px !important;
            border-radius: 8px !important;
        }

        .st-key-oldlook_pitch_surface .badge-cost,
        .st-key-oldlook_pitch_surface .badge-xp,
        .st-key-oldlook_bench_surface .badge-cost,
        .st-key-oldlook_bench_surface .badge-xp {
            min-width: 0 !important;
            max-width: 50% !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: clip !important;
            font-size: 0.43rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- HELPER FUNCTIONS FOR MILP OPTIMIZATION ---


def extract_gw_xp_map(p, target_gws, optimizer=False):
    """
    Extract individual predicted xP for every GW.

    Raw predicted_xp_by_gw is kept for UI/display.
    optimizer_xp_by_gw is used only for squad/lineup decisions when available.
    """
    by_gw_dict = (
        p.get('optimizer_xp_by_gw')
        if optimizer
        else p.get('predicted_xp_by_gw')
    ) or p.get('predicted_xp_by_gw', {}) or {}
    gw_xp_map = {}
    
    for gw in target_gws:
        gw_key = f"GW{gw}"
        val = None
        if isinstance(by_gw_dict, dict) and gw_key in by_gw_dict:
            val = by_gw_dict[gw_key]
        else:
            possible_keys = [f'gw{gw}_xp', f'gw_{gw}_xp', f'gameweek_{gw}_xp', f'gw{gw}_points']
            for k in possible_keys:
                if k in p and p[k] is not None:
                    val = p[k]
                    break

        if val is None:
            val = p.get('predicted_xP') or p.get('predicted_points') or p.get('xP') or 0.0

        try:
            gw_xp_map[gw_key] = max(0.0, float(val))
        except (ValueError, TypeError):
            gw_xp_map[gw_key] = 0.0

    return gw_xp_map

def extract_team_info(p, dynamic_team_map):
    team_name = p.get('team_name') or p.get('club') or p.get('team_short_name')
    if team_name and not str(team_name).isdigit():
        return str(team_name), str(team_name)

    team_id = p.get('team') or p.get('team_id') or p.get('team_code') or '1'
    str_team_id = str(team_id).strip()

    if str_team_id in dynamic_team_map:
        return str_team_id, dynamic_team_map[str_team_id]

    return str_team_id, "N/A"


FPL_API_BASE = "https://fantasy.premierleague.com/api"


def normalize_fpl_entry_id(value):
    """Return a positive integer FPL Entry ID, or None for invalid input."""
    try:
        entry_id = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return entry_id if entry_id > 0 else None


FPL_CHIP_NAME_MAP = {
    "bboost": "Bench Boost",
    "benchboost": "Bench Boost",
    "bench_boost": "Bench Boost",
    "3xc": "Triple Captain",
    "triplecaptain": "Triple Captain",
    "triple_captain": "Triple Captain",
    "freehit": "Free Hit",
    "free_hit": "Free Hit",
    "wildcard": "Wildcard",
}


def normalize_fpl_chip_name(value):
    """Map the public FPL API chip code to the Team-page planner label."""
    key = str(value or "").strip().lower().replace("-", "_").replace(" ", "")
    if key in FPL_CHIP_NAME_MAP:
        return FPL_CHIP_NAME_MAP[key]

    # Retry after removing underscores too, so harmless API/name formatting
    # differences do not stop a known chip from being recognized.
    compact = key.replace("_", "")
    return FPL_CHIP_NAME_MAP.get(compact)


def fetch_public_fpl_chip_history(entry_id):
    """
    Fetch chip usage from the public /entry/{id}/history/ endpoint.

    This is advisory import metadata only: failure to load chip history must never
    prevent the user's 15-player squad from loading.
    """
    entry_id = normalize_fpl_entry_id(entry_id)
    if entry_id is None:
        return None, "Invalid FPL Team ID / Entry ID."

    try:
        response = requests.get(
            f"{FPL_API_BASE}/entry/{entry_id}/history/",
            timeout=10,
        )
    except requests.RequestException as exc:
        return None, f"Could not load chip history: {exc}"

    if response.status_code != 200:
        return None, f"FPL chip-history API returned HTTP {response.status_code}."

    try:
        payload = response.json()
    except ValueError:
        return None, "FPL chip-history API returned an unreadable response."

    api_chips = payload.get("chips", []) if isinstance(payload, dict) else []
    usage = []

    for item in api_chips if isinstance(api_chips, list) else []:
        if not isinstance(item, dict):
            continue

        chip_name = normalize_fpl_chip_name(item.get("name"))
        if not chip_name:
            # Ignore chips the current planner does not model.
            continue

        try:
            gw = int(item.get("event"))
        except (TypeError, ValueError):
            continue

        if not (1 <= gw <= TOTAL_GAMEWEEKS):
            continue

        usage.append({
            "chip": chip_name,
            "gw": gw,
            "half": 1 if gw <= 19 else 2,
            "api_name": item.get("name"),
        })

    usage.sort(key=lambda row: (row["gw"], row["chip"]))

    used_first = sorted({
        row["chip"] for row in usage if row["half"] == 1
    })
    used_second = sorted({
        row["chip"] for row in usage if row["half"] == 2
    })

    return {
        "usage": usage,
        "used_first_half": used_first,
        "used_second_half": used_second,
    }, None


def _fpl_import_get_with_retry(url):
    """Fetch one public FPL resource; retry once for transient server failures.

    Inputs: an FPL API URL. Dependencies: requests and time (already imported).
    Effects: up to two read-only HTTP GETs, with a short bounded delay.
    Does not touch Streamlit session state, player selections, or screenshot code.
    """
    transient_statuses = {429, 500, 502, 503, 504}
    last_error = None
    for attempt in range(2):
        try:
            response = requests.get(url, timeout=10)
        except requests.RequestException as exc:
            last_error = str(exc)
            if attempt == 0:
                time.sleep(0.35)
                continue
            return None, last_error
        if response.status_code not in transient_statuses or attempt == 1:
            return response, None
        time.sleep(0.35)
    return None, last_error or "Unknown FPL network error"


def fetch_public_fpl_squad(entry_id, preferred_gw=None):
    """
    Load the latest publicly available 15-player FPL squad for an Entry ID.

    No FPL login, password, cookie or session token is used. Public picks are
    requested from /entry/{id}/event/{gw}/picks/. If the preferred/current GW
    has not become public yet, walk backwards until a valid published squad is
    found.

    Returns: (result_dict, error_message)
    """
    entry_id = normalize_fpl_entry_id(entry_id)
    if entry_id is None:
        return None, "Enter a valid positive FPL Team ID / Entry ID."

    # FPL ID import: the public profile is OPTIONAL metadata. Its endpoint can
    # temporarily return HTTP 503 while /event/<GW>/picks/ remains available.
    # Dependencies: requests + public FPL API only. Effects: network reads only;
    # this function does not mutate session state or the user's saved squad.
    # Never treat a failed profile request as a reason to discard valid picks.
    entry_data = {}
    profile_response, profile_error = _fpl_import_get_with_retry(
        f"{FPL_API_BASE}/entry/{entry_id}/"
    )
    if profile_response is not None:
        if profile_response.status_code == 404:
            return None, "That FPL Team ID / Entry ID was not found."
        if profile_response.status_code == 200:
            try:
                profile_data = profile_response.json()
                if isinstance(profile_data, dict):
                    entry_data = profile_data
            except ValueError:
                pass  # Picks are authoritative for the 15-player squad.

    # Chip usage is public manager-history metadata. Keep it separate from squad
    # retrieval so a temporary history-endpoint failure never blocks team import.
    chip_history, chip_history_error = fetch_public_fpl_chip_history(entry_id)

    # Start with the app's active prediction GW. Before its deadline, the public
    # picks endpoint will normally fail/not expose the squad, so we automatically
    # fall back to the latest earlier published GW.
    try:
        start_gw = int(preferred_gw) if preferred_gw is not None else TOTAL_GAMEWEEKS
    except (TypeError, ValueError):
        start_gw = TOTAL_GAMEWEEKS
    start_gw = max(1, min(TOTAL_GAMEWEEKS, start_gw))

    last_http_error = None

    for gw in range(start_gw, 0, -1):
        # A single transient 503 must not discard an otherwise available squad.
        # Request the preferred GW, then earlier published GWs as before.
        picks_response, picks_error = _fpl_import_get_with_retry(
            f"{FPL_API_BASE}/entry/{entry_id}/event/{gw}/picks/"
        )
        if picks_response is None:
            return None, (
                "FPL squad-picks service is temporarily unreachable. "
                "Your existing squad has not been changed. "
                f"Details: {picks_error}"
            )
        if picks_response.status_code in (429, 500, 502, 503, 504):
            return None, (
                f"FPL squad-picks service returned HTTP {picks_response.status_code} "
                "after a retry. Please try again later; your existing squad is unchanged."
            )
        if picks_response.status_code != 200:
            last_http_error = picks_response.status_code
            continue

        try:
            picks_data = picks_response.json()
        except ValueError:
            continue

        picks = picks_data.get("picks", []) if isinstance(picks_data, dict) else []
        element_ids = [
            p.get("element")
            for p in picks
            if isinstance(p, dict) and p.get("element") is not None
        ]

        # A legal FPL squad is exactly 15 unique players.
        unique_ids = list(dict.fromkeys(element_ids))
        if len(unique_ids) != 15:
            continue

        captain_id = next(
            (
                p.get("element")
                for p in picks
                if isinstance(p, dict) and p.get("is_captain")
            ),
            None,
        )
        vice_captain_id = next(
            (
                p.get("element")
                for p in picks
                if isinstance(p, dict) and p.get("is_vice_captain")
            ),
            None,
        )

        entry_history = (
            picks_data.get("entry_history", {})
            if isinstance(picks_data, dict)
            else {}
        )
        try:
            bank_m = float(entry_history.get("bank", 0) or 0) / 10.0
        except (TypeError, ValueError):
            bank_m = 0.0

        return {
            "entry_id": entry_id,
            "entry_name": entry_data.get("name") or "",
            "player_first_name": entry_data.get("player_first_name") or "",
            "player_last_name": entry_data.get("player_last_name") or "",
            "gameweek": gw,
            "element_ids": unique_ids,
            "captain_id": captain_id,
            "vice_captain_id": vice_captain_id,
            "bank_m": bank_m,
            "raw_picks": picks,
            "chip_history_loaded": isinstance(chip_history, dict),
            "chip_history_error": chip_history_error,
            "chip_usage": (
                list(chip_history.get("usage", []) or [])
                if isinstance(chip_history, dict)
                else []
            ),
            "used_chips_first_half": (
                list(chip_history.get("used_first_half", []) or [])
                if isinstance(chip_history, dict)
                else None
            ),
            "used_chips_second_half": (
                list(chip_history.get("used_second_half", []) or [])
                if isinstance(chip_history, dict)
                else None
            ),
        }, None

    if last_http_error is not None:
        return None, (
            "No publicly available 15-player squad was found for this entry yet. "
            "This can happen before the first deadline or when the FPL API has not "
            "published the latest picks."
        )

    return None, "No publicly available 15-player squad was found for this entry."


def clear_team_selector_widget_state():
    """
    Clear only Team-page selector widget values.

    This lets a newly imported FPL squad become the defaults on the next rerun
    without disturbing unrelated page/session state.
    """
    for key in list(st.session_state.keys()):
        if str(key).startswith("team_select_"):
            st.session_state.pop(key, None)


def apply_imported_fpl_squad(import_result, all_players):
    """
    Validate imported FPL element IDs against the current prediction pool and
    persist them through the EXISTING user-owned squad flow.
    """
    if not isinstance(import_result, dict):
        return False, "Imported FPL squad data is invalid."

    imported_ids = [
        pid for pid in (import_result.get("element_ids", []) or [])
        if pid is not None
    ]
    if len(imported_ids) != 15:
        return False, "The imported FPL squad does not contain exactly 15 players."

    available_by_id = {
        str(p.get("id")): p
        for p in (all_players or [])
        if p.get("id") is not None
    }
    missing = [pid for pid in imported_ids if str(pid) not in available_by_id]

    if missing:
        return False, (
            "The FPL squad was found, but one or more players are missing from "
            "the current prediction dataset. Run the normal data/prediction "
            "pipeline and try the import again."
        )

    # Reuse the exact same ownership state as a manually confirmed 15-man squad.
    st.session_state["team_squad_mode"] = "user"
    st.session_state["persisted_user_team_squad_ids"] = list(imported_ids)
    st.session_state["persisted_team_squad_ids"] = list(imported_ids)
    imported_bank_m = float(import_result.get("bank_m", 0.0) or 0.0)
    chip_history_loaded = bool(import_result.get("chip_history_loaded"))
    chip_usage = list(import_result.get("chip_usage", []) or [])
    used_first_half = import_result.get("used_chips_first_half")
    used_second_half = import_result.get("used_chips_second_half")

    st.session_state["fpl_import_info"] = {
        "entry_id": import_result.get("entry_id"),
        "entry_name": import_result.get("entry_name", ""),
        "gameweek": import_result.get("gameweek"),
        "captain_id": import_result.get("captain_id"),
        "vice_captain_id": import_result.get("vice_captain_id"),
        "bank_m": imported_bank_m,
        "element_ids": list(imported_ids),
        "chip_history_loaded": chip_history_loaded,
        "chip_history_error": import_result.get("chip_history_error"),
        "chip_usage": chip_usage,
        "used_chips_first_half": (
            list(used_first_half or []) if used_first_half is not None else None
        ),
        "used_chips_second_half": (
            list(used_second_half or []) if used_second_half is not None else None
        ),
    }

    # When the public chip-history endpoint succeeded, make its result the default
    # chip-availability state. The existing multiselect remains editable, so the
    # user can still correct anything manually if FPL changes its API semantics.
    #
    # If chip-history loading failed, preserve whatever the user had entered before
    # rather than silently replacing it with an empty list.
    if chip_history_loaded:
        st.session_state["chips_used_first_half"] = list(used_first_half or [])
        st.session_state["chips_used_second_half"] = list(used_second_half or [])

    # Force the existing horizon-change block to rebuild squad_data from these
    # 15 locked players on the next rerun.
    st.session_state.pop("active_gw_key", None)
    st.session_state.pop("squad_data", None)

    # Imported ownership invalidates prior manual/automatic planning state just
    # like confirming a different manually-built squad would.
    for key in (
        "chip_plan",
        "chip_opportunities",
        "chip_plan_range",
        "manual_chip_strategy",
        "manual_chip_strategy_signature",
        "custom_starting_xi",
        "custom_bench",
        "custom_lineup_active",
        "captaincy_choices",
    ):
        st.session_state.pop(key, None)

    clear_team_selector_widget_state()
    return True, None


def load_raw_data():
    """Load the latest prediction JSON on every Streamlit rerun.

    Do not cache this no-argument loader: fpl_predictions_latest.json is
    intentionally overwritten by the weekly pipeline, and a persistent cache
    makes the Team page disagree with the main app.
    """
    try:
        with open('fpl_predictions_latest.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return []

def load_all_players(raw_data, target_gws):
    """Normalizes player pool from raw json for selected range of gameweeks."""
    if not raw_data:
        return []

    dynamic_team_map = {}
    if isinstance(raw_data, dict) and 'teams' in raw_data:
        for t in raw_data['teams']:
            tid = t.get('id') or t.get('code')
            tname = t.get('name') or t.get('short_name')
            if tid is not None and tname:
                dynamic_team_map[str(tid)] = str(tname)

    player_iterable = raw_data
    if isinstance(raw_data, dict):
        player_iterable = raw_data.get('elements') or raw_data.get('players') or raw_data.get('predictions') or list(raw_data.values())

    players = []
    seen_ids = set()

    for p in player_iterable:
        if not isinstance(p, dict):
            continue

        pos_id = normalize_position(p)
        if pos_id is None:
            continue
            
        p_id = p.get('id') or p.get('web_name') or p.get('name')
        if p_id in seen_ids:
            continue
        seen_ids.add(p_id)

        team_id, team_name = extract_team_info(p, dynamic_team_map)
        gw_xp_map = extract_gw_xp_map(p, target_gws, optimizer=False)
        optimizer_gw_xp_map = extract_gw_xp_map(p, target_gws, optimizer=True)
        total_horizon_xp = sum(gw_xp_map.values())
        optimizer_horizon_xp = sum(optimizer_gw_xp_map.values())
        
        p_copy = dict(p)
        p_copy['id'] = p_id
        p_copy['web_name'] = p.get('web_name') or p.get('name') or 'Player'
        p_copy['element_type'] = pos_id
        p_copy['team_id'] = team_id
        p_copy['team_name'] = team_name
        p_copy['gw_xp_map'] = gw_xp_map
        p_copy['optimizer_gw_xp_map'] = optimizer_gw_xp_map
        p_copy['predicted_points'] = round(total_horizon_xp, 2)
        p_copy['optimizer_points'] = round(optimizer_horizon_xp, 2)
        p_copy['team_defensive_reliability'] = float(
            p.get('team_defensive_reliability', 1.0) or 1.0
        )
        p_copy['team_defensive_strength'] = float(
            p.get('team_defensive_strength', 3.0) or 3.0
        )
        p_copy['defensive_team_strength_by_gw'] = (
            p.get('defensive_team_strength_by_gw', {}) or {}
        )
        p_copy['team_defensive_quality_index'] = float(
            p.get('team_defensive_quality_index', 0.35) or 0.35
        )
        p_copy['historical_team_cs_rate'] = float(
            p.get('historical_team_cs_rate', 25.0) or 25.0
        )
        p_copy['historical_team_gc_per_match'] = float(
            p.get('historical_team_gc_per_match', 1.45) or 1.45
        )
        p_copy['now_cost'] = extract_cost(p)
        p_copy['status'] = p.get('status', 'a')
        p_copy['availability_multiplier'] = float(p.get('availability_multiplier', 1.0) or 0.0)
        p_copy['availability_label'] = p.get('availability_label', 'AVAILABLE')
        p_copy['availability_chance'] = p.get('availability_chance', 100.0)
        p_copy['news'] = p.get('news', '')
        players.append(p_copy)

    return players


def horizon_weights(target_gws):
    """
    Opening-squad horizon weighting.

    The Team page is an OPENING-SQUAD builder, not a transfer planner.
    Therefore, when the user explicitly selects GW1-GW19, later fixtures must
    still carry meaningful authority.

    Instead of setting an aggressive per-week decay, define how much the LAST
    selected GW should matter relative to the FIRST selected GW:

      1 GW      -> 100%
      2-3 GWs   -> ~96%
      4-5 GWs   -> ~92%
      6-10 GWs  -> ~84%
      11-19 GWs -> ~75%
      20+ GWs   -> ~70%

    The per-GW decay is derived from that endpoint retention. Weights are then
    normalized to mean 1.0 so the objective scale remains stable.

    Example:
      GW1-GW19: GW19 retains ~75% of GW1's weight, rather than collapsing to
      roughly one-sixth of GW1 under the previous aggressive decay.
    """
    gws = list(target_gws or [])
    if not gws:
        return {}

    horizon_len = len(gws)

    if horizon_len <= 1:
        return {f"GW{gws[0]}": 1.0}
    elif horizon_len <= 3:
        terminal_retention = 0.96
    elif horizon_len <= 5:
        terminal_retention = 0.92
    elif horizon_len <= 10:
        terminal_retention = 0.84
    elif horizon_len <= 19:
        terminal_retention = 0.75
    else:
        terminal_retention = 0.70

    per_gw_decay = terminal_retention ** (1.0 / float(horizon_len - 1))

    raw = [
        (gw, per_gw_decay ** i)
        for i, gw in enumerate(gws)
    ]

    mean_w = sum(w for _, w in raw) / len(raw)
    if mean_w <= 0:
        return {f"GW{gw}": 1.0 for gw in gws}

    return {
        f"GW{gw}": w / mean_w
        for gw, w in raw
    }



def get_player_team_strength_for_gw(player, gw):
    """
    Structural strength of the player's OWN team on the 1-5 FDR scale.

    generate_predictions.py exports this explicitly because the feature file's
    player-perspective FDR naming is intentionally non-obvious.
    """
    key = f"GW{gw}"
    strength_map = player.get('defensive_team_strength_by_gw', {}) or {}

    value = (
        strength_map.get(key)
        if isinstance(strength_map, dict)
        else None
    )

    if value is None:
        value = player.get('team_defensive_strength', 3.0)

    try:
        return max(1.0, min(5.0, float(value)))
    except (TypeError, ValueError):
        return 3.0


def defensive_horizon_scale(target_gws):
    """
    How much structural defensive ceiling should influence squad selection.

    One fixture should still be driven mainly by that fixture.
    As the horizon grows, repeatable team defensive quality matters more.

      1 GW   -> 0.00
      5 GWs -> ~0.33
      10 GWs-> ~0.75
      13+    -> 1.00
    """
    horizon_len = max(1, len(list(target_gws or [])))
    return max(0.0, min(1.0, (horizon_len - 1) / 12.0))


def defensive_quality_multiplier(player, gw, target_gws):
    """
    Decision-only long-horizon team-quality adjustment.

    For GKP/DEF:
      historical clean sheets + goals conceded carry the strongest structural
      importance because those positions receive 4 CS points.

    For MID:
      the same signal is applied at one-quarter strength because midfielders
      receive 1 clean-sheet point.

    FWD:
      no defensive-quality bonus is applied because forwards receive no clean-
      sheet points. Their team quality already reaches them through attacking xG,
      FDR and fixture context in generate_predictions.py.

    No club names are hardcoded.
    """
    pos = player.get('element_type')
    if pos not in (1, 2, 3):
        return 1.0

    scale = defensive_horizon_scale(target_gws)

    try:
        quality = float(player.get('team_defensive_quality_index', 0.50) or 0.50)
    except (TypeError, ValueError):
        quality = 0.50
    quality = max(0.0, min(1.0, quality))

    try:
        reliability = float(player.get('team_defensive_reliability', 0.80) or 0.80)
    except (TypeError, ValueError):
        reliability = 0.80
    reliability = max(0.65, min(1.0, reliability))

    # Convert quality around neutral 0.50 into a modest structural multiplier.
    # At a full long horizon:
    #   elite defence (~1.0) -> about +7%
    #   average (~0.5)       -> neutral
    #   weak (~0.1)          -> about -6%
    adjustment = (quality - 0.50) * 0.14 * scale

    # Low-evidence teams receive a small additional uncertainty discount.
    adjustment += (reliability - 0.85) * 0.05 * scale

    # MID gets only one CS point versus four for DEF/GKP.
    if pos == 3:
        adjustment *= 0.25

    return max(0.90, min(1.08, 1.0 + adjustment))


def team_defensive_profile(players, team_id, target_gws):
    """
    Team structural profile used by defensive-correlation control.
    Returns historical defensive quality (0-1) and evidence reliability.
    """
    defenders = [
        p for p in players
        if str(p.get('team_id')) == str(team_id)
        and p.get('element_type') in (1, 2)
    ]

    if not defenders:
        return 0.50, 1.0

    quality_values = []
    reliability_values = []

    for p in defenders:
        try:
            quality_values.append(
                max(
                    0.0,
                    min(
                        1.0,
                        float(p.get('team_defensive_quality_index', 0.50) or 0.50),
                    ),
                )
            )
        except (TypeError, ValueError):
            quality_values.append(0.50)

        try:
            reliability_values.append(
                max(
                    0.65,
                    min(
                        1.0,
                        float(p.get('team_defensive_reliability', 1.0) or 1.0),
                    ),
                )
            )
        except (TypeError, ValueError):
            reliability_values.append(1.0)

    avg_quality = sum(quality_values) / len(quality_values)
    avg_reliability = sum(reliability_values) / len(reliability_values)

    return avg_quality, avg_reliability


def bench_insurance_weight(player):
    """
    Small generic insurance value for a player while he is BENCHED.

    Starting xP is worth 100%.
    Bench xP is worth only a small fraction because bench players mainly provide
    autosub/rotation cover rather than direct weekly points.

    Backup goalkeepers receive less insurance value than outfield substitutes.
    """
    try:
        availability = float(player.get('availability_multiplier', 1.0) or 0.0)
    except (TypeError, ValueError):
        availability = 1.0

    availability = max(0.0, min(1.0, availability))
    pos = player.get('element_type')

    # Keep genuine autosub/rotation insurance, but do not let a strong expensive
    # player earn too much objective value merely by sitting on the bench.
    base = 0.005 if pos == 1 else 0.02
    return base * availability


def value_above_replacement(players):
    """
    Compute a light positional Value Above Replacement (VAR) tie-breaker.
    The primary objective remains usable XI xP; VAR only helps allocate budget
    more efficiently between near-equal solutions.
    """
    by_pos = {1: [], 2: [], 3: [], 4: []}
    for p in players:
        if p.get('element_type') in by_pos:
            by_pos[p['element_type']].append(p)

    replacement_by_pos = {}
    for pos, group in by_pos.items():
        if not group:
            replacement_by_pos[pos] = 0.0
            continue

        # Use a lower-quartile viable baseline rather than the absolute minimum,
        # which is often a non-playing player.
        pts = sorted(float(p.get('optimizer_points', p.get('predicted_points', 0.0)) or 0.0) for p in group)
        idx = max(0, min(len(pts) - 1, int(round((len(pts) - 1) * 0.30))))
        replacement_by_pos[pos] = pts[idx]

    vals = []
    for p in players:
        base = replacement_by_pos.get(p.get('element_type'), 0.0)
        vals.append(max(0.0, float(p.get('optimizer_points', p.get('predicted_points', 0.0)) or 0.0) - base))
    return np.array(vals, dtype=float)





# ==============================================================================
# CLOSE-CALL SECONDARY EVIDENCE — DECISION LAYER ONLY
# ==============================================================================
# Canonical xP stays untouched.  This bounded score is only used by Stage 2
# inside the raw-xP tolerance.  It rewards repeatable FPL returns, low blank
# frequency and secure minutes rather than one isolated haul.
CLOSE_CALL_SECONDARY_MAX_BONUS = 0.60
CLOSE_CALL_SECONDARY_MAX_PENALTY = -0.25

def close_call_secondary_bonus(player, base_xp, gw=None, target_gws=None):
    """Decision-only reliability adjustment for near-equal projections.

    Generic evidence used:
      * repeated 5+ point FPL returns across separate completed GWs;
      * blank frequency (<=2 points when the player appeared);
      * current form, with only a small bounded influence;
      * starts/minutes sample authority.

    The value may be mildly negative for a noisy small-sample profile.  It never
    changes predicted_xP and cannot operate outside the Stage-2 raw-xP floor.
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
    observed = 0
    returns_5 = 0
    blanks = 0
    attacking_returns = 0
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

    # Repeated attacking returns add a little extra evidence, but the first
    # return is deliberately ignored so one lucky event cannot drive selection.
    repeat_attack_signal = min(1.0, max(0, attacking_returns - 1) / 3.0)
    repeat_attack_bonus = 0.10 * authority * repeat_attack_signal

    try:
        form = max(0.0, float(player.get("form", 0.0) or 0.0))
    except (TypeError, ValueError):
        form = 0.0
    form_signal = max(-1.0, min(1.0, (form - base_xp) / 4.0))
    form_bonus = 0.08 * authority * form_signal

    # Sustained realised FPL output is confidence evidence, not a replacement for
    # xG/xA.  After several full appearances, a player repeatedly beating the
    # model mean gets a bounded close-call credit; one haul cannot earn much.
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

    # Long-horizon uncertainty: a 2-3 match live sample can be enough to identify
    # a role, but not enough to assume the same attacking level for 13 GWs.  Apply
    # a small decision-only uncertainty charge to thin samples; it disappears by
    # roughly five full matches and never changes canonical xP.
    if len(list(target_gws or [])) >= 8:
        if minutes < 270.0:
            value -= 0.16 * (1.0 - (minutes / 270.0))
        elif minutes < 450.0:
            value -= 0.06 * (1.0 - ((minutes - 270.0) / 180.0))

    # Current-season evidence is strongest for the near future.  It should not be
    # assumed to persist unchanged 10-13 Gameweeks ahead.  Keep full authority for
    # the first five forecast weeks, then shrink the decision-only evidence toward
    # neutral by 10% every two additional weeks.  Canonical xP is untouched.
    try:
        first_gw = min(int(x) for x in (target_gws or []) )
        forecast_distance = max(0, int(gw) - first_gw) if gw is not None else 0
    except (TypeError, ValueError):
        forecast_distance = 0
    if forecast_distance >= 5:
        decay_steps = (forecast_distance - 4) / 2.0
        evidence_authority = 0.90 ** decay_steps
        value *= max(0.45, evidence_authority)

    # For a 3-6 GW planning window, live evidence is unusually actionable: there
    # is enough runway for repeated form/role to matter, but not so much distance
    # that we should regress it heavily.  Strengthen ONLY this Stage-2 close-call
    # evidence; canonical xP and the Stage-1 floor remain unchanged.
    horizon_len = len(list(target_gws or []))
    if 3 <= horizon_len <= 6:
        value *= 1.20

    return max(
        CLOSE_CALL_SECONDARY_MAX_PENALTY,
        min(CLOSE_CALL_SECONDARY_MAX_BONUS, value),
    )


def horizon_fixture_robustness_adjustment(player, gw, target_gws):
    """Decision-only defensive fixture robustness; canonical xP is unchanged.

    Long-horizon totals can overrate DefCon-heavy defenders because 2 appearance
    points + DC can keep them near 4 xP even through fixtures where clean-sheet
    upside is genuinely poor.  Use the model's own projected opponent-xG profile
    and give extra weight to an immediately difficult cluster.  This acts only in
    Stage 2 and therefore cannot override a clearly superior raw projection.
    """
    if player.get('element_type') not in (1, 2):
        return 0.0

    target_gws = list(target_gws or [])
    if not target_gws:
        return 0.0

    xg_map = player.get('projected_opponent_xg_by_gw', {}) or {}
    fixtures = player.get('upcoming_fixtures', {}) or {}
    xgs = []
    fdrs = []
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
        front = xgs[: min(4, len(xgs))]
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
        front = fdrs[: min(4, len(fdrs))]
        front_red_share = sum(1 for v in front if v >= 4.0) / max(1, len(front))
        adjustment -= 0.10 * max(0.0, avg_fdr - 3.0)
        adjustment -= 0.12 * red_share
        adjustment -= 0.10 * front_red_share

    # In close calls, reward a genuinely strong defensive environment and
    # discount a defence whose clean-sheet ceiling stays low across the horizon.
    # This is deliberately small because CS probability is already inside raw xP.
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

# ==============================================================================
# LIVE ROLE RELIABILITY — TEAM OPTIMIZER ONLY
# ==============================================================================
ROLE_RELIABLE_MINUTES_PER_COMPLETED_GW = 65.0
ROLE_RELIABILITY_FLOOR = 0.68
ROLE_START_SHARE = 0.65
ROLE_MINUTES_SHARE = 0.35
ROLE_EVIDENCE_DECAY_PER_FUTURE_GW = 0.25
ROLE_EVIDENCE_MIN_FUTURE_WEIGHT = 0.10


def live_role_reliability_multiplier(player, gw, target_gws):
    """
    Decision-only role reliability for the Team optimizer.

    Why this exists:
      Early in a season, a player can still carry an attractive model xP from
      historical/preseason priors despite not playing in the live league data.
      For FPL squad selection that is risky: a £5.0m player with 0 minutes in
      GW1 should not automatically beat a similarly priced player who actually
      started and played 65+ minutes.

    Generic rule — NO player/team hardcoding:
      - infer how many league rounds should have been completed before the first
        optimized GW;
      - treat 65 minutes per completed GW plus starts as strong role evidence;
      - players meeting that evidence receive no penalty (1.00);
      - weak/no live role evidence receives a bounded decision-only shrinkage;
      - the evidence matters most for the immediate GW and fades over later GWs.

    This never changes:
      predicted_xP / displayed xP / prediction history / calibration.
    It only changes who the optimizer prefers when choosing the legal squad/XI.
    """
    target_gws = list(target_gws or [])
    if not target_gws:
        return 1.0

    first_gw = int(target_gws[0])

    # No live-season evidence exists before GW1.
    if first_gw <= 1:
        return 1.0

    # Approximate completed league opportunities before the optimization starts.
    # For GW2 this is exactly one completed GW, which is the current use case.
    completed_gws = max(1, first_gw - 1)

    try:
        live_minutes = max(0.0, float(player.get("minutes", 0.0) or 0.0))
    except (TypeError, ValueError):
        live_minutes = 0.0

    try:
        live_starts = max(0.0, float(player.get("starts", 0.0) or 0.0))
    except (TypeError, ValueError):
        live_starts = 0.0

    minute_target = ROLE_RELIABLE_MINUTES_PER_COMPLETED_GW * completed_gws
    start_target = float(completed_gws)

    minute_rate = min(1.0, live_minutes / max(minute_target, 1.0))
    start_rate = min(1.0, live_starts / max(start_target, 1.0))

    role_evidence = (
        ROLE_START_SHARE * start_rate
        + ROLE_MINUTES_SHARE * minute_rate
    )

    immediate_multiplier = (
        ROLE_RELIABILITY_FLOOR
        + (1.0 - ROLE_RELIABILITY_FLOOR) * role_evidence
    )

    # Current role evidence should strongly influence the next decision, but it
    # should not permanently punish a player several GWs into the future.
    future_distance = max(0, int(gw) - first_gw)
    evidence_weight = max(
        ROLE_EVIDENCE_MIN_FUTURE_WEIGHT,
        1.0 - ROLE_EVIDENCE_DECAY_PER_FUTURE_GW * future_distance,
    )

    return (
        1.0
        - evidence_weight * (1.0 - immediate_multiplier)
    )




# ==============================================================================
# LONG-HORIZON KEEPER + SQUAD FLEXIBILITY — DECISION LAYER ONLY
# ==============================================================================
# Goalkeepers are rarely transferred outside a Wildcard/Free Hit/injury event.
# For a short wildcard planning range such as GW6-GW10, assess the owned keeper
# pair through GW19 while leaving the outfield XI objective on the user's selected
# horizon.
KEEPER_PLANNING_END_GW = 19

# Future keeper weeks are a secondary objective only. They can break close calls,
# but cannot sacrifice more than the normal XI-primary tolerance.
KEEPER_FUTURE_WEEK_WEIGHT = 1.0

# Cheapest keeper pair within 1.0 xP of the absolute best GW6-GW19 rotation.
KEEPER_ROTATION_XP_TOLERANCE = 1.0
KEEPER_VALUE_HURDLE_XP_PER_M = 4.0
KEEPER_PLANNED_TRANSFER_COST_XP = 1.5

# Within the XI-primary tolerance, prefer cheaper squad structures because bank
# improves access to returning/form players without forcing a second transfer.
# £1.0m saved is worth 0.10 secondary objective points.
FUTURE_FLEXIBILITY_VALUE_PER_M = 0.02


def choose_keeper_backup(players):
    """Pick one minimum-price insurance goalkeeper only."""
    keepers = [
        p for p in players
        if p.get('element_type') == 1
        and p.get('id') is not None
        and p.get('now_cost') is not None
        and p.get('status') != 'i'
    ]
    if len(keepers) < 2:
        return None, {"status": "insufficient_keeper_pool"}

    def expected_mins(player):
        try:
            return max(
                0.0,
                min(90.0, float(player.get('expected_minutes', 0.0) or 0.0)),
            )
        except (TypeError, ValueError):
            return 0.0

    min_cost = min(float(p.get('now_cost', 9999)) for p in keepers)
    cheapest = [p for p in keepers if float(p.get('now_cost', 9999)) == min_cost]
    backup = max(
        cheapest,
        key=lambda p: (
            expected_mins(p),
            float(p.get('selected_by_percent', 0.0) or 0.0),
        ),
    )

    return backup.get('id'), {
        "status": "backup_selected",
        "backup_keeper": backup.get('web_name'),
        "backup_keeper_cost": round(min_cost / 10.0, 1),
    }


def evaluate_planned_keeper_switch(
    players,
    current_keeper,
    current_end_gw,
    end_gw=KEEPER_PLANNING_END_GW,
):
    """Audit one possible keeper transfer after the current planning horizon."""
    if not current_keeper:
        return {
            "planned_switch_gw": None,
            "planned_future_keeper": None,
            "planned_future_gain_xp": 0.0,
        }

    future_weeks = list(range(int(current_end_gw) + 1, int(end_gw) + 1))
    if not future_weeks:
        return {
            "planned_switch_gw": None,
            "planned_future_keeper": current_keeper.get('web_name'),
            "planned_future_gain_xp": 0.0,
        }

    def gw_xp(player, gw):
        key = f"GW{gw}"
        for field in ("optimizer_xp_by_gw", "predicted_xp_by_gw"):
            mapping = player.get(field, {}) or {}
            if isinstance(mapping, dict) and key in mapping:
                try:
                    return max(0.0, float(mapping[key]))
                except (TypeError, ValueError):
                    pass
        return 0.0

    def expected_mins(player):
        try:
            return max(
                0.0,
                min(90.0, float(player.get('expected_minutes', 0.0) or 0.0)),
            )
        except (TypeError, ValueError):
            return 0.0

    viable = [
        p for p in players
        if p.get('element_type') == 1
        and p.get('id') is not None
        and p.get('status') != 'i'
        and expected_mins(p) >= 75.0
    ]

    hold_xp = sum(gw_xp(current_keeper, gw) for gw in future_weeks)
    best = current_keeper
    best_gain = 0.0
    best_required = 0.0

    for candidate in viable:
        if candidate.get('id') == current_keeper.get('id'):
            continue

        candidate_xp = sum(gw_xp(candidate, gw) for gw in future_weeks)
        gain = candidate_xp - hold_xp
        price_delta = max(
            0.0,
            (
                float(candidate.get('now_cost', 0) or 0)
                - float(current_keeper.get('now_cost', 0) or 0)
            ) / 10.0,
        )
        required = (
            KEEPER_PLANNED_TRANSFER_COST_XP
            + price_delta * KEEPER_VALUE_HURDLE_XP_PER_M
        )

        if gain > best_gain and gain + 1e-9 >= required:
            best = candidate
            best_gain = gain
            best_required = required

    return {
        "planned_switch_gw": (
            int(current_end_gw) + 1
            if best.get('id') != current_keeper.get('id')
            else None
        ),
        "planned_future_keeper": best.get('web_name'),
        "planned_future_gain_xp": round(best_gain, 3),
        "planned_transfer_required_gain_xp": round(best_required, 3),
        "hold_future_xp": round(hold_xp, 3),
        "planned_future_xp": round(
            sum(gw_xp(best, gw) for gw in future_weeks),
            3,
        ),
    }

def prune_optimizer_player_pool(players, target_gws, preserve_ids=None):
    """Reduce the MILP candidate pool without changing the football model.

    The raw prediction JSON contains hundreds of deep reserves who cannot enter a
    rational £100m 15-man optimum but still multiply binary variables for every GW.
    Keep a broad, position-balanced frontier: high xP, high value, cheap playable
    enablers, strong live form, club coverage, and every explicitly preserved player.
    This is used only for multi-GW model-built squads; one-GW and fully locked squads
    remain exhaustive.
    """
    target_gws = list(target_gws or [])
    if len(target_gws) <= 1 or len(players) <= 220:
        return players

    preserve = {str(x).strip() for x in (preserve_ids or []) if str(x).strip()}
    selected = set()

    def ident(p):
        return str(p.get('id')).strip()

    for p in players:
        if ident(p) in preserve or str(p.get('web_name')).strip() in preserve:
            selected.add(ident(p))

    quotas = {1: 16, 2: 42, 3: 42, 4: 28}
    value_quotas = {1: 8, 2: 14, 3: 14, 4: 10}
    cheap_quotas = {1: 8, 2: 14, 3: 12, 4: 8}

    for pos in (1, 2, 3, 4):
        group = [p for p in players if int(p.get('element_type', 0) or 0) == pos]
        if not group:
            continue

        def horizon_xp(p):
            try:
                return float(p.get('predicted_points', 0.0) or 0.0)
            except (TypeError, ValueError):
                return 0.0

        def cost_m(p):
            try:
                return max(3.5, float(p.get('now_cost', 0.0) or 0.0) / 10.0)
            except (TypeError, ValueError):
                return 20.0

        ranked = sorted(group, key=horizon_xp, reverse=True)
        for p in ranked[:quotas[pos]]:
            selected.add(ident(p))

        value_ranked = sorted(
            group,
            key=lambda p: horizon_xp(p) / max(cost_m(p), 0.1),
            reverse=True,
        )
        for p in value_ranked[:value_quotas[pos]]:
            selected.add(ident(p))

        playable = []
        for p in group:
            try:
                mins = float(p.get('expected_minutes', 0.0) or 0.0)
            except (TypeError, ValueError):
                mins = 0.0
            if mins >= 60.0 and p.get('status') != 'i':
                playable.append(p)
        cheap_ranked = sorted(playable, key=lambda p: (cost_m(p), -horizon_xp(p)))
        for p in cheap_ranked[:cheap_quotas[pos]]:
            selected.add(ident(p))

        # Also retain a small set of true minimum-price dead/enabler options.
        # These can be strategically useful even with low expected minutes.
        floor_ranked = sorted(group, key=lambda p: (cost_m(p), -horizon_xp(p)))
        for p in floor_ranked[:6]:
            selected.add(ident(p))

        form_ranked = sorted(
            playable,
            key=lambda p: float(p.get('form', 0.0) or 0.0),
            reverse=True,
        )
        for p in form_ranked[:8]:
            selected.add(ident(p))

        # Preserve club coverage so the reduced pool cannot manufacture a false
        # max-three-per-club bottleneck.
        clubs = {}
        for p in playable:
            clubs.setdefault(str(p.get('team_id')), []).append(p)
        for club_group in clubs.values():
            for p in sorted(club_group, key=horizon_xp, reverse=True)[:2]:
                selected.add(ident(p))

    reduced = [p for p in players if ident(p) in selected]

    # Safety: only accept the reduction if all legal positional minima remain far
    # above the 2/5/5/3 squad requirements.
    counts = {pos: sum(1 for p in reduced if int(p.get('element_type', 0) or 0) == pos) for pos in (1,2,3,4)}
    if counts[1] < 8 or counts[2] < 20 or counts[3] < 20 or counts[4] < 12:
        return players
    return reduced


def solve_joint_squad_and_xi(players, target_gws, locked_player_ids=None, budget=1000, chip_schedule=None):
    """
    Joint MILP:
      - chooses the legal 15-player squad;
      - chooses a legal XI for every selected GW;
      - maximizes weighted usable XI xP;
      - optimizes one captain per selected GW as part of the MILP;
      - gives bench players only a small insurance value;
      - uses VAR and cost only as tiny tie-breakers.

    Returns a dict compatible with the existing Team page structure.
    """
    if locked_player_ids is None:
        locked_player_ids = []
    chip_schedule = {
        int(gw): str(chip)
        for gw, chip in (chip_schedule or {}).items()
        if chip
    }

    target_gws = list(target_gws or [])
    if not players or not target_gws:
        return None, "No players/Gameweeks available for optimization."

    n = len(players)
    g = len(target_gws)

    # A complete 15-player user-owned squad (manual or imported from an FPL
    # Entry ID) must be evaluated EXACTLY as owned.  Do not force the model's
    # preferred cheap backup goalkeeper into that squad: doing so can create a
    # 16th forced player and make an otherwise legal imported FPL squad
    # infeasible.
    locked_identity_set = {
        str(pid).strip()
        for pid in (locked_player_ids or [])
        if pid is not None and str(pid).strip()
    }
    complete_user_owned_squad = len(locked_identity_set) == 15

    backup_keeper_id = None
    keeper_pair_audit = {
        "status": (
            "user_owned_squad_preserved"
            if complete_user_owned_squad
            else "not_applied"
        )
    }
    if len(target_gws) > 1 and not complete_user_owned_squad:
        backup_keeper_id, keeper_pair_audit = choose_keeper_backup(players)

    # Multi-GW MILP speed: solve over the broad Pareto frontier rather than every
    # deep reserve in the raw API pool. Preserve locks and the chosen backup GK.
    _preserve_optimizer_ids = list(locked_identity_set)
    if backup_keeper_id is not None:
        _preserve_optimizer_ids.append(str(backup_keeper_id))
    if not complete_user_owned_squad:
        players = prune_optimizer_player_pool(
            players, target_gws, preserve_ids=_preserve_optimizer_ids
        )
    n = len(players)
    g = len(target_gws)

    # Extend keeper planning to GW19 for short multi-GW wildcard horizons.
    # Outfield selection/captaincy remains optimized only over target_gws.
    keeper_future_gws = []
    kg = len(keeper_future_gws)

    # Variables:
    # [ squad_i for i in n,
    #   starter_(gw,i) for gw in g for i in n,
    #   captain_(gw,i) for gw in g for i in n,
    #   keeper_start_(future_gw,i) for future keeper-only weeks ]
    #
    # Future keeper variables model the best rotating keeper from the owned pair
    # through GW19 without forcing the whole outfield squad onto that long horizon.
    starter_offset = n
    captain_offset = n + (g * n)
    keeper_future_offset = n + (2 * g * n)
    total_vars = n + (2 * g * n) + (kg * n)

    # Raw xP is retained for display/reporting.
    xp_by_gw = np.zeros((g, n), dtype=float)
    # Decision-only xP includes defensive reliability shrinkage.
    optimizer_xp_by_gw = np.zeros((g, n), dtype=float)

    for gi, gw in enumerate(target_gws):
        key = f"GW{gw}"
        for i, p in enumerate(players):
            raw_local = p.get('gw_xp_map', {}) or {}
            raw_source = p.get('predicted_xp_by_gw', {}) or {}
            opt_local = p.get('optimizer_gw_xp_map', {}) or {}
            opt_source = p.get('optimizer_xp_by_gw', {}) or {}

            raw_val = (
                raw_local.get(key)
                if isinstance(raw_local, dict) and key in raw_local
                else raw_source.get(key)
                if isinstance(raw_source, dict) and key in raw_source
                else p.get('predicted_points', 0.0)
            )
            opt_val = (
                opt_local.get(key)
                if isinstance(opt_local, dict) and key in opt_local
                else opt_source.get(key)
                if isinstance(opt_source, dict) and key in opt_source
                else raw_val
            )

            try:
                xp_by_gw[gi, i] = max(0.0, float(raw_val))
            except (TypeError, ValueError):
                xp_by_gw[gi, i] = 0.0

            try:
                optimizer_base = max(0.0, float(opt_val))
            except (TypeError, ValueError):
                optimizer_base = xp_by_gw[gi, i]

            # generate_predictions.py owns football/player xP. When upstream
            # optimizer_xp_by_gw is available, its defensive fixture/team treatment
            # has already been applied there, so Team.py must not apply a second
            # defensive-quality multiplier.
            #
            # Keep the Team-only live-role reliability layer because it is a
            # decision safeguard against stale/non-playing roles and does not alter
            # displayed prediction xP.
            has_upstream_optimizer = (
                (
                    isinstance(opt_local, dict)
                    and key in opt_local
                )
                or (
                    isinstance(opt_source, dict)
                    and key in opt_source
                )
            )

            defensive_fallback = (
                1.0
                if has_upstream_optimizer
                else defensive_quality_multiplier(p, gw, target_gws)
            )

            _decision_base = (
                optimizer_base
                * defensive_fallback
                * live_role_reliability_multiplier(p, gw, target_gws)
            )
            optimizer_xp_by_gw[gi, i] = (
                _decision_base
                + close_call_secondary_bonus(p, optimizer_base, gw=gw, target_gws=target_gws)
                + horizon_fixture_robustness_adjustment(p, gw, target_gws)
            )

    weights = horizon_weights(target_gws)

    # Keepers are evaluated across the full keeper-planning horizon, but their
    # total influence is normalized to one positional slot over the user's
    # selected horizon. This prevents 14 keeper weeks from overpowering five
    # outfield weeks while still choosing the pair on GW6-GW19 rotation value.
    selected_horizon_weight = max(
        1e-9,
        sum(float(weights.get(f"GW{gw}", 1.0)) for gw in target_gws),
    )
    keeper_planning_week_count = len(target_gws) + len(keeper_future_gws)
    keeper_week_weight = (
        selected_horizon_weight / keeper_planning_week_count
        if keeper_planning_week_count > 0
        else 1.0
    )

    weighted_xi_coeff = np.zeros(total_vars, dtype=float)
    # Stage 1 uses displayed/raw XI + captain xP. Stage 2 is allowed to use the
    # existing decision-only role/form/consistency evidence, but only inside a
    # bounded raw-xP close-call window. Stage 3 then handles bench/bank economics
    # inside a much tighter window so money-saving cannot undo a football upgrade.
    primary_xi_coeff = np.zeros(total_vars, dtype=float)
    performance_xi_coeff = np.zeros(total_vars, dtype=float)

    # ------------------------------------------------------------------
    # ROLE + CAPTAIN-AWARE OBJECTIVE
    #
    # Per player/per GW:
    #   benched  -> only bench_weight × xP contributes
    #   starter  -> full xP contributes
    #   captain  -> one ADDITIONAL copy of xP contributes
    #
    # Linear form:
    #   Squad_i   += bench_weight × xP
    #   Starter_i += (1 - bench_weight) × xP
    #   Captain_i += 1.0 × xP
    #
    # This makes the optimized squad maximize actual normal-captain FPL
    # expectation rather than base XI points alone.
    # ------------------------------------------------------------------
    for gi, gw in enumerate(target_gws):
        gw_w = weights.get(f"GW{gw}", 1.0)
        start = starter_offset + gi * n
        captain_start = captain_offset + gi * n
        planned_chip = chip_schedule.get(gw)

        for i, p in enumerate(players):
            xp_val = optimizer_xp_by_gw[gi, i]
            bench_w = bench_insurance_weight(p)
            if len(target_gws) == 1 and planned_chip != 'Bench Boost':
                # One-GW squad: preserve the XI + captain raw-xP optimum while
                # valuing usable automatic substitutes more than banked cash.
                # These weights act ONLY in the Stage-3 tie-break objective;
                # Stage 1 and Stage 2 still protect starting-XI quality.
                bench_w = (0.05 if p.get('element_type') == 1 else 0.14) * max(
                    0.0, min(1.0, float(p.get('availability_multiplier', 1.0) or 0.0))
                )

            # Outfield slots use the selected-horizon GW weight. Goalkeepers use
            # a normalized GW6-GW19 planning weight because managers rarely spend
            # routine free transfers changing a fit keeper.
            player_week_weight = (
                keeper_week_weight
                if p.get('element_type') == 1
                else gw_w
            )

            if planned_chip == 'Bench Boost':
                weighted_xi_coeff[i] += xp_val * player_week_weight
                primary_xi_coeff[i] += xp_by_gw[gi, i] * player_week_weight
                performance_xi_coeff[i] += xp_val * player_week_weight
            else:
                weighted_xi_coeff[i] += (
                    xp_val * player_week_weight * bench_w
                )
                weighted_xi_coeff[start + i] += (
                    xp_val * player_week_weight * (1.0 - bench_w)
                )
                primary_xi_coeff[start + i] += (
                    xp_by_gw[gi, i] * player_week_weight
                )
                performance_xi_coeff[start + i] += (
                    xp_val * player_week_weight
                )

            # Normal captaincy = one extra copy. Triple Captain = two extra
            # copies on top of the starter's normal points. Captaincy is primary.
            captain_multiplier = 2.0 if planned_chip == 'Triple Captain' else 1.0
            weighted_xi_coeff[captain_start + i] += (
                xp_val * gw_w * captain_multiplier
            )
            primary_xi_coeff[captain_start + i] += (
                xp_by_gw[gi, i] * gw_w * captain_multiplier
            )
            performance_xi_coeff[captain_start + i] += (
                xp_val * gw_w * captain_multiplier
            )

    # ------------------------------------------------------------------
    # LONG-HORIZON GOALKEEPER ROTATION
    # ------------------------------------------------------------------
    # These weeks are SECONDARY only. Stage 1 still maximizes the selected
    # GW6-GW10 (or user-selected) XI + captain objective. Stage 2 asks which
    # keeper pair is best to own through GW19 and chooses the better owned
    # goalkeeper in each future week.
    for kgi, gw in enumerate(keeper_future_gws):
        start = keeper_future_offset + kgi * n
        for i, p in enumerate(players):
            if p.get('element_type') != 1:
                continue

            key = f"GW{gw}"
            opt_map = p.get('optimizer_xp_by_gw', {}) or {}
            raw_map = p.get('predicted_xp_by_gw', {}) or {}
            value = (
                opt_map.get(key)
                if isinstance(opt_map, dict) and key in opt_map
                else raw_map.get(key)
                if isinstance(raw_map, dict) and key in raw_map
                else 0.0
            )
            try:
                value = max(0.0, float(value))
            except (TypeError, ValueError):
                value = 0.0

            weighted_xi_coeff[start + i] += (
                value * keeper_week_weight * KEEPER_FUTURE_WEEK_WEIGHT
            )
            primary_xi_coeff[start + i] += (
                value * keeper_week_weight
            )
            performance_xi_coeff[start + i] += (
                value * keeper_week_weight
            )

    # ------------------------------------------------------------------
    # BENCH BUDGET EFFICIENCY
    #
    # A fixed multi-GW squad can legitimately contain a £6m defender who is on
    # the GW4 bench if he starts often later in the horizon. What we want to
    # discourage is *money parked on the bench for most of the horizon*.
    #
    # Charge a small penalty only on spend above a cheap viable positional
    # baseline, then rebate that penalty in proportion to weighted GW starts.
    # Therefore:
    #   - starts essentially every selected GW -> penalty cancels;
    #   - rotates in regularly                -> partial penalty only;
    #   - expensive permanent bench player    -> full penalty.
    #
    # This is decision-only and never changes displayed player xP.
    # ------------------------------------------------------------------
    cost = np.array([float(p.get('now_cost', 0) or 0) for p in players], dtype=float)
    total_horizon_weight = max(
        1e-9,
        sum(float(weights.get(f"GW{gw}", 1.0)) for gw in target_gws),
    )
    cheap_baseline_m = {1: 4.0, 2: 4.0, 3: 4.5, 4: 4.5}
    bench_budget_penalty_per_m = 0.60

    for i, p in enumerate(players):
        pos = int(p.get('element_type', 0) or 0)
        cost_m = cost[i] / 10.0
        excess_cost_m = max(0.0, cost_m - cheap_baseline_m.get(pos, 4.5))
        full_bench_cost_penalty = bench_budget_penalty_per_m * excess_cost_m

        if full_bench_cost_penalty <= 0:
            continue

        # Squad selection pays the full "luxury reserve" cost first.
        weighted_xi_coeff[i] -= full_bench_cost_penalty

        # Every weighted start earns back its proportional share.
        for gi, gw in enumerate(target_gws):
            gw_w = float(weights.get(f"GW{gw}", 1.0))
            start = starter_offset + gi * n
            weighted_xi_coeff[start + i] += (
                full_bench_cost_penalty * (gw_w / total_horizon_weight)
            )

    # ------------------------------------------------------------------
    # XI-FIRST BUDGET CONCENTRATION — MULTI-GW DECISION LAYER
    # ------------------------------------------------------------------
    # A fixed 15-man squad can gain a tiny theoretical xP edge by spreading
    # budget across several rotating players.  In practice, that can leave a
    # stronger weekly starter unfunded while expensive assets sit out selected
    # weeks.  Penalise only the money ABOVE a cheap viable positional floor for
    # every weighted bench-week.  Minimum-price/dead bench slots are therefore
    # intentionally unpenalised.
    #
    # This is generic, position-aware and decision-only:
    #   - no player/team/formation hardcoding;
    #   - a player who starts every selected GW pays no concentration penalty;
    #   - a £6m+ rotation asset pays more than a £4.0-4.5m bench enabler;
    #   - Stage 1 still protects raw XI + captain xP with an explicit floor.
    # ------------------------------------------------------------------
    if len(target_gws) > 1:
        core_bench_penalty_per_m_per_week = 1.10

        for i, p in enumerate(players):
            pos = int(p.get('element_type', 0) or 0)
            cost_m = cost[i] / 10.0
            excess_cost_m = max(
                0.0,
                cost_m - cheap_baseline_m.get(pos, 4.5),
            )
            if excess_cost_m <= 0.0:
                continue

            per_week_penalty = (
                core_bench_penalty_per_m_per_week * excess_cost_m
            )

            # Owning the player pays the reserve/opportunity-cost charge.
            performance_xi_coeff[i] -= (
                per_week_penalty * total_horizon_weight
            )

            # Every week he starts earns that week's charge back in full.
            for gi, gw in enumerate(target_gws):
                gw_w = float(weights.get(f"GW{gw}", 1.0))
                start = starter_offset + gi * n
                performance_xi_coeff[start + i] += (
                    per_week_penalty * gw_w
                )

    # ------------------------------------------------------------------
    # CLUB-SLOT OPPORTUNITY COST — GKP ONLY, STAGE 2
    # ------------------------------------------------------------------
    # A goalkeeper can be individually excellent yet consume the third slot of
    # a club with three unusually strong outfield options.  Max-3-per-club is
    # already enforced by the MILP; this small close-call charge makes the
    # *opportunity cost* explicit when an alternative keeper is nearly equal.
    # No club/player names are hard-coded.
    if len(target_gws) > 1:
        team_third_outfield_avg = {}
        for team in teams if 'teams' in locals() else sorted(set(str(p.get('team_id')) for p in players)):
            candidates = []
            for p in players:
                if str(p.get('team_id')) != str(team) or p.get('element_type') == 1:
                    continue
                try:
                    mins = float(p.get('expected_minutes', 0.0) or 0.0)
                except (TypeError, ValueError):
                    mins = 0.0
                if mins < 60.0:
                    continue
                avg = float(p.get('optimizer_points', p.get('predicted_points', 0.0)) or 0.0) / max(1, len(target_gws))
                candidates.append(avg)
            candidates.sort(reverse=True)
            team_third_outfield_avg[str(team)] = candidates[2] if len(candidates) >= 3 else 0.0

        for i, p in enumerate(players):
            if p.get('element_type') != 1:
                continue
            third_avg = team_third_outfield_avg.get(str(p.get('team_id')), 0.0)
            # Only activate when the third outfield option itself projects like a
            # credible recurring starter.  The cap keeps this strictly close-call.
            slot_pressure = max(0.0, third_avg - 4.0)
            performance_xi_coeff[i] -= min(3.00, slot_pressure * 10.0)

    # Cheap autosub defender quality — Stage 3 only.  When two squad structures
    # are already virtually tied, prefer a low-cost, secure-minute defender with
    # repeatable defensive-contribution volume over a similarly priced low-floor
    # placeholder.  This rewards the Thomas/Egan/Mendy/O'Shea *type* generically;
    # no player or club is hard-coded and starting-XI xP remains primary.
    if len(target_gws) > 1:
        for i, p in enumerate(players):
            if p.get('element_type') != 2:
                continue
            try:
                cost_m = float(p.get('now_cost', 0.0) or 0.0) / 10.0
                mins = float(p.get('expected_minutes', 0.0) or 0.0)
                dc90 = float(p.get('current_dc_per_90', p.get('predicted_dc_per_90', 0.0)) or 0.0)
                dc_xp = float(p.get('predicted_dc_xP', 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if cost_m > 4.5 or mins < 65.0:
                continue
            dc_signal = max(0.0, min(1.0, (dc90 - 6.0) / 7.0))
            dc_xp_signal = max(0.0, min(1.0, dc_xp / 0.75))
            weighted_xi_coeff[i] += 0.18 * (0.65 * dc_signal + 0.35 * dc_xp_signal)

    # Secondary tie-breakers.
    var = value_above_replacement(players)
    weighted_xi_coeff[:n] += var * 0.003

    # Bank is allowed and useful. Within the tiny Stage-1 XI tolerance, reward a
    # cheaper 15-man structure so future returning/form players are easier to
    # reach with one transfer instead of forcing a second funding transfer.
    if len(target_gws) > 1:
        weighted_xi_coeff[:n] -= (
            (cost / 10.0) * FUTURE_FLEXIBILITY_VALUE_PER_M
        )

    rows = []
    lbs = []
    ubs = []

    def add_row(coeff, lb, ub):
        # The joint squad + weekly-XI model is extremely sparse: most
        # constraints touch only a handful of the thousands of binary variables.
        # Convert each row immediately so GW1-19 does not retain thousands of
        # dense all-zero arrays in memory.
        rows.append(csr_matrix(np.asarray(coeff, dtype=float).reshape(1, -1)))
        lbs.append(lb)
        ubs.append(ub)

    # Squad constraints.
    squad_slice = slice(0, n)
    pos_masks = {
        1: np.array([1.0 if p.get('element_type') == 1 else 0.0 for p in players]),
        2: np.array([1.0 if p.get('element_type') == 2 else 0.0 for p in players]),
        3: np.array([1.0 if p.get('element_type') == 3 else 0.0 for p in players]),
        4: np.array([1.0 if p.get('element_type') == 4 else 0.0 for p in players]),
    }

    coeff = np.zeros(total_vars); coeff[squad_slice] = 1.0
    add_row(coeff, 15, 15)

    for pos, required in [(1,2),(2,5),(3,5),(4,3)]:
        coeff = np.zeros(total_vars); coeff[squad_slice] = pos_masks[pos]
        add_row(coeff, required, required)

    # Keeper architecture:
    # one minimum-price backup is fixed; the MAIN goalkeeper is selected by the
    # full 15-man optimization, so his extra cost is compared with every possible
    # outfield use of that budget rather than an arbitrary keeper-only hurdle.
    if backup_keeper_id is not None:
        for i, p in enumerate(players):
            if p.get('element_type') != 1:
                continue

            if p.get('id') == backup_keeper_id:
                coeff = np.zeros(total_vars)
                coeff[i] = 1.0
                add_row(coeff, 1.0, 1.0)
                continue

            try:
                keeper_expected_minutes = max(
                    0.0,
                    min(90.0, float(p.get('expected_minutes', 0.0) or 0.0)),
                )
            except (TypeError, ValueError):
                keeper_expected_minutes = 0.0

            if keeper_expected_minutes < 70.0 or p.get('status') == 'i':
                coeff = np.zeros(total_vars)
                coeff[i] = 1.0
                add_row(coeff, 0.0, 0.0)

    coeff = np.zeros(total_vars); coeff[squad_slice] = cost
    add_row(coeff, 0, budget)

    teams = sorted(set(str(p.get('team_id')) for p in players))
    for team in teams:
        mask = np.array([1.0 if str(p.get('team_id')) == team else 0.0 for p in players])
        coeff = np.zeros(total_vars); coeff[squad_slice] = mask
        add_row(coeff, 0, 3)

    # --------------------------------------------------------------
    # DEFENSIVE CORRELATION CONTROL
    #
    # One cheap defender from a weak/uncertain defence can be a rational
    # enabler. Two defensive slots tied to the same low-ceiling defence is a
    # different risk, especially across a multi-GW planning horizon.
    #
    # This is generic: no promoted team or club name is hardcoded.
    # --------------------------------------------------------------
    horizon_len = len(target_gws)

    if horizon_len >= 4:
        for team in teams:
            avg_strength, avg_reliability = team_defensive_profile(
                players,
                team,
                target_gws,
            )

            # Use the actual horizon clean-sheet environment as the decisive
            # concentration test.  This allows doubles from genuinely strong
            # defences while preventing two slots being tied to a defence with a
            # low CS ceiling and a cluster of red fixtures.
            team_defs = [
                p for p in players
                if str(p.get('team_id')) == str(team)
                and p.get('element_type') in (1, 2)
            ]
            cs_values = []
            fdr_values = []
            if team_defs:
                ref = team_defs[0]
                cs_map = ref.get('fixture_cs_prob_by_gw', {}) or {}
                fixtures = ref.get('upcoming_fixtures', {}) or {}
                for target_gw in target_gws:
                    key = f"GW{target_gw}"
                    try:
                        cs_values.append(float(cs_map.get(key)))
                    except (TypeError, ValueError):
                        pass
                    info = fixtures.get(key, {}) if isinstance(fixtures, dict) else {}
                    try:
                        fdr_values.append(float(info.get('team_fdr', 3.0) or 3.0))
                    except (TypeError, ValueError):
                        fdr_values.append(3.0)

            avg_cs = (sum(cs_values) / len(cs_values)) if cs_values else 40.0
            red_count = sum(1 for v in fdr_values if v >= 4.0)
            red_share = red_count / max(1, len(fdr_values))

            low_ceiling_defence = (
                avg_cs < 35.0
                and (red_count >= 2 or red_share >= 0.25)
            )

            if not low_ceiling_defence:
                continue

            defensive_mask = np.array([
                1.0
                if (
                    str(p.get('team_id')) == team
                    and p.get('element_type') in (1, 2)
                )
                else 0.0
                for p in players
            ])

            # At most one GKP/DEF from a low-ceiling defence by default.
            #
            # IMPORTANT: manual locks are explicit user requirements. If the user
            # locks two defensive assets from the same team (e.g. GK + DEF), this
            # diversification safeguard must NOT make the MILP infeasible.
            locked_set_preview = {
                str(pid).strip()
                for pid in (locked_player_ids or [])
                if pid is not None and str(pid).strip()
            }
            locked_defensive_count = sum(
                1
                for p in players
                if (
                    str(p.get('team_id')) == team
                    and p.get('element_type') in (1, 2)
                    and (
                        str(p.get('id')).strip() in locked_set_preview
                        or str(p.get('web_name')).strip() in locked_set_preview
                    )
                )
            )

            defensive_cap = max(1, locked_defensive_count)

            coeff = np.zeros(total_vars)
            coeff[squad_slice] = defensive_mask
            add_row(coeff, 0, defensive_cap)

    # Lock players into squad.
    # Compare IDs as strings because FPL API element IDs and prediction JSON IDs
    # can arrive as int/string representations of the same value.
    locked_set = {
        str(pid).strip()
        for pid in (locked_player_ids or [])
        if pid is not None and str(pid).strip()
    }
    lower_bounds = np.zeros(total_vars, dtype=float)
    upper_bounds = np.ones(total_vars, dtype=float)

    # Generic club-slot opportunity-cost guard for goalkeepers.  Evaluate the
    # selected horizon directly from the GW maps (rather than a cached aggregate)
    # so a premium keeper cannot quietly consume the third club slot when a
    # near-equal keeper from another club unlocks a materially stronger outfielder.
    keeper_slot_blocked_ids = set()
    if len(target_gws) > 1 and not complete_user_owned_squad:
        keeper_candidates = [p for p in players if p.get('element_type') == 1]

        def _horizon_avg_xp(p):
            vals = []
            raw = p.get('gw_xp_map', {}) or p.get('predicted_xp_by_gw', {}) or {}
            for _gw in target_gws:
                try:
                    vals.append(float(raw.get(f"GW{_gw}", 0.0) or 0.0))
                except (TypeError, ValueError):
                    vals.append(0.0)
            return sum(vals) / max(1, len(vals))

        def _club_key(p):
            return str(p.get('team_id') or p.get('team_name') or '').strip().lower()

        keeper_avg = {str(p.get('id')): _horizon_avg_xp(p) for p in keeper_candidates}
        for keeper in keeper_candidates:
            team = _club_key(keeper)
            outfield_options = []
            for candidate in players:
                if _club_key(candidate) != team or candidate.get('element_type') == 1:
                    continue
                try:
                    mins = float(candidate.get('expected_minutes', 0.0) or 0.0)
                    cost_m = float(candidate.get('now_cost', 0.0) or 0.0) / 10.0
                except (TypeError, ValueError):
                    mins, cost_m = 0.0, 20.0
                if mins < 60.0:
                    continue
                avg = _horizon_avg_xp(candidate)
                outfield_options.append((avg, cost_m, candidate))
            outfield_options.sort(key=lambda x: x[0], reverse=True)
            if len(outfield_options) < 3 or outfield_options[2][0] < 4.10:
                continue

            # Opportunity cost must also be economically meaningful.  A costly
            # third outfielder with only moderate xP is not the same as a strong
            # value starter being blocked by the goalkeeper club slot.
            third_avg, third_cost_m, _third_player = outfield_options[2]
            third_value_utility = third_avg - (0.25 * third_cost_m)
            if third_value_utility < 2.65:
                continue

            other_keeper_avgs = [
                keeper_avg.get(str(other.get('id')), 0.0)
                for other in keeper_candidates
                if _club_key(other) != team
                and float(other.get('expected_minutes', 0.0) or 0.0) >= 70.0
                and other.get('status') != 'i'
            ]
            if not other_keeper_avgs:
                continue
            best_other = max(other_keeper_avgs)
            this_keeper = keeper_avg.get(str(keeper.get('id')), 0.0)

            # A <=0.30 xP/GW keeper edge is a close call if the club's third
            # outfielder itself projects as a recurring starter.  Leave that slot
            # available and let the joint MILP compare the complete combinations.
            if this_keeper <= best_other + 0.30:
                keeper_slot_blocked_ids.add(str(keeper.get('id')))

    represented_gws = target_gws
    single_gw_mode = len(represented_gws) == 1

    for i, p in enumerate(players):
        player_is_locked = (
            str(p.get('id')).strip() in locked_set
            or str(p.get('web_name')).strip() in locked_set
        )

        if (
            str(p.get('id')).strip() in keeper_slot_blocked_ids
            and not player_is_locked
        ):
            upper_bounds[i] = 0.0

        # For a complete imported/user-owned 15-man squad, availability affects
        # XI choice/xP but must NOT remove the player from ownership.  Otherwise
        # loading a real squad containing one injured/suspended player silently
        # changes the squad or makes the locked solve infeasible.
        if (
            single_gw_mode
            and float(p.get('availability_multiplier', 1.0) or 0.0) <= 0.0
            and not (complete_user_owned_squad and player_is_locked)
        ):
            upper_bounds[i] = 0.0

        if player_is_locked and upper_bounds[i] > 0.0:
            lower_bounds[i] = 1.0

    # GW-specific XI + captain constraints.
    for gi, gw in enumerate(target_gws):
        start = starter_offset + gi * n
        end = start + n
        captain_start = captain_offset + gi * n
        captain_end = captain_start + n

        # Exactly 11 starters.
        coeff = np.zeros(total_vars); coeff[start:end] = 1.0
        add_row(coeff, 11, 11)

        # Exactly 1 GK.
        coeff = np.zeros(total_vars); coeff[start:end] = pos_masks[1]
        add_row(coeff, 1, 1)

        # Legal formation bounds.
        coeff = np.zeros(total_vars); coeff[start:end] = pos_masks[2]
        add_row(coeff, 3, 5)

        coeff = np.zeros(total_vars); coeff[start:end] = pos_masks[3]
        add_row(coeff, 2, 5)

        coeff = np.zeros(total_vars); coeff[start:end] = pos_masks[4]
        add_row(coeff, 1, 3)

        # Exactly one captain each GW.
        coeff = np.zeros(total_vars); coeff[captain_start:captain_end] = 1.0
        add_row(coeff, 1, 1)

        for i in range(n):
            # Starter_i <= Squad_i
            coeff = np.zeros(total_vars)
            coeff[start + i] = 1.0
            coeff[i] = -1.0
            add_row(coeff, -np.inf, 0.0)

            # Captain_i <= Starter_i
            coeff = np.zeros(total_vars)
            coeff[captain_start + i] = 1.0
            coeff[start + i] = -1.0
            add_row(coeff, -np.inf, 0.0)

    # Future keeper-only weeks: exactly one owned goalkeeper is selected.
    # Non-goalkeepers are explicitly disabled for these variables.
    for kgi, gw in enumerate(keeper_future_gws):
        start = keeper_future_offset + kgi * n
        end = start + n

        coeff = np.zeros(total_vars)
        coeff[start:end] = pos_masks[1]
        add_row(coeff, 1, 1)

        for i, p in enumerate(players):
            if p.get('element_type') != 1:
                upper_bounds[start + i] = 0.0
                continue

            # future_keeper_start_i <= Squad_i
            coeff = np.zeros(total_vars)
            coeff[start + i] = 1.0
            coeff[i] = -1.0
            add_row(coeff, -np.inf, 0.0)

    # Keep the joint MILP sparse. This preserves the exact optimization model
    # while substantially reducing the dense matrix build/memory cost on long
    # horizons such as GW1-GW19.
    A = sparse_vstack(rows, format="csr")
    constraints = LinearConstraint(A, np.array(lbs), np.array(ubs))
    bounds = Bounds(lower_bounds, upper_bounds)
    integrality = np.ones(total_vars)

    # ------------------------------------------------------------------
    # THREE-STAGE LEXICOGRAPHIC OPTIMIZATION
    # ------------------------------------------------------------------
    # Stage 1: maximize visible/raw XI + captain xP.
    # Stage 2: inside a bounded multi-GW robustness window, use the
    # existing decision evidence (role reliability, live form and repeated
    # returns) to decide between similarly projected players. This is where a
    # sustained performer can beat a near-equal raw-xP alternative.
    # Stage 3: bench/bank economics are allowed only inside a much tighter
    # window, so saving money cannot undo the football decision from Stage 2.
    # Horizon-sensitive close-call policy. A one-GW horizon is effectively a
    # Free Hit / best-team-for-this-week problem, so raw fixture-specific xP
    # must dominate and form/consistency may only break near-identical calls.
    # Multi-GW horizons can accept a small amount of theoretical rotation xP
    # when that buys a materially stronger, more stable core XI.  The Stage-1
    # raw-xP floor still caps the sacrifice, so this cannot override a clearly
    # superior football projection.
    single_gw_free_hit_mode = len(target_gws) == 1
    if single_gw_free_hit_mode:
        PERFORMANCE_CLOSE_CALL_TOLERANCE_PER_GW = 0.05
    elif len(target_gws) >= 8:
        # Deep-horizon raw xP is inherently less certain because today's form,
        # role and team strength cannot be assumed unchanged 8-13 weeks ahead.
        # Give Stage 2 a slightly wider robustness window there, while canonical
        # xP remains the hard Stage-1 reference and still limits the sacrifice.
        PERFORMANCE_CLOSE_CALL_TOLERANCE_PER_GW = 0.50
    else:
        PERFORMANCE_CLOSE_CALL_TOLERANCE_PER_GW = 0.30
    BUDGET_TIEBREAK_TOLERANCE_PER_GW = (
        0.01 if single_gw_free_hit_mode else 0.02
    )

    _milp_options = {"presolve": True, "mip_rel_gap": 0.0005}
    primary_res = milp(
        c=-primary_xi_coeff,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options=_milp_options,
    )

    if not primary_res.success or primary_res.x is None:
        return None, (
            "No legal squad could be found for the selected locks and horizon. "
            "Check budget, position limits, max-3-per-team, and player availability."
        )

    primary_optimum = float(np.dot(primary_xi_coeff, primary_res.x))
    performance_close_call = (
        PERFORMANCE_CLOSE_CALL_TOLERANCE_PER_GW * total_horizon_weight
    )

    # Stage 2: performance evidence may only operate inside the raw-xP close-call
    # band. It cannot rescue a clearly inferior football projection.
    primary_floor_row = csr_matrix(primary_xi_coeff.reshape(1, -1))
    A_stage2 = sparse_vstack([A, primary_floor_row], format="csr")
    constraints_stage2 = LinearConstraint(
        A_stage2,
        np.append(np.array(lbs), primary_optimum - performance_close_call),
        np.append(np.array(ubs), np.inf),
    )

    performance_res = milp(
        c=-performance_xi_coeff,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints_stage2,
        options=_milp_options,
    )

    if not performance_res.success or performance_res.x is None:
        performance_res = primary_res

    performance_optimum = float(
        np.dot(performance_xi_coeff, performance_res.x)
    )
    performance_raw_score = float(
        np.dot(primary_xi_coeff, performance_res.x)
    )
    budget_tolerance = BUDGET_TIEBREAK_TOLERANCE_PER_GW * total_horizon_weight

    # Stage 3: price/bench/flexibility only break near-identical Stage-2
    # solutions. Preserve both the performance decision and nearly all of its raw
    # XI/captain xP.
    performance_floor_row = csr_matrix(performance_xi_coeff.reshape(1, -1))
    raw_stage3_floor_row = csr_matrix(primary_xi_coeff.reshape(1, -1))
    A_stage3 = sparse_vstack(
        [A, performance_floor_row, raw_stage3_floor_row],
        format="csr",
    )
    constraints_stage3 = LinearConstraint(
        A_stage3,
        np.append(
            np.array(lbs),
            [
                performance_optimum - budget_tolerance,
                performance_raw_score - budget_tolerance,
            ],
        ),
        np.append(np.array(ubs), [np.inf, np.inf]),
    )

    res = milp(
        c=-weighted_xi_coeff,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints_stage3,
        options=_milp_options,
    )

    # Defensive fallbacks: Stage 2 and Stage 1 are already legal solutions.
    if not res.success or res.x is None:
        res = performance_res if performance_res.x is not None else primary_res

    squad_idx = np.where(res.x[:n] > 0.5)[0]
    squad = [players[i] for i in squad_idx]

    # ------------------------------------------------------------------
    # FIXED-SQUAD WEEKLY XI RE-SELECTION
    # ------------------------------------------------------------------
    # The joint MILP is allowed to use budget/bench economics to decide which
    # 15 players are worth owning. Once those 15 are fixed, however, price must
    # not influence the weekly XI. Re-select every GW using decision xP only.
    first_gw = target_gws[0]
    first_xi, bench, formation, _ = choose_best_weekly_xi(squad, first_gw)

    # Real, unweighted horizon XI + captain xP for audit/display.
    horizon_xp = 0.0
    horizon_captain_bonus_xp = 0.0
    weekly_xi = {}
    weekly_captain = {}

    for gi, gw in enumerate(target_gws):
        xi, week_bench, week_formation, week_display_xp = choose_best_weekly_xi(
            squad, gw
        )
        weekly_xi[f"GW{gw}"] = [p.get('id') for p in xi]
        horizon_xp += week_display_xp

        planned_chip = chip_schedule.get(gw)

        if planned_chip == 'Bench Boost':
            horizon_xp += sum(player_gw_xp(p, gw) for p in week_bench)

        captain = max(
            xi,
            key=lambda p: fixed_squad_decision_xp(p, gw),
            default=None,
        )
        if captain is not None:
            weekly_captain[f"GW{gw}"] = captain.get('id')
            captain_copies = 2.0 if planned_chip == 'Triple Captain' else 1.0
            horizon_captain_bonus_xp += (
                player_gw_xp(captain, gw) * captain_copies
            )

    squad_keepers = [p for p in squad if p.get('element_type') == 1]
    primary_keeper = next(
        (p for p in squad_keepers if p.get('id') != backup_keeper_id),
        squad_keepers[0] if squad_keepers else None,
    )
    keeper_pair_audit = {
        **keeper_pair_audit,
        "current_keeper": (
            primary_keeper.get('web_name') if primary_keeper else None
        ),
        "current_keeper_cost": (
            round(float(primary_keeper.get('now_cost', 0) or 0) / 10.0, 1)
            if primary_keeper else None
        ),
        "current_pair_cost": round(
            sum(float(p.get('now_cost', 0) or 0) for p in squad_keepers) / 10.0,
            1,
        ),
        **evaluate_planned_keeper_switch(
            players,
            primary_keeper,
            max(target_gws),
            KEEPER_PLANNING_END_GW,
        ),
    }

    return {
        "formation": formation,
        "total_xp": round(horizon_xp, 2),
        "captain_bonus_xp": round(horizon_captain_bonus_xp, 2),
        "captain_adjusted_total_xp": round(
            horizon_xp + horizon_captain_bonus_xp,
            2,
        ),
        "squad_cost": round(sum(float(p.get('now_cost', 0) or 0) for p in squad) / 10.0, 1),
        "starting_xi": first_xi,
        "bench": bench,
        "squad": squad,
        "weekly_xi_ids": weekly_xi,
        "weekly_captain_ids": weekly_captain,
        "optimization_method": "joint_squad_weekly_xi_xi_first_v23",
        "optimization_audit": {
            "candidate_pool_size": int(n),
            "stage1_squad": [players[i].get('web_name') for i in np.where(primary_res.x[:n] > 0.5)[0]],
            "stage2_squad": [players[i].get('web_name') for i in np.where(performance_res.x[:n] > 0.5)[0]],
            "stage1_raw_objective": round(primary_optimum, 4),
            "stage2_raw_objective": round(performance_raw_score, 4),
            "stage2_performance_objective": round(performance_optimum, 4),
        },
        "keeper_pair_audit": keeper_pair_audit,
        "keeper_planning_gws": keeper_future_gws,
        "future_keeper_rotation_ids": {
            f"GW{gw}": next(
                (
                    players[i].get('id')
                    for i in range(n)
                    if res.x[keeper_future_offset + kgi * n + i] > 0.5
                ),
                None,
            )
            for kgi, gw in enumerate(keeper_future_gws)
        },
        "planned_chip_schedule": {
            str(gw): chip for gw, chip in sorted(chip_schedule.items())
        },
        "horizon_weights": {
            str(gw): round(weights.get(f"GW{gw}", 1.0), 4)
            for gw in target_gws
        },
    }, None


def solve_optimal_squad(
    players,
    locked_player_ids=None,
    chip_schedule=None,
    target_gws_override=None,
    budget=1000,
):
    """
    Backwards-compatible wrapper used throughout the Team page/chip planner.
    Uses the new joint squad + weekly-XI optimizer whenever the active horizon
    can be inferred from gw_xp_map.
    """
    if locked_player_ids is None:
        locked_player_ids = []

    if target_gws_override is not None:
        represented_gws = sorted(set(int(gw) for gw in target_gws_override))
    else:
        represented_gws = sorted({
            int(str(gw).upper().replace("GW", ""))
            for p in players
            for gw in (p.get('gw_xp_map', {}) or {}).keys()
            if str(gw).upper().startswith("GW")
            and str(gw).upper().replace("GW", "").isdigit()
        })

    if not represented_gws:
        return None, "No Gameweeks found in player prediction maps."

    return shared_solve_joint_squad_and_xi(
        players,
        represented_gws,
        locked_player_ids=locked_player_ids,
        budget=int(budget),
        chip_schedule=chip_schedule,
    )



def evaluate_fixed_user_squad(players, locked_player_ids, target_gws):
    """Evaluate a complete imported/user-owned 15 without reconstructing the squad.

    Inputs: normalized player pool, the exact 15 FPL IDs and selected GWs.
    Dependencies: choose_best_weekly_xi and player_gw_xp (existing Team helpers).
    Effects: none; does not change state, prices, transfers or model selection.

    Unlike the joint squad-construction MILP, this path must not impose new
    acquisition/availability constraints on players that the manager ALREADY owns.
    It optimizes only legal weekly starting XIs, bench priority and captaincy.
    """
    from collections import Counter

    ids = [str(pid) for pid in (locked_player_ids or []) if pid is not None]
    if len(ids) != 15 or len(set(ids)) != 15:
        return None, "A saved squad must contain 15 unique player IDs."

    by_id = {str(p.get("id")): p for p in (players or []) if p.get("id") is not None}
    missing = [pid for pid in ids if pid not in by_id]
    if missing:
        return None, "Saved squad players are missing from current predictions: " + ", ".join(missing)

    squad = [by_id[pid] for pid in ids]
    counts = Counter(int(p.get("element_type", 0) or 0) for p in squad)
    if any(counts[pos] != required for pos, required in ((1, 2), (2, 5), (3, 5), (4, 3))):
        return None, "Saved squad has an invalid position distribution (need 2 GK / 5 DEF / 5 MID / 3 FWD)."

    club_counts = Counter(str(p.get("team_id") or p.get("team_name")) for p in squad)
    if any(number > 3 for number in club_counts.values()):
        return None, "Saved squad exceeds the three-players-per-club limit."

    gws = list(target_gws or [])
    if not gws:
        return None, "No selected Gameweeks to evaluate."

    from utils.shared_team_optimizer import weekly_lineup_projection

    weekly_xi_ids, weekly_captain_ids, weekly_selection_reasons = {}, {}, {}
    total_xp = 0.0
    captain_bonus_xp = 0.0
    initial_xi, initial_bench, initial_formation = [], [], ""

    for index, gw in enumerate(gws):
        lineup = weekly_lineup_projection(squad, gw)
        if lineup is None or len(lineup["bench"]) != 4:
            return None, f"No legal starting XI could be selected for GW{gw}."
        xi, bench = lineup["xi"], lineup["bench"]
        formation, base_xp = lineup["formation"], lineup["base_xp"]
        captain = max(xi, key=lambda p: player_gw_xp(p, gw))
        if lineup["selection_reason"]:
            weekly_selection_reasons[f"GW{gw}"] = lineup["selection_reason"]
        weekly_xi_ids[f"GW{gw}"] = [p.get("id") for p in xi]
        weekly_captain_ids[f"GW{gw}"] = captain.get("id")
        total_xp += base_xp
        captain_bonus_xp += player_gw_xp(captain, gw)

        if index == 0:
            initial_xi, initial_bench, initial_formation = xi, bench, formation

    return {
        "formation": initial_formation,
        "total_xp": round(total_xp, 2),
        "captain_bonus_xp": round(captain_bonus_xp, 2),
        "captain_adjusted_total_xp": round(total_xp + captain_bonus_xp, 2),
        "squad_cost": round(sum(float(p.get("now_cost", 0) or 0) for p in squad) / 10.0, 1),
        "starting_xi": initial_xi,
        "bench": initial_bench,
        "squad": squad,
        "weekly_xi_ids": weekly_xi_ids,
        "weekly_captain_ids": weekly_captain_ids,
        "weekly_selection_reasons": weekly_selection_reasons,
        "optimization_method": "fixed_user_squad_weekly_xi_raw_xp_v1",
        "planned_chip_schedule": {},
    }, None


def user_owned_squad_budget(players, locked_player_ids, base_budget=1000):
    """
    Budget semantics for the Team page.

    - MODEL-generated / partially locked squads: hard £100.0m budget.
    - COMPLETE 15-player USER squad: allow its current market value above £100m.

    A real FPL squad can legitimately have a current value above £100m after
    player price rises. Re-evaluating that exact owned squad must therefore not
    reject it merely because today's summed prices exceed the original budget.

    This helper does NOT give the optimizer extra money when it is choosing or
    filling players. The relaxed ceiling applies only when all 15 owned players
    are explicitly locked.
    """
    locked_ids = {
        str(pid)
        for pid in (locked_player_ids or [])
        if pid is not None
    }

    if len(locked_ids) != 15:
        return int(base_budget)

    selected = [
        p for p in players
        if str(p.get("id")) in locked_ids
    ]

    if len(selected) != 15:
        return int(base_budget)

    current_value = int(round(sum(
        float(p.get("now_cost", 0.0) or 0.0)
        for p in selected
    )))

    return max(int(base_budget), current_value)


def archive_single_gw_model_prediction(
    squad_result,
    target_gws,
    locked_player_ids=None,
    history_file="fpl_prediction_history.json",
):
    """
    Persist the canonical model-generated single-GW squad before future pipeline
    updates overwrite the live prediction files.

    Only a clean, unlocked, one-Gameweek optimization is archived. Manually
    locked teams and chip-generated variants are deliberately excluded so the
    History page remains an audit of the MODEL's own recommendation.
    """
    gws = list(target_gws or [])
    locked_player_ids = list(locked_player_ids or [])

    if len(gws) != 1 or locked_player_ids or not squad_result:
        return False

    gw = int(gws[0])
    squad = squad_result.get("squad", []) or []
    xi = squad_result.get("starting_xi", []) or []
    bench = goalkeeper_first_bench(squad_result.get("bench", []) or [])

    if len(squad) != 15 or len(xi) != 11:
        return False

    gw_key = f"GW{gw}"
    captain_id = (squad_result.get("weekly_captain_ids", {}) or {}).get(gw_key)

    if captain_id is None and xi:
        captain = max(xi, key=lambda p: player_gw_xp(p, gw))
        captain_id = captain.get("id")

    def compact_player(p):
        return {
            "id": p.get("id"),
            "web_name": p.get("web_name"),
            "team_name": p.get("team_name"),
            "team_id": p.get("team_id"),
            "element_type": p.get("element_type"),
            "position": POS_MAP.get(p.get("element_type"), "MID"),
            "now_cost": p.get("now_cost"),
            "predicted_xp": round(player_gw_xp(p, gw), 3),
        }

    xi_xp = round(sum(player_gw_xp(p, gw) for p in xi), 3)
    captain = next(
        (p for p in xi if str(p.get("id")) == str(captain_id)),
        None,
    )
    captain_xp = round(player_gw_xp(captain, gw), 3) if captain else 0.0

    snapshot = {
        "gw": gw,
        "saved_at_utc": pd.Timestamp.utcnow().isoformat(),
        "model_version": squad_result.get("optimization_method", "unknown"),
        "formation": squad_result.get("formation", ""),
        "squad_cost": squad_result.get("squad_cost", 0.0),
        "base_xi_xp": xi_xp,
        "captain_id": captain_id,
        "captain_name": captain.get("web_name") if captain else None,
        "captain_xp": captain_xp,
        "captain_adjusted_xp": round(xi_xp + captain_xp, 3),
        "starting_xi": [compact_player(p) for p in xi],
        "bench": [compact_player(p) for p in bench],
        "squad": [compact_player(p) for p in squad],
    }

    history = {}
    if os.path.exists(history_file):
        try:
            with open(history_file, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                history = loaded
        except Exception:
            history = {}

    gw_store = history.setdefault(str(gw), {})
    # A frozen GW is a permanent audit: do not change it after the rollover.
    if gw_store.get("frozen"):
        return False

    method = str(snapshot.get("model_version", "") or "")
    is_official = method==OPTIMIZER_POLICY_VERSION or "xi_first" in method.lower()

    # Keep all modes available for audit, but never let an alternative
    # budget-efficiency run silently replace the official XI-first model.
    if "canonical" not in gw_store:
        gw_store["canonical"] = snapshot

    previous_latest = gw_store.get("latest")
    if isinstance(previous_latest, dict):
        old_signature = (
            [str(p.get("id")) for p in previous_latest.get("starting_xi", [])],
            str(previous_latest.get("captain_id")),
            round(float(previous_latest.get("captain_adjusted_xp", 0) or 0), 3),
        )
        new_signature = (
            [str(p.get("id")) for p in snapshot.get("starting_xi", [])],
            str(snapshot.get("captain_id")),
            round(float(snapshot.get("captain_adjusted_xp", 0) or 0), 3),
        )
        if old_signature != new_signature:
            gw_store.setdefault("reruns", []).append(previous_latest)

    gw_store["latest"] = snapshot  # Last run, whatever the method.
    if is_official:
        # Last pre-deadline XI-first result is the authoritative prediction.
        gw_store["official"] = snapshot
        gw_store["official_method"] = method
    else:
        # Alternative modes remain visible without replacing `official`.
        gw_store["alternative_latest"] = snapshot
    gw_store["run_count"] = int(gw_store.get("run_count", 0) or 0) + 1

    try:
        with open(history_file, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        return True
    except Exception:
        return False



def archive_displayed_single_gw_team(active_xi, active_bench, squad_data, gw, captain, vice, history_file="fpl_prediction_history.json"):
    """Freeze exactly the model lineup rendered on the pitch, not an earlier solve.

    Do not overwrite frozen records or user-edited teams. Store an auditable
    display snapshot separately from the optimizer's historical run metadata.
    """
    if len(active_xi) != 11 or len(active_bench) != 4 or captain is None:
        return False
    active_bench = goalkeeper_first_bench(active_bench)
    try:
        with open(history_file, 'r', encoding='utf-8') as f:
            history = json.load(f)
    except (OSError, ValueError):
        history = {}
    store = history.setdefault(str(int(gw)), {})
    if store.get('frozen'):
        return False
    def compact(p):
        return {'id': p.get('id'), 'web_name': p.get('web_name'),
                'team_name': p.get('team_name'), 'team_id': p.get('team_id'),
                'element_type': p.get('element_type'),
                'position': POS_MAP.get(p.get('element_type'), 'MID'),
                'now_cost': p.get('now_cost'),
                'predicted_xp': round(player_gw_xp(p, gw), 3)}
    base = round(sum(player_gw_xp(p, gw) for p in active_xi), 3)
    cap_bonus = round(player_gw_xp(captain, gw), 3)
    snap = {'gw': int(gw), 'saved_at_utc': pd.Timestamp.utcnow().isoformat(),
            'model_version': squad_data.get('optimization_method', 'unknown'),
            'snapshot_source': 'team_page_displayed_model_pitch',
            'formation': lineup_formation(active_xi),
            'squad_cost': squad_data.get('squad_cost', 0.0),
            'base_xi_xp': base, 'captain_id': captain.get('id'),
            'captain_name': captain.get('web_name'), 'captain_xp': cap_bonus,
            'vice_captain_id': vice.get('id') if vice else None,
            'vice_captain_name': vice.get('web_name') if vice else None,
            'captain_adjusted_xp': round(base + cap_bonus, 3),
            'starting_xi': [compact(p) for p in active_xi],
            'bench': [compact(p) for p in active_bench],
            'squad': [compact(p) for p in active_xi + active_bench]}
    old = store.get('displayed_final')
    old_identity = ([str(p.get('id')) for p in old.get('starting_xi', [])],
                    str(old.get('captain_id'))) if isinstance(old, dict) else None
    new_identity = ([str(p.get('id')) for p in snap['starting_xi']], str(snap['captain_id']))
    if old_identity == new_identity:
        return False
    if isinstance(old, dict):
        store.setdefault('displayed_revisions', []).append(old)
    store['displayed_final'] = snap
    try:
        tmp = history_file + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        os.replace(tmp, history_file)
        return True
    except OSError:
        return False

def validate_manual_chip_schedule(chip_schedule, target_gws):
    """Validate a user-entered chip schedule before changing the generated team."""
    schedule = {
        int(gw): str(chip)
        for gw, chip in (chip_schedule or {}).items()
        if chip
    }
    target = set(int(gw) for gw in target_gws)

    seen_weeks = set()
    chip_half_seen = set()

    for gw, chip in sorted(schedule.items()):
        if gw not in target:
            return False, f"GW{gw} is outside the selected optimization horizon."

        if gw in seen_weeks:
            return False, f"Only one chip can be played in GW{gw}."
        seen_weeks.add(gw)

        if chip == 'Free Hit' and gw == 1:
            return False, "Free Hit cannot be used in GW1."

        half = 1 if gw <= 19 else 2
        key = (half, chip)
        if key in chip_half_seen:
            return False, (
                f"{chip} can only be planned once in "
                f"{'GW1-19' if half == 1 else 'GW20-38'}."
            )
        chip_half_seen.add(key)

    return True, None


def solve_planned_chip_strategy(
    full_player_pool,
    target_gws,
    locked_player_ids=None,
    chip_schedule=None,
):
    """
    Generate the CURRENT permanent squad around a user-declared chip plan.

    Key semantics:
      Bench Boost -> all 15 current-squad players matter at full xP that GW.
      Free Hit     -> current permanent squad is ignored for that GW; a separate
                      temporary one-week squad is generated.
      Triple Capt. -> captain receives two extra copies of xP (3x total).
      Wildcard     -> current opening squad only needs to survive until the WC;
                      a new permanent squad is generated from the WC onward.

    This makes a plan such as:
      GW1 BB, GW2 FH, GW3 TC, GW4 WC
    optimize the opening squad for GW1 + GW3 only, with BB/TC scoring applied,
    while separately producing the GW2 FH squad and GW4+ Wildcard squad.
    """
    locked_player_ids = list(locked_player_ids or [])
    target_gws = sorted(set(int(gw) for gw in target_gws))
    chip_schedule = {
        int(gw): str(chip)
        for gw, chip in (chip_schedule or {}).items()
        if chip
    }

    ok, err = validate_manual_chip_schedule(chip_schedule, target_gws)
    if not ok:
        return None, err

    if not target_gws:
        return None, "Select at least one Gameweek."

    start_gw = target_gws[0]
    wildcard_gws = sorted(
        gw for gw, chip in chip_schedule.items()
        if chip == 'Wildcard'
    )
    first_wc = wildcard_gws[0] if wildcard_gws else None

    free_hit_gws = {
        gw for gw, chip in chip_schedule.items()
        if chip == 'Free Hit'
    }

    # Opening/current permanent squad stops mattering once Wildcard activates.
    if first_wc is None:
        opening_window = list(target_gws)
    elif first_wc > start_gw:
        opening_window = [gw for gw in target_gws if gw < first_wc]
    else:
        # Wildcard in the first selected GW means the generated squad IS the
        # wildcard squad; there is no pre-WC permanent squad to optimize.
        opening_window = [gw for gw in target_gws if gw >= first_wc]

    opening_effective_gws = [
        gw for gw in opening_window
        if gw not in free_hit_gws
    ]

    # If every opening GW is a Free Hit (rare), retain the first legal week so a
    # valid permanent squad can still be shown, but it carries no special chip.
    if not opening_effective_gws:
        fallback = opening_window[0] if opening_window else start_gw
        opening_effective_gws = [fallback]

    opening_schedule = {
        gw: chip
        for gw, chip in chip_schedule.items()
        if gw in opening_effective_gws and chip in {'Bench Boost', 'Triple Captain'}
    }

    # The opening squad may be the user's existing 15-man squad, whose live
    # market value can legitimately exceed £100m after price rises. If fewer
    # than 15 players are locked, the model is still constructing the squad and
    # the normal £100m cap applies.
    opening_budget = user_owned_squad_budget(
        full_player_pool,
        locked_player_ids,
        base_budget=1000,
    )

    opening_result, err = shared_solve_joint_squad_and_xi(
        full_player_pool,
        opening_effective_gws,
        locked_player_ids=locked_player_ids,
        budget=opening_budget,
        chip_schedule=opening_schedule,
    )
    if err or not opening_result:
        return None, (
            err
            or "Could not generate the opening squad. If fewer than 15 players are "
               "locked, the completed squad must remain within the normal £100.0m budget."
        )

    special_squads = []

    # Temporary Free Hit squads are independent of permanent-squad locks.
    for fh_gw in sorted(free_hit_gws):
        if fh_gw not in target_gws:
            continue

        fh_result, fh_err = shared_solve_joint_squad_and_xi(
            full_player_pool,
            [fh_gw],
            locked_player_ids=[],
            budget=1000,
            chip_schedule={},
        )
        if fh_result and not fh_err:
            special_squads.append({
                'chip': 'Free Hit',
                'gw': fh_gw,
                'result': fh_result,
                'comparison_window': [fh_gw],
            })

    # Generate the post-Wildcard permanent squad when the WC occurs after the
    # opening week. If WC is at the start, opening_result already is that squad.
    wildcard_result = None
    if first_wc is not None and first_wc > start_gw:
        wc_window = [gw for gw in target_gws if gw >= first_wc]
        wc_effective_gws = [
            gw for gw in wc_window
            if gw not in free_hit_gws
        ]
        if not wc_effective_gws:
            wc_effective_gws = [first_wc]

        wc_schedule = {
            gw: chip
            for gw, chip in chip_schedule.items()
            if gw in wc_effective_gws and chip in {'Bench Boost', 'Triple Captain'}
        }

        wildcard_result, wc_err = shared_solve_joint_squad_and_xi(
            full_player_pool,
            wc_effective_gws,
            locked_player_ids=[],
            budget=1000,
            chip_schedule=wc_schedule,
        )
        if wildcard_result and not wc_err:
            special_squads.append({
                'chip': 'Wildcard',
                'gw': first_wc,
                'result': wildcard_result,
                'comparison_window': wc_effective_gws,
            })

    opening_result['planned_chip_schedule'] = {
        str(gw): chip for gw, chip in sorted(chip_schedule.items())
    }
    opening_result['planned_effective_gws'] = opening_effective_gws
    opening_result['planned_first_wildcard_gw'] = first_wc

    return {
        'opening_result': opening_result,
        'special_squads': special_squads,
        'chip_schedule': chip_schedule,
        'opening_effective_gws': opening_effective_gws,
        'wildcard_result': wildcard_result,
    }, None


# -----------------------------------------------------------------------------
# GAMEWEEK / CHIP-PLANNER HELPERS
# -----------------------------------------------------------------------------
def detect_available_gameweeks(raw_data):
    """Return sorted GW numbers actually present in predicted_xp_by_gw."""
    if not raw_data:
        return []

    player_iterable = raw_data
    if isinstance(raw_data, dict):
        player_iterable = (
            raw_data.get('elements')
            or raw_data.get('players')
            or raw_data.get('predictions')
            or list(raw_data.values())
        )

    found = set()
    for p in player_iterable:
        if not isinstance(p, dict):
            continue
        gw_map = p.get('optimizer_xp_by_gw') or p.get('predicted_xp_by_gw', {}) or {}
        if not isinstance(gw_map, dict):
            continue
        for key in gw_map.keys():
            match = re.fullmatch(r'GW(\d+)', str(key).strip().upper())
            if match:
                gw = int(match.group(1))
                if 1 <= gw <= TOTAL_GAMEWEEKS:
                    found.add(gw)

    return sorted(found)


def player_gw_xp(player, gw):
    """Read one player's xP for one GW without depending on the active UI range."""
    gw_key = f'GW{gw}'

    local_map = player.get('gw_xp_map', {}) or {}
    if isinstance(local_map, dict) and gw_key in local_map:
        try:
            return max(0.0, float(local_map[gw_key]))
        except (TypeError, ValueError):
            pass

    raw_map = player.get('predicted_xp_by_gw', {}) or {}
    if isinstance(raw_map, dict) and gw_key in raw_map:
        try:
            return max(0.0, float(raw_map[gw_key]))
        except (TypeError, ValueError):
            pass

    return 0.0


def fixed_squad_decision_xp(player, gw):
    """Weekly-XI authority: use the same displayed/raw xP shown to the user.

    Availability and expected minutes are already embedded upstream in predicted
    xP. Once the legal 15-player squad is fixed, hidden price, bench, form or
    role tie-breakers must not make a lower displayed-xP player start ahead of a
    higher displayed-xP player.
    """
    return player_gw_xp(player, gw)

def choose_best_weekly_xi(squad, gw):
    # [KEYWORD: SHARED_FIXED_SQUAD_SELECTION] Team and Transfers use the same
    # legal XI preference; displayed xP stays the unchanged forecast sum.
    from utils.shared_team_optimizer import choose_best_weekly_xi as shared_choose
    return shared_choose(squad,gw,min_midfielders=2)



def players_for_horizon(player_pool, gws):
    """Clone the pool with predicted_points replaced by xP over exactly `gws`."""
    out = []
    for p in player_pool:
        cp = dict(p)
        cp['predicted_points'] = sum(player_gw_xp(p, gw) for gw in gws)
        out.append(cp)
    return out


def evaluate_squad_xi_over_window(squad, gws):
    """Total best-XI xP for a fixed squad across a sequence of GWs."""
    total = 0.0
    for gw in gws:
        _, _, _, xi_xp = choose_best_weekly_xi(squad, gw)
        total += xi_xp
    return total


def chip_strength_score(chip, gain):
    """
    Convert expected chip gain into a readable 0-10 strength score.

    These are generic value scales, NOT hardcoded Gameweeks. They simply put the
    four chips onto a comparable display scale.
    """
    gain = max(0.0, float(gain or 0.0))
    denominators = {
        'Bench Boost': 2.0,       # 20 expected bench points ~= 10/10
        'Triple Captain': 0.8,    # 8 extra captain xP ~= 10/10
        'Free Hit': 1.5,          # +15 one-week xP ~= 10/10
        'Wildcard': 2.0,          # +20 five-week xP ~= 10/10
    }
    return round(min(10.0, gain / denominators.get(chip, 1.0)), 1)



def solve_chip_squad_fast(players, budget=1000):
    """
    Lightweight MILP used ONLY inside chip opportunity scanning.

    Why this exists:
    The main Team page now uses a joint squad + weekly-XI MILP, which is more
    accurate but far more expensive. The chip planner may solve dozens of
    hypothetical FH/WC squads in one click, so using the full joint optimizer
    there can make the planner appear to run forever.

    This fast solver restores the previous chip-planner complexity:
      - chooses a legal 15-man squad from horizon predicted_points;
      - budget / position / max-3-team constraints are preserved;
      - confirmed-out players are excluded only for one-GW pools;
      - choose_best_weekly_xi() still selects the best legal XI afterward.

    It does NOT replace the main displayed-team optimizer.
    """
    if not players:
        return None, "No players available."

    n = len(players)
    xp = np.array(
        [float(p.get('predicted_points', 0.0) or 0.0) for p in players],
        dtype=float,
    )
    cost = np.array(
        [float(p.get('now_cost', 0.0) or 0.0) for p in players],
        dtype=float,
    )

    # Tiny cost tie-breaker only.
    objective = xp - (cost * 0.001)

    is_gkp = np.array([1.0 if p.get('element_type') == 1 else 0.0 for p in players])
    is_def = np.array([1.0 if p.get('element_type') == 2 else 0.0 for p in players])
    is_mid = np.array([1.0 if p.get('element_type') == 3 else 0.0 for p in players])
    is_fwd = np.array([1.0 if p.get('element_type') == 4 else 0.0 for p in players])

    teams = sorted(set(str(p.get('team_id')) for p in players))
    team_constraints = [
        np.array(
            [1.0 if str(p.get('team_id')) == t else 0.0 for p in players]
        )
        for t in teams
    ]

    A = np.vstack([
        np.ones(n),
        is_gkp,
        is_def,
        is_mid,
        is_fwd,
        cost,
        *team_constraints,
    ])

    lb = np.array([15, 2, 5, 5, 3, 0] + [0] * len(teams), dtype=float)
    ub = np.array([15, 2, 5, 5, 3, budget] + [3] * len(teams), dtype=float)

    lower_bounds = np.zeros(n)
    upper_bounds = np.ones(n)

    represented_gws = sorted({
        int(str(gw).upper().replace("GW", ""))
        for p in players
        for gw in (p.get('gw_xp_map', {}) or {}).keys()
        if str(gw).upper().startswith("GW")
        and str(gw).upper().replace("GW", "").isdigit()
    })
    single_gw_mode = len(represented_gws) == 1

    if single_gw_mode:
        for i, p in enumerate(players):
            try:
                if float(p.get('availability_multiplier', 1.0) or 0.0) <= 0.0:
                    upper_bounds[i] = 0.0
            except (TypeError, ValueError):
                pass

    res = milp(
        c=-objective,
        integrality=np.ones(n),
        bounds=Bounds(lower_bounds, upper_bounds),
        constraints=LinearConstraint(A, lb, ub),
    )

    if not res.success or res.x is None:
        return None, "Fast chip MILP could not find a legal squad."

    squad_indices = np.where(res.x > 0.5)[0]
    squad = [players[i] for i in squad_indices]

    return {
        "squad": squad,
        "squad_cost": round(
            sum(float(p.get('now_cost', 0.0) or 0.0) for p in squad) / 10.0,
            1,
        ),
        "optimization_method": "fast_chip_scan",
    }, None


def compute_chip_opportunities(current_squad, full_player_pool, candidate_gws, all_available_gws=None):
    """
    Evaluate every chip in every selected Gameweek using the GENERATED squad.

    Bench Boost:
        Expected gain = xP of the four players who would otherwise be benched.

    Triple Captain:
        Expected gain = one additional copy of the best captain's xP because
        ordinary captaincy already doubles the player's points.

    Free Hit:
        Expected gain = best legal one-week XI from a fresh £100m squad minus
        the best legal XI from the current squad.

    Wildcard:
        Expected gain = best-XI xP from an optimized permanent squad over a
        rolling five-GW window minus the current squad over the same window.

    No chip week is hardcoded. FPL rule restrictions are applied separately.
    """
    opportunities = []
    candidate_gws = sorted(set(int(gw) for gw in candidate_gws if 1 <= int(gw) <= 38))
    if all_available_gws is None:
        all_available_gws = candidate_gws
    all_available_gws = sorted(
        set(int(gw) for gw in all_available_gws if 1 <= int(gw) <= 38)
    )

    for gw in candidate_gws:
        current_xi, current_bench, formation, current_xi_xp = choose_best_weekly_xi(
            current_squad, gw
        )
        if not current_xi:
            continue

        # ------------------------- Bench Boost -------------------------
        bb_gain = sum(player_gw_xp(p, gw) for p in current_bench)
        opportunities.append({
            'gw': gw,
            'chip': 'Bench Boost',
            'gain': round(bb_gain, 2),
            'score': chip_strength_score('Bench Boost', bb_gain),
            'detail': f'Bench projects {bb_gain:.1f} xP',
        })

        # ----------------------- Triple Captain ------------------------
        captain = max(current_xi, key=lambda p: player_gw_xp(p, gw))
        captain_xp = player_gw_xp(captain, gw)
        opportunities.append({
            'gw': gw,
            'chip': 'Triple Captain',
            'gain': round(captain_xp, 2),
            'score': chip_strength_score('Triple Captain', captain_xp),
            'detail': f"{captain.get('web_name', 'Captain')} projects {captain_xp:.1f} xP",
        })

        # --------------------------- Free Hit --------------------------
        if gw != 1:
            one_week_pool = players_for_horizon(full_player_pool, [gw])

            # Free Hit is a fresh one-Gameweek squad, so use the exact same
            # joint squad/XI/captain optimizer as the main Team page.
            fh_result, _ = shared_solve_joint_squad_and_xi(
                one_week_pool,
                [gw],
                locked_player_ids=[],
                budget=1000,
                chip_schedule={},
            )
            if fh_result:
                fh_squad = fh_result.get('squad', []) or []

                current_week = _normal_squad_week_score(current_squad, gw)
                fh_week = _normal_squad_week_score(fh_squad, gw)

                current_normal_xp = float(
                    current_week.get('normal_score', 0.0) or 0.0
                )
                fh_normal_xp = float(
                    fh_week.get('normal_score', 0.0) or 0.0
                )
                fh_gain = max(0.0, fh_normal_xp - current_normal_xp)

                fh_best_xi = (
                    fh_result.get('starting_xi', [])
                    or fh_week.get('xi', [])
                )
                fh_bench = (
                    fh_result.get('bench', [])
                    or fh_week.get('bench', [])
                )
                fh_formation = (
                    fh_result.get('formation', '')
                    or fh_week.get('formation', '')
                )

                opportunities.append({
                    'gw': gw,
                    'chip': 'Free Hit',
                    'gain': round(fh_gain, 2),
                    'score': chip_strength_score('Free Hit', fh_gain),
                    'detail': (
                        f'Exact one-week Team optimizer gains {fh_gain:.1f} xP '
                        f'including normal captaincy'
                    ),
                    'recommended_squad': fh_squad,
                    'recommended_xi': fh_best_xi,
                    'recommended_bench': fh_bench,
                    'recommended_formation': fh_formation,
                    'comparison_window': [gw],
                })

        # --------------------------- Wildcard --------------------------
        half_end = 19 if gw <= 19 else 38
        wc_window = [g for g in all_available_gws if gw <= g <= min(half_end, gw + 4)]
        if not wc_window:
            wc_window = [gw]

        wc_pool = players_for_horizon(full_player_pool, wc_window)
        wc_result, _ = solve_chip_squad_fast(wc_pool, budget=1000)
        if wc_result:
            wc_squad = wc_result.get('squad', [])
            current_window_xp = evaluate_squad_xi_over_window(current_squad, wc_window)
            wc_window_xp = evaluate_squad_xi_over_window(wc_squad, wc_window)
            wc_gain = max(0.0, wc_window_xp - current_window_xp)

            # The fast chip scan chooses the 15-man WC squad. The existing
            # weekly-XI selector still determines the legal activation-GW XI.
            wc_best_xi, wc_bench, wc_formation, _ = choose_best_weekly_xi(
                wc_squad,
                gw,
            )

            opportunities.append({
                'gw': gw,
                'chip': 'Wildcard',
                'gain': round(wc_gain, 2),
                'score': chip_strength_score('Wildcard', wc_gain),
                'detail': (
                    f'+{wc_gain:.1f} xP across '
                    f"GW{wc_window[0]}-GW{wc_window[-1]}"
                ),
                'recommended_squad': wc_squad,
                'recommended_xi': wc_best_xi,
                'recommended_bench': wc_bench,
                'recommended_formation': wc_formation,
                'comparison_window': wc_window,
            })

    return opportunities



def compute_stateful_chip_opportunities(
    current_squad,
    full_player_pool,
    candidate_gws,
    all_available_gws=None,
    used_first_half=None,
    used_second_half=None,
):
    """
    Evaluate the automatic chip plan with permanent-squad state carried forward.

    A Wildcard permanently replaces the current squad. Any later Bench Boost,
    Triple Captain or Free Hit must therefore be evaluated against that NEW
    permanent squad, not against the squad that existed before the Wildcard.

    The Wildcard week in each half is chosen first from that half's current
    permanent-squad opportunities. The remaining chip opportunities are then
    rebuilt around the resulting permanent squad. This prevents combinations
    such as "Wildcard GW5 -> Free Hit GW6" being credited with a Free Hit gain
    measured against the pre-Wildcard team.
    """
    candidate_gws = sorted(set(
        int(gw) for gw in (candidate_gws or []) if 1 <= int(gw) <= 38
    ))
    if all_available_gws is None:
        all_available_gws = candidate_gws
    all_available_gws = sorted(set(
        int(gw) for gw in (all_available_gws or []) if 1 <= int(gw) <= 38
    ))

    used_first_half = set(used_first_half or [])
    used_second_half = set(used_second_half or [])

    # Keep this in sync with build_chip_plan's generic pre-expiry safeguard.
    wildcard_floor = 8.0
    permanent_squad = list(current_squad or [])
    combined = []

    for half_start, half_end, used in [
        (1, 19, used_first_half),
        (20, 38, used_second_half),
    ]:
        weeks = [gw for gw in candidate_gws if half_start <= gw <= half_end]
        if not weeks:
            continue

        # First evaluate this half from the permanent squad that actually exists
        # when the half begins. If a first-half WC was played, that WC squad is
        # therefore automatically the baseline for GW20+ too.
        half_base = compute_chip_opportunities(
            permanent_squad,
            full_player_pool,
            weeks,
            all_available_gws=all_available_gws,
        )

        wildcard_opp = None
        if 'Wildcard' not in used:
            wc_candidates = [
                o for o in half_base
                if o.get('chip') == 'Wildcard' and o.get('gw') in weeks
            ]
            if wc_candidates:
                best_wc = max(
                    wc_candidates,
                    key=lambda o: float(o.get('gain', 0.0) or 0.0),
                )
                force_expiry = half_end in weeks
                if force_expiry or float(best_wc.get('gain', 0.0) or 0.0) >= wildcard_floor:
                    wildcard_opp = best_wc

        if wildcard_opp is None:
            combined.extend(half_base)
            continue

        wc_gw = int(wildcard_opp['gw'])
        wc_squad = list(wildcard_opp.get('recommended_squad', []) or [])
        if not wc_squad:
            # Fail safe: if the optimized WC payload is unexpectedly missing,
            # retain the old independent opportunities rather than corrupting the
            # planner state.
            combined.extend(half_base)
            continue

        # Lock the automatic Wildcard opportunity to the selected activation GW.
        # Other WC weeks are intentionally omitted so build_chip_plan cannot move
        # the WC after downstream opportunities have been rebased around it.
        combined.append(wildcard_opp)

        # Before the Wildcard, the old permanent squad is still the real squad.
        combined.extend([
            o for o in half_base
            if o.get('chip') != 'Wildcard' and int(o.get('gw', 0) or 0) < wc_gw
        ])

        # After the Wildcard, every ordinary chip is measured from the WC squad.
        # Recompute only the inexpensive BB/TC values plus the one-week FH squad;
        # there is no need to solve another rolling Wildcard scan here.
        for gw in weeks:
            if gw <= wc_gw:
                continue

            wc_xi, wc_bench, _, wc_xi_xp = choose_best_weekly_xi(wc_squad, gw)
            if not wc_xi:
                continue

            bb_gain = sum(player_gw_xp(p, gw) for p in wc_bench)
            combined.append({
                'gw': gw,
                'chip': 'Bench Boost',
                'gain': round(bb_gain, 2),
                'score': chip_strength_score('Bench Boost', bb_gain),
                'detail': f'Bench projects {bb_gain:.1f} xP after the GW{wc_gw} Wildcard',
                'baseline_squad': wc_squad,
            })

            captain = max(wc_xi, key=lambda p: player_gw_xp(p, gw))
            captain_xp = player_gw_xp(captain, gw)
            combined.append({
                'gw': gw,
                'chip': 'Triple Captain',
                'gain': round(captain_xp, 2),
                'score': chip_strength_score('Triple Captain', captain_xp),
                'detail': (
                    f"{captain.get('web_name', 'Captain')} projects {captain_xp:.1f} xP "
                    f'from the post-Wildcard squad'
                ),
                'baseline_squad': wc_squad,
            })

            if gw != 1:
                one_week_pool = players_for_horizon(full_player_pool, [gw])

                # Keep post-Wildcard Free Hit evaluation consistent with the main
                # Team optimizer too. The Wildcard squad remains the permanent
                # baseline; Free Hit is only a temporary one-week replacement.
                fh_result, _ = shared_solve_joint_squad_and_xi(
                    one_week_pool,
                    [gw],
                    locked_player_ids=[],
                    budget=1000,
                    chip_schedule={},
                )
                if fh_result:
                    fh_squad = fh_result.get('squad', []) or []

                    wc_week = _normal_squad_week_score(wc_squad, gw)
                    fh_week = _normal_squad_week_score(fh_squad, gw)

                    wc_normal_xp = float(
                        wc_week.get('normal_score', 0.0) or 0.0
                    )
                    fh_normal_xp = float(
                        fh_week.get('normal_score', 0.0) or 0.0
                    )
                    fh_gain = max(0.0, fh_normal_xp - wc_normal_xp)

                    fh_best_xi = (
                        fh_result.get('starting_xi', [])
                        or fh_week.get('xi', [])
                    )
                    fh_bench = (
                        fh_result.get('bench', [])
                        or fh_week.get('bench', [])
                    )
                    fh_formation = (
                        fh_result.get('formation', '')
                        or fh_week.get('formation', '')
                    )

                    combined.append({
                        'gw': gw,
                        'chip': 'Free Hit',
                        'gain': round(fh_gain, 2),
                        'score': chip_strength_score('Free Hit', fh_gain),
                        'detail': (
                            f'Exact one-week Team optimizer gains {fh_gain:.1f} xP '
                            f'versus the GW{wc_gw} Wildcard squad'
                        ),
                        'recommended_squad': fh_squad,
                        'recommended_xi': fh_best_xi,
                        'recommended_bench': fh_bench,
                        'recommended_formation': fh_formation,
                        'comparison_window': [gw],
                        'baseline_squad': wc_squad,
                    })

        # The Wildcard is permanent, so this is the baseline entering the next
        # half of the season as well.
        permanent_squad = wc_squad

    return combined

def build_chip_plan(opportunities, candidate_gws, used_first_half=None, used_second_half=None):
    """
    Build a non-conflicting chip plan for the selected horizon.

    Rules respected:
      - one chip per Gameweek;
      - one of each chip in GW1-19 and one of each in GW20-38;
      - Free Hit cannot be used in GW1;
      - if FH1 is allocated to GW19, FH2 is not allocated to GW20;
      - if the selected horizon reaches a chip-reset boundary (GW19 or GW38),
        every still-unused chip in that half is treated as expiring and the
        planner tries to schedule it before expiry instead of recommending HOLD.

    Planning behaviour:
      - Before the expiry boundary is included, weak chip opportunities may be
        held using generic expected-value safeguards.
      - Once the selected horizon includes GW19/GW38, unused chips should be
        spent before they disappear. The optimizer therefore maximizes:
            1) number of remaining chips successfully scheduled,
            2) total expected chip gain,
        while still respecting one-chip-per-GW and Free Hit restrictions.

    No Gameweek is hardcoded as a preferred chip week.
    """
    used_first_half = set(used_first_half or [])
    used_second_half = set(used_second_half or [])

    # Generic minimum expected-gain safeguards.
    # These only control whether HOLD is acceptable before the chip-expiry
    # boundary is included in the selected planning horizon.
    floors = {
        'Bench Boost': 10.0,
        'Triple Captain': 5.5,
        'Free Hit': 6.0,
        'Wildcard': 8.0,
    }

    by_key = {(o['chip'], o['gw']): o for o in opportunities}
    plan = []

    for half_name, half_start, half_end, used in [
        ('First Half', 1, 19, used_first_half),
        ('Second Half', 20, 38, used_second_half),
    ]:
        weeks = sorted(gw for gw in candidate_gws if half_start <= gw <= half_end)
        if not weeks:
            continue

        chips = [
            c for c in ['Bench Boost', 'Triple Captain', 'Free Hit', 'Wildcard']
            if c not in used
        ]

        # If the user selected through the reset/expiry Gameweek, every unused
        # chip in this half should be spent if a legal slot exists.
        force_expiring_chips = half_end in weeks

        best_assignment = {}
        best_assigned_count = -1
        best_value = -1.0

        def search_assign(i, occupied, assignment, assigned_count, value):
            nonlocal best_assignment, best_assigned_count, best_value

            if i >= len(chips):
                # Once chips are expiring, prioritize using as many as possible.
                # Otherwise expected value alone remains the objective.
                objective_count = assigned_count if force_expiring_chips else 0

                if (
                    objective_count > best_assigned_count
                    or (
                        objective_count == best_assigned_count
                        and value > best_value
                    )
                ):
                    best_assigned_count = objective_count
                    best_value = value
                    best_assignment = dict(assignment)
                return

            chip = chips[i]

            valid_candidates = []

            for gw in weeks:
                if gw in occupied:
                    continue

                # Free Hit is unavailable in GW1.
                if chip == 'Free Hit' and gw == 1:
                    continue

                # If FH1 was planned in GW19, FH2 cannot immediately be GW20.
                if chip == 'Free Hit' and half_name == 'Second Half' and gw == 20:
                    first_half_fh = next(
                        (
                            p for p in plan
                            if p.get('chip') == 'Free Hit'
                            and p.get('half') == 'First Half'
                            and p.get('action') == 'PLAY'
                        ),
                        None,
                    )
                    if first_half_fh and first_half_fh.get('gw') == 19:
                        continue

                opp = by_key.get((chip, gw))
                if not opp:
                    continue

                # Before expiry, only opportunities clearing the generic floor
                # are candidates for PLAY. At expiry, every legal opportunity
                # is considered because an unused chip would otherwise vanish.
                if not force_expiring_chips and opp['gain'] < floors[chip]:
                    continue

                valid_candidates.append((gw, opp))

            # HOLD remains available when:
            #   - chips are not yet expiring; or
            #   - there are too few legal weeks left to place every chip.
            # The assigned-count objective means HOLD will only be chosen at
            # expiry when a legal full assignment is impossible.
            assignment[chip] = None
            search_assign(
                i + 1,
                occupied,
                assignment,
                assigned_count,
                value,
            )
            assignment.pop(chip, None)

            for gw, opp in valid_candidates:
                assignment[chip] = gw
                occupied.add(gw)

                # When chips are expiring, maximize actual expected gain.
                # Before expiry, maximize value above the safeguard floor.
                contribution = (
                    opp['gain']
                    if force_expiring_chips
                    else max(0.0, opp['gain'] - floors[chip])
                )

                search_assign(
                    i + 1,
                    occupied,
                    assignment,
                    assigned_count + 1,
                    value + contribution,
                )

                occupied.remove(gw)
                assignment.pop(chip, None)

        search_assign(
            0,
            set(),
            {},
            0,
            0.0,
        )

        for chip in chips:
            gw = best_assignment.get(chip)

            if gw is None:
                candidates = [
                    o for o in opportunities
                    if o['chip'] == chip
                    and half_start <= o['gw'] <= half_end
                    and o['gw'] in weeks
                    and not (chip == 'Free Hit' and o['gw'] == 1)
                ]
                best_candidate = max(
                    candidates,
                    key=lambda o: o['gain'],
                    default=None,
                )

                if force_expiring_chips:
                    hold_reason = (
                        "Chip expires at the end of this selected half, but there "
                        "are not enough legal non-conflicting Gameweeks remaining "
                        "to schedule every unused chip."
                    )
                else:
                    hold_reason = (
                        f"Best selected-window option: GW{best_candidate['gw']} — "
                        f"{best_candidate['detail']}"
                        if best_candidate
                        else "No valid opportunity in selected horizon"
                    )

                plan.append({
                    'half': half_name,
                    'gw': None,
                    'chip': chip,
                    'action': 'HOLD',
                    'gain': best_candidate['gain'] if best_candidate else 0.0,
                    'score': best_candidate['score'] if best_candidate else 0.0,
                    'detail': hold_reason,
                })

            else:
                opp = by_key[(chip, gw)]
                detail = opp['detail']

                if force_expiring_chips and opp['gain'] < floors[chip]:
                    detail += (
                        " | Scheduled because this chip expires at the end of "
                        f"GW{half_end}."
                    )

                plan.append({
                    'half': half_name,
                    'gw': gw,
                    'chip': chip,
                    'action': 'PLAY',
                    'gain': opp['gain'],
                    'score': opp['score'],
                    'detail': detail,
                    # Free Hit / Wildcard explanation payload. Other chips simply
                    # leave these empty.
                    'recommended_squad': opp.get('recommended_squad', []),
                    'recommended_xi': opp.get('recommended_xi', []),
                    'recommended_bench': opp.get('recommended_bench', []),
                    'recommended_formation': opp.get('recommended_formation', ''),
                    'comparison_window': opp.get('comparison_window', []),
                    'baseline_squad': opp.get('baseline_squad', []),
                })

    # Final safety check for the cross-half consecutive-Free-Hit restriction.
    fh1 = next(
        (
            p for p in plan
            if p['chip'] == 'Free Hit'
            and p['half'] == 'First Half'
            and p.get('action') == 'PLAY'
        ),
        None,
    )
    fh2 = next(
        (
            p for p in plan
            if p['chip'] == 'Free Hit'
            and p['half'] == 'Second Half'
            and p.get('action') == 'PLAY'
        ),
        None,
    )

    if fh1 and fh2 and fh1.get('gw') == 19 and fh2.get('gw') == 20:
        fh2['action'] = 'HOLD'
        fh2['gw'] = None
        fh2['detail'] = (
            'Cannot use the second Free Hit in GW20 immediately after '
            'using the first-half Free Hit in GW19.'
        )

    # Keep the plan chronologically ordered everywhere it is displayed.
    half_order = {'First Half': 0, 'Second Half': 1}
    plan.sort(
        key=lambda p: (
            half_order.get(p.get('half'), 99),
            p.get('gw') is None,
            p.get('gw') if p.get('gw') is not None else 99,
            p.get('chip', ''),
        )
    )

    return plan



def _player_identity(player):
    """Stable comparison key for chip squad IN/OUT analysis."""
    return (
        str(player.get('id', '')),
        str(player.get('web_name', player.get('name', ''))).strip().lower(),
        str(player.get('team_name', '')).strip().lower(),
    )


def _player_display_name(player):
    return str(player.get('web_name', player.get('name', 'Player')))


def _player_opponent_for_gw(player, gw):
    """
    Return the opponent for a player's fixture in one GW, expressed from the
    PLAYER'S perspective, e.g. 'Chelsea (H)' or 'Sunderland (A)'.

    generate_predictions.py stores upcoming_fixtures with team_display and
    opponent_display. team_display carries the player's own H/A venue, so use
    that venue beside the opponent name for intuitive FPL fixture notation.
    """
    key = f"GW{gw}"
    fixtures = player.get("upcoming_fixtures", {}) or {}

    if isinstance(fixtures, dict):
        fixture = fixtures.get(key)
        if isinstance(fixture, dict):
            opponent_display = str(
                fixture.get("opponent_display")
                or fixture.get("opponent")
                or ""
            ).strip()
            team_display = str(fixture.get("team_display") or "").strip()

            # Strip the opponent's own venue suffix because for an FPL player
            # table we want the player's fixture perspective instead.
            opponent_name = re.sub(
                r"\s*\((?:H|A)\)\s*$",
                "",
                opponent_display,
                flags=re.IGNORECASE,
            ).strip()

            venue_match = re.search(
                r"\((H|A)\)\s*$",
                team_display,
                flags=re.IGNORECASE,
            )
            venue = venue_match.group(1).upper() if venue_match else ""

            if opponent_name:
                return f"{opponent_name} ({venue})" if venue else opponent_name

    # Current-GW fallback for older prediction files without upcoming_fixtures.
    current_opp = str(player.get("opponent_team") or "").strip()
    if current_opp:
        return current_opp

    return "N/A"


def _player_official_fdr_for_gw(player, gw):
    """Return the official FPL fixture difficulty for this player/GW (1-5)."""
    key = f"GW{gw}"

    fixtures = player.get("upcoming_fixtures", {}) or {}
    if isinstance(fixtures, dict):
        fixture = fixtures.get(key)
        if isinstance(fixture, dict):
            # In the generated player fixture schema, team_fdr is the player's
            # official FPL fixture difficulty against that opponent.
            value = fixture.get("team_fdr")
            if value is not None:
                try:
                    return max(1, min(5, int(round(float(value)))))
                except (TypeError, ValueError):
                    pass

    # Current-GW / older-file fallback. These fields are official FPL FDR
    # display fields; Dynamic FDR is intentionally NOT used here.
    for field in ("team_fdr", "fixture_fdr", "fdr"):
        value = player.get(field)
        if value is not None:
            try:
                return max(1, min(5, int(round(float(value)))))
            except (TypeError, ValueError):
                pass

    return 3


def _format_official_fdr_badge(opponent, fdr):
    """Same badge markup used by predictions.py: opponent text + official FPL FDR."""
    safe_opponent = html.escape(str(opponent or "N/A"))
    fdr = max(1, min(5, int(fdr)))
    return f'<span class="fdr-badge fdr-{fdr}">{safe_opponent} ({fdr})</span>'


def _chip_squad_table(players, gw, label):
    """Create a compact DataFrame for a recommended FH/WC squad section."""
    rows = []
    for p in players:
        rows.append({
            'Role': label,
            'Player': _player_display_name(p),
            'Pos': POS_MAP.get(p.get('element_type'), 'MID'),
            'Team': p.get('team_name', 'N/A'),
            'Opponent': _player_opponent_for_gw(p, gw),
            'Price £M': round(
                (
                    float(p.get('now_cost', 0)) / 10.0
                    if float(p.get('now_cost', 0) or 0) > 20
                    else float(p.get('now_cost', 0) or 0)
                ),
                1,
            ),
            f'GW{gw} xP': round(player_gw_xp(p, gw), 2),
        })
    return pd.DataFrame(rows)


def render_chip_squad_details(item, current_squad):
    """
    Explain a Free Hit or Wildcard recommendation in practical FPL terms:
      - transfers OUT from the current generated squad;
      - transfers IN to the recommended chip squad;
      - recommended formation;
      - recommended XI and bench;
      - activation-GW xP comparison.

    Free Hit changes are temporary for that Gameweek.
    Wildcard changes are permanent and optimized over the displayed rolling window.
    """
    chip = item.get('chip')
    if chip not in {'Free Hit', 'Wildcard'}:
        return

    gw = item.get('gw')
    recommended_squad = item.get('recommended_squad', []) or []
    recommended_xi = item.get('recommended_xi', []) or []
    recommended_bench = item.get('recommended_bench', []) or []

    if not gw or not recommended_squad:
        return

    current_map = {_player_identity(p): p for p in current_squad}
    recommended_map = {_player_identity(p): p for p in recommended_squad}

    players_out = [
        p for key, p in current_map.items()
        if key not in recommended_map
    ]
    players_in = [
        p for key, p in recommended_map.items()
        if key not in current_map
    ]

    # Use one scoring definition everywhere in the chip planner:
    # best XI xP + one normal captain bonus.
    #
    # Previously this detail expander showed BASE XI xP while the summary above
    # showed captain-adjusted xP, so the same Free Hit appeared to have two
    # different scores.
    current_week = _normal_squad_week_score(current_squad, gw)
    rec_week = _normal_squad_week_score(recommended_squad, gw)

    current_xi = current_week.get('xi', [])
    current_bench = current_week.get('bench', [])
    current_formation = current_week.get('formation', '')
    current_xi_xp = float(current_week.get('xi_xp', 0.0) or 0.0)
    current_total_xp = float(current_week.get('normal_score', 0.0) or 0.0)
    current_captain = current_week.get('captain')

    rec_xi = rec_week.get('xi', [])
    rec_bench = rec_week.get('bench', [])
    rec_formation = rec_week.get('formation', '')
    rec_xi_xp = float(rec_week.get('xi_xp', 0.0) or 0.0)
    rec_total_xp = float(rec_week.get('normal_score', 0.0) or 0.0)
    rec_captain = rec_week.get('captain')

    title = (
        f"🔎 GW{gw} {chip} — view recommended squad & changes"
    )

    with st.expander(title, expanded=False):
        if chip == 'Free Hit':
            st.caption(
                "Temporary one-Gameweek squad. Your original squad returns after "
                f"GW{gw}."
            )
        else:
            window = item.get('comparison_window', []) or []
            if window:
                st.caption(
                    "Permanent Wildcard squad optimized for "
                    f"GW{window[0]}-GW{window[-1]}."
                )
            else:
                st.caption("Permanent Wildcard squad.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Current total xP (incl. C)",
            f"{current_total_xp:.2f}",
        )
        c2.metric(
            f"{chip} total xP (incl. C)",
            f"{rec_total_xp:.2f}",
            delta=f"{rec_total_xp - current_total_xp:+.2f}",
        )
        c3.metric(
            "Suggested changes",
            len(players_in),
        )
        c4.metric(
            "Formation",
            rec_formation or item.get('recommended_formation', 'N/A'),
        )

        current_cap_name = (
            _player_display_name(current_captain)
            if current_captain
            else 'N/A'
        )
        rec_cap_name = (
            _player_display_name(rec_captain)
            if rec_captain
            else 'N/A'
        )
        st.caption(
            f"Base XI: {current_xi_xp:.2f} → {rec_xi_xp:.2f} xP • "
            f"Captain: {current_cap_name} → {rec_cap_name} • "
            "Totals above include normal captaincy."
        )

        if players_in or players_out:
            st.markdown("##### Suggested transfers")
            left, right = st.columns(2)

            with left:
                st.markdown("**OUT**")
                if players_out:
                    out_rows = []
                    for p in sorted(
                        players_out,
                        key=lambda x: (
                            POS_MAP.get(x.get('element_type'), ''),
                            _player_display_name(x),
                        ),
                    ):
                        out_rows.append({
                            'Player': _player_display_name(p),
                            'Pos': POS_MAP.get(p.get('element_type'), 'MID'),
                            'Team': p.get('team_name', 'N/A'),
                            'Opponent': _player_opponent_for_gw(p, gw),
                            f'GW{gw} xP': round(player_gw_xp(p, gw), 2),
                        })
                    render_chip_plan_table(
                        pd.DataFrame(out_rows),
                        max_height=360,
                        compact=True,
                    )
                else:
                    st.success("No players need to leave.")

            with right:
                st.markdown("**IN**")
                if players_in:
                    in_rows = []
                    for p in sorted(
                        players_in,
                        key=lambda x: (
                            POS_MAP.get(x.get('element_type'), ''),
                            _player_display_name(x),
                        ),
                    ):
                        in_rows.append({
                            'Player': _player_display_name(p),
                            'Pos': POS_MAP.get(p.get('element_type'), 'MID'),
                            'Team': p.get('team_name', 'N/A'),
                            'Opponent': _player_opponent_for_gw(p, gw),
                            f'GW{gw} xP': round(player_gw_xp(p, gw), 2),
                        })
                    render_chip_plan_table(
                        pd.DataFrame(in_rows),
                        max_height=360,
                        compact=True,
                    )
                else:
                    st.success("Current squad already matches the optimized squad.")

        st.markdown("##### Recommended starting XI")
        xi_df = _chip_squad_table(
            rec_xi,
            gw,
            "XI",
        )
        if not xi_df.empty:
            render_chip_plan_table(
                xi_df,
                max_height=420,
                compact=True,
            )

        st.markdown("##### Recommended bench")
        bench_df = _chip_squad_table(
            rec_bench,
            gw,
            "Bench",
        )
        if not bench_df.empty:
            render_chip_plan_table(
                bench_df,
                max_height=320,
                compact=True,
            )




def render_triple_captain_squad_details(item, current_squad):
    """
    Show the actual squad/XI/captain behind a model-recommended Triple Captain.

    Triple Captain does not change the 15-man squad, so unlike Free Hit/Wildcard
    there are no IN/OUT transfers. The value here is showing the exact legal XI,
    bench, formation and the player receiving the armband.
    """
    if not item or item.get('chip') != 'Triple Captain':
        return

    gw = item.get('gw')
    if not gw or not current_squad:
        return

    xi, bench, formation, xi_xp = choose_best_weekly_xi(current_squad, gw)
    if not xi:
        return

    captain = max(xi, key=lambda p: player_gw_xp(p, gw))
    captain_xp = float(player_gw_xp(captain, gw) or 0.0)

    base_xi = float(xi_xp or 0.0)
    normal_captain_total = base_xi + captain_xp
    triple_captain_total = base_xi + (2.0 * captain_xp)

    title = f"🔎 GW{gw} Triple Captain — view recommended squad & captain"

    with st.expander(title, expanded=False):
        st.caption(
            "Triple Captain uses your existing 15-player squad. "
            "This shows the recommended XI, bench and the player receiving 3× points."
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Base XI xP",
            f"{base_xi:.2f}",
        )
        c2.metric(
            "Normal captain total",
            f"{normal_captain_total:.2f}",
        )
        c3.metric(
            "Triple Captain total",
            f"{triple_captain_total:.2f}",
            delta=f"+{captain_xp:.2f} vs normal captain",
        )
        c4.metric(
            "Triple Captain",
            _player_display_name(captain),
            delta=f"{captain_xp:.2f} xP × 3",
            delta_color="off",
        )

        st.caption(
            f"Recommended formation: **{formation or 'N/A'}** • "
            f"{_player_display_name(captain)} projects **{captain_xp:.2f} xP** "
            f"before captaincy, **{captain_xp * 3.0:.2f} xP** as Triple Captain."
        )

        st.markdown("##### Recommended starting XI")
        xi_rows = []
        captain_id = str(captain.get("id"))
        for p in xi:
            role = "TC" if str(p.get("id")) == captain_id else "XI"
            xi_rows.append({
                "Role": role,
                "Player": _player_display_name(p),
                "Pos": POS_MAP.get(p.get("element_type"), "MID"),
                "Team": p.get("team_name", "N/A"),
                "Opponent": _player_opponent_for_gw(p, gw),
                f"GW{gw} xP": round(player_gw_xp(p, gw), 2),
            })

        if xi_rows:
            render_chip_plan_table(
                pd.DataFrame(xi_rows),
                max_height=420,
                compact=True,
            )

        st.markdown("##### Recommended bench")
        bench_df = _chip_squad_table(
            bench,
            gw,
            "Bench",
        )
        if not bench_df.empty:
            render_chip_plan_table(
                bench_df,
                max_height=320,
                compact=True,
            )



def _player_by_id(players, player_id):
    for p in players or []:
        if str(p.get('id')) == str(player_id):
            return p
    return None


def _planned_result_week_metrics(result, gw, squad_override=None):
    """
    Calculate human-readable before/after-chip scoring for one planned GW.

    Returns NORMAL score (XI + normal captain bonus) and the score after the
    scheduled chip in `result['planned_chip_schedule']`.
    """
    if not result:
        return None

    squad = list(squad_override or result.get('squad', []) or [])
    if not squad:
        return None

    gw_key = f'GW{gw}'
    planned_schedule = result.get('planned_chip_schedule', {}) or {}
    planned_chip = planned_schedule.get(str(gw), planned_schedule.get(gw))

    # Use the MILP's actual weekly XI where available.
    xi_ids = (result.get('weekly_xi_ids', {}) or {}).get(gw_key, [])
    xi = [
        p for pid in xi_ids
        for p in [_player_by_id(squad, pid)]
        if p is not None
    ]

    if len(xi) != 11:
        xi, _, _, _ = choose_best_weekly_xi(squad, gw)

    if not xi:
        return None

    xi_xp = sum(player_gw_xp(p, gw) for p in xi)

    captain_id = (result.get('weekly_captain_ids', {}) or {}).get(gw_key)
    captain = _player_by_id(squad, captain_id)

    if captain is None or captain not in xi:
        captain = max(xi, key=lambda p: player_gw_xp(p, gw))

    captain_xp = player_gw_xp(captain, gw)
    normal_score = xi_xp + captain_xp

    bench = [p for p in squad if p not in xi]
    bench_xp = sum(player_gw_xp(p, gw) for p in bench)

    chip_score = normal_score
    chip_gain = 0.0

    if planned_chip == 'Bench Boost':
        chip_gain = bench_xp
        chip_score = normal_score + bench_xp
    elif planned_chip == 'Triple Captain':
        # Normal captain already contributes one extra copy; TC adds one more.
        chip_gain = captain_xp
        chip_score = normal_score + captain_xp

    return {
        'gw': gw,
        'chip': planned_chip,
        'xi': xi,
        'bench': bench,
        'captain': captain,
        'captain_xp': captain_xp,
        'xi_xp': xi_xp,
        'bench_xp': bench_xp,
        'normal_score': normal_score,
        'chip_score': chip_score,
        'chip_gain': chip_gain,
    }


def _normal_squad_week_score(squad, gw):
    """Best normal one-GW score for a fixed 15-man squad, including captain."""
    xi, bench, formation, xi_xp = choose_best_weekly_xi(squad, gw)
    if not xi:
        return {
            'xi': [], 'bench': [], 'formation': '',
            'captain': None, 'xi_xp': 0.0,
            'normal_score': 0.0,
        }

    captain = max(xi, key=lambda p: player_gw_xp(p, gw))
    captain_xp = player_gw_xp(captain, gw)

    return {
        'xi': xi,
        'bench': bench,
        'formation': formation,
        'captain': captain,
        'xi_xp': xi_xp,
        'normal_score': xi_xp + captain_xp,
    }



def render_chip_week_lineup_table(result, squad, gw, title, captain_id=None):
    """Render the exact XI/bench for one chip GW directly under that chip."""
    if not result or not squad:
        return

    gw_key = f'GW{gw}'
    xi_ids = (result.get('weekly_xi_ids', {}) or {}).get(gw_key, [])
    xi_id_set = {str(x) for x in xi_ids}

    if not xi_id_set:
        xi, bench, _, _ = choose_best_weekly_xi(squad, gw)
        xi_id_set = {str(p.get('id')) for p in xi}
    else:
        xi = [p for p in squad if str(p.get('id')) in xi_id_set]
        bench = [p for p in squad if str(p.get('id')) not in xi_id_set]

    if captain_id is None:
        captain_id = (result.get('weekly_captain_ids', {}) or {}).get(gw_key)

    captain_id = str(captain_id) if captain_id is not None else None

    rows = []
    ordered_players = list(xi) + list(bench)
    for p in ordered_players:
        pid = str(p.get('id'))
        role = 'XI' if pid in xi_id_set else 'Bench'
        if captain_id is not None and pid == captain_id:
            role = 'TC' if title.lower().find('triple captain') >= 0 else 'C'

        rows.append({
            'Role': role,
            'Player': p.get('web_name', ''),
            'Team': p.get('team_name', ''),
            'Pos': POS_MAP.get(p.get('element_type'), 'MID'),
            'Cost': f"£{float(p.get('now_cost', 0) or 0) / 10.0:.1f}M",
            f'GW{gw} xP': round(player_gw_xp(p, gw), 2),
        })

    st.markdown(f'###### {title}')
    render_chip_plan_table(
        pd.DataFrame(rows),
        max_height=420,
        compact=True,
    )



def calculate_planned_strategy_total(strategy, target_gws):
    """
    Calculate the projected total FPL score across the selected horizon AFTER
    following the user's planned chip strategy.

    Per GW:
      - normal week: best XI + normal captain
      - Bench Boost: best XI + captain + all four bench players
      - Triple Captain: best XI + two extra captain copies
      - Free Hit: use the generated temporary FH squad for that GW
      - Wildcard onward: use the generated post-WC permanent squad

    Returns both the chip-strategy total and a no-chip baseline using the opening
    permanent squad throughout the same selected horizon.
    """
    if not strategy or not target_gws:
        return None

    schedule = {
        int(gw): str(chip)
        for gw, chip in (strategy.get('chip_schedule', {}) or {}).items()
    }

    opening_result = strategy.get('opening_result') or {}
    opening_squad = opening_result.get('squad', []) or []
    wildcard_result = strategy.get('wildcard_result') or None

    specials = strategy.get('special_squads', []) or []
    special_lookup = {
        (str(item.get('chip')), int(item.get('gw'))): item
        for item in specials
        if item.get('chip') and item.get('gw') is not None
    }

    first_wc = strategy.get('planned_first_wildcard_gw')
    if first_wc is None:
        first_wc = strategy.get('opening_result', {}).get(
            'planned_first_wildcard_gw'
        )
    try:
        first_wc = int(first_wc) if first_wc is not None else None
    except (TypeError, ValueError):
        first_wc = None

    # If WC was selected in the first GW, opening_result itself is the WC squad.
    if first_wc is not None and target_gws and first_wc == min(target_gws):
        active_wc_result = opening_result
    else:
        active_wc_result = wildcard_result

    baseline_total = 0.0
    strategy_total = 0.0
    weekly_rows = []

    for gw in sorted(int(x) for x in target_gws):
        chip = schedule.get(gw)

        # Baseline = what the opening squad would score normally in this GW.
        baseline_week = _normal_squad_week_score(opening_squad, gw)
        baseline_score = float(baseline_week.get('normal_score', 0.0) or 0.0)
        baseline_total += baseline_score

        # Determine which squad actually exists in this GW after following plan.
        if chip == 'Free Hit':
            item = special_lookup.get(('Free Hit', gw))
            result = (item or {}).get('result') or {}
            squad = result.get('squad', []) or []
        elif first_wc is not None and gw >= first_wc and active_wc_result:
            result = active_wc_result
            squad = result.get('squad', []) or []
        else:
            result = opening_result
            squad = opening_squad

        if not squad:
            week_score = 0.0
            captain_name = 'N/A'
        elif chip in {'Bench Boost', 'Triple Captain'}:
            # Make sure the requested chip is applied even when this GW belongs
            # to the post-Wildcard squad.
            result_for_week = dict(result)
            schedule_for_result = dict(
                result_for_week.get('planned_chip_schedule', {}) or {}
            )
            schedule_for_result[str(gw)] = chip
            result_for_week['planned_chip_schedule'] = schedule_for_result

            metrics = _planned_result_week_metrics(
                result_for_week,
                gw,
                squad_override=squad,
            )
            week_score = float(metrics.get('chip_score', 0.0) or 0.0)
            captain = metrics.get('captain')
            captain_name = (
                captain.get('web_name', 'N/A')
                if isinstance(captain, dict)
                else 'N/A'
            )
        else:
            normal = _normal_squad_week_score(squad, gw)
            week_score = float(normal.get('normal_score', 0.0) or 0.0)
            captain = normal.get('captain')
            captain_name = (
                captain.get('web_name', 'N/A')
                if isinstance(captain, dict)
                else 'N/A'
            )

        strategy_total += week_score

        weekly_rows.append({
            'GW': f'GW{gw}',
            'Chip': chip or '—',
            'Projected score': round(week_score, 2),
            'Baseline score': round(baseline_score, 2),
            'Gain vs baseline': round(week_score - baseline_score, 2),
            'Captain': captain_name,
        })

    return {
        'baseline_total': round(baseline_total, 2),
        'strategy_total': round(strategy_total, 2),
        'strategy_gain': round(strategy_total - baseline_total, 2),
        'average_per_gw': round(
            strategy_total / max(len(target_gws), 1),
            2,
        ),
        'weekly_rows': weekly_rows,
    }


def render_planned_strategy_total_summary(strategy, target_gws):
    """Render a dashboard-style total after all planned chip decisions."""
    totals = calculate_planned_strategy_total(strategy, target_gws)
    if not totals:
        return

    st.markdown('### 🏆 Total points after following chip strategy')

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        'No-chip baseline',
        f"{totals['baseline_total']:.2f} xP",
    )
    c2.metric(
        'After chip strategy',
        f"{totals['strategy_total']:.2f} xP",
        delta=f"{totals['strategy_gain']:+.2f} xP",
    )
    c3.metric(
        'Average per GW',
        f"{totals['average_per_gw']:.2f} xP",
    )

    c4.metric(
        'Strategy gain',
        f"{totals['strategy_gain']:+.2f} xP",
    )

    with st.expander('View projected score by Gameweek', expanded=False):
        render_chip_plan_table(
            pd.DataFrame(totals['weekly_rows']),
            max_height=460,
            compact=True,
        )


def render_planned_chip_impact_summary(strategy, current_squad):
    """
    Keep the important output INSIDE the chip-planner area:
      - which player is captained / triple-captained;
      - score without the chip;
      - score with the chip;
      - expected gain;
      - Bench Boost bench contribution;
      - Free Hit / Wildcard squad score comparisons.
    """
    if not strategy:
        return

    schedule = strategy.get('chip_schedule', {}) or {}
    opening_result = strategy.get('opening_result') or {}
    opening_squad = opening_result.get('squad', []) or current_squad or []
    specials = strategy.get('special_squads', []) or []

    special_lookup = {
        (str(item.get('chip')), int(item.get('gw'))): item
        for item in specials
        if item.get('chip') and item.get('gw') is not None
    }

    if not schedule:
        return

    st.markdown('#### 📊 Planned chip impact')
    st.caption(
        'These are projected FPL scores for the specific chip Gameweeks. '
        'Triple Captain is shown as base XI → normal captain → Triple Captain; '
        'other chips compare the normal-captain score with the chip-adjusted score.'
    )

    for gw, chip in sorted(schedule.items()):
        gw = int(gw)

        if chip in {'Bench Boost', 'Triple Captain'}:
            metrics = _planned_result_week_metrics(
                opening_result,
                gw,
                squad_override=opening_squad,
            )
            if not metrics:
                continue

            captain = metrics['captain']
            captain_name = captain.get('web_name', 'Unknown') if captain else 'Unknown'

            st.markdown(f'##### GW{gw} — {chip}')

            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                'Without chip',
                f"{metrics['normal_score']:.2f} xP",
            )
            c2.metric(
                'With chip',
                f"{metrics['chip_score']:.2f} xP",
                delta=f"+{metrics['chip_gain']:.2f} xP",
            )

            if chip == 'Bench Boost':
                c3.metric(
                    'Bench contribution',
                    f"{metrics['bench_xp']:.2f} xP",
                )
                c4.metric(
                    'Captain',
                    captain_name,
                    delta=f"{metrics['captain_xp']:.2f} xP",
                    delta_color='off',
                )

                bench_rows = []
                for p in metrics['bench']:
                    bench_rows.append({
                        'Bench player': p.get('web_name', ''),
                        'Position': POS_MAP.get(p.get('element_type'), 'MID'),
                        'xP': round(player_gw_xp(p, gw), 2),
                    })
                if bench_rows:
                    render_chip_plan_table(
                        pd.DataFrame(bench_rows),
                        max_height=320,
                        compact=True,
                    )

                render_chip_week_lineup_table(
                    opening_result,
                    opening_squad,
                    gw,
                    f"GW{gw} Bench Boost squad",
                    captain_id=(opening_result.get('weekly_captain_ids', {}) or {}).get(
                        f'GW{gw}'
                    ),
                )

            else:  # Triple Captain
                # Show the scoring ladder explicitly:
                # base XI -> normal captain -> Triple Captain.
                #
                # xi_xp already includes the captain's ordinary single-player
                # score as part of the XI. Normal captaincy adds one extra copy;
                # Triple Captain adds two extra copies.
                base_score = float(metrics['xi_xp'])
                normal_captain_score = float(metrics['normal_score'])
                triple_captain_score = float(metrics['chip_score'])

                c1.metric(
                    'Base XI (no captain bonus)',
                    f"{base_score:.2f} xP",
                )
                c2.metric(
                    'With Captain',
                    f"{normal_captain_score:.2f} xP",
                    delta=f"+{metrics['captain_xp']:.2f} xP",
                )
                c3.metric(
                    'With Triple Captain',
                    f"{triple_captain_score:.2f} xP",
                    delta=f"+{metrics['captain_xp'] * 2.0:.2f} vs base",
                )
                c4.metric(
                    'Triple Captain',
                    captain_name,
                    delta=f"{metrics['captain_xp']:.2f} xP × 3",
                    delta_color='off',
                )

                st.caption(
                    f"{captain_name}: base player xP {metrics['captain_xp']:.2f}. "
                    f"Normal captain contribution = {metrics['captain_xp'] * 2:.2f} xP; "
                    f"Triple Captain contribution = {metrics['captain_xp'] * 3:.2f} xP. "
                    f"TC adds {metrics['captain_xp']:.2f} xP over normal captaincy."
                )

                # Keep the GW3 (or selected TC week) squad directly under the
                # Triple Captain section so it cannot visually appear beneath a
                # later Wildcard section.
                render_chip_week_lineup_table(
                    opening_result,
                    opening_squad,
                    gw,
                    f"GW{gw} Triple Captain squad",
                    captain_id=(opening_result.get('weekly_captain_ids', {}) or {}).get(
                        f'GW{gw}'
                    ),
                )

        elif chip in {'Free Hit', 'Wildcard'}:
            item = special_lookup.get((chip, gw))
            if not item:
                continue

            result = item.get('result') or {}
            recommended_squad = result.get('squad', []) or []
            rec_metrics = _planned_result_week_metrics(
                result,
                gw,
                squad_override=recommended_squad,
            )

            # For FH/WC result there may be no chip entry in its own schedule.
            # We only need its optimized normal one-week score.
            rec_normal = _normal_squad_week_score(recommended_squad, gw)
            before = _normal_squad_week_score(opening_squad, gw)

            before_score = before.get('normal_score', 0.0)
            after_score = rec_normal.get('normal_score', 0.0)
            gain = after_score - before_score
            captain = rec_normal.get('captain')
            captain_name = captain.get('web_name', 'Unknown') if captain else 'Unknown'

            st.markdown(f'##### GW{gw} — {chip}')
            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                'Current squad score',
                f"{before_score:.2f} xP",
            )
            c2.metric(
                f'{chip} squad score',
                f"{after_score:.2f} xP",
                delta=f"{gain:+.2f} xP",
            )
            c3.metric(
                'Captain',
                captain_name,
            )
            c4.metric(
                'Squad cost',
                f"£{float(result.get('squad_cost', 0.0) or 0.0):.1f}M",
            )



def render_planned_special_squad(item, current_squad):
    """Render a user-planned Free Hit or Wildcard squad generated by v10."""
    result = item.get('result') or {}
    chip = item.get('chip')
    gw = item.get('gw')
    squad = result.get('squad', []) or []
    xi = result.get('starting_xi', []) or []
    bench = result.get('bench', []) or []

    if chip not in {'Free Hit', 'Wildcard'} or not gw or not squad:
        return

    payload = {
        'chip': chip,
        'gw': gw,
        'recommended_squad': squad,
        'recommended_xi': xi,
        'recommended_bench': bench,
        'recommended_formation': result.get('formation', ''),
        'comparison_window': item.get('comparison_window', [gw]),
    }
    render_chip_squad_details(payload, current_squad)


def render_chip_plan_table(
    df,
    *,
    max_height=520,
    compact=True,
    target=None,
):
    """
    Render only the Team chip-planner audit tables with theme-aware text.

    The shared dashboard table CSS intentionally stays untouched. This local
    renderer gives these two chip tables one extra class and uses a selector
    that is more specific than the shared ``unified-page-table`` text rule, so
    Light mode keeps dark text and Dark mode gets readable light text.
    """
    host = target if target is not None else st

    if df is None:
        host.info("No data available.")
        return

    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    if df.empty:
        host.info("No data available.")
        return

    display_df = df.copy()
    display_df = display_df.where(pd.notna(display_df), "—")

    classes = "neo-table unified-page-table chip-plan-theme-table"
    if compact:
        classes += " unified-page-table-compact"

    table_html = display_df.to_html(
        index=False,
        border=0,
        classes=classes,
        escape=True,
        na_rep="—",
    )

    host.markdown(
        """
<style>
/* Team chip-planner only.
   Deliberately more specific than the shared table rule that otherwise forces
   black text in Dark mode. */
html body .neo-table-scroll table.neo-table.unified-page-table.chip-plan-theme-table th,
html body .neo-table-scroll table.neo-table.unified-page-table.chip-plan-theme-table td,
html body .neo-table-scroll table.neo-table.unified-page-table.chip-plan-theme-table th:first-child,
html body .neo-table-scroll table.neo-table.unified-page-table.chip-plan-theme-table td:first-child {
    color: var(--text-color) !important;
}

/* Keep chip-plan rows readable on hover in both Streamlit themes.
   The shared table hover rule was applying a very light background while
   these cells correctly switched to white text in Dark mode. */
html body .neo-table-scroll table.neo-table.unified-page-table.chip-plan-theme-table tbody tr:hover td,
html body .neo-table-scroll table.neo-table.unified-page-table.chip-plan-theme-table tbody tr:hover td:first-child {
    background: var(--secondary-background-color) !important;
    color: var(--text-color) !important;
}
</style>
""",
        unsafe_allow_html=True,
    )

    host.markdown(
        (
            '<div class="neo-table-scroll" '
            f'style="--neo-table-max-height:{int(max_height)}px;">'
            f"{table_html}</div>"
        ),
        unsafe_allow_html=True,
    )


def render_chip_planner(
    current_squad,
    full_player_pool,
    target_gws,
    all_available_gws,
    locked_player_ids=None,
):
    """Streamlit UI for both user-declared and model-recommended chip planning."""
    st.divider()
    st.subheader('🎴 Chip Strategy Planner')
    st.caption(
        'Either declare the chip weeks you want to use and regenerate the squad '
        'around that plan, or let the model analyse the best chip opportunities.'
    )

    # ------------------------------------------------------------------
    # USER-DECLARED CHIP PLAN
    # ------------------------------------------------------------------
    with st.expander('🎯 Plan my chip usage', expanded=False):
        st.caption(
            'Example: GW1 Bench Boost, GW2 Free Hit, GW3 Triple Captain, '
            'GW4 Wildcard. The opening squad will be optimized around those '
            'decisions rather than treating every Gameweek as a normal week.'
        )

        none_label = 'Not planned'
        gw_labels = [none_label] + [f'GW{gw}' for gw in target_gws]

        bb_choice = st.selectbox(
            'Bench Boost',
            gw_labels,
            key='manual_chip_bb',
        )

        fh_labels = [none_label] + [
            f'GW{gw}' for gw in target_gws if gw != 1
        ]
        fh_choice = st.selectbox(
            'Free Hit',
            fh_labels,
            key='manual_chip_fh',
        )

        tc_choice = st.selectbox(
            'Triple Captain',
            gw_labels,
            key='manual_chip_tc',
        )

        wc_choice = st.selectbox(
            'Wildcard',
            gw_labels,
            key='manual_chip_wc',
        )

        choices = {
            'Bench Boost': bb_choice,
            'Free Hit': fh_choice,
            'Triple Captain': tc_choice,
            'Wildcard': wc_choice,
        }

        manual_schedule = {}
        duplicate_gws = []
        for chip, label in choices.items():
            if label == none_label:
                continue
            gw = int(label.replace('GW', ''))
            if gw in manual_schedule:
                duplicate_gws.append(gw)
            manual_schedule[gw] = chip

        if duplicate_gws:
            st.error(
                'Only one chip can be used in a Gameweek. '
                f"Conflict in: {', '.join(f'GW{x}' for x in sorted(set(duplicate_gws)))}"
            )

        if manual_schedule:
            plan_text = ' → '.join(
                f"GW{gw}: {chip}"
                for gw, chip in sorted(manual_schedule.items())
            )
            st.info(f'Planned sequence: **{plan_text}**')

        if st.button(
            '🚀 Generate Team From My Chip Plan',
            type='primary',
            key='generate_from_manual_chip_plan',
            disabled=bool(duplicate_gws),
            width="stretch",
        ):
            # Planner modes are mutually exclusive. Clear the old automatic plan
            # before starting a manual strategy so stale recommendation state
            # cannot survive if this solve errors or Streamlit reruns mid-action.
            st.session_state.pop('chip_plan', None)
            st.session_state.pop('chip_opportunities', None)
            st.session_state.pop('chip_plan_range', None)

            with st.spinner('Optimizing opening squad and planned chip squads...'):
                strategy, strategy_err = solve_planned_chip_strategy(
                    full_player_pool,
                    target_gws,
                    locked_player_ids=locked_player_ids or [],
                    chip_schedule=manual_schedule,
                )

                if strategy_err:
                    st.error(strategy_err)
                else:
                    st.session_state.squad_data = strategy['opening_result']
                    _opening_ids = [
                        p.get('id') for p in strategy['opening_result'].get('squad', [])
                        if p.get('id') is not None
                    ]
                    if len(_opening_ids) == 15:
                        st.session_state['persisted_model_optimal_team_ids'] = list(_opening_ids)
                        st.session_state['persisted_model_optimal_horizon'] = (
                            int(target_gws[0]), int(target_gws[-1])
                        )
                    st.session_state['manual_chip_strategy'] = strategy
                    st.session_state['manual_chip_strategy_signature'] = (
                        target_gws[0],
                        target_gws[-1],
                        tuple(sorted(manual_schedule.items())),
                    )

                    # Manual lineup/captain overrides refer to the old squad.
                    st.session_state.pop('custom_starting_xi', None)
                    st.session_state.pop('custom_bench', None)
                    st.session_state.pop('custom_lineup_active', None)
                    st.session_state.pop('captaincy_choices', None)

                    st.success('Squad regenerated. Chip-by-chip score impact is shown below.')
                    st.rerun()

    saved_manual_strategy = st.session_state.get('manual_chip_strategy')
    if saved_manual_strategy:
        saved_schedule = saved_manual_strategy.get('chip_schedule', {})
        if saved_schedule:
            st.markdown('#### Active planned chip strategy')
            st.write(
                ' • '.join(
                    f"**GW{gw}: {chip}**"
                    for gw, chip in sorted(saved_schedule.items())
                )
            )

            effective = saved_manual_strategy.get('opening_effective_gws', [])
            if effective:
                st.caption(
                    'Opening permanent squad is optimized for: '
                    + ', '.join(f'GW{gw}' for gw in effective)
                    + '. Free Hit weeks are excluded from permanent-squad value; '
                      'a Wildcard ends the opening-squad planning window.'
                )

            render_planned_chip_impact_summary(
                saved_manual_strategy,
                current_squad,
            )

            render_planned_strategy_total_summary(
                saved_manual_strategy,
                target_gws,
            )

            specials = saved_manual_strategy.get('special_squads', []) or []
            if specials:
                st.markdown('##### 🔄 Free Hit / Wildcard generated squads')
                for item in specials:
                    render_planned_special_squad(
                        item,
                        current_squad,
                    )

    with st.expander('Chip availability / already-used chips', expanded=False):
        chip_options = ['Bench Boost', 'Triple Captain', 'Free Hit', 'Wildcard']

        imported_chip_info = st.session_state.get("fpl_import_info") or {}
        if imported_chip_info.get("chip_history_loaded"):
            imported_usage = imported_chip_info.get("chip_usage", []) or []
            if imported_usage:
                imported_usage_text = ", ".join(
                    f"GW{int(row['gw'])} {row['chip']}"
                    for row in imported_usage
                    if row.get("gw") is not None and row.get("chip")
                )
                st.caption(
                    "Auto-filled from the loaded FPL Team ID: "
                    f"**{imported_usage_text}**. You can still edit the fields below."
                )
            else:
                st.caption(
                    "FPL Team ID chip history loaded successfully; no used planner "
                    "chips were detected yet."
                )

        used_first = st.multiselect(
            'Already used in GW1-19',
            chip_options,
            key='chips_used_first_half',
        )
        used_second = st.multiselect(
            'Already used in GW20-38',
            chip_options,
            key='chips_used_second_half',
        )

    if not target_gws:
        st.info('Select at least one Gameweek to analyse chips.')
        return

    if st.button('🧠 Analyse Chip Plan', type='primary', key='analyse_chip_plan'):
        # Planner modes are mutually exclusive. Starting a fresh model analysis
        # retires any previously generated manual chip strategy.
        st.session_state.pop('manual_chip_strategy', None)
        st.session_state.pop('manual_chip_strategy_signature', None)

        with st.spinner('Evaluating Bench Boost, Triple Captain, Free Hit and Wildcard opportunities...'):
            opportunities = compute_stateful_chip_opportunities(
                current_squad,
                full_player_pool,
                target_gws,
                all_available_gws=all_available_gws,
                used_first_half=used_first,
                used_second_half=used_second,
            )
            plan = build_chip_plan(
                opportunities,
                target_gws,
                used_first_half=used_first,
                used_second_half=used_second,
            )
            st.session_state['chip_opportunities'] = opportunities
            st.session_state['chip_plan'] = plan
            st.session_state['chip_plan_range'] = (
                target_gws[0], target_gws[-1],
                tuple(sorted(used_first)), tuple(sorted(used_second))
            )

    plan = st.session_state.get('chip_plan', [])
    opportunities = st.session_state.get('chip_opportunities', [])
    saved_range = st.session_state.get('chip_plan_range')
    current_plan_signature = (
        target_gws[0], target_gws[-1],
        tuple(sorted(used_first)), tuple(sorted(used_second))
    )

    if saved_range != current_plan_signature:
        st.info('Gameweek horizon changed. Click **Analyse Chip Plan** to refresh the recommendations.')
        return

    if not plan:
        st.info('Click **Analyse Chip Plan** to generate a squad-specific strategy.')
        return

    playable = [p for p in plan if p.get('action') == 'PLAY']
    playable = sorted(playable, key=lambda p: p.get('gw') or 99)

    if playable:
        st.markdown('#### Recommended plan')
        for item in playable:
            st.success(
                f"**GW{item['gw']} — {item['chip']}**  |  "
                f"Chip score: **{item['score']}/10**  |  "
                f"Expected gain: **+{item['gain']:.1f} xP**  |  {item['detail']}"
            )

        # Show the concrete squad/XI behind every recommendation where a lineup
        # view adds value. Free Hit/Wildcard show the optimized replacement squad
        # and transfers; Triple Captain shows the current squad's optimized XI,
        # bench and the exact captain receiving 3x points.
        squad_detail_items = [
            item for item in playable
            if item.get('chip') in {'Free Hit', 'Wildcard', 'Triple Captain'}
        ]
        if squad_detail_items:
            st.markdown('#### Suggested chip squads')
            st.caption(
                'Open a recommendation to see the squad, formation and lineup. '
                'Free Hit/Wildcard include players IN/OUT; Triple Captain shows '
                'the exact recommended captain and 3x scoring impact.'
            )
            for item in squad_detail_items:
                if item.get('chip') == 'Triple Captain':
                    render_triple_captain_squad_details(
                        item,
                        current_squad,
                    )
                else:
                    render_chip_squad_details(
                        item,
                        item.get('baseline_squad') or current_squad,
                    )
    else:
        st.info('No chip clears the value safeguards inside the selected horizon. Recommendation: **HOLD**.')

    st.markdown('#### Chip-by-chip view')

    def _chip_plan_explanatory_reason(item, all_opportunities, full_plan, squad):
        """Explain *why* the selected chip/week won instead of repeating gain."""
        chip = item.get('chip', '')
        gw = item.get('gw')
        action = item.get('action')

        if action != 'PLAY' or gw is None:
            return item.get('detail', '')

        # Restrict comparisons to the same half and currently analysed window.
        half_start, half_end = (1, 19) if int(gw) <= 19 else (20, 38)
        chip_opps = [
            o for o in all_opportunities
            if o.get('chip') == chip
            and half_start <= int(o.get('gw', 0) or 0) <= half_end
        ]

        # Other scheduled chips make those GWs unavailable to this chip.
        occupied_by_other = {
            int(p.get('gw')): p.get('chip')
            for p in full_plan
            if p.get('action') == 'PLAY'
            and p.get('gw') is not None
            and p.get('chip') != chip
        }
        legal_non_conflicting = [
            o for o in chip_opps
            if int(o.get('gw', 0) or 0) not in occupied_by_other
            and not (chip == 'Free Hit' and int(o.get('gw', 0) or 0) == 1)
        ]

        absolute_best = max(chip_opps, key=lambda o: float(o.get('gain', 0.0) or 0.0), default=None)
        available_best = max(legal_non_conflicting, key=lambda o: float(o.get('gain', 0.0) or 0.0), default=None)

        chosen_is_available_best = (
            available_best is not None
            and int(available_best.get('gw', -1)) == int(gw)
        )

        conflict_note = ''
        if absolute_best is not None and int(absolute_best.get('gw', -1)) != int(gw):
            blocked_gw = int(absolute_best.get('gw', -1))
            blocker = occupied_by_other.get(blocked_gw)
            if blocker:
                conflict_note = f' GW{blocked_gw} scores higher for this chip but is reserved for {blocker}.'

        # Count how much a temporary/permanent optimized squad differs from the
        # current 15. This gives the reason column useful structural context.
        recommended = item.get('recommended_squad', []) or []
        baseline_squad = item.get('baseline_squad') or squad
        squad_changes = 0
        if recommended and baseline_squad:
            current_keys = {lineup_player_key(p) for p in baseline_squad}
            recommended_keys = {lineup_player_key(p) for p in recommended}
            squad_changes = len(recommended_keys - current_keys)

        if chip == 'Wildcard':
            window = item.get('comparison_window', []) or []
            if window:
                window_text = f'GW{window[0]}–GW{window[-1]}'
            else:
                window_text = f'GW{gw}'
            lead = 'Best non-conflicting Wildcard window in the selected horizon' if chosen_is_available_best else 'Selected Wildcard window after chip conflicts are resolved'
            changes = f'; rebuilds {squad_changes} of 15 squad slots' if squad_changes else ''
            return f'{lead}; the optimized permanent squad keeps its advantage across {window_text}{changes}.{conflict_note}'.strip()

        if chip == 'Free Hit':
            lead = 'Best non-conflicting one-week squad gap in the selected horizon' if chosen_is_available_best else 'Selected one-week spike after chip conflicts are resolved'
            changes = f'; {squad_changes} temporary squad changes exploit the GW{gw} fixture set' if squad_changes else f'; optimized specifically for the GW{gw} fixture set'
            return f'{lead}{changes}.{conflict_note}'.strip()

        if chip == 'Bench Boost':
            expiry = ' It is also scheduled before the GW19 chip reset.' if int(gw) <= 19 else ' It is also scheduled before the GW38 chip reset.'
            lead = 'Best non-conflicting bench-total week in the selected horizon' if chosen_is_available_best else 'Best available bench-total slot after chip conflicts are resolved'
            return f'{lead}; all four bench scores count instead of being left unused.{expiry}{conflict_note}'.strip()

        if chip == 'Triple Captain':
            detail = str(item.get('detail', '') or '')
            captain_name = detail.split(' projects ')[0].strip() if ' projects ' in detail else 'The selected captain'
            lead = 'Best non-conflicting captain projection in the selected horizon' if chosen_is_available_best else 'Best available captain slot after chip conflicts are resolved'
            return f'{lead}; {captain_name} receives the extra third copy of captain points in GW{gw}.{conflict_note}'.strip()

        return item.get('detail', '')

    # Chronological display: chip usage is shown in ascending Gameweek order.
    # HOLD rows are placed after scheduled chips inside each half.
    half_order = {'First Half': 0, 'Second Half': 1}
    display_plan = sorted(
        plan,
        key=lambda p: (
            half_order.get(p.get('half'), 99),
            p.get('gw') is None,
            p.get('gw') if p.get('gw') is not None else 99,
            p.get('chip', ''),
        ),
    )

    plan_rows = []
    for item in display_plan:
        plan_rows.append({
            'Half': item['half'],
            'Chip': item['chip'],
            'Recommendation': (
                f"GW{item['gw']}" if item.get('action') == 'PLAY' and item.get('gw') else 'HOLD'
            ),
            'Chip Score / 10': item['score'],
            'Expected Gain xP': round(float(item['gain']), 2),
            'Reason': _chip_plan_explanatory_reason(
                item, opportunities, display_plan, current_squad
            ),
        })
    render_chip_plan_table(
        pd.DataFrame(plan_rows),
        max_height=520,
        compact=True,
    )

    if opportunities:
        st.markdown('#### Gameweek opportunity map')
        opp_df = pd.DataFrame(opportunities)
        pivot = opp_df.pivot_table(
            index='gw',
            columns='chip',
            values='score',
            aggfunc='max',
        )
        # Always show the opportunity map in true chronological order.
        pivot = pivot.sort_index()
        pivot.index = [f'GW{int(gw)}' for gw in pivot.index]
        render_chip_plan_table(
            pivot.round(1).reset_index().rename(columns={"index": "Gameweek"}),
            max_height=500,
            compact=True,
        )

    st.caption(
        'Long-range xP is naturally less certain than near-term xP. Re-run the '
        'planner after every Gameweek so live 26/27 minutes, starts, form and '
        'underlying data can update the strategy.'
    )


# -----------------------------------------------------------------------------
# MANUAL STARTING-XI EDITING
# -----------------------------------------------------------------------------
VALID_FPL_FORMATIONS = {
    (3, 5, 2), (3, 4, 3), (4, 5, 1), (4, 4, 2),
    (4, 3, 3), (5, 4, 1), (5, 3, 2), (5, 2, 3),
}


def lineup_player_key(player):
    """Stable key for session-state XI/bench swaps."""
    for key in ['id', 'element', 'player_id', 'code']:
        value = player.get(key)
        if value is not None and str(value).strip() != '':
            return f"id:{value}"

    return (
        f"name_team:"
        f"{str(player.get('web_name', '')).strip().lower()}|"
        f"{str(player.get('team_name', '')).strip().lower()}"
    )


def lineup_formation(starting_xi):
    """Return DEF-MID-FWD formation string if XI is legal, else None."""
    if len(starting_xi) != 11:
        return None

    gkp = sum(1 for p in starting_xi if p.get('element_type') == 1)
    defs = sum(1 for p in starting_xi if p.get('element_type') == 2)
    mids = sum(1 for p in starting_xi if p.get('element_type') == 3)
    fwds = sum(1 for p in starting_xi if p.get('element_type') == 4)

    if gkp != 1:
        return None

    shape = (defs, mids, fwds)
    if shape not in VALID_FPL_FORMATIONS:
        return None

    return f"{defs}-{mids}-{fwds}"


def lineup_horizon_xp(starting_xi, target_gws):
    """Total xP of the active XI across exactly the selected horizon."""
    return round(
        sum(
            player_gw_xp(p, gw)
            for p in starting_xi
            for gw in target_gws
        ),
        2,
    )


def player_swap_label(player, target_gws):
    """Readable unique label using xP over exactly the selected horizon."""
    pos = POS_MAP.get(player.get('element_type'), 'MID')
    horizon_xp = sum(player_gw_xp(player, gw) for gw in target_gws)
    return (
        f"{player.get('web_name', 'Player')} "
        f"({pos} · {player.get('team_name', 'N/A')} · "
        f"{horizon_xp:.1f} xP)"
    )


# -----------------------------------------------------------------------------
# CAPTAIN / VICE-CAPTAIN PLANNER
# -----------------------------------------------------------------------------
def suggested_captaincy(starting_xi, gw):
    from utils.shared_team_optimizer import choose_model_captain
    # Explicit risk preferences remain available alongside the balanced default.
    strategy=st.session_state.get('captaincy_shared_strategy','Balanced')
    if str(strategy).lower() in ('safe','aggressive'):
        from utils.captaincy_decisions import ranked
        picks=ranked(starting_xi,gw,strategy=strategy,limit=2)
        if len(picks)>=2:
            return picks[0]['player'],picks[1]['player']
    # Respect the joint solve's raw-xP guardrail when this is its exact XI.
    result=st.session_state.get('squad_data',{}) or {}
    ids=(result.get('weekly_xi_ids') or {}).get(f'GW{gw}',[])
    cid=(result.get('weekly_captain_ids') or {}).get(f'GW{gw}')
    matches={str(p.get('id')) for p in starting_xi}==set(map(str,ids))
    captain=next((p for p in starting_xi if matches and str(p.get('id'))==str(cid)),None)
    captain=captain or choose_model_captain(starting_xi,gw)
    vice=choose_model_captain([p for p in starting_xi if p is not captain],gw)
    return captain,vice



def resolve_captaincy_for_gw(starting_xi, gw, saved_choices):
    """Use valid manual captaincy if saved; otherwise use model suggestions."""
    suggested_c, suggested_vc = suggested_captaincy(starting_xi, gw)
    by_key = {lineup_player_key(p): p for p in starting_xi}
    saved = (saved_choices or {}).get(str(gw), {})

    captain = by_key.get(saved.get('captain_key')) or suggested_c
    vice = by_key.get(saved.get('vice_key')) or suggested_vc

    if vice is None or (
        captain is not None
        and lineup_player_key(vice) == lineup_player_key(captain)
    ):
        candidates = [
            p for p in starting_xi
            if captain is None
            or lineup_player_key(p) != lineup_player_key(captain)
        ]
        candidates = sorted(
            candidates,
            key=lambda p: player_gw_xp(p, gw),
            reverse=True,
        )
        vice = candidates[0] if candidates else None

    is_manual = saved.get('captain_key') in by_key
    return captain, vice, is_manual


def captaincy_horizon_summary(starting_xi, target_gws, saved_choices):
    """
    Build per-GW captaincy rows and the total captain bonus.
    Normal captaincy doubles points, so one extra copy of captain xP is added.
    """
    rows = []
    bonus = 0.0

    for gw in target_gws:
        captain, vice, is_manual = resolve_captaincy_for_gw(
            starting_xi, gw, saved_choices
        )
        captain_xp = player_gw_xp(captain, gw) if captain else 0.0
        vice_xp = player_gw_xp(vice, gw) if vice else 0.0
        bonus += captain_xp

        rows.append({
            'GW': f'GW{gw}',
            'Captain': captain.get('web_name', 'N/A') if captain else 'N/A',
            'Captain xP': round(captain_xp, 2),
            'Vice Captain': vice.get('web_name', 'N/A') if vice else 'N/A',
            'VC xP': round(vice_xp, 2),
            'Captain Bonus': round(captain_xp, 2),
            'Source': 'Manual' if is_manual else 'Suggested',
        })

    return rows, round(bonus, 2)


# Card HTML Generator
def generate_card_html(
    p,
    target_gws,
    is_bench=False,
    captain_key=None,
    vice_key=None,
):
    # [KEYWORD: TEAM_SHARED_PLAYER_CARD] Values and click callbacks stay owned
    # by Team; the visual markup is the same renderer used by History.
    from utils.components import player_card_html
    key = lineup_player_key(p)
    marker = ("C" if not is_bench and captain_key and key == captain_key else
              "VC" if not is_bench and vice_key and key == vice_key else "")
    cost = float(p.get('now_cost',0) or 0)
    cost = cost/10 if cost>20 else cost
    pending = str(st.session_state.get("team_pending_removed_player", "")) == str(p.get("id", ""))
    value = sum(player_gw_xp(p,gw) for gw in target_gws)
    return player_card_html(name=p.get('web_name') or 'Player', team=p.get('team_name',''),
                            position=POS_MAP.get(p.get('element_type'),'MID'),
                            value='—' if pending else f'{value:.1f}', unit='Replace' if pending else 'xP',
                            marker=marker,cost=None if pending else cost,bench=is_bench,empty=pending)


def _persist_active_team_state(active_xi, active_bench, squad_data):
    """Persist one legal 15-player Team-page squad after an interactive edit."""
    full_squad = list(active_xi) + list(active_bench)
    ids = [p.get("id") for p in full_squad if p.get("id") is not None]

    if len(ids) != 15 or len(set(str(x) for x in ids)) != 15:
        return False, "A legal FPL squad must contain 15 unique players."

    # Max three players per club.
    team_counts = {}
    for p in full_squad:
        team_key = str(p.get("team_id") or p.get("team_name") or "")
        team_counts[team_key] = team_counts.get(team_key, 0) + 1
        if team_counts[team_key] > 3:
            return False, f"That change would create more than 3 players from {p.get('team_name', 'one club')}."

    formation = lineup_formation(active_xi)
    if formation is None:
        return False, "That change would create an invalid FPL starting formation."

    st.session_state.custom_starting_xi = list(active_xi)
    st.session_state.custom_bench = list(active_bench)
    st.session_state.custom_lineup_active = True
    st.session_state["team_squad_mode"] = "user"
    st.session_state["persisted_user_team_squad_ids"] = list(ids)
    st.session_state["persisted_team_squad_ids"] = list(ids)

    if isinstance(squad_data, dict):
        squad_data["starting_xi"] = list(active_xi)
        squad_data["bench"] = list(active_bench)
        squad_data["squad"] = list(full_squad)
        squad_data["formation"] = formation
        squad_data["squad_cost"] = round(
            sum(float(p.get("now_cost", 0) or 0) for p in full_squad) / 10.0,
            1,
        )
        st.session_state.squad_data = squad_data

    for key in (
        "chip_plan",
        "chip_opportunities",
        "chip_plan_range",
        "manual_chip_strategy",
        "manual_chip_strategy_signature",
    ):
        st.session_state.pop(key, None)

    return True, None


def _replace_player_in_active_team(old_player, new_player, active_xi, active_bench, squad_data):
    """Replace one squad player with another player of the same FPL position."""
    if old_player is None or new_player is None:
        return False, "Could not resolve that replacement."

    if int(old_player.get("element_type", 0) or 0) != int(new_player.get("element_type", 0) or 0):
        return False, "Replacement must be from the same FPL position."

    old_key = lineup_player_key(old_player)
    new_key = lineup_player_key(new_player)

    existing_keys = {
        lineup_player_key(p)
        for p in (list(active_xi) + list(active_bench))
    }
    if new_key in existing_keys and new_key != old_key:
        return False, "That player is already in your squad."

    next_xi = [
        new_player if lineup_player_key(p) == old_key else p
        for p in active_xi
    ]
    next_bench = [
        new_player if lineup_player_key(p) == old_key else p
        for p in active_bench
    ]

    ok, err = _persist_active_team_state(next_xi, next_bench, squad_data)
    if ok:
        st.session_state.pop("team_pending_removed_player", None)
    return ok, err


def _valid_swap_candidates(selected_player, active_xi, active_bench, selected_is_bench):
    """
    Return legal counterpart players for a XI/bench swap.

    This is what makes formation changes dynamic: a MID/FWD can be benched for a
    DEF only when the resulting XI matches one of FPL's legal formations.
    """
    selected_key = lineup_player_key(selected_player)
    candidates = active_xi if selected_is_bench else active_bench
    valid = []

    for candidate in candidates:
        candidate_key = lineup_player_key(candidate)

        if selected_is_bench:
            proposed_xi = [
                selected_player if lineup_player_key(p) == candidate_key else p
                for p in active_xi
            ]
        else:
            proposed_xi = [
                candidate if lineup_player_key(p) == selected_key else p
                for p in active_xi
            ]

        if lineup_formation(proposed_xi) is not None:
            valid.append(candidate)

    return valid


def _apply_xi_bench_swap(selected_player, counterpart, active_xi, active_bench, selected_is_bench, squad_data):
    selected_key = lineup_player_key(selected_player)
    counterpart_key = lineup_player_key(counterpart)

    if selected_is_bench:
        next_xi = [
            selected_player if lineup_player_key(p) == counterpart_key else p
            for p in active_xi
        ]
        next_bench = [
            counterpart if lineup_player_key(p) == selected_key else p
            for p in active_bench
        ]
    else:
        next_xi = [
            counterpart if lineup_player_key(p) == selected_key else p
            for p in active_xi
        ]
        next_bench = [
            selected_player if lineup_player_key(p) == counterpart_key else p
            for p in active_bench
        ]

    return _persist_active_team_state(next_xi, next_bench, squad_data)



_TEAM_PITCH_FRAGMENT = "team_pitch"
_TEAM_PLAYER_ACTIONS_FRAGMENT = "team_player_actions"
_TEAM_KEYED_FRAGMENTS = "key" in signature(st.fragment).parameters


def _open_team_player_actions(player_id):
    st.session_state["team_selected_player_id"] = str(player_id)
    if _TEAM_KEYED_FRAGMENTS:
        st.rerun(_TEAM_PLAYER_ACTIONS_FRAGMENT)


def _close_team_player_actions():
    st.session_state.pop("team_selected_player_id", None)


def _dismiss_team_player_actions():
    _close_team_player_actions()
    if _TEAM_KEYED_FRAGMENTS:
        st.rerun(_TEAM_PLAYER_ACTIONS_FRAGMENT)


def _toggle_pending_team_player_removal(selected_id):
    if st.session_state.get("team_pending_removed_player") == selected_id:
        st.session_state.pop("team_pending_removed_player", None)
    else:
        st.session_state["team_pending_removed_player"] = selected_id
    if _TEAM_KEYED_FRAGMENTS:
        # The card itself also displays the pending removal marker.
        st.rerun(_TEAM_PITCH_FRAGMENT)


def _render_team_player_overlay(
    selected_id,
    active_xi,
    active_bench,
    all_players,
    target_gws,
    squad_data,
):
    selected = next(
        (
            p for p in (list(active_xi) + list(active_bench))
            if str(p.get("id")) == str(selected_id)
        ),
        None,
    )
    if selected is None:
        _close_team_player_actions()
        return

    selected_key = lineup_player_key(selected)
    is_bench = any(lineup_player_key(p) == selected_key for p in active_bench)
    action_gw = int(target_gws[0])
    horizon_xp = lineup_horizon_xp([selected], target_gws)

    with st.container(key="team_player_overlay"):
        h1, h2 = st.columns([5, 1])
        h1.markdown(
            f"### {selected.get('web_name', 'Player')} · "
            f"{POS_MAP.get(selected.get('element_type'), 'MID')} · "
            f"{selected.get('team_name', 'N/A')}"
        )
        if target_gws:
            gw_start = int(target_gws[0])
            gw_end = int(target_gws[-1])
            gw_range_label = (
                f"GW{gw_start}"
                if gw_start == gw_end
                else f"GW{gw_start} - GW{gw_end}"
            )
        else:
            gw_range_label = "Selected horizon"

        h1.caption(
            f"{'Bench' if is_bench else 'Starting XI'} · "
            f"{horizon_xp:.1f} xP · {gw_range_label}"
        )

        h2.button(
            "✕",
            key=f"overlay_close_{selected_id}",
            on_click=_dismiss_team_player_actions,
            width="stretch",
        )

        if not is_bench:
            c1, c2 = st.columns(2)

            if c1.button(
                "Captain",
                key=f"overlay_c_{selected_id}_{action_gw}",
                width="stretch",
            ):
                _, current_vc, _ = resolve_captaincy_for_gw(
                    active_xi,
                    action_gw,
                    st.session_state.captaincy_choices,
                )
                vc_key = (
                    lineup_player_key(current_vc)
                    if current_vc and lineup_player_key(current_vc) != selected_key
                    else next(
                        (
                            lineup_player_key(p)
                            for p in sorted(
                                active_xi,
                                key=lambda q: player_gw_xp(q, action_gw),
                                reverse=True,
                            )
                            if lineup_player_key(p) != selected_key
                        ),
                        None,
                    )
                )
                st.session_state.captaincy_choices[str(action_gw)] = {
                    "captain_key": selected_key,
                    "vice_key": vc_key,
                }
                _close_team_player_actions()
                st.rerun()

            if c2.button(
                "Vice Captain",
                key=f"overlay_vc_{selected_id}_{action_gw}",
                width="stretch",
            ):
                current_c, _, _ = resolve_captaincy_for_gw(
                    active_xi,
                    action_gw,
                    st.session_state.captaincy_choices,
                )
                c_key = (
                    lineup_player_key(current_c)
                    if current_c and lineup_player_key(current_c) != selected_key
                    else next(
                        (
                            lineup_player_key(p)
                            for p in sorted(
                                active_xi,
                                key=lambda q: player_gw_xp(q, action_gw),
                                reverse=True,
                            )
                            if lineup_player_key(p) != selected_key
                        ),
                        None,
                    )
                )
                st.session_state.captaincy_choices[str(action_gw)] = {
                    "captain_key": c_key,
                    "vice_key": selected_key,
                }
                _close_team_player_actions()
                st.rerun()

        st.markdown("##### Lineup")
        valid_swaps = _valid_swap_candidates(
            selected,
            active_xi,
            active_bench,
            selected_is_bench=is_bench,
        )
        valid_swaps = sorted(
            valid_swaps,
            key=lambda p: lineup_horizon_xp([p], target_gws),
            reverse=True,
        )

        if valid_swaps:
            swap_labels = {
                (
                    f"{p.get('web_name')} · "
                    f"{POS_MAP.get(p.get('element_type'), 'MID')} · "
                    f"{p.get('team_name')} · "
                    f"{lineup_horizon_xp([p], target_gws):.1f} xP"
                ): lineup_player_key(p)
                for p in valid_swaps
            }
            swap_label = st.selectbox(
                "Starter to bench:" if is_bench else "Bench player to bring on:",
                options=list(swap_labels.keys()),
                key=f"overlay_swap_{selected_id}",
            )
            if st.button(
                "⬆ Move to XI" if is_bench else "⬇ Send to Bench",
                type="primary",
                key=f"overlay_swap_go_{selected_id}",
                width="stretch",
            ):
                counterpart_key = swap_labels[swap_label]
                counterpart = next(
                    p for p in valid_swaps
                    if lineup_player_key(p) == counterpart_key
                )
                ok, err = _apply_xi_bench_swap(
                    selected,
                    counterpart,
                    active_xi,
                    active_bench,
                    selected_is_bench=is_bench,
                    squad_data=squad_data,
                )
                if not ok:
                    st.error(err)
                else:
                    _close_team_player_actions()
                    st.rerun()

        r1, r2 = st.columns(2)
        show_replacements = r1.toggle(
            "Show replacements",
            key=f"overlay_show_replacements_{selected_id}",
        )
        pending = (
            str(st.session_state.get("team_pending_removed_player", ""))
            == str(selected_id)
        )
        r2.button(
            "↩ Undo Remove" if pending else "🗑 Remove",
            key=f"overlay_remove_{selected_id}",
            on_click=_toggle_pending_team_player_removal,
            args=(selected_id,),
            width="stretch",
        )

        if show_replacements or pending:
            current_keys = {lineup_player_key(p) for p in (*active_xi, *active_bench)}
            ranked_candidates = sorted(
                (
                    (lineup_horizon_xp([p], target_gws), p)
                    for p in all_players
                    if p.get("element_type") == selected.get("element_type")
                    and lineup_player_key(p) not in current_keys
                    and float(p.get("availability_multiplier", 1.0) or 0.0) > 0.0
                ),
                key=lambda option: option[0],
                reverse=True,
            )
            repl_labels = {
                (
                    f"{p.get('web_name')} · {p.get('team_name')} · "
                    f"£{(float(p.get('now_cost', 0) or 0)/10.0):.1f}m · "
                    f"{xp:.1f} xP"
                ): p
                for xp, p in ranked_candidates
            }
            if repl_labels:
                repl_label = st.selectbox(
                    f"{POS_MAP.get(selected.get('element_type'), 'Players')} ranked by xP",
                    options=list(repl_labels),
                    key=f"overlay_replace_{selected_id}",
                )
                if st.button(
                    "🔁 Replace",
                    type="primary",
                    key=f"overlay_replace_go_{selected_id}",
                    width="stretch",
                ):
                    ok, err = _replace_player_in_active_team(
                        selected,
                        repl_labels[repl_label],
                        active_xi,
                        active_bench,
                        squad_data,
                    )
                    if not ok:
                        st.error(err)
                    else:
                        _close_team_player_actions()
                        st.rerun()
            else:
                st.caption("No available replacements at this position.")

        with st.expander(
            f"📊 Weekly xP · {horizon_xp:.1f} total",
            expanded=False,
        ):
            weekly_rows_html = []
            for gw in target_gws:
                opponent = _player_opponent_for_gw(selected, gw)
                official_fdr = _player_official_fdr_for_gw(selected, gw)
                opponent_badge = _format_official_fdr_badge(opponent, official_fdr)
                weekly_rows_html.append(
                    "<tr>"
                    f"<td>GW{int(gw)}</td>"
                    f"<td>{opponent_badge}</td>"
                    f"<td>{player_gw_xp(selected, gw):.2f}</td>"
                    "</tr>"
                )

            weekly_table_html = (
                '<div class="weekly-xp-table-wrap">'
                '<table class="weekly-xp-table">'
                '<thead><tr>'
                '<th>Gameweek</th>'
                '<th>Opponent</th>'
                '<th>Predicted xP</th>'
                '</tr></thead>'
                '<tbody>'
                + "".join(weekly_rows_html)
                + '</tbody></table></div>'
            )
            st.markdown(weekly_table_html, unsafe_allow_html=True)


def _render_oldlook_card(
    player,
    target_gws,
    *,
    row_key,
    is_bench=False,
    captain_key=None,
    vice_key=None,
):
    player_id = str(player.get("id", ""))
    with st.container(key=f"oldlook_card_{row_key}_{player_id}"):
        st.markdown(
            generate_card_html(
                player,
                target_gws,
                is_bench=is_bench,
                captain_key=captain_key,
                vice_key=vice_key,
            ),
            unsafe_allow_html=True,
        )
        st.button(
            str(player.get("web_name") or "Player"),
            key=f"oldlook_action_{row_key}_{player_id}",
            on_click=_open_team_player_actions,
            args=(player_id,),
        )


def _render_oldlook_row(
    players,
    target_gws,
    *,
    row_key,
    is_bench=False,
    captain_key=None,
    vice_key=None,
):
    if not players:
        return

    n = len(players)

    # Real spacer columns, not CSS gaps.
    #
    # Virtual row width = 1000 units.
    # Field cards use 160 units; bench cards use 220 for four balanced slots.
    # Remaining width is divided into n+1 IDENTICAL spacer columns:
    # border -> card -> card -> ... -> border.
    #
    # Because st.columns preserves these ratios responsively, the same
    # symmetry scales down on mobile without separate hard-coded positions.
    virtual_width = 1000.0
    # Shared field cards occupy 16%; four bench cards use the wider dugout grid.
    card_width = 220.0 if is_bench else 160.0
    spacer_width = max(
        12.0,
        (virtual_width - (n * card_width)) / float(n + 1),
    )

    specs = [spacer_width]
    player_slots = []

    for _ in range(n):
        player_slots.append(len(specs))
        specs.extend([card_width, spacer_width])

    # New key deliberately avoids all legacy "cardrow_" CSS rules.
    with st.container(key=f"spacedrow_{row_key}_n{n}"):
        cols = st.columns(specs, gap=None)

        for player, slot in zip(players, player_slots):
            with cols[slot]:
                _render_oldlook_card(
                    player,
                    target_gws,
                    row_key=row_key,
                    is_bench=is_bench,
                    captain_key=captain_key,
                    vice_key=vice_key,
                )


def _render_team_player_actions(starting_xi, bench, all_players, target_gws, squad_data):
    selected_id = st.session_state.get("team_selected_player_id")
    if not selected_id:
        return

    with st.container(key="team_overlay_backdrop"):
        st.button(
            "Close player actions",
            key=f"overlay_backdrop_close_{selected_id}",
            on_click=_dismiss_team_player_actions,
            width="stretch",
        )

    _render_team_player_overlay(
        str(selected_id), starting_xi, bench, all_players, target_gws, squad_data,
    )


# Older Streamlit releases redraw the pitch fragment for these interactions.
# Keyed reruns allow the panel to update independently of the 15 cards.
if _TEAM_KEYED_FRAGMENTS:
    _render_team_player_actions = st.fragment(
        _render_team_player_actions, key=_TEAM_PLAYER_ACTIONS_FRAGMENT,
    )


@st.fragment(**({"key": _TEAM_PITCH_FRAGMENT} if _TEAM_KEYED_FRAGMENTS else {}))
def render_pitch_visualizer(
    starting_xi,
    bench,
    target_gws,
    all_players,
    squad_data,
    captain_key=None,
    vice_key=None,
):
    if not starting_xi:
        return

    bench = goalkeeper_first_bench(bench)

    gkp = [p for p in starting_xi if p['element_type'] == 1]
    defs = [p for p in starting_xi if p['element_type'] == 2]
    mids = [p for p in starting_xi if p['element_type'] == 3]
    fwds = [p for p in starting_xi if p['element_type'] == 4]

    with st.container(key="team_pitch_heading"):
        st.subheader("FC Pitch Visualizer")
        st.caption("Defender xP includes clean-sheet chances and points from defensive contributions.")

    with st.container(key="team_visualiser_shell"):
        with st.container(key="oldlook_pitch_surface"):
            _render_oldlook_row(
                gkp, target_gws,
                row_key="gkp",
                captain_key=captain_key,
                vice_key=vice_key,
            )
            _render_oldlook_row(
                defs, target_gws,
                row_key="def",
                captain_key=captain_key,
                vice_key=vice_key,
            )
            _render_oldlook_row(
                mids, target_gws,
                row_key="mid",
                captain_key=captain_key,
                vice_key=vice_key,
            )
            _render_oldlook_row(
                fwds, target_gws,
                row_key="fwd",
                captain_key=captain_key,
                vice_key=vice_key,
            )

        with st.container(key="team_bench_heading"):
            st.subheader("🪑 Bench")
        with st.container(key="oldlook_bench_surface"):
            _render_oldlook_row(
                bench, target_gws,
                row_key="bench",
                is_bench=True,
            )

        _render_team_player_actions(starting_xi, bench, all_players, target_gws, squad_data)

# Data Processing & Sidebar Filter
raw_data = load_raw_data()

if not raw_data:
    st.error("🚫 Pipeline Error: Player predictions file `fpl_predictions_latest.json` is missing or invalid.")
    st.stop()

# -----------------------------------------------------------------------------
# DYNAMIC GAMEWEEK RANGE
# The prediction generator now writes from the live current/next GW through GW38.
# Therefore the Team page never needs a hardcoded five-week limit.
# -----------------------------------------------------------------------------
available_gws = detect_available_gameweeks(raw_data)

if not available_gws:
    st.error("🚫 No `predicted_xp_by_gw` Gameweeks were found in the predictions file. Re-run generate_predictions.py.")
    st.stop()

current_prediction_gw = min(available_gws)
last_prediction_gw = max(available_gws)

# -----------------------------------------------------------------------------
# TRANSFERS -> TEAM HANDOFF
# -----------------------------------------------------------------------------
# Transfers can send the final squad produced at the end of its selected route.
# Consume the payload once, preserve the exact 15 players as a USER squad and
# seed Team's horizon to the same range used by the Transfer Planner.
_transfers_payload = st.session_state.pop("transfers_to_team_payload", None)
if isinstance(_transfers_payload, dict):
    _incoming_ids = [
        pid for pid in (_transfers_payload.get("player_ids", []) or [])
        if pid is not None
    ]
    if len(_incoming_ids) == 15:
        st.session_state["team_squad_mode"] = "user"
        st.session_state["persisted_user_team_squad_ids"] = list(_incoming_ids)
        st.session_state["persisted_team_squad_ids"] = list(_incoming_ids)

    try:
        _incoming_start = int(_transfers_payload.get("start_gw"))
    except (TypeError, ValueError):
        _incoming_start = current_prediction_gw
    if _incoming_start not in available_gws:
        _incoming_start = current_prediction_gw

    _valid_ends = [gw for gw in available_gws if gw >= _incoming_start]
    try:
        _incoming_end = int(_transfers_payload.get("end_gw"))
    except (TypeError, ValueError):
        _incoming_end = _valid_ends[min(4, len(_valid_ends) - 1)]
    if _incoming_end not in _valid_ends:
        _incoming_end = _valid_ends[min(4, len(_valid_ends) - 1)]

    st.session_state["team_start_gw"] = _incoming_start
    st.session_state["team_end_gw"] = _incoming_end
    # Shared durable horizon survives Streamlit page-widget cleanup and keeps
    # Team + Transfers on the same user-selected range.
    st.session_state["persisted_horizon_start_gw"] = _incoming_start
    st.session_state["persisted_horizon_end_gw"] = _incoming_end
    st.session_state.pop("squad_data", None)
    st.session_state.pop("active_gw_key", None)

def _invalidate_team_horizon_state():
    """Invalidate only horizon-derived Team state when a GW selector changes."""
    for _key in (
        "active_gw_key",
        "squad_data",
        "chip_plan",
        "chip_opportunities",
        "chip_plan_range",
        "manual_chip_strategy",
        "manual_chip_strategy_signature",
        "custom_starting_xi",
        "custom_bench",
        "custom_lineup_active",
        "team_selected_player_id",
        "team_pending_removed_player",
    ):
        st.session_state.pop(_key, None)


st.sidebar.header("🗓️ Gameweek Horizon Range")

# Streamlit can discard page-specific widget keys while navigating. Restore Team
# from the shared durable horizon before creating the selectboxes.
if (
    "team_start_gw" not in st.session_state
    and st.session_state.get("persisted_horizon_start_gw") in available_gws
):
    st.session_state["team_start_gw"] = int(
        st.session_state["persisted_horizon_start_gw"]
    )

if st.session_state.get("team_start_gw") not in available_gws:
    st.session_state["team_start_gw"] = current_prediction_gw

start_gw = st.sidebar.selectbox(
    "Start Gameweek:",
    options=available_gws,
    format_func=lambda x: f"Gameweek {x}",
    index=0,
    key="team_start_gw",
    on_change=_invalidate_team_horizon_state,
)

end_options = [gw for gw in available_gws if gw >= start_gw]
default_end = min(start_gw + 4, end_options[-1])
default_end_index = end_options.index(default_end) if default_end in end_options else 0

if (
    "team_end_gw" not in st.session_state
    and st.session_state.get("persisted_horizon_end_gw") in end_options
):
    st.session_state["team_end_gw"] = int(
        st.session_state["persisted_horizon_end_gw"]
    )

if st.session_state.get("team_end_gw") not in end_options:
    st.session_state["team_end_gw"] = default_end

end_gw = st.sidebar.selectbox(
    "End Gameweek:",
    options=end_options,
    format_func=lambda x: f"Gameweek {x}",
    index=default_end_index,
    key="team_end_gw",
    on_change=_invalidate_team_horizon_state,
)

# Persist every user horizon change independently of this page's widget keys.
st.session_state["persisted_horizon_start_gw"] = int(start_gw)
st.session_state["persisted_horizon_end_gw"] = int(end_gw)

target_gws = [gw for gw in available_gws if start_gw <= gw <= end_gw]
gw_range_label = (
    f"GW{target_gws[0]}"
    if len(target_gws) == 1
    else f"GW{target_gws[0]} - GW{target_gws[-1]}"
)

st.sidebar.info(
    f"Live prediction range available: **GW{current_prediction_gw} - GW{last_prediction_gw}**\n\n"
    f"Active optimization horizon: **{gw_range_label}**"
)

# Selected-range pool powers the existing optimizer.
# [KEYWORD: TEAM_BUILD_BUDGET] Budget is purchase power, independent of owned
# players/locks. Keep the canonical £100m history and target registry separate.
if 'team_extra_budget' not in st.session_state:
    st.session_state['team_extra_budget'] = st.session_state.get('persisted_team_extra_budget', 0.0)
extra_budget = st.sidebar.number_input(
    'Extra budget above £100m (£m)', min_value=0.0, max_value=50.0,
    step=0.1, key='team_extra_budget',
    help='Enter 0.6 for a total squad-building budget of £100.6m. Selected players remain locked.',
)
st.session_state['persisted_team_extra_budget'] = float(extra_budget)
team_build_budget = 1000 + int(round(extra_budget * 10))
st.sidebar.caption(f'Total squad budget: £{team_build_budget / 10:.1f}m')
all_players = shared_load_all_players(raw_data, target_gws)

# Full remaining-season pool powers chip comparisons without restricting the
# analysis to whatever range was used to optimize the displayed squad.
all_players_full = shared_load_all_players(raw_data, available_gws)

if not all_players:
    st.error("🚫 No player data found for the selected Gameweek horizon.")
    st.stop()

# -----------------------------------------------------------------------------
# SQUAD OWNERSHIP MODE
# -----------------------------------------------------------------------------
# There are now two distinct states:
#
#   MODEL mode:
#       The page is showing the optimizer's default squad. Changing the GW
#       horizon is allowed to replace the 15-man squad with a new optimum.
#
#   USER mode:
#       The user has explicitly generated/confirmed a squad from the selectors.
#       That exact 15-man squad is THEIR squad and must survive page navigation
#       and horizon changes. Changing GW2-GW6 -> GW2 only re-evaluates the same
#       15 players for the new horizon (best XI, captain, xP, bench ordering etc.).
#
# This prevents the default model optimum from silently overwriting a squad the
# user deliberately built.
active_state_key = f"{start_gw}_{end_gw}"
team_squad_mode = st.session_state.get("team_squad_mode", "model")
if team_squad_mode == 'model':
    # [KEYWORD: MODEL_POLICY_CACHE] Recompute model defaults after a policy
    # update; preserve user-owned squad identities and their normal workflow.
    # [KEYWORD: MODEL_PREDICTION_CACHE_SIGNATURE] A new same-GW forecast must
    # refresh the default squad too. User-owned squad identities stay preserved.
    active_state_key += f'_{OPTIMIZER_POLICY_VERSION}_{team_build_budget}_{os.stat("fpl_predictions_latest.json").st_mtime_ns}'
user_squad_ids = [
    pid
    for pid in (st.session_state.get("persisted_user_team_squad_ids", []) or [])
    if pid is not None
]

horizon_changed = (
    "squad_data" not in st.session_state
    or st.session_state.get("active_gw_key") != active_state_key
)

if horizon_changed:
    if team_squad_mode == "user" and len(user_squad_ids) == 15:
        # Lock all 15 user-owned players into the optimizer. The solver can still
        # choose the best legal XI/captain/bench for the NEW horizon, but it cannot
        # replace the squad itself.
        # A complete USER-owned squad is already purchased. Evaluate only its
        # weekly legal XI, captain and bench; never pass it through the joint
        # squad-construction MILP (which may reject otherwise valid owned players).
        _candidate_squad, squad_err = evaluate_fixed_user_squad(
            all_players,
            user_squad_ids,
            target_gws,
        )

        if squad_err or not _candidate_squad:
            # Safety first: never display an old-horizon result under a new
            # horizon label. Stop instead of silently keeping stale predictions.
            st.error(
                "The saved squad could not be re-evaluated for the selected "
                "Gameweek horizon. No previous-horizon prediction has been "
                "shown. Reason: " + str(squad_err or "No legal fixed-squad result.") +
                " Please refresh predictions if saved player IDs are missing."
            )
            st.stop()

        st.session_state.squad_data = _candidate_squad
        st.session_state["persisted_team_squad_ids"] = list(user_squad_ids)
    else:
        # No user-owned squad: normal model-following behaviour.
        st.session_state["team_squad_mode"] = "model"
        _team_progress = st.progress(6, text="Preparing optimizer candidate pool…")
        _team_status = st.empty()
        _solve_started = time.perf_counter()
        # Empirical ETA only: the bar is intentionally capped below 95% until
        # HiGHS actually returns, so it never falsely claims completion.
        _eta_seconds = max(2.0, 1.8 + (0.72 * len(target_gws)))
        with ThreadPoolExecutor(max_workers=1) as _executor:
            _future = _executor.submit(
                solve_optimal_squad,
                all_players,
                [],
                None,
                None,
                team_build_budget,
            )
            while not _future.done():
                _elapsed = max(0.0, time.perf_counter() - _solve_started)
                _ratio = min(0.92, _elapsed / max(_eta_seconds, 0.1))
                _pct = int(12 + (80 * _ratio))
                _remaining = max(0, int(round(_eta_seconds - _elapsed)))
                _team_progress.progress(
                    _pct,
                    text=(
                        f"Optimizing recurring XI… about {_remaining}s remaining"
                        if _remaining > 0
                        else "Optimizing recurring XI… finishing final checks"
                    ),
                )
                _team_status.caption(
                    f"⏳ Solving {len(target_gws)}-GW squad + weekly XI model • elapsed {_elapsed:.1f}s"
                )
                time.sleep(0.20)
            _candidate_squad, squad_err = _future.result()
        _team_progress.progress(100, text="Optimization complete")
        _team_status.empty()
        time.sleep(0.08)
        _team_progress.empty()
        if squad_err or not _candidate_squad:
            st.error(
                "The optimizer could not produce a valid squad for the selected "
                "Gameweek horizon. The previous horizon has not been reused. "
                f"Reason: {squad_err}"
            )
            st.stop()

        st.session_state.squad_data = _candidate_squad

        new_horizon_squad = st.session_state.squad_data.get("squad", [])
        st.session_state["persisted_team_squad_ids"] = [
            p.get("id")
            for p in new_horizon_squad
            if p.get("id") is not None
        ]
        # Durable model target used by Transfers.  This is deliberately separate
        # from the user's owned squad so Transfer Planner can converge toward the
        # exact same-horizon Team solution without mistaking an imported squad for
        # the model optimum.
        if team_build_budget == 1000:
            st.session_state["persisted_model_optimal_team_ids"] = list(
                st.session_state["persisted_team_squad_ids"]
            )
            st.session_state["persisted_model_optimal_horizon"] = (
                int(target_gws[0]), int(target_gws[-1])
            )
            archive_single_gw_model_prediction(
                st.session_state.squad_data,
                target_gws,
                locked_player_ids=[],
            )

    # Mark this horizon as active ONLY after a successful fresh solve.
    st.session_state.active_gw_key = active_state_key

    # A horizon change invalidates lineup/chip calculations, regardless of mode.
    st.session_state.pop('chip_plan', None)
    st.session_state.pop('chip_opportunities', None)
    st.session_state.pop('chip_plan_range', None)
    st.session_state.pop('manual_chip_strategy', None)
    st.session_state.pop('manual_chip_strategy_signature', None)
    st.session_state.pop('custom_starting_xi', None)
    st.session_state.pop('custom_bench', None)
    st.session_state.pop('custom_lineup_active', None)

st.divider()

# --- MAIN AREA: PLAYER SELECTION SECTION ---
selection_card = st.expander("⚙️ Squad Setup / Import", expanded=False)
selection_card.markdown("#### 📌 Build, Import or Reset Squad")
selection_card.write(
    f"Search and lock mandatory players for **{gw_range_label}**. "
    "If fewer than 15 players are selected, Auto-Fill completes the squad under "
    f"selected **£{team_build_budget / 10:.1f}m** budget. If you enter all 15 players from your current "
    "FPL squad, its live team value may be above £100m after price rises."
)

selection_card.markdown("#### 🔗 Load My FPL Squad")
selection_card.caption(
    "Enter your public **FPL Team ID / Entry ID** to load the latest published "
    "15-player squad automatically. The same public import also checks your chip "
    "history so already-used Bench Boost, Triple Captain, Free Hit and Wildcard "
    "are filled into the Chip Strategy Planner automatically. No password, cookie "
    "or FPL login is required. You can still edit the imported squad or chip "
    "availability manually."
)

fpl_import_col, fpl_button_col = selection_card.columns([3, 1])
with fpl_import_col:
    fpl_entry_input = st.text_input(
        "FPL Team ID / Entry ID",
        value=str(st.session_state.get("last_fpl_entry_id", "") or ""),
        placeholder="e.g. 1234567",
        key="fpl_entry_id_input",
        help=(
            "This is the numeric ID from your FPL team URL/profile. "
            "It is not a footballer's player ID."
        ),
    )

with fpl_button_col:
    st.write("")
    st.write("")
    load_fpl_clicked = st.button(
        "Load FPL Team",
        type="primary",
        width="stretch",
        key="load_fpl_team_button",
    )

if load_fpl_clicked:
    normalized_entry = normalize_fpl_entry_id(fpl_entry_input)
    if normalized_entry is None:
        selection_card.error("Enter a valid positive FPL Team ID / Entry ID.")
    else:
        with st.spinner("Loading the latest public FPL squad..."):
            imported_squad, import_error = fetch_public_fpl_squad(
                normalized_entry,
                preferred_gw=current_prediction_gw,
            )

        if import_error or not imported_squad:
            selection_card.error(import_error or "Could not load that FPL squad.")
        else:
            imported_ok, validation_error = apply_imported_fpl_squad(
                imported_squad,
                all_players,
            )
            if not imported_ok:
                selection_card.error(validation_error)
            else:
                st.session_state["last_fpl_entry_id"] = normalized_entry
                # The persistent owned-squad source panel below is the single
                # confirmation of a successful FPL import. Do not render an
                # additional transient success banner with duplicate details.
                st.rerun()

saved_import = st.session_state.get("fpl_import_info")
if (
    st.session_state.get("team_squad_mode", "model") == "user"
    and isinstance(saved_import, dict)
    and saved_import.get("entry_id")
):
    imported_label = (
        f"FPL Team ID **{saved_import['entry_id']}** · "
        f"Imported from **GW{saved_import.get('gameweek', '?')}**"
    )
    if saved_import.get("entry_name"):
        imported_label += f" · **{saved_import['entry_name']}**"
    imported_label += (
        f" · Bank **£{float(saved_import.get('bank_m', 0.0) or 0.0):.1f}m**"
    )
    chip_usage = saved_import.get("chip_usage", []) or []
    if saved_import.get("chip_history_loaded"):
        if chip_usage:
            chip_summary = " · Used chips: " + ", ".join(
                f"GW{int(row['gw'])} {row['chip']}"
                for row in chip_usage
                if row.get("gw") is not None and row.get("chip")
            )
        else:
            chip_summary = " · Used chips: none detected"
    else:
        chip_summary = " · Chip history: unavailable"

    selection_card.info(
        f"Current owned squad source: {imported_label}{chip_summary}. "
        "Manual changes below remain available."
    )

selection_card.markdown("#### ✍️ Manual Squad Selection")

# Explicit, unique string mappings for selections
gkps_opts = {f"{p['web_name']} ({p['team_name']} - £{p['now_cost']/10}M)": p['id'] for p in all_players if p['element_type'] == 1}
defs_opts = {f"{p['web_name']} ({p['team_name']} - £{p['now_cost']/10}M)": p['id'] for p in all_players if p['element_type'] == 2}
mids_opts = {f"{p['web_name']} ({p['team_name']} - £{p['now_cost']/10}M)": p['id'] for p in all_players if p['element_type'] == 3}
fwds_opts = {f"{p['web_name']} ({p['team_name']} - £{p['now_cost']/10}M)": p['id'] for p in all_players if p['element_type'] == 4}

search_options = list(gkps_opts.keys()) + list(defs_opts.keys()) + list(mids_opts.keys()) + list(fwds_opts.keys())

selected_search_labels = selection_card.multiselect(
    "🔍 Quick Search Player Pool (Type name, team, or position):",
    options=search_options,
    placeholder="Search and pick any player...",
    max_selections=15,
    key="team_quick_search_player_pool",
)

# -------------------------------------------------------------------------
# PERSISTED TEAM SELECTIONS
# -------------------------------------------------------------------------
# Streamlit removes page-widget state when a widget is no longer rendered on
# another page. `squad_data`, however, is ordinary session state and survives.
# Keep a separate non-widget copy of the generated 15-player IDs so the four
# player selectors repopulate when the user returns to Team.
persisted_team_ids = {
    str(pid)
    for pid in (st.session_state.get("persisted_team_squad_ids", []) or [])
}

# Keep selector defaults aligned with the currently displayed squad, while
# preserving the distinction between MODEL-owned and USER-owned squads.
existing_squad_data = st.session_state.get("squad_data") or {}
existing_squad = existing_squad_data.get("squad", []) or []

if st.session_state.get("team_squad_mode", "model") == "user":
    persisted_team_ids = {
        str(pid)
        for pid in (
            st.session_state.get("persisted_user_team_squad_ids", []) or []
        )
        if pid is not None
    }
elif existing_squad:
    persisted_team_ids = {
        str(p.get("id"))
        for p in existing_squad
        if p.get("id") is not None
    }
    st.session_state["persisted_team_squad_ids"] = list(persisted_team_ids)


def _labels_for_ids(option_map, ids):
    return [
        label
        for label, pid in option_map.items()
        if str(pid) in ids
    ]

# Search selections are used when no generated squad exists yet. Once a squad
# exists, the selectors mirror that complete 15-player team instead.
default_gkps = (
    _labels_for_ids(gkps_opts, persisted_team_ids)
    if persisted_team_ids
    else [lbl for lbl in selected_search_labels if lbl in gkps_opts][:2]
)
default_defs = (
    _labels_for_ids(defs_opts, persisted_team_ids)
    if persisted_team_ids
    else [lbl for lbl in selected_search_labels if lbl in defs_opts][:5]
)
default_mids = (
    _labels_for_ids(mids_opts, persisted_team_ids)
    if persisted_team_ids
    else [lbl for lbl in selected_search_labels if lbl in mids_opts][:5]
)
default_fwds = (
    _labels_for_ids(fwds_opts, persisted_team_ids)
    if persisted_team_ids
    else [lbl for lbl in selected_search_labels if lbl in fwds_opts][:3]
)

st.markdown(
    """
<style>
/* Manual squad: keep searchable multiselects, but show selected names as a
   secondary, readable one-player-per-line summary underneath. */
.st-key-team_manual_position_selectors
div[data-testid="stMultiSelect"] [data-baseweb="tag"] {
    display: none !important;
}

.st-key-team_manual_position_selectors
div[data-testid="stMultiSelect"] [data-baseweb="select"] > div {
    min-height: 2.40rem !important;
}

.team-selected-player-summary {
    display: grid;
    grid-template-columns: 1fr;
    gap: 0.16rem;
    margin-top: 0.22rem;
    margin-bottom: 0.10rem;
    width: 100%;
}

.team-selected-player-label {
    margin: 0.02rem 0 0.10rem 0.10rem;
    font-size: 0.56rem;
    font-weight: 750;
    letter-spacing: 0.02em;
    text-transform: uppercase;
    color: var(--fpl-muted);
}

.team-selected-player-line {
    width: 100%;
    box-sizing: border-box;
    padding: 0.24rem 0.42rem;
    border-radius: 0.50rem;
    background: color-mix(in srgb, var(--fpl-card) 97%, var(--fpl-text) 3%);
    color: var(--fpl-text);
    border: 1px solid color-mix(in srgb, var(--fpl-border) 16%, transparent);
    box-shadow:
        1px 1px 3px color-mix(in srgb, var(--fpl-text) 5%, transparent),
        -1px -1px 3px color-mix(in srgb, white 38%, transparent);
    font-size: 0.64rem;
    font-weight: 650;
    line-height: 1.10;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

@media (max-width: 640px) {
    /* Give each positional group some breathing room on phone. */
    .st-key-team_manual_position_selectors
    div[data-testid="stColumn"] {
        margin-bottom: 0.62rem !important;
    }

    .team-selected-player-summary {
        gap: 0.16rem;
        margin-top: 0.28rem;
        margin-bottom: 0.16rem;
    }

    .team-selected-player-label {
        margin: 0.02rem 0 0.10rem 0.10rem;
        font-size: 0.54rem;
        line-height: 1.10;
    }

    .team-selected-player-line {
        padding: 0.27rem 0.42rem;
        border-radius: 0.52rem;
        font-size: 0.63rem;
        line-height: 1.12;
        box-shadow:
            1px 1px 3px color-mix(in srgb, var(--fpl-text) 5%, transparent),
            -1px -1px 3px color-mix(in srgb, white 36%, transparent);
    }

    /* Slightly separate the selector itself from the selected-player summary. */
    .st-key-team_manual_position_selectors
    div[data-testid="stMultiSelect"] {
        margin-bottom: 0.04rem !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

with selection_card.container(key="team_manual_position_selectors"):
    col1, col2, col3, col4 = st.columns(4)

# Explicit widget keys let us detect when Streamlit has cleaned a page widget.
# If the key is absent, `default=` restores the persistent team automatically.
# IMPORTANT: key each selector by the ACTIVE HORIZON.
#
# A fixed widget key lets Streamlit preserve the previous horizon's selected
# values even when `default=` changes. That is exactly why GW2-GW6 remained in
# the boxes after the visualiser had already switched to GW2.
#
# Horizon-scoped keys make each optimization horizon a genuinely separate
# selector state. When the user changes GW2-GW6 -> GW2, Streamlit creates fresh
# widgets whose defaults come from the newly optimized GW2 squad.
selector_key_suffix = (
    "user_squad"
    if st.session_state.get("team_squad_mode", "model") == "user"
    else str(active_state_key)
)

def _stack_selected_players(labels):
    """Render currently selected players one per visible line."""
    if not labels:
        return
    rows = "".join(
        f'<div class="team-selected-player-line">{html.escape(str(label))}</div>'
        for label in labels
    )
    st.markdown(
        '<div class="team-selected-player-summary">'
        '<div class="team-selected-player-label">Selected players</div>'
        f'{rows}'
        '</div>',
        unsafe_allow_html=True,
    )


with col1:
    selected_gkps = st.multiselect(
        "GKP — choose 2",
        list(gkps_opts.keys()),
        default=default_gkps,
        max_selections=2,
        key=f"team_select_gkps_{selector_key_suffix}",
    )
    _stack_selected_players(selected_gkps)

with col2:
    selected_defs = st.multiselect(
        "DEF — choose 5",
        list(defs_opts.keys()),
        default=default_defs,
        max_selections=5,
        key=f"team_select_defs_{selector_key_suffix}",
    )
    _stack_selected_players(selected_defs)

with col3:
    selected_mids = st.multiselect(
        "MID — choose 5",
        list(mids_opts.keys()),
        default=default_mids,
        max_selections=5,
        key=f"team_select_mids_{selector_key_suffix}",
    )
    _stack_selected_players(selected_mids)

with col4:
    selected_fwds = st.multiselect(
        "FWD — choose 3",
        list(fwds_opts.keys()),
        default=default_fwds,
        max_selections=3,
        key=f"team_select_fwds_{selector_key_suffix}",
    )
    _stack_selected_players(selected_fwds)

# Safely extract IDs for locked constraints
chosen_ids = []
for label in selected_gkps:
    if label in gkps_opts:
        chosen_ids.append(gkps_opts[label])
for label in selected_defs:
    if label in defs_opts:
        chosen_ids.append(defs_opts[label])
for label in selected_mids:
    if label in mids_opts:
        chosen_ids.append(mids_opts[label])
for label in selected_fwds:
    if label in fwds_opts:
        chosen_ids.append(fwds_opts[label])

chosen_ids = list(set(chosen_ids))

# Make the ownership state explicit. A manually generated squad remains fixed
# across horizons until the user deliberately releases it back to the optimizer.
if st.session_state.get("team_squad_mode", "model") == "user":
    selection_card.success(
        "🔒 **My squad is locked across horizons.** Changing the Gameweek range "
        "will re-evaluate this same 15-player squad instead of replacing it."
    )

    if selection_card.button(
        "🤖 Reset to Model-Optimal Squad for This Horizon",
        key="reset_user_squad_to_model",
        width="content",
    ):
        st.session_state["team_squad_mode"] = "model"
        st.session_state.pop("persisted_user_team_squad_ids", None)
        st.session_state.pop("persisted_team_squad_ids", None)

        # Force the current horizon to be solved again in MODEL mode.
        st.session_state.pop("active_gw_key", None)

        for _key in (
            "team_select_gkps_user_squad",
            "team_select_defs_user_squad",
            "team_select_mids_user_squad",
            "team_select_fwds_user_squad",
        ):
            st.session_state.pop(_key, None)

        st.rerun()

if selection_card.button("🚀 Auto-Generate Team", type="primary"):
    with st.spinner("Optimizing squad with locked selections..."):
        # A complete 15-player selection represents the user's EXISTING squad,
        # whose current market value may legitimately be above £100m after price
        # rises. Partial selections ask the model to fill/suggest players under
        # the explicitly selected Team budget (default £100m).
        selected_budget = user_owned_squad_budget(
            all_players,
            chosen_ids,
            base_budget=team_build_budget,
        )
        result, err = solve_optimal_squad(
            all_players,
            chosen_ids,
            budget=selected_budget,
        )
        if err:
            st.error(err)
        else:
            st.session_state.squad_data = result

            generated_squad_ids = [
                p.get("id")
                for p in (result.get("squad", []) or [])
                if p.get("id") is not None
            ]

            # The user explicitly pressed Auto-Generate using the visible squad
            # selectors. From this point onward this 15-man squad belongs to the
            # user and must NOT be replaced merely because the horizon changes or
            # because they visit Transfers and return.
            if len(generated_squad_ids) == 15:
                st.session_state["team_squad_mode"] = "user"
                st.session_state["persisted_user_team_squad_ids"] = list(
                    generated_squad_ids
                )
                st.session_state["persisted_team_squad_ids"] = list(
                    generated_squad_ids
                )

                # Re-seed the stable USER-mode selector widgets from this squad.
                # The horizon-scoped MODEL widgets are left alone and become
                # irrelevant while USER mode is active.
                for _key in (
                    "team_select_gkps_user_squad",
                    "team_select_defs_user_squad",
                    "team_select_mids_user_squad",
                    "team_select_fwds_user_squad",
                ):
                    st.session_state.pop(_key, None)

            st.session_state.pop('custom_starting_xi', None)
            st.session_state.pop('custom_bench', None)
            st.session_state.pop('custom_lineup_active', None)
            st.session_state.pop('chip_plan', None)
            st.session_state.pop('chip_opportunities', None)
            st.session_state.pop('chip_plan_range', None)
            st.session_state.pop('manual_chip_strategy', None)
            st.session_state.pop('manual_chip_strategy_signature', None)

            saved_to_history = team_build_budget == 1000 and archive_single_gw_model_prediction(
                result,
                target_gws,
                locked_player_ids=chosen_ids,
            )

            if saved_to_history and len(target_gws) == 1 and not chosen_ids:
                st.success(
                    f"Squad optimized successfully for {gw_range_label}! "
                    "Canonical model prediction saved to History."
                )
            else:
                st.success(f"Squad optimized successfully for {gw_range_label}!")

st.divider()

# --- DISPLAY METRICS, MANUAL XI EDITOR, CAPTAINCY & VISUALIZER ---
squad_data = st.session_state.get("squad_data")

# Register Team's exact model-optimal 15 for this horizon so Transfers can use
# the SAME destination. This is session-local planning state only.
if (
    st.session_state.get("team_squad_mode", "model") == "model"
    and team_build_budget == 1000
    and isinstance(squad_data, dict)
    and len(list(squad_data.get("squad", []) or [])) == 15
    and target_gws
):
    try:
        _prediction_mtime = os.path.getmtime("fpl_predictions_latest.json")
    except OSError:
        _prediction_mtime = None
    _target_ids = [p.get("id") for p in (squad_data.get("squad", []) or []) if p.get("id") is not None]
    if len(_target_ids) == 15:
        _horizon_key = f"{int(target_gws[0])}_{int(target_gws[-1])}"
        _targets = dict(st.session_state.get("model_optimal_targets_by_horizon", {}) or {})
        _targets[_horizon_key] = {"player_ids": list(_target_ids), "prediction_mtime": _prediction_mtime,
                                  "optimizer_policy": OPTIMIZER_POLICY_VERSION}
        st.session_state["model_optimal_targets_by_horizon"] = _targets
        # Team and Transfers can be open in separate browser tabs, which means
        # separate Streamlit session_state objects. Persist only this deterministic
        # model target (never the user's owned squad) so both tabs use the same
        # destination for the same prediction snapshot + horizon.
        save_model_optimal_target(int(target_gws[0]), int(target_gws[-1]), _target_ids)

if squad_data:
    model_optimal_xi = squad_data.get("starting_xi", [])
    model_optimal_bench = goalkeeper_first_bench(squad_data.get("bench", []))

    if (
        'custom_starting_xi' not in st.session_state
        or 'custom_bench' not in st.session_state
    ):
        st.session_state.custom_starting_xi = list(model_optimal_xi)
        st.session_state.custom_bench = list(model_optimal_bench)
        st.session_state.custom_lineup_active = False

    if 'captaincy_choices' not in st.session_state:
        st.session_state.captaincy_choices = {}

    active_xi = list(st.session_state.custom_starting_xi)
    active_bench = list(st.session_state.custom_bench)

    model_keys = {
        lineup_player_key(p)
        for p in (model_optimal_xi + model_optimal_bench)
    }
    active_keys = {
        lineup_player_key(p)
        for p in (active_xi + active_bench)
    }

    # If the optimized 15-man squad changed, reset stale manual XI/captaincy.
    if model_keys != active_keys:
        active_xi = list(model_optimal_xi)
        active_bench = list(model_optimal_bench)
        st.session_state.custom_starting_xi = active_xi
        st.session_state.custom_bench = active_bench
        st.session_state.custom_lineup_active = False
        st.session_state.captaincy_choices = {}

    active_formation = (
        lineup_formation(active_xi)
        or squad_data.get("formation", "N/A")
    )
    active_xi_xp = lineup_horizon_xp(active_xi, target_gws)
    model_xi_xp = lineup_horizon_xp(model_optimal_xi, target_gws)
    active_bench_xp = round(
        sum(
            player_gw_xp(p, gw)
            for p in active_bench
            for gw in target_gws
        ),
        2,
    )

    captaincy_rows, captain_bonus_xp = captaincy_horizon_summary(
        active_xi,
        target_gws,
        st.session_state.captaincy_choices,
    )
    captain_adjusted_xp = round(
        active_xi_xp + captain_bonus_xp,
        2,
    )

    custom_active = bool(
        st.session_state.get('custom_lineup_active', False)
    )

    # The pitch shows the PRIMARY-GW XI, but an optimized multi-GW squad is
    # allowed to rotate starters from its 15 players in later Gameweeks.
    #
    # Previously the summary incorrectly summed the visible GW6 XI unchanged
    # across the whole horizon. For GW6-GW10 that produced 261.31 base xP even
    # though the optimizer's actual weekly XI plan produced ~275.3 base xP.
    #
    # In untouched model mode display the solver's real multi-GW totals. Keep
    # the existing fixed-lineup calculation for a manually customized XI.
    if not custom_active:
        summary_base_xp = round(
            float(squad_data.get('total_xp', active_xi_xp) or active_xi_xp),
            2,
        )
        summary_captain_bonus_xp = round(
            float(
                squad_data.get(
                    'captain_bonus_xp',
                    captain_bonus_xp,
                )
                or captain_bonus_xp
            ),
            2,
        )
        summary_captain_adjusted_xp = round(
            float(
                squad_data.get(
                    'captain_adjusted_total_xp',
                    summary_base_xp + summary_captain_bonus_xp,
                )
                or (summary_base_xp + summary_captain_bonus_xp)
            ),
            2,
        )
    else:
        summary_base_xp = active_xi_xp
        summary_captain_bonus_xp = captain_bonus_xp
        summary_captain_adjusted_xp = captain_adjusted_xp

    primary_gw = int(target_gws[0])
    squad_value_m = float(squad_data.get('squad_cost', 0.0) or 0.0)

    # Desktop keeps the existing four-metric summary. On mobile, the same data
    # is condensed into an FPL-style three-column scoreboard so the pitch starts
    # much higher on the screen.
    with st.container(key="team_capture_frame"):
        with st.container(key="team_summary_desktop_heading"):
            st.subheader(
                f"🏆 {'Custom' if custom_active else 'Optimal'} Squad Summary "
                f"({gw_range_label})"
            )

        with st.container(key="team_summary_desktop"):
            mcol1, mcol2, mcol3, mcol4 = st.columns(4)
            mcol1.metric("Selected Formation", active_formation)
            mcol2.metric(
                f"Base XI xP ({gw_range_label})",
                f"{summary_base_xp:.2f} xP",
                delta=(
                    f"{active_xi_xp - model_xi_xp:+.2f} vs optimal"
                    if custom_active
                    else None
                ),
            )
            mcol3.metric(
                "Total xP (Optimal Rotation)",
                f"{summary_captain_adjusted_xp:.2f} xP",
                delta=f"+{summary_captain_bonus_xp:.2f} captain bonus",
            )
            mcol4.metric(
                "Current Squad Value",
                f"£{squad_value_m:.1f}M",
            )

        # Mobile scoreboard:
        # left  = formation + base XI xP
        # centre = captain-adjusted total (primary number)
        # right = squad value + upcoming GW
        # [KEYWORD: TEAM_SHARED_PITCH_SUMMARY] Identical summary component to
        # History; only the labels and supplied precomputed values differ.
        from utils.components import pitch_summary_html
        mobile_summary_html = '<div class="team-mobile-summary-wrap">' + pitch_summary_html(
            ('Formation', active_formation, f'Base xP {summary_base_xp:.2f}'),
            ('Total xP', f'{summary_captain_adjusted_xp:.2f}', f'+{summary_captain_bonus_xp:.2f} captain · optimal rotation'),
            ('Squad value', f'£{squad_value_m:.1f}m', gw_range_label),
        ) + '</div>'

        st.markdown(mobile_summary_html, unsafe_allow_html=True)

        with st.container(key="team_summary_status"):
            if custom_active:
                st.caption(
                    f"✏️ Custom XI active · Model-optimal XI: **{model_xi_xp:.2f} xP** · "
                    f"Current bench: **{active_bench_xp:.2f} xP**."
                )
            else:
                st.caption(
                    f"🤖 Balanced model XI active · Bench: **{active_bench_xp:.2f} xP** · Forecast xP unchanged."
                )

        # TEAM -> TRANSFERS handoff moved directly below the pitch.

        # -------------------------------------------------------------------------
        # PRIMARY MOBILE-FIRST TEAM VIEW
        # -------------------------------------------------------------------------
        primary_captain, primary_vice, _ = resolve_captaincy_for_gw(
            active_xi,
            primary_gw,
            st.session_state.captaincy_choices,
        )
        primary_c_key = lineup_player_key(primary_captain) if primary_captain else None
        primary_vc_key = lineup_player_key(primary_vice) if primary_vice else None

        # Archive the actual model XI/captain visible on the pitch, not only
        # the preliminary optimizer solve. Never archive user custom edits.
        if (len(target_gws) == 1
                and team_build_budget == 1000
                and st.session_state.get('team_squad_mode', 'model') == 'model'
                and not custom_active):
            archive_displayed_single_gw_team(
                active_xi, active_bench, squad_data, primary_gw,
                primary_captain, primary_vice,
            )

        render_pitch_visualizer(
            active_xi,
            active_bench,
            target_gws,
            all_players_full,
            squad_data,
            captain_key=primary_c_key,
            vice_key=primary_vc_key,
        )
        reasons = squad_data.get("weekly_selection_reasons") or {}
        with st.expander("Team selection reasons", expanded=False):
            if not custom_active:
                for gw in target_gws:
                    reason = reasons.get(f"GW{gw}")
                    if reason:
                        st.write(f"**GW{gw}** · {reason}")
            from utils.captaincy_decisions import ranked
            from utils.fixture_confidence import percent

            options = active_xi + active_bench
            captain_index = next(
                (i for i, p in enumerate(options) if lineup_player_key(p) == primary_c_key), 0
            )
            index = st.selectbox(
                f"GW{primary_gw} player",
                range(len(options)),
                index=captain_index,
                format_func=lambda i: f"{options[i]['web_name']} · {'XI' if i < len(active_xi) else 'Bench'}",
                key=f"selection_reason_player_{primary_gw}",
            )
            selected = options[index]
            assessment = ranked([selected], primary_gw, limit=1)
            if assessment:
                row = assessment[0]
                label = "Captain" if lineup_player_key(selected) == primary_c_key else "Selection"
                st.write(f"**{label} · {row['xp']:.2f} xP**")
                if selected.get("element_type") in (1, 2):
                    gw_key = f"GW{primary_gw}"
                    cs = percent(row["player"]["fixture_cs_prob_by_gw"].get(gw_key))
                    components = row["player"]["xp_components_by_gw"].get(gw_key, {})
                    details = [f"{cs} team clean-sheet chance"] if cs != "—" else []
                    for key, label in (
                        ("clean_sheet", "from clean sheets"),
                        ("defcon", "from defensive contributions"),
                    ):
                        points = components.get(key)
                        if isinstance(points, (int, float)) and np.isfinite(points):
                            details.append(f"{points:.2f} expected points {label}")
                    if details:
                        st.caption(" · ".join(details))
                st.write(row["why"])
                if row["matchup_context"]:
                    st.caption(row["matchup_context"])
                if row["why_not"]:
                    st.caption(f"Risk · {row['why_not']}")

        current_squad = active_xi + active_bench

    # Screenshot Mode uses the actual themed Team UI above as the capture surface.
    if TEAM_SCREENSHOT_MODE:
        if st.session_state.get("team_capture_requested", False):
            # Clear first so a future rerun cannot download repeatedly.
            st.session_state["team_capture_requested"] = False

            safe_range = re.sub(r"[^A-Za-z0-9_-]+", "_", str(gw_range_label)).strip("_")
            capture_name = f"optimal_team_{safe_range or 'FPL'}.png"
            capture_request_id = os.urandom(4).hex()

            # Capture exactly the visible screenshot-mode border.
            # No extra crop, no reconstructed frame, no guessed padding.
            capture_html = f"""
            <div id="team-capture-run-{capture_request_id}" style="display:none"></div>
            <script type="module">
            (async function() {{
                const pdoc = window.parent.document;
                const runId = "{capture_request_id}";
                if (pdoc.body.dataset.lastTeamCaptureRun === runId) return;
                pdoc.body.dataset.lastTeamCaptureRun = runId;

                function notice(message, ok) {{
                    let box = pdoc.getElementById("team-capture-notice");
                    if (!box) {{
                        box = pdoc.createElement("div");
                        box.id = "team-capture-notice";
                        Object.assign(box.style, {{
                            position: "fixed",
                            left: "50%",
                            bottom: "18px",
                            transform: "translateX(-50%)",
                            zIndex: "999999",
                            padding: "10px 16px",
                            borderRadius: "12px",
                            fontFamily: "sans-serif",
                            fontSize: "13px",
                            boxShadow: "0 4px 18px rgba(0,0,0,.18)"
                        }});
                        pdoc.body.appendChild(box);
                    }}

                    const rootEl = pdoc.documentElement;
                    const rootStyles = pdoc.defaultView.getComputedStyle(rootEl);
                    const appRoot =
                        pdoc.querySelector('[data-testid="stAppViewContainer"]') ||
                        pdoc.querySelector('[data-testid="stMain"]') ||
                        pdoc.body;
                    const appStyles = pdoc.defaultView.getComputedStyle(appRoot);
                    const bodyStyles = pdoc.defaultView.getComputedStyle(pdoc.body);

                    function parseNoticeColor(value) {{
                        const raw = String(value || "").trim();
                        if (!raw || raw === "transparent" || raw === "rgba(0, 0, 0, 0)") return null;
                        const rgb = raw.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i);
                        if (rgb) return [Number(rgb[1]), Number(rgb[2]), Number(rgb[3])];
                        const hex = raw.match(/^#([0-9a-f]{{3}}|[0-9a-f]{{6}})$/i);
                        if (hex) {{
                            let h = hex[1];
                            if (h.length === 3) h = h.split("").map(ch => ch + ch).join("");
                            return [parseInt(h.slice(0,2),16), parseInt(h.slice(2,4),16), parseInt(h.slice(4,6),16)];
                        }}
                        return null;
                    }}

                    function noticeIsDark(value) {{
                        const rgb = parseNoticeColor(value);
                        if (!rgb) return false;
                        const linear = rgb.map(channel => {{
                            const c = channel / 255;
                            return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
                        }});
                        const luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2];
                        return luminance < 0.36;
                    }}

                    const bridgedMode = (rootEl.dataset.fplColorMode || "").toLowerCase();
                    const noticeBg =
                        (rootStyles.getPropertyValue("--background-color") || "").trim() ||
                        appStyles.backgroundColor ||
                        bodyStyles.backgroundColor;
                    const isDarkTheme = bridgedMode === "dark"
                        ? true
                        : bridgedMode === "light"
                            ? false
                            : noticeIsDark(noticeBg);

                    box.textContent = message;
                    if (ok) {{
                        box.style.background = isDarkTheme ? "#151922" : "#ffffff";
                        box.style.color = isDarkTheme ? "#f5f7fb" : "#222222";
                        box.style.border = isDarkTheme
                            ? "1px solid rgba(255,255,255,.12)"
                            : "1px solid rgba(17,24,39,.08)";
                    }} else {{
                        box.style.background = isDarkTheme ? "#2a1714" : "#fff1ef";
                        box.style.color = isDarkTheme ? "#ffd9d2" : "#8a1f11";
                        box.style.border = isDarkTheme
                            ? "1px solid rgba(255,120,120,.18)"
                            : "1px solid rgba(138,31,17,.10)";
                    }}
                    clearTimeout(box._timer);
                    box._timer = setTimeout(() => box.remove(), 3200);
                }}

                const hidden = [
                    pdoc.querySelector('.st-key-capture_team_screenshot_mode'),
                    pdoc.querySelector('.st-key-exit_team_screenshot_mode')
                ].filter(Boolean);

                try {{
                    notice("Preparing screenshot…", true);

                    // Streamlit can retain stale copies of a previously rendered
                    // frame during a rerun. Never capture the first CSS match:
                    // it may contain only the old summary/footer.
                    const candidates = Array.from(
                        pdoc.querySelectorAll('.st-key-team_capture_frame')
                    );
                    const frameDetails = candidates.map((node, index) => {{
                        const rect = node.getBoundingClientRect();
                        const pitch = node.querySelector('.st-key-oldlook_pitch_surface');
                        const bench = node.querySelector('.st-key-oldlook_bench_surface');
                        const cards = pitch ? pitch.querySelectorAll('.player-card').length : 0;
                        const benchCards = bench ? bench.querySelectorAll('.player-card-bench').length : 0;
                        const stale = !!node.closest('[data-stale="true"], [data-testid="stElementContainer"][data-stale="true"]');
                        const valid = rect.width > 350 && rect.height > 400 && cards >= 11 && benchCards >= 4;
                        return {{node,index,rect,valid,stale,cards,benchCards}};
                    }});
                    const matching = frameDetails.filter(info => info.valid && !info.stale);
                    // The latest full render supersedes earlier Streamlit copies.
                    const chosen = (matching.length ? matching : frameDetails.filter(info => info.valid)).at(-1);
                    if (!chosen) throw new Error(
                        'Complete squad not ready: capture cancelled (pitch/bench missing). ' +
                        frameDetails.map(x => `${{x.index}}:${{x.cards}}+${{x.benchCards}}`).join(',')
                    );
                    const target = chosen.node;

                    hidden.forEach(el => {{
                        el.dataset.captureOldVisibility = el.style.visibility || "";
                        el.style.visibility = "hidden";
                    }});

                    await new Promise(resolve => setTimeout(resolve, 120));

                    const mod = await import("https://cdn.jsdelivr.net/npm/html-to-image@1.11.13/+esm");
                    const pixelRatio = Math.min(
                        2,
                        Math.max(1.5, window.parent.devicePixelRatio || 1.5)
                    );

                    // Capture the bordered element itself, exactly as rendered.
                    // Freeze CURRENT computed styles inline immediately before export
                    // so the PNG matches the live preview. Use the app container's
                    // real themed background (light or dark) as the export canvas.
                    const appRoot =
                        pdoc.querySelector('[data-testid="stAppViewContainer"]') ||
                        pdoc.querySelector('[data-testid="stMain"]') ||
                        pdoc.body;

                    // Read Streamlit's actual theme variable first. On mobile,
                    // the app container can report transparent even in Light mode,
                    // which html-to-image then resolves as black.
                    const rootStyles = pdoc.defaultView.getComputedStyle(pdoc.documentElement);
                    const bodyStyles = pdoc.defaultView.getComputedStyle(pdoc.body);
                    const appStyles = pdoc.defaultView.getComputedStyle(appRoot);

                    const themeBackground =
                        rootStyles.getPropertyValue("--background-color").trim();

                    const isTransparent = (value) =>
                        !value ||
                        value === "transparent" ||
                        value === "rgba(0, 0, 0, 0)";

                    const exportBackground = !isTransparent(themeBackground)
                        ? themeBackground
                        : !isTransparent(appStyles.backgroundColor)
                            ? appStyles.backgroundColor
                            : !isTransparent(bodyStyles.backgroundColor)
                                ? bodyStyles.backgroundColor
                                : "#ecebe7";

                    const lightLogoDataUrl = "data:image/png;base64,{TEAM_LOGO_LIGHT_B64}";
                    const darkLogoDataUrl = "data:image/png;base64,{TEAM_LOGO_DARK_B64}";
                    const captureWebsite = {TEAM_SCREENSHOT_WEBSITE!r};

                    function parseColorValue(value) {{
                        const raw = String(value || "").trim();
                        if (!raw) return null;

                        const rgbMatch = raw.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i);
                        if (rgbMatch) {{
                            return [Number(rgbMatch[1]), Number(rgbMatch[2]), Number(rgbMatch[3])];
                        }}

                        const hexMatch = raw.match(/^#([0-9a-f]{{3}}|[0-9a-f]{{6}})$/i);
                        if (hexMatch) {{
                            let hex = hexMatch[1];
                            if (hex.length === 3) hex = hex.split("").map(ch => ch + ch).join("");
                            return [
                                parseInt(hex.slice(0, 2), 16),
                                parseInt(hex.slice(2, 4), 16),
                                parseInt(hex.slice(4, 6), 16),
                            ];
                        }}
                        return null;
                    }}

                    function isDarkCaptureBackground(value) {{
                        const rgb = parseColorValue(value);
                        if (!rgb) return false;
                        const [r, g, b] = rgb.map(channel => {{
                            const c = channel / 255;
                            return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
                        }});
                        const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        return luminance < 0.36;
                    }}

                    const useDarkBrand = isDarkCaptureBackground(exportBackground);
                    const captureLogoDataUrl = (useDarkBrand ? darkLogoDataUrl : lightLogoDataUrl) || lightLogoDataUrl;
                    const captureTextColor = useDarkBrand ? "rgba(255,255,255,0.82)" : "rgba(17,24,39,0.74)";
                    const captureDivider = useDarkBrand ? "rgba(255,255,255,0.10)" : "rgba(17,24,39,0.10)";

                    const pinned = [];
                    function pinComputedStyle(el, props) {{
                        if (!el) return;
                        const cs = pdoc.defaultView.getComputedStyle(el);
                        const previous = el.getAttribute("style");
                        props.forEach((prop) => {{
                            const value = cs.getPropertyValue(prop);
                            if (value) el.style.setProperty(prop, value, "important");
                        }});
                        pinned.push(() => {{
                            if (previous === null) el.removeAttribute("style");
                            else el.setAttribute("style", previous);
                        }});
                    }}

                    function pinInlineStyle(el, styleMap) {{
                        if (!el) return;
                        const previous = el.getAttribute("style");
                        Object.entries(styleMap).forEach(([prop, value]) => {{
                            el.style.setProperty(prop, value, "important");
                        }});
                        pinned.push(() => {{
                            if (previous === null) el.removeAttribute("style");
                            else el.setAttribute("style", previous);
                        }});
                    }}

                    function restorePinnedStyles() {{
                        while (pinned.length) {{
                            const restore = pinned.pop();
                            try {{ restore(); }} catch (_) {{}}
                        }}
                    }}

                    pinComputedStyle(target, [
                        "background", "background-color", "color",
                        "border", "border-radius", "box-shadow", "opacity"
                    ]);
                    pinInlineStyle(target, {{
                        "background": exportBackground,
                        "background-color": exportBackground
                    }});

                    const compactBrand = target.getBoundingClientRect().width < 520;
                    const watermark = pdoc.createElement("div");
                    watermark.setAttribute("data-fpl-capture-brand", "1");
                    watermark.setAttribute(
                        "style",
                        [
                            "width:100%",
                            "display:flex",
                            "justify-content:flex-end",
                            "align-items:center",
                            `margin-top:${{compactBrand ? 10 : 14}}px`,
                            `padding-top:${{compactBrand ? 8 : 10}}px`,
                            `border-top:1px solid ${{captureDivider}}`,
                            "box-sizing:border-box"
                        ].join(";")
                    );
                    watermark.innerHTML = `
                        <div style="display:flex;align-items:center;gap:${{compactBrand ? 8 : 10}}px;opacity:0.96;">
                            <img src="${{captureLogoDataUrl}}" alt="FP2" style="display:block;width:${{compactBrand ? 54 : 68}}px;height:auto;object-fit:contain;">
                            <span style="display:block;font-family:'Space Grotesk',sans-serif;font-size:${{compactBrand ? 10.5 : 11.5}}px;font-weight:700;line-height:1.1;letter-spacing:0.01em;color:${{captureTextColor}};white-space:nowrap;">
                                ${{captureWebsite}}
                            </span>
                        </div>`;
                    target.appendChild(watermark);

                    // Mobile browsers can start html-to-image before the embedded
                    // logo has finished decoding. The URL text is immediate, which
                    // is why mobile captures could show the website but omit FP2.
                    // Wait only for this already-embedded data-URL image; no layout
                    // or screenshot functionality is changed.
                    const watermarkLogo = watermark.querySelector("img");
                    if (watermarkLogo) {{
                        try {{
                            if (!watermarkLogo.complete) {{
                                await watermarkLogo.decode();
                            }} else if (typeof watermarkLogo.decode === "function") {{
                                await watermarkLogo.decode();
                            }}
                        }} catch (_) {{
                            await new Promise(resolve => setTimeout(resolve, 80));
                        }}
                    }}
                    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));

                    pinned.push(() => {{
                        try {{ watermark.remove(); }} catch (_) {{}}
                    }});

                    // Streamlit mobile wrappers can export with default white block
                    // fills even though they render transparent in the live page.
                    // Force those layout wrappers transparent to remove the ugly
                    // rectangular edge artifact, especially around the bench cards.
                    const transparentWrappers = target.querySelectorAll(
                        '.st-key-oldlook_pitch_surface [data-testid="stHorizontalBlock"], ' +
                        '.st-key-oldlook_pitch_surface [data-testid="column"], ' +
                        '.st-key-oldlook_pitch_surface [data-testid="column"] > div, ' +
                        '.st-key-oldlook_bench_surface [data-testid="stHorizontalBlock"], ' +
                        '.st-key-oldlook_bench_surface [data-testid="column"], ' +
                        '.st-key-oldlook_bench_surface [data-testid="column"] > div'
                    );
                    transparentWrappers.forEach((node) => pinInlineStyle(node, {{
                        "background": "transparent",
                        "background-color": "transparent",
                        "box-shadow": "none",
                        "filter": "none",
                        "border": "0"
                    }}));

                    // Remove export-only surface shadows from the pitch and bench
                    // containers themselves. These shadows are what produce the
                    // ugly rectangular dark/light edge on mobile screenshots.
                    target.querySelectorAll(".st-key-oldlook_pitch_surface, .st-key-oldlook_bench_surface").forEach((node) => {{
                        pinInlineStyle(node, {{
                            "box-shadow": "none",
                            "filter": "none"
                        }});
                    }});

                    const captureNodes = [
                        ...target.querySelectorAll('.st-key-team_pitch_heading, .st-key-team_bench_heading'),
                        ...target.querySelectorAll('.st-key-oldlook_pitch_surface, .st-key-oldlook_bench_surface'),
                        ...target.querySelectorAll('.player-card, .player-card-bench'),
                        ...target.querySelectorAll('.player-name, .player-pos-team'),
                        ...target.querySelectorAll('.player-badge, .badge-cost, .badge-xp'),
                        ...target.querySelectorAll('.captain-marker, .vice-marker'),
                        // [KEYWORD: SHARED_CARD_CAPTURE_STYLES] Pin the current
                        // shared markup as well as legacy aliases for export.
                        ...target.querySelectorAll('.fpl-player-name, .fpl-player-club, .fpl-player-score, .fpl-player-marker, .history-pitch-summary-panel, .history-pitch-summary-label, .history-pitch-summary-value, .history-pitch-summary-detail')
                    ];

                    captureNodes.forEach((node) => pinComputedStyle(node, [
                        "background", "background-color", "color",
                        "border", "border-radius", "box-shadow", "opacity",
                        "font-family", "font-size", "font-weight", "line-height",
                        "-webkit-text-fill-color"
                    ]));

                    // Bench cards: remove export-time shadow completely.
                    // This avoids the ugly rectangular shadow edge visible on
                    // mobile captures. Pitch cards are left exactly as rendered.
                    target.querySelectorAll(".player-card-bench").forEach((node) => {{
                        pinInlineStyle(node, {{
                            "box-shadow": "none"
                        }});
                    }});

                    if (target.querySelectorAll('.st-key-oldlook_pitch_surface .player-card').length < 11 ||
                        target.querySelectorAll('.st-key-oldlook_bench_surface .player-card-bench').length < 4) {{
                        throw new Error("Screenshot cancelled: squad frame changed during capture.");
                    }}
                    const dataUrl = await mod.toPng(target, {{
                        cacheBust: true,
                        pixelRatio: pixelRatio,
                        backgroundColor: exportBackground,
                        skipAutoScale: true
                    }});

                    restorePinnedStyles();

                    hidden.forEach(el => {{
                        el.style.visibility = el.dataset.captureOldVisibility || "";
                        delete el.dataset.captureOldVisibility;
                    }});

                    const link = pdoc.createElement("a");
                    link.download = {capture_name!r};
                    link.href = dataUrl;
                    pdoc.body.appendChild(link);
                    link.click();
                    link.remove();

                    delete pdoc.body.dataset.lastTeamCaptureRun;
                    notice("Screenshot saved.", true);
                }} catch (err) {{
                    if (typeof restorePinnedStyles === "function") restorePinnedStyles();
                    hidden.forEach(el => {{
                        el.style.visibility = el.dataset.captureOldVisibility || "";
                        delete el.dataset.captureOldVisibility;
                    }});
                    delete pdoc.body.dataset.lastTeamCaptureRun;
                    notice(
                        "Could not capture screenshot: " +
                        (err && err.message ? err.message : String(err)),
                        false
                    );
                    console.error("Team screenshot capture failed", err);
                }}
            }})();
            </script>
            """
            components.html(capture_html, height=0)

        st.stop()

    action_col_left, action_col_spacer, action_col_right = st.columns([1.8, 6.4, 1.8], vertical_alignment="center")

    with action_col_left:
        if st.button(
            "🔁 Send to Transfers",
            key="send_squad_to_transfers",
            width="content",
        ):
            squad_cost_m = float(squad_data.get("squad_cost", 0.0) or 0.0)
            exported_ids = [
                p.get("id")
                for p in current_squad
                if p.get("id") is not None
            ]
            if len(exported_ids) == 15:
                st.session_state["team_squad_mode"] = "user"
                st.session_state["persisted_user_team_squad_ids"] = list(exported_ids)
                st.session_state["persisted_team_squad_ids"] = list(exported_ids)

            st.session_state["persisted_transfer_squad_ids"] = list(exported_ids)
            for _pos_id in (1, 2, 3, 4):
                st.session_state.pop(f"transfer_team_pos_{_pos_id}", None)

            # If this is still the exact squad loaded from an FPL Team ID, carry
            # the OFFICIAL bank value from FPL rather than inferring bank as
            # £100m - current squad cost. The latter is not equivalent once player
            # prices have moved.
            exported_id_set = {str(pid) for pid in exported_ids if pid is not None}
            saved_fpl_import = st.session_state.get("fpl_import_info") or {}
            imported_id_set = {
                str(pid)
                for pid in (saved_fpl_import.get("element_ids", []) or [])
                if pid is not None
            }
            use_official_bank = bool(
                imported_id_set
                and exported_id_set == imported_id_set
                and saved_fpl_import.get("bank_m") is not None
            )

            handoff_bank_m = (
                float(saved_fpl_import.get("bank_m", 0.0) or 0.0)
                if use_official_bank
                else round(max(0.0, 100.0 - squad_cost_m), 1)
            )

            st.session_state["team_to_transfers_payload"] = {
                "player_ids": list(exported_ids),
                "player_fallbacks": [
                {
                    "web_name": p.get("web_name", ""),
                    "team_name": p.get("team_name", ""),
                    "element_type": p.get("element_type"),
                }
                for p in current_squad
            ],
            "start_gw": int(target_gws[0]),
            "end_gw": int(target_gws[-1]),
            "bank_m": round(handoff_bank_m, 1),
            "starting_ft": 1,
            "auto_build_route": True,
            "source": (
                "Team page · official FPL bank"
                if use_official_bank
                else "Team page"
            ),
        }
            st.switch_page("pages/2_Transfers.py")

    with action_col_right:
        if st.button(
            "📸 Screenshot",
            key="enter_team_screenshot_mode",
            help="Show only the real themed summary, pitch and bench for a uniform screenshot.",
            width="content",
        ):
            st.session_state["team_screenshot_mode"] = True
            st.rerun()

    with st.container(key="team_interaction_hint"):
        st.caption(
            "Tap any player card to captain, vice-captain, bench, replace or remove them. "
            "XI/bench swaps automatically enforce a valid FPL formation."
        )

    # -------------------------------------------------------------------------
    # MANUAL XI / BENCH SWAP CONTROLS
    # -------------------------------------------------------------------------
    edit_card = st.expander("🔄 Advanced Lineup Editor", expanded=False)
    edit_card.markdown("#### Edit Starting XI")
    edit_card.caption(
        "The optimizer remains the recommended default. You can manually promote "
        "a bench player and bench one starter. Formation and XI xP recalculate "
        "immediately; illegal FPL formations are rejected."
    )

    starter_options = {
        player_swap_label(p, target_gws): lineup_player_key(p)
        for p in active_xi
    }
    bench_options = {
        player_swap_label(p, target_gws): lineup_player_key(p)
        for p in active_bench
    }

    ecol1, ecol2 = edit_card.columns(2)

    with ecol1:
        starter_label = st.selectbox(
            "Starter to bench:",
            options=list(starter_options.keys()),
            key="manual_starter_to_bench",
        )

    with ecol2:
        bench_label = st.selectbox(
            "Bench player to start:",
            options=list(bench_options.keys()),
            key="manual_bench_to_start",
        )

    bcol1, bcol2 = edit_card.columns(2)

    if bcol1.button(
        "🔁 Make Swap",
        type="primary",
        key="manual_lineup_swap",
        width="stretch",
    ):
        starter_key = starter_options[starter_label]
        incoming_key = bench_options[bench_label]

        starter = next(
            (p for p in active_xi if lineup_player_key(p) == starter_key),
            None,
        )
        incoming = next(
            (p for p in active_bench if lineup_player_key(p) == incoming_key),
            None,
        )

        if starter is None or incoming is None:
            st.error("Could not resolve the selected players. Please try again.")
        else:
            proposed_xi = [
                incoming if lineup_player_key(p) == starter_key else p
                for p in active_xi
            ]
            proposed_bench = [
                starter if lineup_player_key(p) == incoming_key else p
                for p in active_bench
            ]

            if lineup_formation(proposed_xi) is None:
                st.error(
                    "⚠️ That swap creates an invalid FPL formation."
                )
            else:
                st.session_state.custom_starting_xi = proposed_xi
                st.session_state.custom_bench = proposed_bench
                st.session_state.custom_lineup_active = True
                st.session_state.captaincy_choices = {}

                st.session_state.pop('chip_plan', None)
                st.session_state.pop('chip_opportunities', None)
                st.session_state.pop('chip_plan_range', None)
                st.rerun()

    if bcol2.button(
        "♻️ Reset to Optimal XI",
        key="reset_manual_lineup",
        width="stretch",
    ):
        st.session_state.custom_starting_xi = list(model_optimal_xi)
        st.session_state.custom_bench = list(model_optimal_bench)
        st.session_state.custom_lineup_active = False
        st.session_state.captaincy_choices = {}

        st.session_state.pop('chip_plan', None)
        st.session_state.pop('chip_opportunities', None)
        st.session_state.pop('chip_plan_range', None)
        st.rerun()

    # -------------------------------------------------------------------------
    # CAPTAIN / VICE-CAPTAIN
    # -------------------------------------------------------------------------
    captain_card = st.expander("©️ Advanced Captaincy Planner", expanded=False)
    captain_card.markdown("#### Captain & Vice-Captain")
    captain_card.caption(
        "Balanced captaincy considers recent involvement among closely projected "
        "starters. You can override captain and vice-captain for any week. "
        "Captain xP is doubled in the projected total; vice-captain is fallback only."
    )

    captain_gw = captain_card.selectbox(
        "Captaincy Gameweek:",
        options=target_gws,
        format_func=lambda x: f"Gameweek {x}",
        key="captaincy_display_gw",
    )

    suggested_c, suggested_vc = suggested_captaincy(active_xi, captain_gw)
    saved_choice = st.session_state.captaincy_choices.get(str(captain_gw), {})

    ordered_xi = sorted(
        active_xi,
        key=lambda p: player_gw_xp(p, captain_gw),
        reverse=True,
    )

    captain_options = {
        player_swap_label(p, target_gws): lineup_player_key(p)
        for p in ordered_xi
    }
    captain_labels = list(captain_options.keys())

    default_c_key = saved_choice.get(
        'captain_key',
        lineup_player_key(suggested_c) if suggested_c else None,
    )
    default_vc_key = saved_choice.get(
        'vice_key',
        lineup_player_key(suggested_vc) if suggested_vc else None,
    )

    def _option_index(target_key):
        for idx, label in enumerate(captain_labels):
            if captain_options[label] == target_key:
                return idx
        return 0

    ccol1, ccol2 = captain_card.columns(2)

    with ccol1:
        selected_c_label = st.selectbox(
            "Captain:",
            options=captain_labels,
            index=_option_index(default_c_key),
            key=f"captain_select_{captain_gw}",
        )

    with ccol2:
        selected_vc_label = st.selectbox(
            "Vice Captain:",
            options=captain_labels,
            index=_option_index(default_vc_key),
            key=f"vice_select_{captain_gw}",
        )

    selected_c_key = captain_options[selected_c_label]
    selected_vc_key = captain_options[selected_vc_label]

    cap_btn1, cap_btn2 = captain_card.columns(2)

    if cap_btn1.button(
        "✅ Save Captaincy",
        type="primary",
        key=f"save_captaincy_{captain_gw}",
        width="stretch",
    ):
        if selected_c_key == selected_vc_key:
            st.error("Captain and vice-captain must be different players.")
        else:
            st.session_state.captaincy_choices[str(captain_gw)] = {
                'captain_key': selected_c_key,
                'vice_key': selected_vc_key,
            }
            st.rerun()

    if cap_btn2.button(
        "🤖 Use Model Suggestion",
        key=f"use_suggested_captaincy_{captain_gw}",
        width="stretch",
    ):
        st.session_state.captaincy_choices.pop(str(captain_gw), None)
        st.rerun()

    # Recalculate summary using any saved overrides.
    captaincy_rows, captain_bonus_xp = captaincy_horizon_summary(
        active_xi,
        target_gws,
        st.session_state.captaincy_choices,
    )
    captain_adjusted_xp = round(active_xi_xp + captain_bonus_xp, 2)

    captain_card.markdown("##### Captaincy Plan")
    render_chip_plan_table(
        pd.DataFrame(captaincy_rows),
        max_height=360,
        compact=True,
        target=captain_card,
    )

    display_captain, display_vice, _ = resolve_captaincy_for_gw(
        active_xi,
        captain_gw,
        st.session_state.captaincy_choices,
    )

    display_c_key = (
        lineup_player_key(display_captain) if display_captain else None
    )
    display_vc_key = (
        lineup_player_key(display_vice) if display_vice else None
    )


    # CAPTAINCY_SHARED_VIEWS_V1 — decision support only; canonical xP & optimizer untouched.
    with st.expander('Captaincy & Lineup · Selected Squad', expanded=False):
        from utils.captaincy_views import show_captaincy, show_lineup
        _c_gw = st.selectbox('Review GW', target_gws, key='shared_team_review_gw')
        _c_key = f'GW{_c_gw}'
        _by_id = {str(p.get('id')):p for p in current_squad}
        _ids = (squad_data.get('weekly_xi_ids') or {}).get(_c_key,[])
        _xi = [_by_id[str(pid)] for pid in _ids if str(pid) in _by_id]
        if len(_xi)!=11:
            _xi = active_xi if _c_gw==primary_gw else choose_best_weekly_xi(current_squad,_c_gw)[0]
        _owned_ids = {str(p.get('id')) for p in _xi}
        _bench = [p for p in current_squad if str(p.get('id')) not in _owned_ids]
        _current_c,_,_ = resolve_captaincy_for_gw(_xi,_c_gw,st.session_state.captaincy_choices)
        show_captaincy(_xi,_c_gw,title='Your Starting XI Captaincy',limit=11,
                       key='team_captain',selected=_current_c.get('id') if _current_c else None)
        show_lineup(_xi,_bench,_c_gw)

    # Advanced controls above are optional; chip planner remains below.

    render_chip_planner(
        current_squad=current_squad,
        full_player_pool=all_players_full,
        target_gws=target_gws,
        all_available_gws=available_gws,
        locked_player_ids=chosen_ids,
    )


    # -------------------------------------------------------------------------
    # WEEK-BY-WEEK SQUAD VIEW
    # -------------------------------------------------------------------------
    # Mirrors the useful Transfers-page horizon view, but keeps the Team page
    # focused on the currently selected fixed 15-man squad. For every GW in the
    # selected Team horizon, choose the best legal XI, bench and captain from
    # that same squad using the existing Team-page prediction helpers.
    with st.expander("View squad for each Gameweek", expanded=False):
        st.caption(
            "Shows the model's best legal XI, bench and captain from this 15-player "
            "squad for every Gameweek in the selected horizon."
        )

        for idx, gw in enumerate(target_gws):
            # Use the exact weekly XI chosen by the main Team MILP so this
            # expander cannot disagree with the pitch visualizer. The old
            # choose_best_weekly_xi() fallback ranks on raw xP only and can
            # differ from the main decision objective (optimizer xP, live-role
            # reliability, bench insurance and bench-budget efficiency).
            gw_key = f"GW{gw}"
            weekly_xi_ids = (
                (squad_data.get("weekly_xi_ids", {}) or {}).get(gw_key, [])
            )
            squad_by_id = {
                str(p.get("id")): p
                for p in current_squad
                if p.get("id") is not None
            }
            week_xi = [
                squad_by_id[str(pid)]
                for pid in weekly_xi_ids
                if str(pid) in squad_by_id
            ]

            if len(week_xi) == 11:
                week_xi_id_set = {
                    str(p.get("id"))
                    for p in week_xi
                    if p.get("id") is not None
                }
                week_bench = [
                    p for p in current_squad
                    if str(p.get("id")) not in week_xi_id_set
                ]

                def _week_pos_count(pos_id):
                    return sum(
                        1 for p in week_xi
                        if p.get("element_type") == pos_id
                    )

                week_formation = (
                    f"{_week_pos_count(2)}-"
                    f"{_week_pos_count(3)}-"
                    f"{_week_pos_count(4)}"
                )
                week_base_xp = sum(
                    player_gw_xp(p, gw)
                    for p in week_xi
                )
            else:
                # Defensive compatibility fallback for old/stale session state
                # that predates weekly_xi_ids.
                week_xi, week_bench, week_formation, week_base_xp = (
                    choose_best_weekly_xi(current_squad, gw)
                )

            if not week_xi:
                st.warning(f"Could not build a legal XI for GW{gw}.")
                if idx < len(target_gws) - 1:
                    st.divider()
                continue

            week_captain, week_vice, _ = resolve_captaincy_for_gw(
                week_xi,
                gw,
                st.session_state.captaincy_choices,
            )

            captain_xp = (
                player_gw_xp(week_captain, gw)
                if week_captain is not None
                else 0.0
            )
            week_total_xp = week_base_xp + captain_xp

            cap_name = (
                html.escape(str(week_captain.get("web_name", "—")))
                if week_captain
                else "—"
            )
            vice_name = (
                html.escape(str(week_vice.get("web_name", "—")))
                if week_vice
                else "—"
            )

            st.markdown(f"#### GW{gw}")

            pos_rows = []
            for pos_id in [1, 2, 3, 4]:
                pos_players = [
                    p for p in week_xi
                    if p.get("element_type") == pos_id
                ]
                names = ", ".join(
                    f"{html.escape(str(p.get('web_name', '')))} "
                    f"({player_gw_xp(p, gw):.1f})"
                    for p in pos_players
                ) or "—"
                pos_rows.append(
                    f"<div><strong>{POS_MAP[pos_id]}:</strong> {names}</div>"
                )

            week_bench = goalkeeper_first_bench(week_bench)
            bench_line = ", ".join(
                f"{html.escape(str(p.get('web_name', '')))} "
                f"({player_gw_xp(p, gw):.1f})"
                for p in week_bench
            ) or "—"

            st.markdown(
                '<div style="padding:10px 0 4px 0;">'
                f'<div><strong>{html.escape(str(week_formation))}</strong>'
                f' &nbsp; Captain: <strong>{cap_name}</strong>'
                f' &nbsp; Vice: <strong>{vice_name}</strong>'
                f' &nbsp; Total: <strong>{week_total_xp:.2f} xP</strong></div>'
                '<div style="margin-top:8px;"><strong>Starting XI</strong></div>'
                + "".join(pos_rows)
                + f'<div style="margin-top:6px;"><strong>Bench:</strong> {bench_line}</div>'
                + f'<div style="margin-top:6px; opacity:0.72;">'
                  f'Base XI: {week_base_xp:.2f} xP · '
                  f'Captain bonus: +{captain_xp:.2f} xP</div>'
                + '</div>',
                unsafe_allow_html=True,
            )

            if idx < len(target_gws) - 1:
                st.divider()


# FINAL mobile-only visual override. Keep this at the end of the file so it wins
# over every earlier Team-page stylesheet. The mobile bench cards should have
# the same clean, flat treatment as the pitch cards: no drop shadow on the card
# itself or on any Streamlit/Markdown wrapper around it.
st.markdown(
    """
    <style>
    @media (max-width: 640px) {
        .st-key-oldlook_bench_surface .player-card-bench,
        .st-key-oldlook_bench_surface .player-card-bench::before,
        .st-key-oldlook_bench_surface .player-card-bench::after,
        .st-key-oldlook_bench_surface [data-testid="stElementContainer"],
        .st-key-oldlook_bench_surface [data-testid="stMarkdownContainer"],
        .st-key-oldlook_bench_surface [data-testid="stColumn"],
        .st-key-oldlook_bench_surface [data-testid="stColumn"] > div,
        .st-key-oldlook_bench_surface [data-testid="stHorizontalBlock"],
        .st-key-oldlook_bench_surface [class*="st-key-spacedrow_bench_"],
        .st-key-oldlook_bench_surface [class*="st-key-spacedrow_bench_"] > div {
            box-shadow: none !important;
            -webkit-box-shadow: none !important;
            filter: none !important;
            text-shadow: none !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# Final mobile-only bench shadow cleanup.
# The remaining "shadow" is coming from the bench card's generated/pseudo layer
# (and possibly a wrapper filter), not the card's ordinary box-shadow. Desktop
# is intentionally untouched.
st.markdown(
    """
    <style>
    @media (max-width: 640px) {
        .st-key-oldlook_bench_surface .player-card-bench,
        .st-key-oldlook_bench_surface .player-card-bench::before,
        .st-key-oldlook_bench_surface .player-card-bench::after,
        .st-key-oldlook_bench_surface [class*="st-key-spacedrow_bench_"] .player-card-bench,
        .st-key-oldlook_bench_surface [class*="st-key-spacedrow_bench_"] .player-card-bench::before,
        .st-key-oldlook_bench_surface [class*="st-key-spacedrow_bench_"] .player-card-bench::after {
            box-shadow: none !important;
            filter: none !important;
            text-shadow: none !important;
        }

        /* Do not let a wrapper create the bottom-right grey slab either. */
        .st-key-oldlook_bench_surface [class*="st-key-spacedrow_bench_"] > div,
        .st-key-oldlook_bench_surface [class*="st-key-spacedrow_bench_"] [data-testid="stColumn"],
        .st-key-oldlook_bench_surface [class*="st-key-spacedrow_bench_"] [data-testid="stColumn"] > div,
        .st-key-oldlook_bench_surface [class*="st-key-spacedrow_bench_"] [data-testid="stElementContainer"],
        .st-key-oldlook_bench_surface [class*="st-key-spacedrow_bench_"] [data-testid="stMarkdownContainer"] {
            box-shadow: none !important;
            filter: none !important;
            background-image: none !important;
        }

        /* Explicitly neutralise any neumorphic pseudo-element inherited
           from shared card CSS. */
        .st-key-oldlook_bench_surface .player-card-bench::before,
        .st-key-oldlook_bench_surface .player-card-bench::after {
            content: none !important;
            display: none !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)
