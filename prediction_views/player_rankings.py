"""Player Rankings sub-view for the Predictions section.

Presentation only. The underlying xP/data pipeline remains owned by predictions.py
and the existing generated data files.
"""

import html
import json
import re

import pandas as pd
import streamlit as st


def _current_official_fixture(row, safe_num):
    fixtures = row.get('upcoming_fixtures')
    gw = safe_num(row.get('next_gameweek'))
    if isinstance(fixtures, dict) and 1 <= gw <= 38:
        fixture = fixtures.get(f'GW{int(gw)}')
        if isinstance(fixture, dict):
            return fixture
    return {}


def render_player_rankings(
    *,
    player_df,
    fixture_df,
    desired_cols,
    fpl_data_refresh_text,
    predictions_iframe_visual_css,
    safe_num,
    availability_group,
    format_fdr_badge,
    format_player_name_with_availability,
    sidebar_host=None,
):
    # --- Sidebar Filters ---
    # Keep all view-specific widgets inside one replaceable sidebar host so
    # switching Prediction Views never leaves disabled/stale controls behind.
    sidebar_ui = sidebar_host.container() if sidebar_host is not None else st.sidebar
    sidebar_ui.header("🔍 Filter Players")

    if not player_df.empty and 'position' in player_df.columns:
        available_positions = list(dict.fromkeys(
            str(p) for p in player_df['position'] if pd.notna(p)
        ))
        preferred_position_order = ["GKP", "DEF", "MID", "FWD"]
        ordered_positions = [
            pos for pos in preferred_position_order
            if pos in available_positions
        ]
        ordered_positions += [
            pos for pos in available_positions
            if pos not in preferred_position_order
        ]
        selected_pos = sidebar_ui.selectbox("Position", ["ALL"] + ordered_positions)
    else:
        selected_pos = "ALL"

    if not player_df.empty and 'team_name' in player_df.columns:
        available_teams = sorted(list(set([str(t) for t in player_df['team_name'] if pd.notna(t)])))
        selected_team = sidebar_ui.selectbox("Team", ["ALL"] + available_teams)
    else:
        selected_team = "ALL"

    # Availability filter restored: ALL / AVAILABLE / FLAGGED / OUT.
    selected_availability = sidebar_ui.selectbox(
        "Availability",
        ["ALL", "AVAILABLE", "FLAGGED", "OUT"],
    )

    if not player_df.empty and 'now_cost_m' in player_df.columns:
        min_cost = max(0.0, float(safe_num(player_df['now_cost_m'].min())))
        max_cost_val = max(min_cost + 0.5, float(safe_num(player_df['now_cost_m'].max())))
        selected_cost = sidebar_ui.slider("Max Price (£M)", min_value=min_cost, max_value=max_cost_val, value=max_cost_val, step=0.5)
    else:
        selected_cost = 15.0

    # --- Player xP Rankings Table ---
    st.markdown(
        """
    <style>
    .player-freshness-inline {
        margin: -0.20rem 0 0.45rem 0;
        font-size: 0.76rem;
        line-height: 1.15;
        color: var(--fpl-muted);
    }
    .player-freshness-inline strong {
        color: var(--fpl-text);
        font-weight: 800;
    }
    @media (max-width: 640px) {
        .player-freshness-inline {
            margin: -0.10rem 0 0.32rem 0;
            font-size: 0.62rem;
        }
    }
    </style>
    """,
        unsafe_allow_html=True,
    )

    player_card = st.container(border=True)
    player_card.markdown(
        '<span class="predictions-rankings-marker" aria-hidden="true"></span>',
        unsafe_allow_html=True,
    )
    player_card.subheader("📊 Player Expected Points Rankings")
    player_card.markdown(
        f'<div class="player-freshness-inline">FPL data last updated: &nbsp; '
        f'<strong>{html.escape(fpl_data_refresh_text)}</strong></div>',
        unsafe_allow_html=True,
    )

    # Player search is intentionally NOT a Streamlit widget.
    # In Advanced Stats mode the table is very wide, so a Streamlit text_input would
    # rerun Python and rebuild/serialize the full advanced table on every keystroke.
    # A browser-native input is rendered inside the table iframe below instead.
    player_filtered_df = player_df.copy()

    if selected_pos != "ALL" and not player_filtered_df.empty:
        player_filtered_df = player_filtered_df[player_filtered_df['position'].astype(str) == selected_pos]

    if selected_team != "ALL" and not player_filtered_df.empty and 'team_name' in player_filtered_df.columns:
        player_filtered_df = player_filtered_df[player_filtered_df['team_name'].astype(str) == selected_team]

    if selected_availability != "ALL" and not player_filtered_df.empty:
        player_filtered_df = player_filtered_df[
            player_filtered_df.apply(
                availability_group,
                axis=1,
            ) == selected_availability
        ]

    if 'now_cost_m' in player_filtered_df.columns:
        player_filtered_df = player_filtered_df[player_filtered_df['now_cost_m'] <= selected_cost]

    if 'predicted_xP' in player_filtered_df.columns:
        sort_cols = [c for c in ['predicted_xP', 'starts', 'avg_mins'] if c in player_filtered_df.columns]
        player_filtered_df = player_filtered_df.sort_values(by=sort_cols, ascending=[False] * len(sort_cols))

    if not player_filtered_df.empty:
        display_df = player_filtered_df[desired_cols].copy()

        def format_team_badge(row):
            label = str(row.get('team_display', row.get('team_venue', 'N/A')))
            label = label.removesuffix(" (H)").removesuffix(" (A)").strip()
            fixture = _current_official_fixture(row, safe_num)
            rating = safe_num(fixture.get('opponent_fdr'), safe_num(row.get('fdr')))
            if rating in (1, 2, 3, 4, 5):
                return format_fdr_badge(label, rating, decimals=0)
            return html.escape(label)

        display_df['team_venue'] = player_filtered_df.apply(format_team_badge, axis=1)

        def format_opponent_badge(row):
            opp_name = str(row.get('opponent_team', 'N/A'))

            if '(H)' in opp_name or ' (H)' in opp_name:
                venue_tag = "(H)"
            elif '(A)' in opp_name or ' (A)' in opp_name:
                venue_tag = "(A)"
            else:
                raw_team = str(row.get('team_display', row.get('team_venue', '')))
                if "(H)" in raw_team:
                    venue_tag = "(H)"
                elif "(A)" in raw_team:
                    venue_tag = "(A)"
                else:
                    venue_tag = ""

            clean_opp = opp_name.replace(" (H)", "").replace(" (A)", "").strip()
            label = f"{clean_opp} {venue_tag}".strip()

            fixture = _current_official_fixture(row, safe_num)
            # The player's side of the official fixture describes their opponent.
            for value in (fixture.get('team_fdr'), fixture.get('fdr'), row.get('team_fdr')):
                rating = safe_num(value)
                if rating in (1, 2, 3, 4, 5):
                    return format_fdr_badge(label, rating, decimals=0)
            return html.escape(label)

        display_df['opponent_team'] = player_filtered_df.apply(format_opponent_badge, axis=1)

        # Surface injury/doubt information directly in Player. Fully available players stay plain.
        display_df['web_name'] = player_filtered_df.apply(
            format_player_name_with_availability,
            axis=1,
        )

        display_df.columns = [
            'Player', 'Pos', 'Price (£M)', 'Team', 'Opponent',
            'Pred xP', 'Expected Mins',
            'Pred xG', 'Pred xA', 'Pred xDC',
            'Goals', 'Assists', 'DefCon',
            '26/27 xG/90', '26/27 xA/90', '26/27 DC/90',
            'Mins', 'Starts',
            'Saves', 'Clean Sheets',
            'GW Pts', 'Total Pts', 'Form', 'PPM',
            'CBI', 'Tackles', 'Selected %', 'xGI', 'ICT Index',
            'Status', 'Chance %', 'News', 'Raw Status'
        ]

        # GKP-only model output for the table.
        # Use the same effective saves expectation that feeds xP:
        #     Pred xSaves = saves xP component × 3.
        # This keeps the table and player overlay mathematically identical.
        def _current_gw_predicted_xsaves(row):
            component_map = row.get("xp_components_by_gw", {})
            if not isinstance(component_map, dict) or not component_map:
                return 0.0

            gw_items = []
            for key, value in component_map.items():
                if not isinstance(value, dict):
                    continue
                match = re.match(r"^GW(\d+)$", str(key).strip().upper())
                gw_num = int(match.group(1)) if match else 999
                gw_items.append((gw_num, value))

            if not gw_items:
                return 0.0

            gw_items.sort(key=lambda item: item[0])
            current_components = gw_items[0][1]
            return round(
                max(0.0, safe_num(current_components.get("saves")) * 3.0),
                3,
            )

        if str(selected_pos).upper() == "GKP":
            display_df["Pred xSaves"] = player_filtered_df.apply(
                _current_gw_predicted_xsaves,
                axis=1,
            )

        # News/status are used to build the player badge/tooltips but do not need
        # their own wide table columns.
        display_df = display_df.drop(
            columns=['News', 'Raw Status'],
            errors='ignore',
        )

        # Default table: decision-useful information only.
        default_columns = [
            'Player', 'Pos', 'Price (£M)', 'Team', 'Opponent',
            'Pred xP', 'Expected Mins', 'Form', 'Selected %'
        ]

        # Position-specific columns that are genuinely useful in the default view.
        pos_filter = str(selected_pos).upper()
        if pos_filter == "GKP":
            form_idx = default_columns.index('Form') + 1
            default_columns.insert(form_idx, 'Pred xSaves')
            default_columns += ['Saves', 'Clean Sheets']
        elif pos_filter == "DEF":
            default_columns += ['Pred xDC', 'DefCon']
        elif pos_filter == "MID":
            default_columns += ['Pred xG', 'Pred xA', 'Pred xDC']
        elif pos_filter == "FWD":
            default_columns += ['Pred xG', 'Pred xA']

        default_columns = [c for c in default_columns if c in display_df.columns]
        compact_display_df = display_df[default_columns].copy()

        show_advanced_stats = st.toggle(
            "Advanced stats",
            value=False,
            help=(
                "Show deeper model/season diagnostics such as xG/xA, defensive contribution, "
                "current-season rates, PPM, xGI and ICT."
            ),
            key="predictions_advanced_stats_toggle",
        )

        if show_advanced_stats:
            # Put the most decision-useful live FPL outputs near the front, then
            # deeper model / underlying diagnostics afterwards.
            advanced_columns = [
                'Player', 'Pos', 'Price (£M)', 'Team', 'Opponent',
                'Pred xP', 'Form',
                'Pred xG', 'Pred xA', 'Pred xDC',
                'Total Pts',
                'Goals', 'Assists', 'DefCon',
                'GW Pts',
                'Expected Mins',
                '26/27 xG/90', '26/27 xA/90', '26/27 DC/90',
                'Mins', 'Starts',
                'Saves', 'Clean Sheets',
                'PPM', 'CBI', 'Tackles',
                'Selected %', 'xGI', 'ICT Index',
                'Status', 'Chance %'
            ]

            # Avoid obviously irrelevant keeper-only / outfield-only columns.
            if pos_filter == "GKP":
                advanced_columns = [
                    c for c in advanced_columns
                    if c not in {
                        'Pred xG', 'Pred xA', 'Pred xDC',
                        'Goals', 'Assists', 'DefCon',
                        '26/27 xG/90', '26/27 xA/90', '26/27 DC/90',
                        'CBI', 'Tackles', 'xGI', 'ICT Index'
                    }
                ]
                form_idx = advanced_columns.index('Form') + 1
                advanced_columns.insert(form_idx, 'Pred xSaves')
            elif pos_filter == "DEF":
                advanced_columns = [c for c in advanced_columns if c != 'Saves']
            elif pos_filter == "MID":
                advanced_columns = [c for c in advanced_columns if c != 'Saves']
            elif pos_filter == "FWD":
                advanced_columns = [c for c in advanced_columns if c not in {'Saves', 'Clean Sheets'}]
            else:
                advanced_columns = [c for c in advanced_columns if c not in {'Saves', 'Clean Sheets'}]

            advanced_columns = [c for c in advanced_columns if c in display_df.columns]
            display_df = display_df[advanced_columns].copy()
        else:
            display_df = compact_display_df
        # Clickable player-detail payload. The overlay is rendered inside the existing
        # table iframe so opening it does not rerun Streamlit or disturb table scroll.
        overlay_gw = None
        if not fixture_df.empty:
            _gw_col = "event" if "event" in fixture_df.columns else (
                "gameweek" if "gameweek" in fixture_df.columns else None
            )
            if _gw_col:
                try:
                    overlay_gw = int(pd.to_numeric(fixture_df[_gw_col], errors="coerce").dropna().min())
                except Exception:
                    overlay_gw = None

        player_overlay_payload = []
        for _, _row in player_filtered_df.iterrows():
            _pos = str(_row.get("position", "") or "").upper()
            _components_all = _row.get("xp_components_by_gw", {})
            if not isinstance(_components_all, dict):
                _components_all = {}

            _gw_key = f"GW{overlay_gw}" if overlay_gw is not None else None
            _components = (
                _components_all.get(_gw_key, {})
                if _gw_key and isinstance(_components_all.get(_gw_key, {}), dict)
                else {}
            )
            if not _components and _components_all:
                _first_key = next(iter(_components_all), None)
                if _first_key and isinstance(_components_all.get(_first_key), dict):
                    _gw_key = _first_key
                    _components = _components_all[_first_key]

            _goal_points_per_goal = {"GKP": 6.0, "DEF": 6.0, "MID": 5.0, "FWD": 4.0}.get(_pos, 0.0)
            _cs_points = {"GKP": 4.0, "DEF": 4.0, "MID": 1.0, "FWD": 0.0}.get(_pos, 0.0)
            _dc_threshold = 10 if _pos == "DEF" else (12 if _pos in {"MID", "FWD"} else None)

            _goal_x = safe_num(
                _components.get(
                    "attack_goal_expectation_final",
                    _components.get("attack_goal_expectation_pre_reconcile", _row.get("predicted_xg", 0.0)),
                )
            )
            _assist_x = safe_num(
                _components.get(
                    "attack_assist_expectation_final",
                    _components.get("attack_assist_expectation_pre_reconcile", _row.get("predicted_xa", 0.0)),
                )
            )
            # The visible scoring components sum to the pre-calibration xP.
            # The canonical Pred xP can then receive a bounded final calibration
            # (for example forecast-memory/self-correction).  Keep the overlay
            # anchored to the exact same canonical value shown in the rankings
            # table and expose the residual adjustment as its own auditable row.
            _component_total = (
                safe_num(_components.get("appearance"))
                + safe_num(_components.get("clean_sheet"))
                + safe_num(_components.get("goal"))
                + safe_num(_components.get("assist"))
                + safe_num(_components.get("defcon"))
                + safe_num(_components.get("saves"))
                - safe_num(_components.get("goals_conceded_penalty"))
                - safe_num(_components.get("discipline_penalty"))
            )
            _canonical_xp = safe_num(_row.get("predicted_xP"))
            if not _canonical_xp and _components:
                _canonical_xp = safe_num(
                    _components.get("final_xp_before_player_calibration", _component_total)
                )
            _final_adjustment = _canonical_xp - _component_total if _components else 0.0

            _opp = str(_row.get("opponent_team", "N/A") or "N/A")
            _team = str(_row.get("team_name", _row.get("team_venue", "N/A")) or "N/A")
            player_overlay_payload.append({
                "name": str(_row.get("web_name", "Player") or "Player"),
                "position": _pos,
                "team": _team,
                "opponent": _opp,
                "price": round(safe_num(_row.get("now_cost_m", safe_num(_row.get("now_cost")) / 10.0)), 1),
                # Always use the same canonical xP as the main table.
                "predicted_xp": round(_canonical_xp, 2),
                "expected_minutes": round(safe_num(_row.get("expected_minutes")), 1),
                "predicted_xg": round(_goal_x, 3),
                "predicted_xa": round(_assist_x, 3),
                "predicted_xdc": round(safe_num(_row.get("predicted_xDC")), 2),
                # Final xSaves is derived from the exact saves-points component so
                # the overlay arithmetic remains auditable: xSaves ÷ 3 = save xP.
                "predicted_xsaves": round(
                    max(0.0, safe_num(_components.get("saves")) * 3.0),
                    3,
                ),
                "cs_probability": round(safe_num(_components.get("cs_probability", _row.get("fixture_cs_prob", 0.0))), 2),
                "goal_points_per_goal": _goal_points_per_goal,
                "clean_sheet_points": _cs_points,
                "dc_threshold": _dc_threshold,
                "components": {
                    "appearance": round(safe_num(_components.get("appearance")), 4),
                    "goal": round(safe_num(_components.get("goal")), 4),
                    "assist": round(safe_num(_components.get("assist")), 4),
                    "clean_sheet": round(safe_num(_components.get("clean_sheet")), 4),
                    "defcon": round(safe_num(_components.get("defcon")), 4),
                    "saves": round(safe_num(_components.get("saves")), 4),
                    "goals_conceded_penalty": round(safe_num(_components.get("goals_conceded_penalty")), 4),
                    "discipline_penalty": round(safe_num(_components.get("discipline_penalty")), 4),
                    "model_calibration": round(_final_adjustment, 4),
                    "calculated_total": round(_component_total + _final_adjustment, 4),
                },
            })

        overlay_payload_json = json.dumps(player_overlay_payload, ensure_ascii=False)

        table_classes = (
            "neo-table predictions-advanced-table"
            if show_advanced_stats
            else "neo-table predictions-default-table"
        )
        html_table = display_df.to_html(
            escape=False,
            index=False,
            classes=table_classes,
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
                    --fpl-fdr3-bg: #e7e7e7;

                    --bg-color: var(--fpl-bg);
                    --card-bg: var(--fpl-card);
                    --text-main: var(--fpl-text);
                    --border-main: var(--fpl-border);
                    --accent-orange: var(--fpl-accent);
                }}

                {css_styles}
                {predictions_iframe_visual_css}
                /* Keep the table iframe mechanics theme-independent.
                   The parent page theme is applied through synced CSS variables below;
                   injecting page-theme CSS here can override sticky/overflow behavior. */
                table.neo-table th {{
                    cursor: pointer;
                    user-select: none;
                    position: sticky;
                    top: 0;
                    z-index: 10;
                }}
                table.neo-table th:hover {{
                    background:
                        color-mix(in srgb, var(--fpl-card) 84%, var(--fpl-accent) 16%) !important;
                }}
                .sort-icon {{
                    display: inline-block;
                    margin-left: 6px;
                    font-size: 0.85em;
                }}

                .predictions-player-search {{
                    width: 100%;
                    box-sizing: border-box;
                    border: 0;
                    border-radius: 12px;
                    background: var(--fpl-card);
                    color: var(--fpl-text);
                    font: inherit;
                    font-size: 0.86rem;
                    font-weight: 600;
                    padding: 9px 11px;
                    margin: 0 0 10px 0;
                    outline: none;
                    box-shadow:
                        inset 2px 2px 6px color-mix(in srgb, var(--fpl-text) 10%, transparent),
                        inset -2px -2px 6px color-mix(in srgb, var(--fpl-card) 82%, white 18%);
                }}
                .predictions-player-search::placeholder {{
                    color: var(--fpl-muted);
                    opacity: 0.82;
                }}
                .predictions-player-search:focus {{
                    box-shadow:
                        inset 2px 2px 6px color-mix(in srgb, var(--fpl-text) 10%, transparent),
                        0 0 0 1px color-mix(in srgb, var(--fpl-accent) 55%, transparent);
                }}

                /* Theme-aware table scrollbars inside the Predictions iframe.
                   This keeps the scrollbar consistent with the active FP2 light/dark theme. */
                .predictions-table-scroll {{
                    scrollbar-width: thin;
                    scrollbar-color:
                        color-mix(in srgb, var(--fpl-text) 42%, var(--fpl-card) 58%)
                        var(--fpl-bg);
                }}
                .predictions-table-scroll::-webkit-scrollbar {{
                    width: 10px;
                    height: 10px;
                }}
                .predictions-table-scroll::-webkit-scrollbar-track {{
                    background: var(--fpl-bg);
                    border-radius: 999px;
                }}
                .predictions-table-scroll::-webkit-scrollbar-thumb {{
                    background:
                        color-mix(in srgb, var(--fpl-text) 42%, var(--fpl-card) 58%);
                    border: 2px solid var(--fpl-bg);
                    border-radius: 999px;
                }}
                .predictions-table-scroll::-webkit-scrollbar-thumb:hover {{
                    background:
                        color-mix(in srgb, var(--fpl-text) 58%, var(--fpl-card) 42%);
                }}
                .predictions-table-scroll::-webkit-scrollbar-corner {{
                    background: var(--fpl-bg);
                }}


                /* v14b: keep original FDR backgrounds; use black label text on badges. */
                .fdr-badge,
                .fdr-1,
                .fdr-2,
                .fdr-3,
                .fdr-4,
                .fdr-5 {{
                    color: #111111 !important;
                    -webkit-text-fill-color: #111111 !important;
                }}


                /* v14c: FDR 3 must stay grey even inside the isolated Predictions iframe. */
                .fdr-3 {{
                    background: #d9d9d9 !important;
                    background-color: #d9d9d9 !important;
                    color: #111111 !important;
                    -webkit-text-fill-color: #111111 !important;
                    border-color: #555555 !important;
                }}

                /* Injury / availability badges shown directly beside player names. */
                .player-name-wrap {{
                    display: inline-flex;
                    align-items: center;
                    gap: 6px;
                    white-space: nowrap;
                }}

                .availability-badge {{
                    display: inline-block;
                    padding: 2px 6px;
                    border: 1.5px solid var(--fpl-border);
                    border-radius: 999px;
                    font-size: 0.70em;
                    font-weight: 900;
                    line-height: 1.2;
                    box-shadow: 1px 1px 0 var(--fpl-border);
                }}

                .availability-out {{
                    background: #ff4b4b;
                    color: #ffffff;
                }}

                .availability-doubt {{
                    background: #ffd84d;
                    color: var(--fpl-text);
                }}


                /* --------------------------------------------------------------
                   Compact default Predictions table
                   --------------------------------------------------------------
                   The shared stylesheet gives the first table column generous room,
                   which is useful for some desktop tables but made Player consume
                   most of a phone viewport. Keep the advanced table untouched and
                   explicitly size only the compact/default table.
                */
                table.predictions-default-table {{
                    width: 100% !important;
                    min-width: 0 !important;
                    table-layout: auto !important;
                }}

                table.predictions-default-table th,
                table.predictions-default-table td {{
                    white-space: nowrap !important;
                    overflow: visible !important;
                    text-overflow: clip !important;
                }}

                /* Desktop gets the space it has available instead of inheriting the
                   narrow mobile caps. This removes the dead gap to the right and
                   keeps Team/Opponent labels readable. */
                table.predictions-default-table th:nth-child(1),
                table.predictions-default-table td:nth-child(1) {{
                    min-width: 120px !important;
                }}
                table.predictions-default-table th:nth-child(4),
                table.predictions-default-table td:nth-child(4) {{
                    min-width: 130px !important;
                }}
                table.predictions-default-table th:nth-child(5),
                table.predictions-default-table td:nth-child(5) {{
                    min-width: 155px !important;
                }}

                /* Clickable player xP breakdown overlay. */
                table.neo-table tbody tr {{ cursor: pointer; }}
                .prediction-player-overlay {{
                    position: fixed; inset: 0; z-index: 9999;
                    display: none; align-items: center; justify-content: center;
                    padding: 14px; box-sizing: border-box;
                    background: color-mix(in srgb, var(--fpl-text) 28%, transparent);
                    backdrop-filter: blur(2px);
                }}
                .prediction-player-overlay.open {{ display: flex; }}
                .prediction-player-overlay-card {{
                    width: min(620px, calc(100vw - 28px));
                    max-height: calc(100vh - 28px); overflow: auto;
                    box-sizing: border-box;
                    border: 1px solid color-mix(in srgb, var(--fpl-border) 18%, transparent);
                    border-radius: 18px;
                    background: var(--fpl-card); color: var(--fpl-text);
                    padding: 16px;
                    box-shadow: 0 10px 28px color-mix(in srgb, var(--fpl-text) 18%, transparent);
                }}
                .prediction-player-overlay-head {{
                    display:flex; justify-content:space-between; align-items:flex-start;
                    gap:12px; margin-bottom:12px;
                }}
                .prediction-player-overlay-name {{ font-size:1.18rem; font-weight:900; line-height:1.1; }}
                .prediction-player-overlay-meta {{ color:var(--fpl-muted); font-size:.80rem; font-weight:700; margin-top:4px; }}
                .prediction-player-overlay-xp {{
                    font-size:1.10rem; font-weight:900; white-space:nowrap;
                    padding:8px 11px; border-radius:12px;
                    background: color-mix(in srgb, var(--fpl-card) 88%, var(--fpl-accent) 12%);
                }}
                .prediction-player-overlay-close {{
                    border:0; border-radius:999px; width:30px; height:30px; cursor:pointer;
                    font-weight:900; background:color-mix(in srgb, var(--fpl-card) 88%, var(--fpl-text) 12%);
                    color:var(--fpl-text);
                }}
                .prediction-player-summary-grid {{
                    display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:8px; margin:10px 0 14px;
                }}
                .prediction-player-summary-item {{
                    border-radius:12px; padding:8px 9px;
                    background:color-mix(in srgb, var(--fpl-card) 94%, var(--fpl-text) 6%);
                }}
                .prediction-player-summary-label {{ color:var(--fpl-muted); font-size:.66rem; font-weight:800; text-transform:uppercase; }}
                .prediction-player-summary-value {{ font-size:.90rem; font-weight:900; margin-top:2px; }}
                .prediction-xp-title {{ font-size:.92rem; font-weight:900; margin:4px 0 7px; }}
                .prediction-xp-row {{
                    display:grid; grid-template-columns:minmax(120px,1fr) minmax(150px,1.35fr) 74px;
                    gap:8px; align-items:center; padding:7px 4px;
                    border-bottom:1px solid color-mix(in srgb, var(--fpl-border) 10%, transparent);
                    font-size:.79rem;
                }}
                .prediction-xp-row:last-child {{ border-bottom:0; }}
                .prediction-xp-label {{ font-weight:800; }}
                .prediction-xp-formula {{ color:var(--fpl-muted); }}
                .prediction-xp-value {{ text-align:right; font-weight:900; }}
                .prediction-xp-total {{
                    margin-top:8px; padding:10px; border-radius:12px;
                    display:flex; justify-content:space-between; align-items:center;
                    background:color-mix(in srgb, var(--fpl-card) 88%, var(--fpl-accent) 12%);
                    font-weight:900;
                }}
                .prediction-xp-note {{ color:var(--fpl-muted); font-size:.70rem; line-height:1.35; margin-top:9px; }}
                @media (max-width: 640px) {{
                    /* Mobile overlay must fit entirely inside the iframe viewport.
                       Avoid fixed minimum grid columns that can force horizontal overflow. */
                    .prediction-player-overlay {{
                        padding: 7px !important;
                    }}

                    .prediction-player-overlay-card {{
                        width: calc(100% - 2px) !important;
                        max-width: calc(100% - 2px) !important;
                        min-width: 0 !important;
                        padding: 11px !important;
                        overflow-x: hidden !important;
                    }}

                    .prediction-player-overlay-head {{
                        gap: 7px !important;
                    }}

                    .prediction-player-overlay-head > div:first-child {{
                        min-width: 0 !important;
                        flex: 1 1 auto !important;
                    }}

                    .prediction-player-overlay-name {{
                        font-size: 1.02rem !important;
                        overflow-wrap: anywhere !important;
                    }}

                    .prediction-player-overlay-meta {{
                        font-size: .72rem !important;
                        line-height: 1.25 !important;
                        overflow-wrap: anywhere !important;
                    }}

                    .prediction-player-overlay-xp {{
                        flex: 0 0 auto !important;
                        font-size: .98rem !important;
                        padding: 7px 9px !important;
                    }}

                    .prediction-player-overlay-close {{
                        flex: 0 0 30px !important;
                    }}

                    .prediction-player-summary-grid {{
                        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
                        gap: 7px !important;
                    }}

                    .prediction-player-summary-item {{
                        min-width: 0 !important;
                        padding: 7px 8px !important;
                    }}

                    .prediction-xp-row {{
                        grid-template-columns: minmax(0, .85fr) minmax(0, 1.30fr) auto !important;
                        gap: 5px !important;
                        padding: 7px 2px !important;
                        font-size: .68rem !important;
                    }}

                    .prediction-xp-label,
                    .prediction-xp-formula {{
                        min-width: 0 !important;
                        overflow-wrap: anywhere !important;
                    }}

                    .prediction-xp-value {{
                        min-width: 0 !important;
                        white-space: nowrap !important;
                        padding-left: 2px !important;
                    }}

                    .prediction-xp-total {{
                        gap: 8px !important;
                        padding: 9px !important;
                    }}

                    .prediction-xp-note {{
                        font-size: .65rem !important;
                        line-height: 1.28 !important;
                    }}
                }}

                @media (max-width: 640px) {{
                    table.predictions-default-table {{
                        min-width: 920px !important;
                        font-size: 0.72rem !important;
                    }}

                    table.predictions-default-table th,
                    table.predictions-default-table td {{
                        padding: 5px 5px !important;
                        overflow: hidden !important;
                        text-overflow: ellipsis !important;
                    }}

                    table.predictions-default-table th:nth-child(1),
                    table.predictions-default-table td:nth-child(1) {{
                        width: 92px !important;
                        min-width: 92px !important;
                        max-width: 92px !important;
                    }}
                    table.predictions-default-table th:nth-child(2),
                    table.predictions-default-table td:nth-child(2) {{
                        width: 40px !important;
                        min-width: 40px !important;
                        max-width: 40px !important;
                    }}
                    table.predictions-default-table th:nth-child(3),
                    table.predictions-default-table td:nth-child(3) {{
                        width: 58px !important;
                        min-width: 58px !important;
                        max-width: 58px !important;
                    }}
                    table.predictions-default-table th:nth-child(4),
                    table.predictions-default-table td:nth-child(4) {{
                        width: 132px !important;
                        min-width: 132px !important;
                        max-width: 132px !important;
                    }}
                    table.predictions-default-table th:nth-child(5),
                    table.predictions-default-table td:nth-child(5) {{
                        width: 158px !important;
                        min-width: 158px !important;
                        max-width: 158px !important;
                    }}


                    table.predictions-default-table td:nth-child(4) .fdr-badge,
                    table.predictions-default-table td:nth-child(5) .fdr-badge {{
                        display: inline-block !important;
                        max-width: 100% !important;
                        overflow: hidden !important;
                        text-overflow: ellipsis !important;
                        white-space: nowrap !important;
                        vertical-align: middle !important;
                        box-sizing: border-box !important;
                    }}

                    .player-name-wrap {{
                        max-width: 88px !important;
                        gap: 3px !important;
                        overflow: hidden !important;
                    }}

                    .availability-badge {{
                        padding: 1px 4px !important;
                        font-size: 0.62em !important;
                        flex: 0 0 auto;
                    }}
                }}
            </style>
        </head>
        <body style="margin: 0; padding: 0; background-color: transparent;">
            <input
                id="predictions-player-search-native"
                class="predictions-player-search"
                type="search"
                placeholder="Search player name..."
                autocomplete="off"
                spellcheck="false"
                aria-label="Search player name"
            >
            <div class="predictions-table-scroll" style="overflow-x: auto; max-height: 478px; overflow-y: auto;">
                {html_table}
            </div>
            <div id="prediction-player-overlay" class="prediction-player-overlay" aria-hidden="true">
                <div class="prediction-player-overlay-card" role="dialog" aria-modal="true" aria-label="Player prediction breakdown">
                    <div class="prediction-player-overlay-head">
                        <div>
                            <div id="ppo-name" class="prediction-player-overlay-name"></div>
                            <div id="ppo-meta" class="prediction-player-overlay-meta"></div>
                        </div>
                        <div style="display:flex;align-items:flex-start;gap:8px;">
                            <div id="ppo-xp" class="prediction-player-overlay-xp"></div>
                            <button id="ppo-close" class="prediction-player-overlay-close" type="button" aria-label="Close">×</button>
                        </div>
                    </div>
                    <div id="ppo-summary" class="prediction-player-summary-grid"></div>
                    <div class="prediction-xp-title">Predicted xP breakdown</div>
                    <div id="ppo-breakdown"></div>
                    <div class="prediction-xp-total"><span>Total Predicted xP</span><span id="ppo-total"></span></div>
                    <div class="prediction-xp-note">Bonus is not forecast or added to predicted xP. Goal/assist points use the displayed event expectation and official positional FPL scoring. Clean-sheet and DefCon values are probability-weighted expected points.</div>
                </div>
            </div>
            <script>
                document.addEventListener("DOMContentLoaded", () => {{
                    const table = document.querySelector('table.neo-table');
                    if (!table) return;
                
                    const tbody = table.querySelector('tbody') || table;
                    const rows = Array.from(tbody.querySelectorAll('tr')).filter(r => !r.querySelector('th'));
                
                    const playerOverlayData = {overlay_payload_json};
                    const overlay = document.getElementById('prediction-player-overlay');
                    const closeBtn = document.getElementById('ppo-close');

                    function escapeHtml(value) {{
                        return String(value ?? '').replace(/[&<>"']/g, ch => ({{
                            '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'
                        }})[ch]);
                    }}
                    function signed(value) {{
                        const n = Number(value || 0);
                        return `${{n >= 0 ? '+' : '−'}}${{Math.abs(n).toFixed(2)}}`;
                    }}
                    function summaryItem(label, value) {{
                        return `<div class="prediction-player-summary-item"><div class="prediction-player-summary-label">${{escapeHtml(label)}}</div><div class="prediction-player-summary-value">${{escapeHtml(value)}}</div></div>`;
                    }}
                    function breakdownRow(label, formula, value) {{
                        return `<div class="prediction-xp-row"><div class="prediction-xp-label">${{escapeHtml(label)}}</div><div class="prediction-xp-formula">${{escapeHtml(formula)}}</div><div class="prediction-xp-value">${{signed(value)}}</div></div>`;
                    }}
                    function openPlayerOverlay(index) {{
                        const p = playerOverlayData[index];
                        if (!p || !overlay) return;
                        document.getElementById('ppo-name').textContent = p.name;
                        document.getElementById('ppo-meta').textContent = `${{p.position}} · ${{p.team}} · £${{Number(p.price).toFixed(1)}}m · vs ${{p.opponent}}`;
                        document.getElementById('ppo-xp').textContent = `${{Number(p.predicted_xp).toFixed(2)}} xP`;
                        document.getElementById('ppo-summary').innerHTML = [
                            summaryItem('Expected mins', Number(p.expected_minutes).toFixed(1)),
                            summaryItem('Pred xG', Number(p.predicted_xg).toFixed(3)),
                            summaryItem('Pred xA', Number(p.predicted_xa).toFixed(3)),
                            summaryItem('Pred xDC', Number(p.predicted_xdc).toFixed(2))
                        ].join('');

                        const c = p.components || {{}};
                        const rowsHtml = [];
                        rowsHtml.push(breakdownRow('Appearance', `${{Number(p.expected_minutes).toFixed(1)}} expected mins`, c.appearance));
                        if (Number(p.goal_points_per_goal) > 0) rowsHtml.push(breakdownRow('Goals', `${{Number(p.predicted_xg).toFixed(3)}} xG × ${{Number(p.goal_points_per_goal).toFixed(0)}} pts`, c.goal));
                        if (p.position !== 'GKP') rowsHtml.push(breakdownRow('Assists', `${{Number(p.predicted_xa).toFixed(3)}} xA × 3 pts`, c.assist));
                        if (Number(p.clean_sheet_points) > 0) rowsHtml.push(breakdownRow('Clean sheet', `${{Number(p.cs_probability).toFixed(1)}}% CS × ${{Number(p.clean_sheet_points).toFixed(0)}} pts`, c.clean_sheet));
                        if (p.dc_threshold) rowsHtml.push(breakdownRow('DefCon', `${{Number(p.predicted_xdc).toFixed(2)}} xDC · ${{p.dc_threshold}} threshold`, c.defcon));
                        if (p.position === 'GKP') rowsHtml.push(breakdownRow('Saves', `${{Number(p.predicted_xsaves).toFixed(3)}} xSaves ÷ 3`, c.saves));
                        if (Number(c.goals_conceded_penalty || 0) > 0) rowsHtml.push(breakdownRow('Goals conceded', 'Expected FPL deduction', -Number(c.goals_conceded_penalty)));
                        if (Number(c.discipline_penalty || 0) > 0) rowsHtml.push(breakdownRow('Discipline', 'Expected card deduction', -Number(c.discipline_penalty)));
                        if (Math.abs(Number(c.model_calibration || 0)) >= 0.005) rowsHtml.push(breakdownRow('Model calibration', 'Forecast-memory / final calibration', Number(c.model_calibration)));
                        document.getElementById('ppo-breakdown').innerHTML = rowsHtml.join('');
                        document.getElementById('ppo-total').textContent = `${{Number(p.predicted_xp).toFixed(2)}} xP`;
                        overlay.classList.add('open');
                        overlay.setAttribute('aria-hidden','false');
                    }}
                    function closePlayerOverlay() {{
                        if (!overlay) return;
                        overlay.classList.remove('open');
                        overlay.setAttribute('aria-hidden','true');
                    }}

                    rows.forEach((row, idx) => {{
                        row.setAttribute('data-orig-index', idx);
                        row.setAttribute('data-player-index', idx);
                        row.addEventListener('click', () => openPlayerOverlay(Number(row.getAttribute('data-player-index'))));
                    }});
                    if (closeBtn) closeBtn.addEventListener('click', closePlayerOverlay);
                    if (overlay) overlay.addEventListener('click', ev => {{ if (ev.target === overlay) closePlayerOverlay(); }});
                    document.addEventListener('keydown', ev => {{ if (ev.key === 'Escape') closePlayerOverlay(); }});

                    // Close the player overlay when the user taps/clicks anywhere
                    // outside the table iframe as well. Keep the parent click intact
                    // so navigation, sidebar controls and scrolling still work.
                    let parentOutsidePointerHandler = null;
                    try {{
                        if (window.parent && window.parent !== window && window.parent.document) {{
                            parentOutsidePointerHandler = () => {{
                                if (overlay && overlay.classList.contains('open')) {{
                                    closePlayerOverlay();
                                }}
                            }};
                            window.parent.document.addEventListener(
                                'pointerdown',
                                parentOutsidePointerHandler,
                                true
                            );
                        }}
                    }} catch (_) {{
                        // Existing iframe backdrop / close button / Escape behavior
                        // remains available if Streamlit ever blocks parent access.
                    }}

                    window.addEventListener('beforeunload', () => {{
                        try {{
                            if (parentOutsidePointerHandler && window.parent && window.parent.document) {{
                                window.parent.document.removeEventListener(
                                    'pointerdown',
                                    parentOutsidePointerHandler,
                                    true
                                );
                            }}
                        }} catch (_) {{}}
                    }});
                
                    const headers = table.querySelectorAll('th');
                
                    headers.forEach((headerCell, columnIndex) => {{
                        headerCell.setAttribute('data-label', headerCell.innerText.trim());
                        headerCell.setAttribute('data-sort-state', '0');
                    
                        headerCell.addEventListener('click', () => {{
                            const currentState = parseInt(headerCell.getAttribute('data-sort-state') || '0', 10);
                            const nextState = (currentState + 1) % 3;
                        
                            headers.forEach(h => {{
                                h.setAttribute('data-sort-state', '0');
                                h.innerText = h.getAttribute('data-label');
                            }});
                        
                            headerCell.setAttribute('data-sort-state', nextState.toString());
                            const baseLabel = headerCell.getAttribute('data-label');
                        
                            if (nextState === 1) {{
                                headerCell.innerHTML = `${{baseLabel}} <span class="sort-icon">▼</span>`;
                            }} else if (nextState === 2) {{
                                headerCell.innerHTML = `${{baseLabel}} <span class="sort-icon">▲</span>`;
                            }} else {{
                                headerCell.innerText = baseLabel;
                            }}
                        
                            const currentRows = Array.from(tbody.querySelectorAll('tr')).filter(r => !r.querySelector('th'));
                        
                            currentRows.sort((rowA, rowB) => {{
                                if (nextState === 0) {{
                                    return parseInt(rowA.getAttribute('data-orig-index')) - parseInt(rowB.getAttribute('data-orig-index'));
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

                    const searchInput = document.getElementById('predictions-player-search-native');
                    if (searchInput) {{
                        const allRows = Array.from(
                            tbody.querySelectorAll('tr')
                        ).filter(r => !r.querySelector('th'));

                        // Cache searchable text once. Do not read innerText repeatedly
                        // while the user types, especially in the 30+ column advanced table.
                        allRows.forEach(row => {{
                            const playerCell = row.children[0];
                            row.dataset.playerSearchName = (
                                playerCell ? (playerCell.textContent || '') : ''
                            ).trim().toLowerCase();
                        }});

                        let lastQuery = null;
                        let searchTimer = null;

                        function renderSearchResults() {{
                            const raw = (searchInput.value || '').trim().toLowerCase();
                            const query = raw.length >= 2 ? raw : '';
                            if (query === lastQuery) return;
                            lastQuery = query;

                            const matches = query
                                ? allRows.filter(row =>
                                    (row.dataset.playerSearchName || '').includes(query)
                                  )
                                : allRows;

                            // One DOM replacement instead of hundreds of per-row
                            // display mutations. This is the key Advanced Stats fix.
                            const fragment = document.createDocumentFragment();
                            matches.forEach(row => fragment.appendChild(row));
                            tbody.replaceChildren(fragment);
                        }}

                        searchInput.addEventListener('input', () => {{
                            clearTimeout(searchTimer);
                            searchTimer = setTimeout(() => {{
                                window.requestAnimationFrame(renderSearchResults);
                            }}, 60);
                        }});
                    }}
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

        with st.container(key="predictions_rankings_iframe_shell"):
            st.iframe(full_html, height=540)

    else:
        player_card.warning("No players match the selected filters or dataset is missing required columns.")
