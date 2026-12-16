"""Fixture Predictions sub-view for the Predictions section.

Displays the existing fixture forecasts with separate 1X2 and exact-score
probabilities. The model outputs and supporting diagnostics remain unchanged.
"""

import html
import re

import pandas as pd
import streamlit as st

from utils.fixture_confidence import fixture_confidence, most_likely_exact_score, percent
from utils.local_model_inputs import order_fixture_predictions


_TEAM_CODES = {
    'arsenal':'ARS', 'aston villa':'AVL', 'bournemouth':'BOU', 'brentford':'BRE',
    'brighton':'BHA', 'brighton & hove albion':'BHA', 'chelsea':'CHE',
    'coventry city':'COV', 'crystal palace':'CRY', 'everton':'EVE', 'fulham':'FUL',
    'hull city':'HUL', 'ipswich town':'IPS', 'leeds':'LEE', 'leeds united':'LEE',
    'liverpool':'LIV', 'man city':'MCI', 'manchester city':'MCI',
    'man utd':'MUN', 'manchester united':'MUN', 'newcastle':'NEW', 'newcastle united':'NEW',
    "nott'm forest":'NFO', 'nottingham forest':'NFO', 'sunderland':'SUN',
    'spurs':'TOT', 'tottenham':'TOT', 'tottenham hotspur':'TOT',
}


def fixture_prediction_text(ordered_rows):
    """Copy the displayed representative scores, one match per line."""
    lines=[]
    for row in ordered_rows:
        match=re.fullmatch(r'\s*(\d+)\s*[-–:]\s*(\d+)\s*',str(row.get('final_predicted_score','')))
        if not match:continue
        def code(side):
            name=str(row.get(f'{side}_team','')).strip().casefold().replace('’',"'")
            return _TEAM_CODES.get(name) or str(row.get(f'{side}_short') or name[:3]).upper()
        lines.append(f'{code("home")} {match[1]}-{match[2]} {code("away")}')
    return '\n'.join(lines)


_FIXTURE_COPY_JS = """
export default function({data, parentElement}) {
  const button = parentElement.querySelector('button');
  const label = parentElement.querySelector('.copy-label');
  let timer;
  label.textContent = 'Copy';
  button.title = 'Copy all fixture predictions';
  button.disabled = !data.text;
  button.onclick = async () => {
    let copied = false;
    try {
      await navigator.clipboard.writeText(data.text);
      copied = true;
    } catch (_) {
      const text = document.createElement('textarea');
      text.value = data.text;
      text.readOnly = true;
      text.style.cssText = 'position:fixed;left:-9999px;top:0;';
      parentElement.appendChild(text);
      text.select();
      try { copied = document.execCommand('copy'); } catch (_) {}
      text.remove();
      button.focus();
    }
    label.textContent = copied ? 'Copied!' : 'Failed';
    button.title = copied ? 'All fixture predictions copied' : 'Clipboard access blocked. Allow access and try again.';
    clearTimeout(timer);
    timer = setTimeout(() => { label.textContent = 'Copy'; }, 2000);
  };
  return () => { clearTimeout(timer); button.onclick = null; };
}
"""

_copy_fixture_predictions = st.components.v2.component(
    'fpl_copy_fixture_predictions',
    html='''<button type="button" aria-label="Copy all fixture predictions" title="Copy all fixture predictions">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
        <rect x="8" y="8" width="12" height="13" rx="2"/><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3"/>
      </svg><span class="copy-label" aria-live="polite">Copy</span></button>''',
    css='''button { display:inline-flex; align-items:center; justify-content:center; gap:5px;
      min-width:76px; height:34px; padding:0 8px; cursor:pointer; font:inherit; font-size:.78rem;
      color:var(--st-text-color); background:var(--st-secondary-background-color);
      border:1px solid var(--st-border-color); border-radius:8px; white-space:nowrap; }
      button:hover,button:focus-visible { border-color:var(--st-primary-color); }
      button:disabled { opacity:.45; cursor:default; }''',
    js=_FIXTURE_COPY_JS,
)


def render_fixture_predictions(
    *,
    fixture_df,
    historical_df,
    market_odds_refresh_text,
    safe_num,
):
    # --- Weekly Fixture Predictions with Robust Fuzzy H2H Integration ---
    st.markdown(
        """
    <style>
    .fixture-key-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
        margin: 8px 0 12px;
    }
    .fixture-key-card {
        border: 2px solid var(--fpl-border);
        box-shadow: 2px 2px 0 var(--fpl-border);
        background: var(--fpl-card);
        padding: 10px 11px;
        min-width: 0;
    }
    .fixture-key-label {
        color: #66665f;
        font-size: 0.72rem;
        font-weight: 800;
        line-height: 1.1;
        margin-bottom: 5px;
    }
    .fixture-key-value {
        color: var(--fpl-text);
        font-size: 1.02rem;
        font-weight: 900;
        line-height: 1.18;
        overflow-wrap: anywhere;
    }
    .fixture-prob-strip {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        border: 2px solid var(--fpl-border);
        background: var(--fpl-card);
        margin: 6px 0 10px;
    }
    .fixture-prob-item {
        padding: 8px 9px;
        text-align: center;
        min-width: 0;
    }
    .fixture-prob-item + .fixture-prob-item {
        border-left: 1px solid #bdbdb5;
    }
    .fixture-prob-label {
        color: #66665f;
        font-size: 0.68rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .fixture-prob-value {
        color: var(--fpl-text);
        font-size: 0.94rem;
        font-weight: 900;
        margin-top: 3px;
    }
    .fixture-secondary-line {
        font-size: 0.86rem;
        line-height: 1.35;
        margin: 4px 0 8px;
    }
    .market-freshness-inline {
        color: #55554f;
        font-size: 0.86rem;
        font-weight: 700;
        line-height: 1.25;
        margin: 1px 0 8px;
    }
    .market-freshness-inline strong {
        color: var(--fpl-text);
        font-weight: 900;
    }
    @media (max-width: 640px) {
        .fixture-key-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 7px;
            margin-top: 5px;
        }
        .fixture-key-card {
            padding: 8px 9px;
        }
        .fixture-key-label {
            font-size: 0.62rem;
        }
        .fixture-key-value {
            font-size: 0.88rem;
        }
        .fixture-prob-strip {
            grid-template-columns: repeat(3, minmax(0, 1fr));
        }
        .fixture-prob-item {
            padding: 7px 4px;
        }
        .fixture-prob-label {
            font-size: 0.56rem;
        }
        .fixture-prob-value {
            font-size: 0.78rem;
        }
        .fixture-secondary-line {
            font-size: 0.76rem;
        }
        .market-freshness-inline {
            font-size: 0.78rem;
            margin-bottom: 7px;
        }
    }
        /* Mobile-only scanability improvements. */
        @media (max-width: 640px) {
            /* Leave reliable touch gutters around the iframe. This gives the user
               somewhere to swipe vertically without the nested table capturing it. */
            .st-key-predictions_rankings_iframe_shell {
                width: 90% !important;
                max-width: 90% !important;
                margin-left: auto !important;
                margin-right: auto !important;
            }

            .st-key-predictions_rankings_iframe_shell iframe {
                border-radius: 0.72rem !important;
            }

            /* Pull the fixture section slightly in from the phone edges. */
            div[data-testid="stVerticalBlockBorderWrapper"]:has(.predictions-fixtures-marker) {
                width: 94% !important;
                max-width: 94% !important;
                margin-left: auto !important;
                margin-right: auto !important;
            }

            /* Compact the collapsed fixture rows. Detailed diagnostics still open
               exactly as before when the row is tapped. */
            div[data-testid="stVerticalBlockBorderWrapper"]:has(.predictions-fixtures-marker)
            div[data-testid="stExpander"] > details > summary {
                padding-top: 0.48rem !important;
                padding-bottom: 0.48rem !important;
                min-height: 3.15rem !important;
            }

            div[data-testid="stVerticalBlockBorderWrapper"]:has(.predictions-fixtures-marker)
            div[data-testid="stExpander"] > details > summary p {
                font-size: 0.68rem !important;
                line-height: 1.18 !important;
                margin: 0 !important;
                letter-spacing: -0.01em !important;
            }

            div[data-testid="stVerticalBlockBorderWrapper"]:has(.predictions-fixtures-marker)
            div[data-testid="stExpander"] > details > summary {
                padding-left: 0.38rem !important;
                padding-right: 0.38rem !important;
            }

            /* Reduce wasted spacing between fixture rows without changing details. */
            div[data-testid="stVerticalBlockBorderWrapper"]:has(.predictions-fixtures-marker)
            div[data-testid="stExpander"] {
                margin-bottom: 0.34rem !important;
            }
        }


    </style>
    """,
        unsafe_allow_html=True,
    )

    fixture_card = st.container(border=True)
    fixture_card.markdown(
        '<span class="predictions-fixtures-marker" aria-hidden="true"></span>',
        unsafe_allow_html=True,
    )
    ordered_rows=order_fixture_predictions(fixture_df.to_dict('records')) if not fixture_df.empty else []
    with fixture_card.container(horizontal=True,vertical_alignment='center',wrap=False):
        st.subheader("🗓️ Gameweek Match Outcome Predictions")
        _copy_fixture_predictions(data={'text':fixture_prediction_text(ordered_rows)},
                                 key='fixture_predictions_copy',width=78,height=38)
    fixture_card.markdown(
        f'<div class="market-freshness-inline">Market odds last updated: &nbsp; <strong>{html.escape(market_odds_refresh_text)}</strong></div>',
        unsafe_allow_html=True,
    )
    fixture_card.caption(
        "The most-likely outcome is the highest home-win / draw / away-win probability. "
        "The most likely exact score uses all scorelines. Copy uses the model’s issued scores."
    )

    def normalize_team_name(name: str) -> str:
        """Normalizes team strings and handles common EPL team name aliases."""
        if not name or pd.isna(name):
            return ""
        clean = str(name).strip().lower()
        clean = re.sub(r'\b(fc|afc|club)\b', '', clean).strip()

        aliases = {
            "spurs": "tottenham",
            "tottenham hotspur": "tottenham",
            "man utd": "manchester united",
            "man city": "manchester city",
            "wolves": "wolverhampton",
            "wolverhampton wanderers": "wolverhampton",
            "west ham united": "west ham",
            "brighton & hove albion": "brighton",
            "brighton and hove albion": "brighton",
            "nottingham forest": "nott'm forest"
        }
        return aliases.get(clean, clean)

    def get_h2h_match_data(home_team, away_team, hist_df):
        """Searches historical matches with alias resolution and bidirectional substring checks."""
        if hist_df.empty or 'home_team' not in hist_df.columns or 'away_team' not in hist_df.columns:
            return None

        h_norm = normalize_team_name(home_team)
        a_norm = normalize_team_name(away_team)

        def is_match(row_h, row_a, target_h, target_a):
            rh = normalize_team_name(row_h)
            ra = normalize_team_name(row_a)
            match_h = (target_h in rh) or (rh in target_h)
            match_a = (target_a in ra) or (ra in target_a)
            return match_h and match_a

        mask = hist_df.apply(
            lambda r: is_match(r['home_team'], r['away_team'], h_norm, a_norm) or
                      is_match(r['home_team'], r['away_team'], a_norm, h_norm),
            axis=1
        )

        matches = hist_df[mask]
        return matches if not matches.empty else None

    if not fixture_df.empty:
        fixture_df = pd.DataFrame(ordered_rows)
        for _, row in fixture_df.iterrows():
            home = str(row.get("home_team", "Home"))
            away = str(row.get("away_team", "Away"))

            h2h_matches = get_h2h_match_data(home, away, historical_df)
            has_h2h = h2h_matches is not None and not h2h_matches.empty

            # Final calibrated values from predict_fixtures.py.
            # These are the authoritative probabilities used downstream.
            final_hw = safe_num(row.get("home_win_prob"))
            final_dr = safe_num(row.get("draw_prob"))
            final_aw = safe_num(row.get("away_win_prob"))
            final_h_cs = safe_num(row.get("home_cs_prob"))
            final_a_cs = safe_num(row.get("away_cs_prob"))

            # Score Distribution v3 / evidence-aware diagnostics.
            market_hw = safe_num(row.get("market_home_win_prob"))
            market_dr = safe_num(row.get("market_draw_prob"))
            market_aw = safe_num(row.get("market_away_win_prob"))

            adaptive_market_weight = safe_num(
                row.get("outcome_market_weight", row.get("adaptive_market_weight", 0.0))
            )
            adaptive_model_weight = safe_num(
                row.get("outcome_model_weight", row.get("adaptive_model_weight", 0.0))
            )
            market_model_disagreement = bool(
                row.get("market_model_disagreement", False)
            )
            internal_signal_consistency = safe_num(
                row.get("internal_signal_consistency", 0.0)
            )
            adaptive_weight_reason = str(
                row.get("adaptive_weight_reason", "base_55_45") or "base_55_45"
            )

            home_cs_raw = safe_num(row.get("home_cs_raw_grid", final_h_cs))
            away_cs_raw = safe_num(row.get("away_cs_raw_grid", final_a_cs))
            home_cs_target = safe_num(row.get("home_cs_target", final_h_cs))
            away_cs_target = safe_num(row.get("away_cs_target", final_a_cs))
            home_cs_live_authority = safe_num(
                row.get("home_cs_live_authority", 0.0)
            )
            away_cs_live_authority = safe_num(
                row.get("away_cs_live_authority", 0.0)
            )
            distribution_family = str(
                row.get("score_distribution_family", "unknown") or "unknown"
            )

            display_score = str(
                row.get("final_predicted_score")
                or row.get("most_likely_score")
                or "1-1"
            )
            exact_score_prob = safe_num(
                row.get("final_confidence", row.get("most_likely_prob", 0.0))
            )

            # Context-aware result lean:
            # If the representative exact score is a draw but one team narrowly has
            # the highest aggregate W/D/L probability, present the more intuitive
            # double-chance interpretation (team or draw) rather than a seemingly
            # contradictory single-team win label.
            try:
                score_home, score_away = [
                    int(part.strip()) for part in display_score.split("-", 1)
                ]
                score_is_draw = (score_home == score_away)
            except Exception:
                score_is_draw = False

            raw_outcomes = [
                (f"{home} Win", final_hw, "home"),
                ("Draw", final_dr, "draw"),
                (f"{away} Win", final_aw, "away"),
            ]
            raw_outcome_label, raw_outcome_confidence, raw_outcome_side = max(
                raw_outcomes,
                key=lambda x: x[1],
            )

            if score_is_draw and raw_outcome_side == "home":
                predicted_outcome_label = f"{home} or Draw"
                outcome_confidence = min(100.0, final_hw + final_dr)
                outcome_type_label = "Double-Chance Probability"
            elif score_is_draw and raw_outcome_side == "away":
                predicted_outcome_label = f"{away} or Draw"
                outcome_confidence = min(100.0, final_aw + final_dr)
                outcome_type_label = "Double-Chance Probability"
            else:
                predicted_outcome_label = raw_outcome_label
                outcome_confidence = raw_outcome_confidence
                outcome_type_label = "Outcome Confidence"

            # Monte Carlo diagnostic only.
            sim_hw = safe_num(row.get("sim_home_win_prob"))
            sim_dr = safe_num(row.get("sim_draw_prob"))
            sim_aw = safe_num(row.get("sim_away_win_prob"))
            sim_h_cs = safe_num(row.get("sim_home_cs_prob"))
            sim_a_cs = safe_num(row.get("sim_away_cs_prob"))

            conditional_sim_scores = [
                (row.get("conditional_sim_top1_score"), safe_num(row.get("conditional_sim_top1_prob"))),
                (row.get("conditional_sim_top2_score"), safe_num(row.get("conditional_sim_top2_prob"))),
                (row.get("conditional_sim_top3_score"), safe_num(row.get("conditional_sim_top3_prob"))),
            ]
            conditional_analytic_scores = [
                (row.get("conditional_analytic_top1_score"), safe_num(row.get("conditional_analytic_top1_prob"))),
                (row.get("conditional_analytic_top2_score"), safe_num(row.get("conditional_analytic_top2_prob"))),
                (row.get("conditional_analytic_top3_score"), safe_num(row.get("conditional_analytic_top3_prob"))),
            ]

            # Raw overall analytic distribution retained for technical audit.
            analytic_score = str(
                row.get("analytic_most_likely_score")
                or row.get("most_likely_score")
                or display_score
            )
            analytic_score_prob = safe_num(
                row.get("analytic_most_likely_prob", row.get("most_likely_prob", 0.0))
            )
            analytic_hw = safe_num(row.get("analytic_home_win_prob", final_hw))
            analytic_dr = safe_num(row.get("analytic_draw_prob", final_dr))
            analytic_aw = safe_num(row.get("analytic_away_win_prob", final_aw))
            analytic_h_cs = safe_num(row.get("analytic_home_cs_prob", final_h_cs))
            analytic_a_cs = safe_num(row.get("analytic_away_cs_prob", final_a_cs))

            parsed_h2h_list = []
            h2h_home_wins = 0
            h2h_draws = 0
            h2h_away_wins = 0

            if has_h2h:
                h_norm = normalize_team_name(home)
                for _, h_row in h2h_matches.iterrows():
                    row_h_raw = str(h_row.get('home_team', ''))
                    row_a_raw = str(h_row.get('away_team', ''))
                    r_h_norm = normalize_team_name(row_h_raw)
                    h_team_is_home = (h_norm in r_h_norm) or (r_h_norm in h_norm)

                    h_goals = int(safe_num(h_row.get('home_score', h_row.get('team_h_score', 0))))
                    a_goals = int(safe_num(h_row.get('away_score', h_row.get('team_a_score', 0))))
                    date_str = str(
                        h_row.get('date', h_row.get('match_date', h_row.get('season', 'Past Match')))
                    )

                    parsed_h2h_list.append({
                        'home_team': row_h_raw,
                        'away_team': row_a_raw,
                        'home_score': h_goals,
                        'away_score': a_goals,
                        'date': date_str
                    })

                    if h_team_is_home:
                        if h_goals > a_goals:
                            h2h_home_wins += 1
                        elif h_goals == a_goals:
                            h2h_draws += 1
                        else:
                            h2h_away_wins += 1
                    else:
                        if a_goals > h_goals:
                            h2h_home_wins += 1
                        elif a_goals == h_goals:
                            h2h_draws += 1
                        else:
                            h2h_away_wins += 1

            # [KEYWORD: FIXTURE_CONFIDENCE_FIRST_GLANCE] Use History's same 1X2
            # interpretation; combined-outcome diagnostics stay separate below.
            confidence = fixture_confidence(row, home, away)
            modal = most_likely_exact_score(row)
            score_summary = f"Issued score {display_score} ({percent(row.get('final_confidence'))})"
            if modal:
                score_summary = f"Most likely exact score {modal[0]} ({percent(modal[1])})"
                if modal[0] != display_score:
                    score_summary += f" · Issued score {display_score} ({percent(row.get('final_confidence'))})"
            summary = (
                f"⚽ {home} vs {away} — {confidence['label']} "
                f"({percent(confidence['probability'])})  \n"
                f"{score_summary}"
            )

            with fixture_card.expander(summary):
                # Keep the open state focused on the actual prediction. Deeper
                # diagnostics remain available below in collapsed disclosures.
                st.markdown("### 🎯 Fixture outlook")

                summary_cards = [
                    ("Most-likely outcome", confidence['label']),
                    ("Outcome probability", percent(confidence['probability'])),
                    ("Issued score", display_score),
                    ("Issued score probability", percent(row.get('final_confidence'))),
                ]
                summary_html = "".join(
                    '<div class="fixture-key-card">'
                    f'<div class="fixture-key-label">{html.escape(str(label))}</div>'
                    f'<div class="fixture-key-value">{html.escape(str(value))}</div>'
                    '</div>'
                    for label, value in summary_cards
                )
                st.markdown(
                    f'<div class="fixture-key-grid">{summary_html}</div>',
                    unsafe_allow_html=True,
                )

                if confidence['other'] is not None:
                    st.caption(
                        f"Other outcomes combined: {percent(confidence['other'])}. "
                        "The leading outcome can still be less likely than all alternatives together."
                    )
                else:
                    st.caption("A complete saved home/draw/away probability split is unavailable.")

                outcome_items = [
                    (f"{home} Win", final_hw),
                    ("Draw", final_dr),
                    (f"{away} Win", final_aw),
                ]
                outcome_html = "".join(
                    '<div class="fixture-prob-item">'
                    f'<div class="fixture-prob-label">{html.escape(str(label))}</div>'
                    f'<div class="fixture-prob-value">{prob:.1f}%</div>'
                    '</div>'
                    for label, prob in outcome_items
                )
                st.markdown(
                    f'<div class="fixture-prob-strip">{outcome_html}</div>',
                    unsafe_allow_html=True,
                )

                st.markdown(
                    '<div class="fixture-secondary-line">'
                    f'<strong>Clean sheets:</strong> {html.escape(home)} {final_h_cs:.1f}%'
                    f' &nbsp;·&nbsp; {html.escape(away)} {final_a_cs:.1f}%'
                    f'<br><strong>Expected goals:</strong> '
                    f'{safe_num(row.get("predicted_home_xg")):.2f} – '
                    f'{safe_num(row.get("predicted_away_xg")):.2f}'
                    '</div>',
                    unsafe_allow_html=True,
                )

                # Market detail is useful, but not part of the first-glance mobile view.
                if (
                    market_hw > 0 or market_dr > 0 or market_aw > 0
                    or adaptive_market_weight > 0 or adaptive_model_weight > 0
                ):
                    with st.expander("📊 Market & model detail", expanded=False):
                        if market_hw > 0 or market_dr > 0 or market_aw > 0:
                            st.write(
                                f"**Market:** {home} {market_hw:.1f}% · "
                                f"Draw {market_dr:.1f}% · "
                                f"{away} {market_aw:.1f}%"
                            )
                            st.write(
                                f"**Model edge:** {home} {final_hw - market_hw:+.1f} pp · "
                                f"Draw {final_dr - market_dr:+.1f} pp · "
                                f"{away} {final_aw - market_aw:+.1f} pp"
                            )

                        if adaptive_market_weight > 0 or adaptive_model_weight > 0:
                            market_pct = (
                                adaptive_market_weight * 100.0
                                if adaptive_market_weight <= 1.0
                                else adaptive_market_weight
                            )
                            model_pct = (
                                adaptive_model_weight * 100.0
                                if adaptive_model_weight <= 1.0
                                else adaptive_model_weight
                            )
                            reason_label = adaptive_weight_reason.replace("_", " ").strip().title()
                            disagreement_label = "Yes" if market_model_disagreement else "No"

                            st.caption(
                                f"Evidence-aware blend: Market {market_pct:.1f}% · "
                                f"Football model {model_pct:.1f}% · "
                                f"Model/market disagreement: {disagreement_label} · "
                                f"Internal signal consistency: "
                                f"{internal_signal_consistency * 100.0:.0f}% · "
                                f"Reason: {reason_label}"
                            )

                with st.expander("🛡️ Clean-sheet calibration", expanded=False):
                    cs_col1, cs_col2 = st.columns(2)
                    with cs_col1:
                        st.markdown(f"**{home}**")
                        st.write(
                            f"Raw **{home_cs_raw:.1f}%** → "
                            f"Target **{home_cs_target:.1f}%** → "
                            f"Final **{final_h_cs:.1f}%**"
                        )
                        st.caption(
                            f"Live-evidence authority: "
                            f"{home_cs_live_authority * 100.0:.1f}%"
                        )

                    with cs_col2:
                        st.markdown(f"**{away}**")
                        st.write(
                            f"Raw **{away_cs_raw:.1f}%** → "
                            f"Target **{away_cs_target:.1f}%** → "
                            f"Final **{final_a_cs:.1f}%**"
                        )
                        st.caption(
                            f"Live-evidence authority: "
                            f"{away_cs_live_authority * 100.0:.1f}%"
                        )

                    st.caption(f"Distribution engine: `{distribution_family}`")

                # Everything below is diagnostic/audit material. It stays available,
                # but no longer dominates the expanded fixture on a phone.
                with st.expander(
                    "🧪 Diagnostics: score checks, Monte Carlo & H2H",
                    expanded=False,
                ):
                    sim_n_val = int(safe_num(row.get('sim_n'), 10000))

                    st.markdown(
                        """
                        **How the headline score is selected**

                        **1. Result first** — the final H/D/A distribution chooses the result type.

                        **2. Score check** — Monte Carlo and the analytical model are compared only within that selected result.

                        **3. Headline score** — the strongest-supported scoreline inside that result becomes the displayed prediction.

                        *The raw overall mode below is only the most likely single score cell before result conditioning, so it may differ from the final headline.*
                        """
                    )

                    st.markdown(f"**Monte Carlo check** · {sim_n_val:,} runs")
                    st.markdown(
                        f"Top scorelines **within the selected result: {predicted_outcome_label}**"
                    )
                    for idx, (score, prob) in enumerate(
                        conditional_sim_scores,
                        start=1,
                    ):
                        if score:
                            marker = " ← selected headline" if str(score) == display_score else ""
                            st.write(
                                f"{idx}. **{score}** — {prob:.1f}%{marker}"
                            )

                    st.write(
                        f"Simulated result distribution: {home} {sim_hw:.1f}% · "
                        f"Draw {sim_dr:.1f}% · {away} {sim_aw:.1f}%"
                    )
                    st.caption(
                        f"Simulated clean sheets: {home} {sim_h_cs:.1f}% · "
                        f"{away} {sim_a_cs:.1f}%"
                    )

                    st.markdown("---")
                    st.markdown("**Analytical check**")
                    st.markdown(
                        f"Top scorelines **within the selected result: {predicted_outcome_label}**"
                    )
                    for idx, (score, prob) in enumerate(
                        conditional_analytic_scores,
                        start=1,
                    ):
                        if score:
                            marker = " ← selected headline" if str(score) == display_score else ""
                            st.write(
                                f"{idx}. **{score}** — {prob:.1f}%{marker}"
                            )

                    with st.expander(
                        "Technical: overall score distribution before result conditioning",
                        expanded=False,
                    ):
                        st.write(
                            f"Most likely single score cell overall: **{analytic_score}** — "
                            f"{analytic_score_prob:.1f}%"
                        )
                        st.write(
                            f"Overall analytical result distribution: "
                            f"{home} {analytic_hw:.1f}% · "
                            f"Draw {analytic_dr:.1f}% · "
                            f"{away} {analytic_aw:.1f}%"
                        )
                        st.caption(
                            "This is not a separate final prediction. A score such as 1-1 "
                            "can be the most likely individual cell even when all home-win "
                            "scorelines combined have the highest total probability."
                        )
                        st.caption(
                            f"Raw clean sheets: {home} {analytic_h_cs:.1f}% · "
                            f"{away} {analytic_a_cs:.1f}%"
                        )

                    st.markdown("---")
                    st.markdown(
                        f"**Historical head-to-head** · N={len(parsed_h2h_list)}"
                    )
                    if parsed_h2h_list:
                        st.write(
                            f"{home} wins {h2h_home_wins} · "
                            f"Draws {h2h_draws} · "
                            f"{away} wins {h2h_away_wins}"
                        )
                        for item in parsed_h2h_list:
                            st.caption(
                                f"• `{item['date']}` — {item['home_team']} "
                                f"{item['home_score']}-{item['away_score']} "
                                f"{item['away_team']}"
                            )
                    else:
                        st.caption("No historical H2H records available.")

                    st.markdown("---")
                    st.markdown("**How to read the confidence numbers**")
                    st.write(
                        f"**Most-likely outcome:** {confidence['label']} "
                        f"({percent(confidence['probability'])}). "
                        "This compares individual home-win, draw and away-win outcomes."
                    )
                    if outcome_type_label == "Double-Chance Probability":
                        st.write(
                            f"**Supporting double-chance probability {outcome_confidence:.1f}%** is the combined probability "
                            f"of **{predicted_outcome_label}**."
                        )
                        st.caption(
                            f"Highest individual 1X2 outcome: "
                            f"{raw_outcome_label} {raw_outcome_confidence:.1f}%."
                        )
                    else:
                        st.write(
                            f"**Outcome confidence {outcome_confidence:.1f}%** = "
                            f"probability of {predicted_outcome_label}."
                        )

                    st.write(
                        f"**Exact score probability {exact_score_prob:.1f}%** = "
                        f"probability of the issued **{display_score}** scoreline."
                    )
    else:
        fixture_card.info("No fixture predictions available yet.")
