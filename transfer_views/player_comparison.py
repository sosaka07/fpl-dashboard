"""Standalone Player Comparison sub-view for the Transfers page.

This module intentionally owns the comparison UI and its small read-only helper
logic so Player Comparison can live as a proper transfer_views sub-page instead
of being embedded inside pages/2_Transfers.py.

It reads the same fpl_predictions_latest player dictionaries already loaded by
2_Transfers.py. It does not alter canonical xP or transfer recommendations.
"""

import html
import re
import textwrap
import unicodedata

import streamlit as st

from utils.shared_team_optimizer import (
    close_call_secondary_bonus,
    horizon_fixture_robustness_adjustment,
    horizon_weights as _shared_horizon_weights,
    live_role_reliability_multiplier,
    player_reliability_profile,
    risk_adjusted_selection_bonus,
)
from utils.model_target_registry import load_model_optimal_target

POS_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


def _clean_string(value):
    if value is None:
        return ""
    value = unicodedata.normalize("NFD", str(value)).encode("ascii", "ignore").decode("utf-8")
    return " ".join(
        value.lower().replace("_", " ").replace("-", " ").replace("&", "and").split()
    )


def _player_key(player):
    pid = player.get("id")
    if pid is not None:
        return str(pid)
    return f"{_clean_string(player.get('web_name'))}|{_clean_string(player.get('team_name'))}"


def _get_position_id(player):
    raw = player.get("element_type", player.get("position"))
    if isinstance(raw, str):
        return {"GKP": 1, "GK": 1, "DEF": 2, "MID": 3, "FWD": 4}.get(raw.upper(), 3)
    try:
        return int(raw)
    except Exception:
        return 3


def _get_cost_m(player):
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


def _get_selected_percent(player):
    try:
        return float(player.get("selected_by_percent", 0.0) or 0.0)
    except Exception:
        return 0.0


def _get_expected_minutes(player):
    try:
        return float(player.get("expected_minutes", 90.0) or 0.0)
    except Exception:
        return 0.0


def _player_gw_xp(player, gw):
    key = f"GW{int(gw)}"
    xp_map = player.get("predicted_xp_by_gw", {}) or {}
    if key in xp_map:
        try:
            return max(0.0, float(xp_map[key] or 0.0))
        except Exception:
            pass
    try:
        return max(0.0, float(player.get("predicted_xP", player.get("predicted_points", 0.0)) or 0.0))
    except Exception:
        return 0.0


def _terminal_retention(horizon_len):
    n = max(1, int(horizon_len or 1))
    if n <= 1: return 1.00
    if n <= 3: return 0.82
    if n <= 5: return 0.68
    if n <= 8: return 0.55
    if n <= 10: return 0.48
    if n <= 15: return 0.35
    if n <= 19: return 0.30
    return 0.25


def _horizon_weights(gws):
    gws = tuple(gws or [])
    if not gws:
        return {}
    if len(gws) == 1:
        return {gws[0]: 1.0}
    terminal_retention = _terminal_retention(len(gws))
    decay = terminal_retention ** (1.0 / max(len(gws) - 1, 1))
    raw = {gw: decay ** i for i, gw in enumerate(gws)}
    mean = sum(raw.values()) / len(raw)
    return {gw: w / mean for gw, w in raw.items()}


def _weighted_horizon_xp(player, gws):
    weights = _horizon_weights(gws)
    return sum(_player_gw_xp(player, gw) * weights.get(gw, 1.0) for gw in gws)


def _fixture_fdr(player, gw):
    """Position-specific Dynamic FDR, matching the prediction/Team architecture.

    MID/FWD evaluate the opponent DEFENCE. DEF/GKP evaluate the opponent ATTACK.
    The old comparison page used the generic opponent FDR, which could make the
    fixture explanation disagree with the model that actually generated xP.
    """
    key = f"GW{int(gw)}"
    pos = _get_position_id(player)
    if pos in (3, 4):
        map_names = ("dynamic_opponent_defence_fdr_by_gw", "dynamic_opponent_fdr_by_gw")
    else:
        map_names = ("dynamic_opponent_attack_fdr_by_gw", "dynamic_opponent_fdr_by_gw")
    for map_name in map_names:
        dynamic_map = player.get(map_name, {}) or {}
        if key in dynamic_map:
            try:
                return float(dynamic_map[key])
            except Exception:
                pass
    fix = (player.get("upcoming_fixtures", {}) or {}).get(key, {}) or {}
    raw = fix.get("team_fdr", fix.get("fdr", player.get("team_fdr", player.get("fdr", 3.0))))
    try:
        return float(raw)
    except Exception:
        return 3.0


def _return_blank_profile(player):
    observed = returns_5 = blanks = 0
    for row in (player.get("current_season_history", []) or []):
        if not isinstance(row, dict):
            continue
        try:
            mins = float(row.get("minutes", 0.0) or 0.0)
        except Exception:
            mins = 0.0
        if mins <= 0:
            continue
        observed += 1
        try:
            pts = float(row.get("total_points", 0.0) or 0.0)
        except Exception:
            pts = 0.0
        if pts >= 5.0:
            returns_5 += 1
        if pts <= 2.0:
            blanks += 1
    if not observed:
        return 0.0, 0.0
    return returns_5 / observed, blanks / observed


def _shared_decision_horizon_score(player, gws):
    """Display the same per-player Stage-2 evidence used by Team.

    This is explanatory only: Team still optimizes the whole legal 15-player
    portfolio, so a pairwise score cannot reproduce club-slot/budget interactions.
    """
    gws = list(gws or [])
    weights = _shared_horizon_weights(gws)
    total = 0.0
    for gw in gws:
        key = f"GW{int(gw)}"
        opt_map = player.get("optimizer_xp_by_gw", {}) or {}
        raw_map = player.get("predicted_xp_by_gw", {}) or {}
        try:
            base = float(opt_map.get(key, raw_map.get(key, _player_gw_xp(player, gw))) or 0.0)
        except Exception:
            base = _player_gw_xp(player, gw)
        decision = (
            base * live_role_reliability_multiplier(player, gw, gws)
            + close_call_secondary_bonus(player, base, gw=gw, target_gws=gws)
            + risk_adjusted_selection_bonus(player, base, gw=gw, target_gws=gws)
            + horizon_fixture_robustness_adjustment(player, gw, gws)
        )
        total += decision * float(weights.get(key, 1.0))
    return total


def _fixture_label(player, gw):
    fix = (player.get("upcoming_fixtures", {}) or {}).get(f"GW{int(gw)}", {}) or {}
    return str(fix.get("opponent_display") or player.get("opponent_team") or "N/A")


def _comparison_history_summary(player):
    rows = [r for r in (player.get("current_season_history", []) or []) if isinstance(r, dict)]
    rows = sorted(rows, key=lambda r: int(r.get("round", 0) or 0))
    apps = starts = 0
    minutes = points = goals = assists = xg = xa = clean_sheets = defcon = 0.0
    for r in rows:
        mins = float(r.get("minutes", 0.0) or 0.0)
        started = int(r.get("starts", 0) or 0)
        apps += 1 if mins > 0 else 0
        starts += 1 if started > 0 else 0
        minutes += mins
        points += float(r.get("total_points", 0.0) or 0.0)
        goals += float(r.get("goals_scored", 0.0) or 0.0)
        assists += float(r.get("assists", 0.0) or 0.0)
        xg += float(r.get("expected_goals", 0.0) or 0.0)
        xa += float(r.get("expected_assists", 0.0) or 0.0)
        clean_sheets += float(r.get("clean_sheets", 0.0) or 0.0)
        defcon += float(r.get("defensive_contribution", 0.0) or 0.0)
    per90 = (90.0 / minutes) if minutes > 0 else 0.0
    return {
        "apps": apps, "starts": starts,
        "minutes_per_game": minutes / apps if apps else 0.0,
        "points": points, "points_per_90": points * per90,
        "goals": goals, "assists": assists, "gi": goals + assists,
        "gi_per_90": (goals + assists) * per90,
        "xgi_per_90": (xg + xa) * per90,
        "defcon": defcon, "defcon_per_90": defcon * per90,
        "clean_sheets": clean_sheets,
    }


_FPL_TEAM_SHORT = {
    "Arsenal": "ARS", "Aston Villa": "AVL", "Bournemouth": "BOU", "Brentford": "BRE",
    "Brighton": "BHA", "Chelsea": "CHE", "Coventry City": "COV", "Crystal Palace": "CRY",
    "Everton": "EVE", "Fulham": "FUL", "Hull City": "HUL", "Ipswich Town": "IPS",
    "Leeds": "LEE", "Liverpool": "LIV", "Man City": "MCI", "Man Utd": "MUN",
    "Newcastle": "NEW", "Nott'm Forest": "NFO", "Spurs": "TOT", "Sunderland": "SUN",
}


def _comparison_fixture_short_label(player, gw):
    full_label = str(_fixture_label(player, gw) or "—").strip()
    match = re.match(r"^(.*?)(?:\s+\(([HA])\))$", full_label)
    if match:
        team_name, venue = match.group(1).strip(), match.group(2)
    else:
        team_name, venue = full_label, ""
    short = _FPL_TEAM_SHORT.get(team_name)
    if not short:
        letters = [part[0] for part in re.findall(r"[A-Za-z]+", team_name) if part]
        short = "".join(letters[:3]).upper() if len(letters) >= 2 else team_name[:3].upper()
    return f"{short} ({venue})" if venue else short


def _comparison_fixture_strip(player, gws):
    pills = []
    for gw in list(gws or [])[:5]:
        fdr = _fixture_fdr(player, gw)
        full_label = html.escape(_fixture_label(player, gw))
        label = html.escape(_comparison_fixture_short_label(player, gw))
        if fdr <= 2.5:
            bg, fg = "#16e58a", "#082718"
            border = "1px solid color-mix(in srgb,#16e58a 70%,#082718 30%)"
        elif fdr >= 3.6:
            bg, fg = "#ff2f63", "#ffffff"
            border = "1px solid color-mix(in srgb,#ff2f63 72%,#7f1737 28%)"
        else:
            bg, fg = "var(--fpl-card)", "var(--fpl-text)"
            border = "1px solid color-mix(in srgb,var(--fpl-text) 30%,transparent)"
        pills.append(
            f'<span class="pc-fixture-pill" title="{full_label}" style="background:{bg};color:{fg};border:{border};">{label}</span>'
        )
    remaining = max(0, len(list(gws or [])) - 5)
    if remaining:
        pills.append(f'<span class="pc-fixture-pill pc-fixture-more" title="{remaining} more selected gameweeks">+{remaining}</span>')
    return "".join(pills)


def _render_player_comparison(player_a, player_b, gws):
    if not player_a or not player_b:
        return
    a_hist = _comparison_history_summary(player_a)
    b_hist = _comparison_history_summary(player_b)
    horizon_len = max(1, len(list(gws or [])))
    a_horizon_xp = float(_weighted_horizon_xp(player_a, gws) or 0.0)
    b_horizon_xp = float(_weighted_horizon_xp(player_b, gws) or 0.0)
    a_exp_mins, b_exp_mins = _get_expected_minutes(player_a), _get_expected_minutes(player_b)
    a_form = float(player_a.get("form", 0) or 0.0)
    b_form = float(player_b.get("form", 0) or 0.0)
    a_decision_score = float(_shared_decision_horizon_score(player_a, gws) or 0.0)
    b_decision_score = float(_shared_decision_horizon_score(player_b, gws) or 0.0)
    a_rel = player_reliability_profile(player_a)
    b_rel = player_reliability_profile(player_b)
    a_return_rate, a_blank_rate = a_rel["return_5_rate"], a_rel["blank_rate"]
    b_return_rate, b_blank_rate = b_rel["return_5_rate"], b_rel["blank_rate"]
    a_resid_adj = float(player_a.get("forecast_residual_xp_adjustment", 0.0) or 0.0)
    b_resid_adj = float(player_b.get("forecast_residual_xp_adjustment", 0.0) or 0.0)
    a_resid_err = float(player_a.get("forecast_residual_weighted_error", 0.0) or 0.0)
    b_resid_err = float(player_b.get("forecast_residual_weighted_error", 0.0) or 0.0)
    a_pred_ret = float(player_a.get("forecast_predicted_return_rate", 0.0) or 0.0)
    b_pred_ret = float(player_b.get("forecast_predicted_return_rate", 0.0) or 0.0)
    a_act_ret = float(player_a.get("forecast_actual_return_rate", 0.0) or 0.0)
    b_act_ret = float(player_b.get("forecast_actual_return_rate", 0.0) or 0.0)

    def fixture_outlook(player):
        vals = []
        for gw in list(gws or []):
            try: vals.append(float(_fixture_fdr(player, gw)))
            except Exception: pass
        if not vals:
            return {"avg": 3.0, "easy": 0, "hard": 0, "count": 0}
        return {"avg": sum(vals)/len(vals), "easy": sum(v <= 2.5 for v in vals), "hard": sum(v >= 3.6 for v in vals), "count": len(vals)}

    a_fx, b_fx = fixture_outlook(player_a), fixture_outlook(player_b)
    def fmt(v, d=1):
        try: return f"{float(v):.{d}f}"
        except Exception: return "—"

    rows = [
        ("Apps (Starts)", f"{a_hist['apps']} ({a_hist['starts']})", f"{b_hist['apps']} ({b_hist['starts']})", a_hist['apps'] + a_hist['starts']/100, b_hist['apps'] + b_hist['starts']/100),
        ("Minutes per Game", f"{a_hist['minutes_per_game']:.0f}'", f"{b_hist['minutes_per_game']:.0f}'", a_hist['minutes_per_game'], b_hist['minutes_per_game']),
        ("GW Score", str(int(float(player_a.get('event_points', 0) or 0))), str(int(float(player_b.get('event_points', 0) or 0))), float(player_a.get('event_points', 0) or 0), float(player_b.get('event_points', 0) or 0)),
        ("Form", fmt(a_form), fmt(b_form), a_form, b_form),
        ("Expected Mins", fmt(a_exp_mins), fmt(b_exp_mins), a_exp_mins, b_exp_mins),
        ("Horizon xP", fmt(a_horizon_xp,2), fmt(b_horizon_xp,2), a_horizon_xp, b_horizon_xp),
        ("xP / GW", fmt(a_horizon_xp/horizon_len,2), fmt(b_horizon_xp/horizon_len,2), a_horizon_xp/horizon_len, b_horizon_xp/horizon_len),
        ("Robust decision score", fmt(a_decision_score,2), fmt(b_decision_score,2), a_decision_score, b_decision_score),
        ("Reliability score", fmt(a_rel["score"],0), fmt(b_rel["score"],0), a_rel["score"], b_rel["score"]),
        ("Useful returns / dynamic target", f"{a_rel['useful_4_count']}/{a_rel['required_useful_returns']}", f"{b_rel['useful_4_count']}/{b_rel['required_useful_returns']}", a_rel['target_attainment'], b_rel['target_attainment']),
        ("Useful 4+ Rate", f"{a_rel['useful_4_rate']*100:.0f}%", f"{b_rel['useful_4_rate']*100:.0f}%", a_rel['useful_4_rate'], b_rel['useful_4_rate']),
        ("Model self-correction / GW", f"{a_resid_adj:+.2f}", f"{b_resid_adj:+.2f}", a_resid_adj, b_resid_adj),
        ("Prior xP error / match", f"{a_resid_err:+.2f}", f"{b_resid_err:+.2f}", -abs(a_resid_err), -abs(b_resid_err)),
        ("Actual vs predicted 5+ returns", f"{a_act_ret*100:.0f}% / {a_pred_ret*100:.0f}%", f"{b_act_ret*100:.0f}% / {b_pred_ret*100:.0f}%", a_act_ret-a_pred_ret, b_act_ret-b_pred_ret),
        ("5+ Return Rate", f"{a_return_rate*100:.0f}%", f"{b_return_rate*100:.0f}%", a_return_rate, b_return_rate),
        ("Blank Rate", f"{a_blank_rate*100:.0f}%", f"{b_blank_rate*100:.0f}%", -a_blank_rate, -b_blank_rate),
        ("Points", fmt(a_hist['points'],0), fmt(b_hist['points'],0), a_hist['points'], b_hist['points']),
        ("Points per 90", fmt(a_hist['points_per_90'],2), fmt(b_hist['points_per_90'],2), a_hist['points_per_90'], b_hist['points_per_90']),
        ("Goals", fmt(a_hist['goals'],0), fmt(b_hist['goals'],0), a_hist['goals'], b_hist['goals']),
        ("Assists", fmt(a_hist['assists'],0), fmt(b_hist['assists'],0), a_hist['assists'], b_hist['assists']),
        ("Goal Involvements", fmt(a_hist['gi'],0), fmt(b_hist['gi'],0), a_hist['gi'], b_hist['gi']),
        ("GI per 90", fmt(a_hist['gi_per_90'],2), fmt(b_hist['gi_per_90'],2), a_hist['gi_per_90'], b_hist['gi_per_90']),
        ("xGI per 90", fmt(a_hist['xgi_per_90'],2), fmt(b_hist['xgi_per_90'],2), a_hist['xgi_per_90'], b_hist['xgi_per_90']),
        ("DefCon", fmt(a_hist['defcon'],0), fmt(b_hist['defcon'],0), a_hist['defcon'], b_hist['defcon']),
        ("DefCon per 90", fmt(a_hist['defcon_per_90'],2), fmt(b_hist['defcon_per_90'],2), a_hist['defcon_per_90'], b_hist['defcon_per_90']),
        ("Clean Sheets", fmt(a_hist['clean_sheets'],0), fmt(b_hist['clean_sheets'],0), a_hist['clean_sheets'], b_hist['clean_sheets']),
        ("Selected %", fmt(_get_selected_percent(player_a)), fmt(_get_selected_percent(player_b)), _get_selected_percent(player_a), _get_selected_percent(player_b)),
    ]
    def ccell(text, own, other):
        cls = "pc-stat-better" if float(own) > float(other)+1e-9 else ""
        return f'<td class="{cls}">{html.escape(str(text))}</td>'
    body = "".join(f"<tr><th>{html.escape(label)}</th>{ccell(at, ar, br)}{ccell(bt, br, ar)}</tr>" for label,at,bt,ar,br in rows)

    a_name_raw, b_name_raw = str(player_a.get('web_name','Player A')), str(player_b.get('web_name','Player B'))
    a_name, b_name = html.escape(a_name_raw), html.escape(b_name_raw)
    a_meta = f"{POS_MAP.get(_get_position_id(player_a),'')} · £{_get_cost_m(player_a):.1f}M · {_get_selected_percent(player_a):.1f}%"
    b_meta = f"{POS_MAP.get(_get_position_id(player_b),'')} · £{_get_cost_m(player_b):.1f}M · {_get_selected_percent(player_b):.1f}%"
    xp_gap = a_horizon_xp - b_horizon_xp
    fx_gap = b_fx['avg'] - a_fx['avg']
    mins_gap, form_gap = a_exp_mins-b_exp_mins, a_form-b_form

    def build_pros(is_a):
        pros, cons = [], []
        ox, xx = (a_horizon_xp,b_horizon_xp) if is_a else (b_horizon_xp,a_horizon_xp)
        of, xf = (a_fx,b_fx) if is_a else (b_fx,a_fx)
        om, xm = (a_exp_mins,b_exp_mins) if is_a else (b_exp_mins,a_exp_mins)
        oF, xF = (a_form,b_form) if is_a else (b_form,a_form)
        if ox > xx + .05: pros.append(f"higher horizon xP ({ox:.2f} vs {xx:.2f})")
        elif ox + .05 < xx: cons.append(f"lower horizon xP ({ox:.2f} vs {xx:.2f})")
        if of['avg'] + .12 < xf['avg']: pros.append(f"easier fixture run (avg FDR {of['avg']:.2f}; {of['easy']} easy)")
        elif of['avg'] > xf['avg'] + .12: cons.append(f"tougher fixture run (avg FDR {of['avg']:.2f}; {of['hard']} hard)")
        if om > xm + 2: pros.append(f"safer minutes ({om:.1f} vs {xm:.1f})")
        elif om + 2 < xm: cons.append(f"weaker minutes ({om:.1f} vs {xm:.1f})")
        if oF > xF + 1: pros.append(f"better form ({oF:.1f} vs {xF:.1f})")
        elif oF + 1 < xF: cons.append(f"weaker form ({oF:.1f} vs {xF:.1f})")
        return (pros or ["no clear secondary edge"])[:3], (cons or ["no major drawback versus the comparison player"])[:2]

    a_pros,a_cons = build_pros(True); b_pros,b_cons = build_pros(False)
    xp_gap_per_gw = xp_gap / max(1, len(gws))
    decision_gap = a_decision_score - b_decision_score
    # Match Team philosophy: canonical horizon xP is primary. Only close raw-xP
    # calls may be resolved by the same Stage-2 role/form/reliability evidence.
    if abs(xp_gap_per_gw) >= .30:
        winner_is_a = xp_gap > 0
        basis = "clear canonical selected-horizon xP advantage; Stage-2 evidence cannot override it"
    elif abs(decision_gap) > 0.05:
        winner_is_a = decision_gap > 0
        basis = "close raw-xP call resolved by the same robust decision evidence used by Team"
    else:
        winner_is_a = xp_gap >= 0
        basis = "near-even robust comparison; canonical horizon xP used as the final tie-breaker"
    winner_name = a_name_raw if winner_is_a else b_name_raw
    winner_pros = a_pros if winner_is_a else b_pros
    loser_name = b_name_raw if winner_is_a else a_name_raw
    loser_pros = b_pros if winner_is_a else a_pros
    winner_cons = a_cons if winner_is_a else b_cons
    residual_context = (
        f"Model memory: {a_name_raw} {a_resid_adj:+.2f} xP/GW, "
        f"{b_name_raw} {b_resid_adj:+.2f} xP/GW from prior forecast-vs-actual error."
    )

    target_context = None
    try:
        target_ids = load_model_optimal_target(int(min(gws)), int(max(gws))) if gws else None
    except Exception:
        target_ids = None
    if target_ids:
        a_in = str(player_a.get("id")) in target_ids
        b_in = str(player_b.get("id")) in target_ids
        if a_in and not b_in:
            target_context = (
                f"Full-squad context: the current GW{min(gws)}–GW{max(gws)} optimal 15 selects {a_name_raw}, "
                f"even though the pairwise robust comparison may prefer {winner_name}; portfolio, club-slot, budget, weekly-XI and captaincy interactions can change the squad-level answer."
            )
        elif b_in and not a_in:
            target_context = (
                f"Full-squad context: the current GW{min(gws)}–GW{max(gws)} optimal 15 selects {b_name_raw}, "
                f"even though the pairwise robust comparison may prefer {winner_name}; portfolio, club-slot, budget, weekly-XI and captaincy interactions can change the squad-level answer."
            )
        elif a_in and b_in:
            target_context = f"Full-squad context: both players are currently selected in the GW{min(gws)}–GW{max(gws)} optimal 15."
        else:
            target_context = f"Full-squad context: neither player is currently selected in the GW{min(gws)}–GW{max(gws)} optimal 15."

    verdict_lines = [
        f"Why: {basis}.",
        residual_context,
        f"{winner_name} advantages: {'; '.join(winner_pros)}.",
        f"Trade-off: {winner_name} — {'; '.join(winner_cons)}.",
        f"{loser_name} still offers: {'; '.join(loser_pros)}.",
    ]
    if target_context:
        verdict_lines.append(target_context)
    verdict_lines.append("Selected % is shown for context only; ownership never increases model preference.")

    css = """
    <style>
    .transfer-player-compare{width:min(100%,860px);margin:0 auto;border-radius:18px;overflow:hidden;background:var(--fpl-card);box-shadow:5px 5px 14px color-mix(in srgb,var(--fpl-text) 12%,transparent),-5px -5px 14px color-mix(in srgb,var(--fpl-bg) 72%,white 28%);border:1px solid color-mix(in srgb,var(--fpl-text) 10%,transparent)}
    .transfer-player-compare .pc-head{display:grid;grid-template-columns:34% 33% 33%;align-items:stretch;width:100%}.pc-label-spacer{grid-column:1}.pc-player-a{grid-column:2}.pc-player-b{grid-column:3}
    .transfer-player-compare .pc-player{padding:10px 8px 9px;text-align:center;min-width:0}.pc-player-b{border-left:1px solid color-mix(in srgb,var(--fpl-text) 8%,transparent)}
    .pc-name{font-size:.96rem;font-weight:900;color:var(--fpl-text);line-height:1.12}.pc-meta{font-size:.70rem;color:var(--fpl-muted);margin:2px 0 6px;line-height:1.15}
    .pc-fixtures{display:flex;gap:3px;justify-content:center;align-items:center;flex-wrap:nowrap;width:100%;min-width:0}.pc-fixture-pill{display:inline-block;min-width:0;text-align:center;padding:3px 5px;border-radius:6px;font-weight:800;font-size:.61rem;line-height:1.15;white-space:nowrap}.pc-fixture-more{background:color-mix(in srgb,var(--fpl-card) 82%,var(--fpl-text) 18%);color:var(--fpl-text);border:1px solid color-mix(in srgb,var(--fpl-text) 24%,transparent)}
    .transfer-player-compare table{width:100%;border-collapse:collapse;table-layout:fixed}.transfer-player-compare th,.transfer-player-compare td{padding:4px 8px;border-top:1px solid color-mix(in srgb,var(--fpl-text) 9%,transparent);color:var(--fpl-text);font-size:.72rem;line-height:1.12}.transfer-player-compare th{text-align:left;color:var(--fpl-muted);font-weight:800}.transfer-player-compare td{text-align:center;font-weight:800}.transfer-player-compare td.pc-stat-better{background:color-mix(in srgb,#16e58a 22%,var(--fpl-card) 78%);font-weight:900}
    .pc-model-verdict{width:min(100%,860px);margin:10px auto 18px;padding:10px 14px;border-radius:12px;background:color-mix(in srgb,#16e58a 10%,var(--fpl-card) 90%);border:1px solid color-mix(in srgb,#16e58a 34%,var(--fpl-text) 10%);color:var(--fpl-text);font-size:.82rem;line-height:1.35}
    .st-key-transfer_compare_position_a div[role="radiogroup"],.st-key-transfer_compare_position_b div[role="radiogroup"]{display:grid!important;grid-template-columns:repeat(4,minmax(0,1fr))!important;gap:.32rem!important;width:100%!important}.st-key-transfer_compare_position_a div[role="radiogroup"]>label,.st-key-transfer_compare_position_b div[role="radiogroup"]>label{justify-content:center!important;text-align:center!important;border:1px solid color-mix(in srgb,var(--text-color) 15%,transparent)!important;border-radius:10px!important;padding:.35rem .15rem!important}.st-key-transfer_compare_position_a div[role="radiogroup"]>label>div:first-child,.st-key-transfer_compare_position_b div[role="radiogroup"]>label>div:first-child{display:none!important}.st-key-transfer_compare_position_a div[role="radiogroup"]>label p,.st-key-transfer_compare_position_b div[role="radiogroup"]>label p{margin:0!important;font-weight:800!important;text-align:center!important}.st-key-transfer_compare_position_a div[role="radiogroup"]>label:has(input:checked),.st-key-transfer_compare_position_b div[role="radiogroup"]>label:has(input:checked){border-color:#ff7a00!important;background:color-mix(in srgb,#ff7a00 12%,var(--background-color) 88%)!important}
    @media(max-width:640px){.transfer-player-compare{width:100%}.transfer-player-compare .pc-head{grid-template-columns:36% 32% 32%}.pc-player{padding:8px 2px 7px!important}.pc-name{font-size:.82rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.pc-meta{font-size:.54rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.pc-fixtures{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:3px 2px;padding:0 2px}.pc-fixture-pill{width:100%;padding:3px 2px;font-size:.43rem}.transfer-player-compare th,.transfer-player-compare td{padding:6px 4px;font-size:.67rem}.pc-model-verdict{width:100%;font-size:.72rem;padding:10px 11px}}
    
/* v8: uniform button palette */
.st-key-transfer_compare_mode_players button,
.st-key-transfer_compare_mode_combinations button,
.st-key-transfer_compare_add_player button,
.st-key-transfer_compare_remove_player button {
    background: var(--fpl-card) !important;
    color: var(--fpl-text) !important;
    border: 1px solid color-mix(in srgb,var(--fpl-text) 18%,transparent) !important;
    box-shadow: 0 2px 8px color-mix(in srgb,var(--fpl-text) 7%,transparent) !important;
}
.st-key-transfer_compare_mode_players button:hover,
.st-key-transfer_compare_mode_combinations button:hover,
.st-key-transfer_compare_add_player button:hover,
.st-key-transfer_compare_remove_player button:hover {
    border-color: #ff7a00 !important;
    background: color-mix(in srgb,#ff7a00 7%,var(--fpl-card) 93%) !important;
}
.st-key-transfer_compare_mode_players button[kind="primary"],
.st-key-transfer_compare_mode_combinations button[kind="primary"] {
    background: var(--fpl-card) !important;
    color: var(--fpl-text) !important;
    border: 2px solid #ff7a00 !important;
    font-weight: 900 !important;
}

</style>
    """
    comparison_html = textwrap.dedent(f"""
    {css}
    <div class="transfer-player-compare"><div class="pc-head"><div class="pc-label-spacer"></div>
      <div class="pc-player pc-player-a"><div class="pc-name">{a_name}</div><div class="pc-meta">{html.escape(a_meta)}</div><div class="pc-fixtures">{_comparison_fixture_strip(player_a,gws)}</div></div>
      <div class="pc-player pc-player-b"><div class="pc-name">{b_name}</div><div class="pc-meta">{html.escape(b_meta)}</div><div class="pc-fixtures">{_comparison_fixture_strip(player_b,gws)}</div></div></div>
      <table><colgroup><col style="width:34%"><col style="width:33%"><col style="width:33%"></colgroup><tbody>{body}</tbody></table></div>
    <div class="pc-model-verdict"><strong>Pairwise robust preference: {html.escape(winner_name)}</strong><br>{'<br>'.join(html.escape(line) for line in verdict_lines)}</div>
    """).strip()
    st.markdown(comparison_html, unsafe_allow_html=True)




def _render_multi_player_comparison(selected_players, gws):
    """Render a single responsive 2-5 player comparison table.

    The visual structure is intentionally identical for every player count so the
    page does not jump between a special pairwise layout and a different multi-player
    layout.  The table progressively tightens spacing for 4-5 players and only falls
    back to horizontal scrolling on genuinely narrow screens.
    """
    selected_players = list(selected_players or [])
    if len(selected_players) < 2:
        return
    gws = list(gws or [])
    horizon_len = max(1, len(gws))

    records = []
    for p in selected_players:
        hist = _comparison_history_summary(p)
        rel = player_reliability_profile(p)
        xp = float(_weighted_horizon_xp(p, gws) or 0.0)
        decision = float(_shared_decision_horizon_score(p, gws) or 0.0)
        exp_mins = _get_expected_minutes(p)
        form = float(p.get("form", 0.0) or 0.0)
        resid_adj = float(p.get("forecast_residual_xp_adjustment", 0.0) or 0.0)
        resid_err = float(p.get("forecast_residual_weighted_error", 0.0) or 0.0)
        pred_ret = float(p.get("forecast_predicted_return_rate", 0.0) or 0.0)
        act_ret = float(p.get("forecast_actual_return_rate", 0.0) or 0.0)
        return_rate = float(rel.get("return_5_rate", 0.0) or 0.0)
        blank_rate = float(rel.get("blank_rate", 0.0) or 0.0)
        fx_vals = []
        for gw in gws:
            try:
                fx_vals.append(float(_fixture_fdr(p, gw)))
            except Exception:
                pass
        records.append({
            "player": p,
            "name": str(p.get("web_name", "Player")),
            "meta": f"{POS_MAP.get(_get_position_id(p),'')} · £{_get_cost_m(p):.1f}M · {_get_selected_percent(p):.1f}%",
            "hist": hist,
            "xp": xp,
            "xpgw": xp / horizon_len,
            "decision": decision,
            "rel": rel,
            "exp_mins": exp_mins,
            "form": form,
            "resid_adj": resid_adj,
            "resid_err": resid_err,
            "pred_ret": pred_ret,
            "act_ret": act_ret,
            "return_rate": return_rate,
            "blank_rate": blank_rate,
            "avg_fdr": sum(fx_vals)/len(fx_vals) if fx_vals else 3.0,
        })

    def fmt(v, d=1):
        try:
            return f"{float(v):.{d}f}"
        except Exception:
            return "—"

    row_specs = [
        ("Apps (Starts)", lambda r: f"{r['hist']['apps']} ({r['hist']['starts']})", lambda r: r['hist']['apps'] + r['hist']['starts']/100),
        ("Minutes per Game", lambda r: f"{r['hist']['minutes_per_game']:.0f}'", lambda r: r['hist']['minutes_per_game']),
        ("GW Score", lambda r: str(int(float(r['player'].get('event_points',0) or 0))), lambda r: float(r['player'].get('event_points',0) or 0)),
        ("Form", lambda r: fmt(r['form']), lambda r: r['form']),
        ("Expected Mins", lambda r: fmt(r['exp_mins']), lambda r: r['exp_mins']),
        ("Horizon xP", lambda r: fmt(r['xp'],2), lambda r: r['xp']),
        ("xP / GW", lambda r: fmt(r['xpgw'],2), lambda r: r['xpgw']),
        ("Robust decision score", lambda r: fmt(r['decision'],2), lambda r: r['decision']),
        ("Reliability score", lambda r: fmt(r['rel'].get('score',0),0), lambda r: float(r['rel'].get('score',0) or 0)),
        ("Useful returns / dynamic target", lambda r: f"{int(r['rel'].get('useful_4_count',0) or 0)}/{int(r['rel'].get('required_useful_returns',0) or 0)}", lambda r: float(r['rel'].get('target_attainment',0) or 0)),
        ("Useful 4+ Rate", lambda r: f"{float(r['rel'].get('useful_4_rate',0) or 0)*100:.0f}%", lambda r: float(r['rel'].get('useful_4_rate',0) or 0)),
        ("Model self-correction / GW", lambda r: f"{r['resid_adj']:+.2f}", lambda r: r['resid_adj']),
        ("Prior xP error / match", lambda r: f"{r['resid_err']:+.2f}", lambda r: -abs(r['resid_err'])),
        ("Actual vs predicted 5+ returns", lambda r: f"{r['act_ret']*100:.0f}% / {r['pred_ret']*100:.0f}%", lambda r: r['act_ret']-r['pred_ret']),
        ("5+ Return Rate", lambda r: f"{r['return_rate']*100:.0f}%", lambda r: r['return_rate']),
        ("Blank Rate", lambda r: f"{r['blank_rate']*100:.0f}%", lambda r: -r['blank_rate']),
        ("Points", lambda r: fmt(r['hist']['points'],0), lambda r: r['hist']['points']),
        ("Points per 90", lambda r: fmt(r['hist']['points_per_90'],2), lambda r: r['hist']['points_per_90']),
        ("Goals", lambda r: fmt(r['hist']['goals'],0), lambda r: r['hist']['goals']),
        ("Assists", lambda r: fmt(r['hist']['assists'],0), lambda r: r['hist']['assists']),
        ("Goal Involvements", lambda r: fmt(r['hist']['gi'],0), lambda r: r['hist']['gi']),
        ("GI per 90", lambda r: fmt(r['hist']['gi_per_90'],2), lambda r: r['hist']['gi_per_90']),
        ("xGI per 90", lambda r: fmt(r['hist']['xgi_per_90'],2), lambda r: r['hist']['xgi_per_90']),
        ("DefCon", lambda r: fmt(r['hist']['defcon'],0), lambda r: r['hist']['defcon']),
        ("DefCon per 90", lambda r: fmt(r['hist']['defcon_per_90'],2), lambda r: r['hist']['defcon_per_90']),
        ("Clean Sheets", lambda r: fmt(r['hist']['clean_sheets'],0), lambda r: r['hist']['clean_sheets']),
        ("Selected %", lambda r: fmt(_get_selected_percent(r['player'])), lambda r: _get_selected_percent(r['player'])),
    ]

    # Mobile keeps only the decision-critical rows to avoid a very long page.
    # Desktop/tablet still show the complete analytical table.
    mobile_core_rows = {
        "Form", "Expected Mins", "Horizon xP", "xP / GW",
        "Robust decision score", "Reliability score",
        "Useful returns / dynamic target", "Useful 4+ Rate",
        "5+ Return Rate", "Blank Rate", "Points", "xGI per 90",
    }

    body_rows = []
    for label, text_fn, rank_fn in row_specs:
        vals = [float(rank_fn(r)) for r in records]
        best = max(vals) if vals else 0.0
        cells = []
        for r, v in zip(records, vals):
            cls = "pc-stat-better" if v >= best - 1e-9 else ""
            cells.append(f'<td class="{cls}">{html.escape(str(text_fn(r)))}</td>')
        row_cls = "pc-mobile-core" if label in mobile_core_rows else "pc-mobile-secondary"
        body_rows.append(f'<tr class="{row_cls}"><th>{html.escape(label)}</th>{"".join(cells)}</tr>')
    body = "".join(body_rows)

    best_raw = max(records, key=lambda r: r["xpgw"])
    eligible = [r for r in records if best_raw["xpgw"] - r["xpgw"] < 0.30]
    winner = max(eligible, key=lambda r: r["decision"])
    if len(eligible) == 1:
        basis = "clear canonical selected-horizon xP advantage"
    elif winner is best_raw:
        basis = "highest canonical xP remains best after reliability/risk-adjusted evidence"
    else:
        basis = "close canonical-xP field resolved by reliability/risk-adjusted evidence"

    # Keep the displayed ranking consistent with the actual selection rule.
    # Players inside the canonical-xP close-call band are ranked by robust decision
    # evidence; players outside that band remain behind them and are ordered by
    # canonical xP. This prevents a lower-xP player outside the eligible close-call
    # band from appearing above a player it could not beat head-to-head.
    contenders = sorted(eligible, key=lambda r: r["decision"], reverse=True)
    outside = sorted(
        [r for r in records if r not in eligible],
        key=lambda r: (r["xpgw"], r["decision"]),
        reverse=True,
    )
    ranked = contenders + outside
    ranking_text = " > ".join(
        f"{r['name']} ({r['decision']:.2f})" if r in eligible else f"{r['name']} ({r['xpgw']:.2f} xP/GW)"
        for r in ranked
    )

    try:
        target_ids = load_model_optimal_target(int(min(gws)), int(max(gws))) if gws else None
    except Exception:
        target_ids = None
    target_text = None
    if target_ids:
        in_names = [r["name"] for r in records if str(r["player"].get("id")) in target_ids]
        if in_names:
            target_text = "Current optimal 15 contains: " + ", ".join(in_names) + "."

    n = len(records)
    # One visual system for 2-5 players.  As more players are added, the metric
    # column shrinks slightly while each player gets an equal share of the rest.
    label_width = {2: 34, 3: 29, 4: 25, 5: 22}.get(n, 22)
    player_width = (100 - label_width) / n
    colgroup = f'<col style="width:{label_width}%">' + ''.join(f'<col style="width:{player_width:.3f}%">' for _ in records)
    head_cols = f"{label_width}% " + " ".join(f"{player_width:.3f}%" for _ in records)
    heads = ''.join(
        f'<div class="pc-player"><div class="pc-name">{html.escape(r["name"])}</div>'
        f'<div class="pc-meta">{html.escape(r["meta"])}</div>'
        f'<div class="pc-fixtures">{_comparison_fixture_strip(r["player"],gws)}</div></div>'
        for r in records
    )

    css = f"""
    <style>
    .pc-unified-wrap{{
      width:100%;max-width:100%;overflow-x:auto;overflow-y:hidden;
      padding:2px 0 4px;scrollbar-width:thin;-webkit-overflow-scrolling:touch;
      overscroll-behavior-inline:contain;direction:ltr;
    }}
    .pc-unified{{
      width:100%;max-width:1320px;margin:0 auto;border-radius:16px;overflow:hidden;
      background:var(--fpl-card);
      box-shadow:4px 4px 12px color-mix(in srgb,var(--fpl-text) 10%,transparent),
                 -4px -4px 12px color-mix(in srgb,var(--fpl-bg) 74%,white 26%);
      border:1px solid color-mix(in srgb,var(--fpl-text) 10%,transparent)
    }}
    .pc-unified .pc-head{{
      display:grid;grid-template-columns:{head_cols};align-items:stretch;width:100%;
      background:color-mix(in srgb,var(--fpl-card) 94%,var(--fpl-text) 6%)
    }}
    .pc-unified .pc-label-spacer{{min-width:0}}
    .pc-unified .pc-player{{
      padding:{'10px 8px 9px' if n <= 3 else '9px 5px 8px' if n == 4 else '8px 3px 7px'};
      text-align:center;min-width:0;border-left:1px solid color-mix(in srgb,var(--fpl-text) 9%,transparent)
    }}
    .pc-unified .pc-name{{
      font-size:{'.96rem' if n == 2 else '.90rem' if n == 3 else '.82rem' if n == 4 else '.76rem'};
      font-weight:900;color:var(--fpl-text);line-height:1.08;white-space:nowrap;overflow:hidden;text-overflow:ellipsis
    }}
    .pc-unified .pc-meta{{
      font-size:{'.68rem' if n <= 2 else '.62rem' if n == 3 else '.56rem' if n == 4 else '.51rem'};
      color:var(--fpl-muted);margin:2px 0 5px;line-height:1.10;white-space:nowrap;overflow:hidden;text-overflow:ellipsis
    }}
    .pc-unified .pc-fixtures{{display:flex;gap:2px;justify-content:center;align-items:center;flex-wrap:nowrap;min-width:0;overflow:hidden}}
    .pc-unified .pc-fixture-pill{{
      display:inline-block;padding:{'3px 5px' if n == 2 else '2px 4px' if n <= 3 else '2px 3px'};
      border-radius:5px;font-weight:800;
      font-size:{'.58rem' if n == 2 else '.52rem' if n == 3 else '.47rem' if n == 4 else '.43rem'};
      line-height:1.08;white-space:nowrap
    }}
    .pc-unified table{{width:100%;border-collapse:collapse;table-layout:fixed}}
    .pc-unified th,.pc-unified td{{
      padding:{'4px 8px' if n == 2 else '4px 6px' if n == 3 else '4px 4px' if n == 4 else '4px 3px'};
      border-top:1px solid color-mix(in srgb,var(--fpl-text) 9%,transparent);color:var(--fpl-text);
      font-size:{'.72rem' if n == 2 else '.69rem' if n == 3 else '.65rem' if n == 4 else '.61rem'};line-height:1.12
    }}
    .pc-unified th{{
      text-align:left;color:var(--fpl-muted);font-weight:800;
      background:color-mix(in srgb,var(--fpl-card) 97%,var(--fpl-text) 3%)
    }}
    .pc-unified td{{text-align:center;font-weight:800}}
    .pc-unified td.pc-stat-better{{background:color-mix(in srgb,#16e58a 20%,var(--fpl-card) 80%);font-weight:900}}
    .pc-unified-verdict{{
      width:100%;max-width:1320px;margin:10px auto 18px;padding:10px 14px;border-radius:12px;
      background:color-mix(in srgb,#16e58a 10%,var(--fpl-card) 90%);
      border:1px solid color-mix(in srgb,#16e58a 34%,var(--fpl-text) 10%);
      color:var(--fpl-text);font-size:.80rem;line-height:1.35
    }}

    @media(max-width:900px){{
      .pc-unified{{min-width:{'620px' if n <= 3 else '760px' if n == 4 else '880px'};}}
    }}

    @media(max-width:640px){{
      .pc-unified-wrap{{
        width:100%!important;max-width:100%!important;overflow-x:auto!important;
        margin:0!important;padding-bottom:6px!important;
      }}

      /* 2-player comparison fits the phone width; 3+ gets a deliberate compact
         horizontal table with the metric column kept readable. */
      .pc-unified{{
        width:{'100%' if n == 2 else '680px' if n == 3 else '820px' if n == 4 else '940px'}!important;
        min-width:{'100%' if n == 2 else '680px' if n == 3 else '820px' if n == 4 else '940px'}!important;
        max-width:none!important;border-radius:10px!important;
      }}
      .pc-unified .pc-head{{
        grid-template-columns:{'42% 29% 29%' if n == 2 else head_cols}!important;
      }}
      .pc-unified .pc-player{{padding:5px 2px 4px!important}}
      .pc-unified .pc-name{{font-size:.66rem!important}}
      .pc-unified .pc-meta{{font-size:.46rem!important;margin:1px 0 3px!important}}
      .pc-unified .pc-fixtures{{gap:1px!important}}
      .pc-unified .pc-fixture-pill{{padding:2px!important;font-size:.38rem!important;border-radius:4px!important}}
      .pc-unified th,.pc-unified td{{
        padding:3px 3px!important;font-size:.56rem!important;line-height:1.05!important;
      }}
      .pc-unified th{{
        position:sticky;left:0;z-index:3;
        background:var(--fpl-card)!important;
        width:{'42%' if n == 2 else '128px'}!important;
      }}
      .pc-unified td{{white-space:nowrap}}
      .pc-unified .pc-mobile-secondary{{display:none!important}}
      .pc-unified-verdict{{
        width:100%!important;margin:7px 0 10px!important;padding:7px 8px!important;
        font-size:.62rem!important;line-height:1.22!important;border-radius:8px!important;
      }}
    }}
    </style>
    """
    verdict_lines = [
        f"Why: {basis}.",
        f"Preference ranking: {ranking_text}.",
        "Selected % is context only; ownership never increases model preference.",
    ]
    if target_text:
        verdict_lines.insert(2, target_text)

    label = "Pairwise robust preference" if n == 2 else "Multi-player robust preference"
    comparison_html = textwrap.dedent(f"""
    {css}
    <div class="pc-unified-wrap"><div class="pc-unified"><div class="pc-head"><div class="pc-label-spacer"></div>{heads}</div>
      <table><colgroup>{colgroup}</colgroup><tbody>{body}</tbody></table></div></div>
    <div class="pc-unified-verdict"><strong>{label}: {html.escape(winner['name'])}</strong><br>{'<br>'.join(html.escape(line) for line in verdict_lines)}</div>
    """).strip()
    st.markdown(comparison_html, unsafe_allow_html=True)

def _availability_risk(player):
    """Small read-only availability summary for comparison displays."""
    status = str(player.get("status", "a") or "a").lower()
    chance = player.get("chance_of_playing_this_round")
    try:
        chance = float(chance) if chance is not None else None
    except Exception:
        chance = None
    flagged = status not in ("a", "") or (chance is not None and chance < 100.0)
    if chance is not None:
        return flagged, f"{chance:.0f}%"
    return flagged, (status.upper() if flagged else "OK")


def _combination_summary(group, gws):
    """Aggregate the same player-level evidence used by the pairwise view.

    This is intentionally read-only.  It does not create a new optimisation model;
    it simply sums/aggregates the canonical xP and robust evidence already used by
    the existing comparison page so users can compare portfolio constructions.
    """
    gws = list(gws or [])
    horizon_len = max(1, len(gws))
    summaries = []
    for p in group:
        hist = _comparison_history_summary(p)
        rel = player_reliability_profile(p)
        xp = float(_weighted_horizon_xp(p, gws) or 0.0)
        robust = float(_shared_decision_horizon_score(p, gws) or 0.0)
        fx_vals = []
        for gw in gws:
            try:
                fx_vals.append(float(_fixture_fdr(p, gw)))
            except Exception:
                pass
        flagged, avail_text = _availability_risk(p)
        summaries.append({
            "player": p,
            "name": str(p.get("web_name", "Player")),
            "pos": POS_MAP.get(_get_position_id(p), ""),
            "cost": _get_cost_m(p),
            "xp": xp,
            "robust": robust,
            "reliability": float(rel.get("score", 0.0) or 0.0),
            "useful_count": int(rel.get("useful_4_count", 0) or 0),
            "required_useful": int(rel.get("required_useful_returns", 0) or 0),
            "meaningful_apps": int(rel.get("meaningful_apps", 0) or 0),
            "useful_rate": float(rel.get("useful_4_rate", 0.0) or 0.0),
            "return5_rate": float(rel.get("return_5_rate", 0.0) or 0.0),
            "blank_rate": float(rel.get("blank_rate", 0.0) or 0.0),
            "expected_minutes": _get_expected_minutes(p),
            "form": float(p.get("form", 0.0) or 0.0),
            "points": float(hist.get("points", 0.0) or 0.0),
            "avg_fdr": (sum(fx_vals) / len(fx_vals)) if fx_vals else 3.0,
            "flagged": flagged,
            "availability": avail_text,
        })

    n = len(summaries)
    meaningful_total = sum(r["meaningful_apps"] for r in summaries)
    useful_total = sum(r["useful_count"] for r in summaries)
    strong_total = sum(
        int((player_reliability_profile(r["player"]) or {}).get("returns_5_count", 0) or 0)
        for r in summaries
    )
    blank_total = sum(
        int((player_reliability_profile(r["player"]) or {}).get("blank_count", 0) or 0)
        for r in summaries
    )
    return {
        "players": summaries,
        "count": n,
        "cost": sum(r["cost"] for r in summaries),
        "xp": sum(r["xp"] for r in summaries),
        "xp_per_gw": sum(r["xp"] for r in summaries) / horizon_len,
        "robust": sum(r["robust"] for r in summaries),
        "reliability_avg": (sum(r["reliability"] for r in summaries) / n) if n else 0.0,
        "reliability_floor": min((r["reliability"] for r in summaries), default=0.0),
        "useful_rate": useful_total / meaningful_total if meaningful_total else 0.0,
        "return5_rate": strong_total / meaningful_total if meaningful_total else 0.0,
        "blank_rate": blank_total / meaningful_total if meaningful_total else 0.0,
        "expected_minutes_avg": (sum(r["expected_minutes"] for r in summaries) / n) if n else 0.0,
        "form_avg": (sum(r["form"] for r in summaries) / n) if n else 0.0,
        "points": sum(r["points"] for r in summaries),
        "avg_fdr": (sum(r["avg_fdr"] for r in summaries) / n) if n else 3.0,
        "flagged": sum(1 for r in summaries if r["flagged"]),
        "meaningful_total": meaningful_total,
        "useful_total": useful_total,
    }


def _render_combination_comparison(group_a, group_b, gws):
    if not group_a or not group_b:
        return
    a = _combination_summary(group_a, gws)
    b = _combination_summary(group_b, gws)
    horizon_len = max(1, len(list(gws or [])))

    def fmt(v, d=1):
        try:
            return f"{float(v):.{d}f}"
        except Exception:
            return "—"

    rows = [
        ("Players", str(a["count"]), str(b["count"]), a["count"], b["count"]),
        ("Total Cost", f"£{a['cost']:.1f}M", f"£{b['cost']:.1f}M", -a["cost"], -b["cost"]),
        ("Horizon xP", fmt(a["xp"], 2), fmt(b["xp"], 2), a["xp"], b["xp"]),
        ("xP / GW", fmt(a["xp_per_gw"], 2), fmt(b["xp_per_gw"], 2), a["xp_per_gw"], b["xp_per_gw"]),
        ("Robust decision score", fmt(a["robust"], 2), fmt(b["robust"], 2), a["robust"], b["robust"]),
        ("Avg Reliability", fmt(a["reliability_avg"], 0), fmt(b["reliability_avg"], 0), a["reliability_avg"], b["reliability_avg"]),
        ("Reliability floor", fmt(a["reliability_floor"], 0), fmt(b["reliability_floor"], 0), a["reliability_floor"], b["reliability_floor"]),
        ("Useful 4+ Rate", f"{a['useful_rate']*100:.0f}%", f"{b['useful_rate']*100:.0f}%", a["useful_rate"], b["useful_rate"]),
        ("5+ Return Rate", f"{a['return5_rate']*100:.0f}%", f"{b['return5_rate']*100:.0f}%", a["return5_rate"], b["return5_rate"]),
        ("Blank Rate", f"{a['blank_rate']*100:.0f}%", f"{b['blank_rate']*100:.0f}%", -a["blank_rate"], -b["blank_rate"]),
        ("Avg Expected Mins", fmt(a["expected_minutes_avg"], 1), fmt(b["expected_minutes_avg"], 1), a["expected_minutes_avg"], b["expected_minutes_avg"]),
        ("Avg Form", fmt(a["form_avg"], 1), fmt(b["form_avg"], 1), a["form_avg"], b["form_avg"]),
        ("Current Points", fmt(a["points"], 0), fmt(b["points"], 0), a["points"], b["points"]),
        ("Avg Fixture FDR", fmt(a["avg_fdr"], 2), fmt(b["avg_fdr"], 2), -a["avg_fdr"], -b["avg_fdr"]),
        ("Flagged players", str(a["flagged"]), str(b["flagged"]), -a["flagged"], -b["flagged"]),
    ]

    def ccell(text, own, other):
        cls = "pc-stat-better" if float(own) > float(other) + 1e-9 else ""
        return f'<td class="{cls}">{html.escape(str(text))}</td>'

    body = "".join(
        f"<tr><th>{html.escape(label)}</th>{ccell(at, ar, br)}{ccell(bt, br, ar)}</tr>"
        for label, at, bt, ar, br in rows
    )

    def head_html(summary, side_class, title):
        player_lines = []
        for r in summary["players"]:
            flag = f" · {r['availability']}" if r["flagged"] else ""
            player_lines.append(
                f'<div class="pc-combo-player"><strong>{html.escape(r["name"])}</strong> '
                f'<span>{html.escape(r["pos"])} · £{r["cost"]:.1f}M{html.escape(flag)}</span></div>'
            )
        return (
            f'<div class="pc-player {side_class}"><div class="pc-name">{html.escape(title)}</div>'
            f'<div class="pc-meta">£{summary["cost"]:.1f}M · {summary["xp"]:.2f} xP · '
            f'R {summary["reliability_avg"]:.0f}</div>{"".join(player_lines)}</div>'
        )

    keys_a = {_player_key(p) for p in group_a}
    keys_b = {_player_key(p) for p in group_b}
    common = keys_a & keys_b
    a_only = [p for p in group_a if _player_key(p) not in common]
    b_only = [p for p in group_b if _player_key(p) not in common]

    comparable_slots = max(1, min(a["count"], b["count"]))
    xp_gap = a["xp"] - b["xp"]
    xp_gap_per_slot_gw = xp_gap / horizon_len / comparable_slots
    robust_gap = a["robust"] - b["robust"]
    if abs(xp_gap_per_slot_gw) >= 0.30:
        winner_a = xp_gap > 0
        basis = "clear canonical xP advantage per compared slot; robust evidence does not override it"
    elif abs(robust_gap) > 0.05:
        winner_a = robust_gap > 0
        basis = "close canonical-xP construction resolved by the same reliability/risk-adjusted evidence used in player decisions"
    else:
        winner_a = xp_gap >= 0
        basis = "near-even risk-adjusted construction; canonical horizon xP used as the final tie-breaker"

    winner = "Combination A" if winner_a else "Combination B"
    loser = b if winner_a else a
    win = a if winner_a else b
    verdict = [f"Why: {basis}."]
    if common:
        verdict.append(
            f"{len(common)} shared player{'s' if len(common) != 1 else ''} cancel out conceptually; "
            f"the practical differential is {len(a_only)} A-only vs {len(b_only)} B-only player{'s' if max(len(a_only),len(b_only)) != 1 else ''}."
        )
    if a["count"] != b["count"]:
        verdict.append("The combinations contain different player counts, so total xP/cost are not a like-for-like slot comparison.")
    if abs(a["cost"] - b["cost"]) >= 0.1:
        cheaper = "A" if a["cost"] < b["cost"] else "B"
        verdict.append(f"Combination {cheaper} costs £{abs(a['cost']-b['cost']):.1f}M less; that saving can be reinvested elsewhere in the squad.")
    if win["reliability_avg"] > loser["reliability_avg"] + 3:
        verdict.append(f"{winner} also has the stronger average reliability ({win['reliability_avg']:.0f} vs {loser['reliability_avg']:.0f}).")
    if win["flagged"] < loser["flagged"]:
        verdict.append(f"{winner} carries less current availability risk ({win['flagged']} vs {loser['flagged']} flagged).")
    verdict.append("Combination comparison is read-only and does not alter canonical xP, Team optimisation or transfer recommendations.")

    css = """
    <style>
    .transfer-player-compare{width:min(100%,980px);margin:0 auto;border-radius:18px;overflow:hidden;background:var(--fpl-card);box-shadow:5px 5px 14px color-mix(in srgb,var(--fpl-text) 12%,transparent),-5px -5px 14px color-mix(in srgb,var(--fpl-bg) 72%,white 28%);border:1px solid color-mix(in srgb,var(--fpl-text) 10%,transparent)}
    .transfer-player-compare .pc-head{display:grid;grid-template-columns:34% 33% 33%;align-items:stretch;width:100%}.pc-label-spacer{grid-column:1}.pc-player-a{grid-column:2}.pc-player-b{grid-column:3}
    .transfer-player-compare .pc-player{padding:10px 8px 9px;text-align:center;min-width:0}.pc-player-b{border-left:1px solid color-mix(in srgb,var(--fpl-text) 8%,transparent)}
    .pc-name{font-size:.96rem;font-weight:900;color:var(--fpl-text);line-height:1.12}.pc-meta{font-size:.70rem;color:var(--fpl-muted);margin:2px 0 6px;line-height:1.15}
    .pc-combo-player{font-size:.66rem;line-height:1.22;color:var(--fpl-text);padding:2px 0}.pc-combo-player span{font-weight:600;color:var(--fpl-muted)}
    .transfer-player-compare table{width:100%;border-collapse:collapse;table-layout:fixed}.transfer-player-compare th,.transfer-player-compare td{padding:5px 8px;border-top:1px solid color-mix(in srgb,var(--fpl-text) 9%,transparent);color:var(--fpl-text);font-size:.72rem;line-height:1.12}.transfer-player-compare th{text-align:left;color:var(--fpl-muted);font-weight:800}.transfer-player-compare td{text-align:center;font-weight:800}.transfer-player-compare td.pc-stat-better{background:color-mix(in srgb,#16e58a 22%,var(--fpl-card) 78%);font-weight:900}
    .pc-model-verdict{width:min(100%,980px);margin:10px auto 18px;padding:10px 14px;border-radius:12px;background:color-mix(in srgb,#16e58a 10%,var(--fpl-card) 90%);border:1px solid color-mix(in srgb,#16e58a 34%,var(--fpl-text) 10%);color:var(--fpl-text);font-size:.82rem;line-height:1.35}
    @media(max-width:640px){.transfer-player-compare{width:100%}.transfer-player-compare .pc-head{grid-template-columns:36% 32% 32%}.pc-player{padding:8px 2px 7px!important}.pc-name{font-size:.82rem}.pc-meta{font-size:.54rem}.pc-combo-player{font-size:.52rem}.transfer-player-compare th,.transfer-player-compare td{padding:6px 4px;font-size:.64rem}.pc-model-verdict{width:100%;font-size:.72rem;padding:10px 11px}}
    </style>
    """
    comparison_html = textwrap.dedent(f"""
    {css}
    <div class="transfer-player-compare"><div class="pc-head"><div class="pc-label-spacer"></div>
      {head_html(a, 'pc-player-a', 'Combination A')}
      {head_html(b, 'pc-player-b', 'Combination B')}</div>
      <table><colgroup><col style="width:34%"><col style="width:33%"><col style="width:33%"></colgroup><tbody>{body}</tbody></table></div>
    <div class="pc-model-verdict"><strong>Combination preference: {html.escape(winner)}</strong><br>{'<br>'.join(html.escape(line) for line in verdict)}</div>
    """).strip()
    st.markdown(comparison_html, unsafe_allow_html=True)

    st.markdown("#### Player breakdown")
    breakdown_rows = []
    max_rows = max(len(a["players"]), len(b["players"]))
    for i in range(max_rows):
        ar = a["players"][i] if i < len(a["players"]) else None
        br = b["players"][i] if i < len(b["players"]) else None
        def player_line(r):
            if not r:
                return "—"
            status = f" · {r['availability']}" if r["flagged"] else ""
            return f"{r['name']} ({r['pos']}) · £{r['cost']:.1f}M · {r['xp']:.2f} xP · R {r['reliability']:.0f}{status}"
        breakdown_rows.append({"Combination A": player_line(ar), "Combination B": player_line(br)})
    st.dataframe(breakdown_rows, use_container_width=True, hide_index=True)


def render_player_comparison_page(players, gws):
    """Render the complete Player Comparison transfer sub-page."""
    with st.sidebar:
        st.markdown("### 📅 Comparison horizon")
        persisted_start = st.session_state.get("persisted_horizon_start_gw", gws[0])
        if persisted_start not in gws:
            persisted_start = gws[0]
        if st.session_state.get("comparison_start_gw") not in gws:
            st.session_state["comparison_start_gw"] = int(persisted_start)
        start_gw = st.selectbox("Start Gameweek", gws, format_func=lambda x: f"Gameweek {x}", key="comparison_start_gw")
        possible_end = [gw for gw in gws if gw >= start_gw]
        persisted_end = st.session_state.get("persisted_horizon_end_gw", possible_end[-1])
        if persisted_end not in possible_end:
            persisted_end = possible_end[min(4, len(possible_end)-1)]
        if st.session_state.get("comparison_end_gw") not in possible_end:
            st.session_state["comparison_end_gw"] = int(persisted_end)
        end_gw = st.selectbox("End Gameweek", possible_end, format_func=lambda x: f"Gameweek {x}", key="comparison_end_gw")
        comparison_gws = [gw for gw in gws if start_gw <= gw <= end_gw]
        st.session_state["persisted_horizon_start_gw"] = int(start_gw)
        st.session_state["persisted_horizon_end_gw"] = int(end_gw)
        st.info(f"**ACTIVE COMPARISON HORIZON:** GW{comparison_gws[0]} - GW{comparison_gws[-1]}")

    # Page-specific responsive shell.
    # Desktop keeps the current spacious layout; phone widths switch to a compact
    # app-style layout: two-column mode/actions, two-column player cards, shorter
    # controls, reduced heading chrome and no redundant helper text.
    st.markdown("""
    <style>
    .pc-page-title{
      font-size:1.85rem;font-weight:900;line-height:1.05;color:var(--fpl-text);
      margin:0 0 .45rem 0;
    }
    .pc-page-subtitle{
      color:var(--fpl-muted);font-size:.86rem;line-height:1.35;margin:0 0 .8rem 0;
    }
    .pc-mode-note,.pc-count-note{
      color:var(--fpl-muted);font-size:.74rem;line-height:1.2;
    }

    @media(max-width:640px){
      /* Mobile page chrome */
      .pc-page-title{
        font-size:1.22rem!important;
        margin:0 0 .22rem 0!important;
        line-height:1!important;
      }
      .pc-page-subtitle{display:none!important;}
      .pc-mode-note{display:none!important;}
      .pc-count-note{display:none!important;}

      /* Streamlit normally stacks columns on phones. For these compact controls
         we deliberately restore a mobile-app two-column grid. */
      .st-key-pc_mode_row [data-testid="stHorizontalBlock"],
      .st-key-pc_action_row [data-testid="stHorizontalBlock"]{
        display:grid!important;
        grid-template-columns:repeat(2,minmax(0,1fr))!important;
        gap:.38rem!important;
        width:100%!important;
      }
      .st-key-pc_mode_row [data-testid="stColumn"],
      .st-key-pc_action_row [data-testid="stColumn"]{
        width:auto!important;min-width:0!important;max-width:none!important;
        flex:none!important;
      }
      .st-key-pc_action_row [data-testid="stColumn"]:nth-child(3){
        display:none!important;
      }

      /* Player slots become compact cards in a 2-column grid.  Two players occupy
         one row; 3-5 players wrap naturally. */
      .st-key-pc_player_slots [data-testid="stHorizontalBlock"]{
        display:grid!important;
        grid-template-columns:1fr!important;
        gap:.42rem!important;
        width:100%!important;
        align-items:start!important;
      }
      .st-key-pc_player_slots [data-testid="stColumn"]{
        width:100%!important;min-width:0!important;max-width:none!important;
        flex:none!important;
        padding:.36rem!important;
        border:1px solid color-mix(in srgb,var(--fpl-text) 10%,transparent)!important;
        border-radius:10px!important;
        background:color-mix(in srgb,var(--fpl-card) 94%,var(--fpl-bg) 6%)!important;
      }

      /* Combination A/B also remain side-by-side like two comparison cards. */
      .st-key-pc_combo_slots [data-testid="stHorizontalBlock"]{
        display:grid!important;
        grid-template-columns:repeat(2,minmax(0,1fr))!important;
        gap:.5rem!important;
        width:100%!important;
      }
      .st-key-pc_combo_slots [data-testid="stColumn"]{
        width:auto!important;min-width:0!important;max-width:none!important;
        flex:none!important;
      }

      /* Compact controls and labels. */
      .st-key-pc_mode_row button,
      .st-key-pc_action_row button{
        min-height:2rem!important;height:2rem!important;
        padding:.15rem .35rem!important;
        font-size:.74rem!important;
        border-radius:9px!important;
      }
      .st-key-pc_player_slots label,
      .st-key-pc_combo_slots label{
        font-size:.64rem!important;
        margin:0 0 .02rem 0!important;
        line-height:1.05!important;
      }
      .st-key-pc_player_slots [data-baseweb="select"]>div,
      .st-key-pc_combo_slots [data-baseweb="select"]>div{
        min-height:2rem!important;height:2rem!important;
        font-size:.68rem!important;
        padding-top:0!important;padding-bottom:0!important;
      }
      .st-key-pc_player_slots [data-baseweb="select"] span,
      .st-key-pc_combo_slots [data-baseweb="select"] span{
        font-size:.68rem!important;
        letter-spacing:-.01em!important;
        max-width:none!important;
      }
      .st-key-pc_player_slots [data-baseweb="select"] [data-testid="stMarkdownContainer"],
      .st-key-pc_combo_slots [data-baseweb="select"] [data-testid="stMarkdownContainer"]{
        overflow:visible!important;
      }

      /* BaseWeb renders select menus in a portal. Give the open menu enough
         width for complete player names while keeping the closed controls compact. */
      div[data-baseweb="popover"]{
        width:min(92vw,380px)!important;
        min-width:min(92vw,380px)!important;
        max-width:min(92vw,380px)!important;
      }
      div[data-baseweb="popover"] [role="option"]{
        font-size:.76rem!important;
        line-height:1.2!important;
        white-space:nowrap!important;
        overflow:visible!important;
        text-overflow:clip!important;
        padding-top:.48rem!important;
        padding-bottom:.48rem!important;
      }

      /* Tighten vertical gaps generated by Streamlit around widgets. */
      .st-key-pc_mode_row [data-testid="stVerticalBlock"],
      .st-key-pc_action_row [data-testid="stVerticalBlock"],
      .st-key-pc_player_slots [data-testid="stVerticalBlock"],
      .st-key-pc_combo_slots [data-testid="stVerticalBlock"]{
        gap:.28rem!important;
      }

      /* Section label spacing */
      .st-key-pc_action_row{margin-top:.12rem!important;}
      .st-key-pc_player_slots{margin-top:.28rem!important;}

      /* Keep enough clearance for the fixed bottom nav. */
      .st-key-pc_player_slots,
      .st-key-pc_combo_slots{padding-bottom:.25rem!important;}
    }

    @media(max-width:360px){
      /* Very narrow phones: keep the same structure but shave typography. */
      .st-key-pc_player_slots [data-testid="stColumn"]{padding:.30rem!important;}
      .st-key-pc_player_slots label{font-size:.60rem!important;}
      .st-key-pc_player_slots [data-baseweb="select"]>div{font-size:.65rem!important;}
    }
    </style>
    <div class="pc-page-title">⚖️ PLAYER COMPARISON</div>
    <div class="pc-page-subtitle">Compare 2–5 players side by side, or compare complete player combinations using the same xP, reliability and robust-decision evidence.</div>
    """, unsafe_allow_html=True)

    # Clean button-based mode switch. This avoids native radio markers entirely
    # and keeps the control visually consistent in both light and dark mode.
    if "transfer_compare_mode_v7" not in st.session_state:
        st.session_state["transfer_compare_mode_v7"] = "Players"

    with st.container(key="pc_mode_row"):
        mode_cols = st.columns([0.14, 0.18, 0.68], gap="small")
        with mode_cols[0]:
            if st.button(
                "👤 Players",
                key="transfer_compare_mode_players_v7",
                type="secondary",
                use_container_width=True,
            ):
                st.session_state["transfer_compare_mode_v7"] = "Players"
        with mode_cols[1]:
            if st.button(
                "🧩 Combinations",
                key="transfer_compare_mode_combos_v7",
                type="secondary",
                use_container_width=True,
            ):
                st.session_state["transfer_compare_mode_v7"] = "Combinations"

    mode = st.session_state["transfer_compare_mode_v7"]
    st.markdown(f'<div class="pc-mode-note">Mode: {html.escape(mode)}</div>', unsafe_allow_html=True)

    if mode == "Players":
        choices = ["Select position", "GKP", "DEF", "MID", "FWD"]
        pos_to_id = {"GKP":1,"DEF":2,"MID":3,"FWD":4}
        if "transfer_compare_dynamic_count_v7" not in st.session_state:
            st.session_state["transfer_compare_dynamic_count_v7"] = 2
        player_count = int(st.session_state["transfer_compare_dynamic_count_v7"])

        st.markdown('<div style="font-weight:800;margin:.35rem 0 .22rem">Players to compare</div>', unsafe_allow_html=True)
        with st.container(key="pc_action_row"):
            count_cols = st.columns([0.15, 0.13, 0.72], gap="small")
            with count_cols[0]:
                if st.button(
                    "＋ Add player",
                    key="transfer_compare_add_player_v7",
                    disabled=player_count >= 5,
                    use_container_width=True,
                ):
                    st.session_state["transfer_compare_dynamic_count_v7"] = min(5, player_count + 1)
                    player_count = int(st.session_state["transfer_compare_dynamic_count_v7"])
            with count_cols[1]:
                if st.button(
                    "− Remove",
                    key="transfer_compare_remove_player_v7",
                    disabled=player_count <= 2,
                    use_container_width=True,
                ):
                    st.session_state["transfer_compare_dynamic_count_v7"] = max(2, player_count - 1)
                    player_count = int(st.session_state["transfer_compare_dynamic_count_v7"])
            with count_cols[2]:
                st.markdown(f'<div class="pc-count-note">Comparing {player_count} players · maximum 5</div>', unsafe_allow_html=True)

        # Unified 2-5 player comparison. Every slot has the same compact control
        # structure so the page behaves and looks consistently at every count.
        with st.container(key="pc_player_slots"):
            cols = st.columns(player_count)
            selected = []
            selected_keys = set()
            for i, col in enumerate(cols, start=1):
                with col:
                    pos = st.selectbox(
                        f"Player {i} position",
                        choices,
                        index=0,
                        key=f"transfer_compare_multi_position_v7_{i}",
                    )

                    # Do not assume a position. Each slot starts neutral and the player
                    # dropdown remains disabled until the user explicitly chooses one.
                    if pos == "Select position":
                        st.selectbox(
                            f"Player {i}",
                            [],
                            index=None,
                            placeholder="Select position first",
                            disabled=True,
                            key=f"transfer_compare_multi_player_v7_disabled_{i}",
                        )
                        continue

                    # Rank by selected-horizon xP, highest first, and hide players
                    # already chosen in earlier comparison slots.
                    pool = [
                        p for p in players
                        if _get_position_id(p) == pos_to_id[pos]
                        and _player_key(p) not in selected_keys
                    ]
                    pool = sorted(
                        pool,
                        key=lambda p: (
                            -float(_weighted_horizon_xp(p, comparison_gws) or 0.0),
                            str(p.get("web_name", "")).lower(),
                            str(p.get("team_name", "")).lower(),
                        ),
                    )
                    labels = {
                        f"{p.get('web_name','Player')} — {_FPL_TEAM_SHORT.get(str(p.get('team_name','N/A')), str(p.get('team_name','N/A'))[:3].upper())} — £{_get_cost_m(p):.1f}M": p
                        for p in pool
                    }

                    # Position + prior-selection scoped key prevents stale or duplicate
                    # values from surviving a Streamlit rerun.
                    prior_sig = "_".join(sorted(selected_keys)) or "none"
                    player_widget_key = f"transfer_compare_multi_player_v7_{i}_{pos}_{prior_sig}"
                    chosen = st.selectbox(
                        f"Player {i}",
                        list(labels),
                        index=None,
                        placeholder="Select player",
                        key=player_widget_key,
                    )
                    if chosen:
                        picked = labels[chosen]
                        selected.append(picked)
                        selected_keys.add(_player_key(picked))

        if len(selected) == player_count:
            keys = [_player_key(p) for p in selected]
            if len(set(keys)) != len(keys):
                st.info("Choose different players in every comparison slot.")
            else:
                _render_multi_player_comparison(selected, comparison_gws)
        else:
            st.caption(f"Select all {player_count} players to start the comparison.")
        return

    # Combination mode: mixed positions are intentional because this is designed
    # for structure-vs-structure questions such as Raya+Gvardiol vs
    # Verbruggen+Konsa, or Rogers+two enablers vs three mid-priced players.
    ordered_players = sorted(
        players,
        key=lambda p: (
            -float(_weighted_horizon_xp(p, comparison_gws) or 0.0),
            _get_position_id(p),
            str(p.get("web_name", "")).lower(),
            str(p.get("team_name", "")).lower(),
        ),
    )
    label_to_player = {}
    for p in ordered_players:
        team_short = _FPL_TEAM_SHORT.get(
            str(p.get("team_name", "N/A")),
            str(p.get("team_name", "N/A"))[:3].upper(),
        )
        label = (
            f"{p.get('web_name','Player')} — {POS_MAP.get(_get_position_id(p),'')} — "
            f"{team_short} — £{_get_cost_m(p):.1f}M"
        )
        # IDs avoid collisions if two players ever share the same display name.
        unique_label = label if label not in label_to_player else f"{label} · #{_player_key(p)}"
        label_to_player[unique_label] = p

    with st.container(key="pc_combo_slots"):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Combination A**")
            selected_a = st.multiselect(
                "Players in Combination A",
                list(label_to_player),
                max_selections=5,
                placeholder="Select up to 5 players",
                key="transfer_compare_combo_a",
            )
        with col_b:
            st.markdown("**Combination B**")
            selected_b = st.multiselect(
                "Players in Combination B",
                list(label_to_player),
                max_selections=5,
                placeholder="Select up to 5 players",
                key="transfer_compare_combo_b",
            )

    group_a = [label_to_player[x] for x in selected_a]
    group_b = [label_to_player[x] for x in selected_b]
    if group_a and group_b:
        _render_combination_comparison(group_a, group_b, comparison_gws)
    else:
        st.caption("Select at least one player on each side to compare combinations.")
