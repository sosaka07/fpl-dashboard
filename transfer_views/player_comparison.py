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

    st.markdown("## ⚖️ Player Comparison")
    st.caption("Compare any two players over the selected horizon using the same prediction dataset and horizon weighting as Transfers.")
    choices = ["GKP", "DEF", "MID", "FWD"]
    pos_to_id = {"GKP":1,"DEF":2,"MID":3,"FWD":4}
    col_a, col_b = st.columns(2)
    with col_a:
        pos_a = st.radio("Player A position", choices, horizontal=True, key="transfer_compare_position_a")
        pa = sorted([p for p in players if _get_position_id(p)==pos_to_id[pos_a]], key=lambda p:(str(p.get('web_name','')).lower(),str(p.get('team_name','')).lower()))
        labels_a = {f"{p.get('web_name','Player')} — {p.get('team_name','N/A')} — £{_get_cost_m(p):.1f}M":p for p in pa}
        la = st.selectbox("Player A", list(labels_a), index=None, placeholder="Select a player", key="transfer_compare_player_a")
    with col_b:
        pos_b = st.radio("Player B position", choices, horizontal=True, key="transfer_compare_position_b")
        pb = sorted([p for p in players if _get_position_id(p)==pos_to_id[pos_b]], key=lambda p:(str(p.get('web_name','')).lower(),str(p.get('team_name','')).lower()))
        labels_b = {f"{p.get('web_name','Player')} — {p.get('team_name','N/A')} — £{_get_cost_m(p):.1f}M":p for p in pb}
        lb = st.selectbox("Player B", list(labels_b), index=None, placeholder="Select a player", key="transfer_compare_player_b")
    if la and lb:
        a,b = labels_a[la], labels_b[lb]
        if _player_key(a)==_player_key(b):
            st.info("Choose two different players to compare.")
        else:
            _render_player_comparison(a,b,comparison_gws)
    else:
        st.caption("Select one player on each side to start the comparison.")
