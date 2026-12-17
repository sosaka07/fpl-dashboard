"""General Buy / Monitor / Sell / Avoid decision board for Transfers.

Presentation/decision-support only. This module consumes the canonical prediction
outputs already produced by the model plus official FPL transfer-market activity.
It does not recalculate football xP.
"""

from bisect import bisect_right
import math

import pandas as pd
import streamlit as st



POS_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
TABLE_LIMIT = None  # show full qualifying universe


def _safe_num(value, default=0.0):
    try:
        if value is None or pd.isna(value):
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _percentile(values, value):
    vals = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if len(vals) <= 1:
        return 0.5
    return (bisect_right(vals, float(value)) - 1) / (len(vals) - 1)


def _position_id(player):
    raw = player.get("element_type", player.get("position"))
    if isinstance(raw, str):
        return {"GKP": 1, "GK": 1, "DEF": 2, "MID": 3, "FWD": 4}.get(raw.upper(), 3)
    try:
        return int(raw)
    except Exception:
        return 3


def _is_fully_available(player):
    """Return whether the player is eligible for a Buy recommendation."""
    status = str(player.get("status", "a") or "a").lower()
    chance = player.get("chance_of_playing_next_round")
    if chance is None and player.get("availability_chance") is None:
        chance = player.get("chance_of_playing_this_round")
    avail_chance = player.get("availability_chance")

    if status != "a":
        return False
    if chance is not None and _safe_num(chance, 100.0) < 100.0:
        return False
    if avail_chance is not None and _safe_num(avail_chance, 100.0) < 100.0:
        return False
    return True


def _price_m(player):
    if player.get("now_cost_m") is not None:
        return _safe_num(player.get("now_cost_m"), 0.0)
    raw = _safe_num(player.get("now_cost"), 0.0)
    return raw / 10.0 if raw > 20 else raw


def _player_xp(player, gw):
    return max(
        0.0,
        _safe_num((player.get("predicted_xp_by_gw", {}) or {}).get(f"GW{int(gw)}", 0.0), 0.0),
    )


def _dynamic_fdr(player, gw):
    key = f"GW{int(gw)}"
    dyn = player.get("dynamic_opponent_fdr_by_gw", {}) or {}
    if key in dyn:
        return _safe_num(dyn.get(key), 3.0)
    fix = (player.get("upcoming_fixtures", {}) or {}).get(key, {}) or {}
    return _safe_num(fix.get("team_fdr", fix.get("fdr", player.get("fdr", 3.0))), 3.0)


def _fixture_label(player, gw):
    fix = (player.get("upcoming_fixtures", {}) or {}).get(f"GW{int(gw)}", {}) or {}
    return str(fix.get("opponent_display") or player.get("opponent_team") or "N/A")


def _fmt_count(value):
    value = int(round(_safe_num(value, 0.0)))
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.2f}m"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.1f}k"
    return f"{value:,}"


def _recent_points_profile(player, window=4):
    """History-based performance evidence for the market board.

    Injury/doubt DNPs are irrelevant here because the market board already excludes
    unavailable players. Tactical/selection zero-minute rows are retained because
    they are genuine role evidence.
    """
    history = [h for h in (player.get("current_season_history", []) or []) if isinstance(h, dict)]
    if not history:
        return {
            "recent_avg": 0.0,
            "last_two_total": None,
            "blank_rate": 0.0,
            "consecutive_blanks": 0,
            "return_rate": 0.0,
            "sample_n": 0,
        }

    history = sorted(history, key=lambda h: int(h.get("round", 0) or 0))[-max(1, int(window)):]
    points = []
    participated = []
    for h in history:
        pts = _safe_num(h.get("total_points"), 0.0)
        mins = _safe_num(h.get("minutes"), 0.0)
        points.append(pts)
        if mins > 0:
            participated.append(pts)

    weights = [1.0 + 0.30 * i for i in range(len(points))]
    recent_avg = sum(v * w for v, w in zip(points, weights)) / max(sum(weights), 1e-9)
    blank_flags = [1 if v <= 2.0 else 0 for v in points]
    blank_rate = sum(blank_flags) / max(len(blank_flags), 1)
    consecutive = 0
    for v in reversed(points):
        if v <= 2.0:
            consecutive += 1
        else:
            break

    # 5+ points is used as a simple cross-position "meaningful FPL return" signal.
    return_rate = sum(1 for v in points if v >= 5.0) / max(len(points), 1)
    last_two_total = sum(participated[-2:]) if len(participated) >= 2 else None
    return {
        "recent_avg": float(recent_avg),
        "last_two_total": last_two_total,
        "blank_rate": float(blank_rate),
        "consecutive_blanks": int(consecutive),
        "return_rate": float(return_rate),
        "sample_n": len(points),
    }


def _reason(row, bucket):
    parts = []
    tin = int(row["transfers_in_event"])
    tout = int(row["transfers_out_event"])
    net = int(row["net_transfers"])
    last2 = row.get("last_two_total")

    if bucket == "BUY":
        parts.append("strong horizon projection")
        if row["recent_perf_score"] >= 0.65:
            parts.append("recent performance supports it")
        if net > 0:
            parts.append(f"+{_fmt_count(net)} net transfers")
    elif bucket == "MONITOR":
        if row["horizon_pct"] >= 0.60:
            parts.append("good horizon xP")
        if last2 is not None and last2 <= 4.0:
            parts.append(f"only {last2:.0f} pts in last 2")
        elif row["recent_perf_score"] < 0.50:
            parts.append("recent output not convincing yet")
        else:
            parts.append("evidence is mixed")
        if net > 0:
            parts.append("manager interest rising")
    elif bucket == "SELL":
        if last2 is not None and last2 <= 4.0:
            parts.append(f"{last2:.0f} pts in last 2")
        elif row["consecutive_blanks"] >= 2:
            parts.append(f"{row['consecutive_blanks']} straight blanks")
        else:
            parts.append("weak recent performance")
        if row["horizon_pct"] <= 0.50:
            parts.append("horizon projection also weak")
        if tout > tin:
            parts.append(f"{_fmt_count(tout)} transferred out")
    else:  # AVOID
        parts.append(f"{_fmt_count(tin)} managers buying")
        if last2 is not None and last2 <= 4.0:
            parts.append(f"but only {last2:.0f} pts in last 2")
        elif row["recent_perf_score"] < 0.45:
            parts.append("performance does not back the move")
        if row["horizon_pct"] < 0.55:
            parts.append("model outlook is not strong")

    return " · ".join(parts[:3])


def _build_rows(players, gws):
    # Keep the complete player universe. Availability is already part of the upstream
    # prediction/Transfer Planner signals; the Market Board must not silently remove
    # flagged players because that also makes them impossible to search.
    rows = []
    for player in players:
        pos_id = _position_id(player)
        xp_values = [_player_xp(player, gw) for gw in gws]
        avg_xp = sum(xp_values) / max(len(xp_values), 1)
        horizon_xp = sum(xp_values)
        price = _price_m(player)
        avg_fdr = sum(_dynamic_fdr(player, gw) for gw in gws) / max(len(gws), 1)
        tin = int(_safe_num(player.get("transfers_in_event"), 0.0))
        tout = int(_safe_num(player.get("transfers_out_event"), 0.0))
        activity = tin + tout
        net = tin - tout
        momentum = net / activity if activity > 0 else 0.0
        hist = _recent_points_profile(player, window=4)

        rows.append(
            {
                "player": player,
                "pos_id": pos_id,
                "pos": POS_MAP.get(pos_id, "MID"),
                "next_xp": xp_values[0] if xp_values else 0.0,
                "horizon_xp": horizon_xp,
                "avg_xp": avg_xp,
                "form": _safe_num(player.get("form"), 0.0),
                "ppm": _safe_num(player.get("points_per_match"), 0.0),
                "total_points": _safe_num(player.get("total_points"), 0.0),
                "mins": _safe_num(player.get("expected_minutes"), 0.0),
                "ownership": _safe_num(player.get("selected_by_percent"), 0.0),
                "price": price,
                "value": avg_xp / max(price, 3.5),
                "avg_fdr": avg_fdr,
                "transfers_in_event": tin,
                "transfers_out_event": tout,
                "transfer_activity": activity,
                "net_transfers": net,
                "transfer_momentum": momentum,
                **hist,
            }
        )

    if not rows:
        return rows

    # All football/performance comparisons are position-relative. This prevents a
    # goalkeeper's natural scoring profile being judged against a midfielder's.
    for pos_id in (1, 2, 3, 4):
        group = [r for r in rows if r["pos_id"] == pos_id]
        if not group:
            continue
        distributions = {
            field: [r[field] for r in group]
            for field in [
                "horizon_xp", "avg_xp", "next_xp", "form", "ppm", "total_points",
                "mins", "value", "recent_avg", "return_rate",
            ]
        }
        fdr_distribution = [-r["avg_fdr"] for r in group]
        for row in group:
            row["horizon_pct"] = _percentile(distributions["horizon_xp"], row["horizon_xp"])
            row["avg_pct"] = _percentile(distributions["avg_xp"], row["avg_xp"])
            row["next_pct"] = _percentile(distributions["next_xp"], row["next_xp"])
            row["form_pct"] = _percentile(distributions["form"], row["form"])
            row["ppm_pct"] = _percentile(distributions["ppm"], row["ppm"])
            row["points_pct"] = _percentile(distributions["total_points"], row["total_points"])
            row["mins_pct"] = _percentile(distributions["mins"], row["mins"])
            row["value_pct"] = _percentile(distributions["value"], row["value"])
            row["recent_avg_pct"] = _percentile(distributions["recent_avg"], row["recent_avg"])
            row["return_rate_pct"] = _percentile(distributions["return_rate"], row["return_rate"])
            row["fixture_pct"] = _percentile(fdr_distribution, -row["avg_fdr"])

            # Forward football outlook: xP stays primary, with role/value/fixtures as support.
            row["quality_score"] = (
                0.55 * row["horizon_pct"]
                + 0.15 * row["next_pct"]
                + 0.10 * row["mins_pct"]
                + 0.10 * row["value_pct"]
                + 0.10 * row["fixture_pct"]
            )
            # Backward-looking evidence: use actual history, not manager behaviour.
            row["recent_perf_score"] = (
                0.28 * row["recent_avg_pct"]
                + 0.22 * row["return_rate_pct"]
                + 0.20 * row["form_pct"]
                + 0.15 * row["ppm_pct"]
                + 0.15 * row["points_pct"]
            )

    in_values = [r["transfers_in_event"] for r in rows]
    out_values = [r["transfers_out_event"] for r in rows]
    activity_values = [r["transfer_activity"] for r in rows]
    ownership_values = [r["ownership"] for r in rows]
    net_values = [r["net_transfers"] for r in rows]

    for row in rows:
        row["in_pct"] = _percentile(in_values, row["transfers_in_event"])
        row["out_pct"] = _percentile(out_values, row["transfers_out_event"])
        row["activity_pct"] = _percentile(activity_values, row["transfer_activity"])
        row["own_pct"] = _percentile(ownership_values, row["ownership"])
        row["net_pct"] = _percentile(net_values, row["net_transfers"])

    return rows


def _classify(rows):
    """History-led market actions, aligned with the main Transfers page philosophy.

    Transfer counts are evidence of manager behaviour, not the definition of Sell.
    A high-xP asset is protected from a Sell label merely because managers are selling.
    Avoid is specifically a trap signal: managers are buying, but actual performance
    and/or the forward model do not justify the move.
    """
    buckets = {"BUY": [], "MONITOR": [], "SELL": [], "AVOID": []}

    for base in rows:
        row = dict(base)
        tin = row["transfers_in_event"]
        tout = row["transfers_out_event"]
        net = row["net_transfers"]
        own = row["ownership"]
        last2 = row["last_two_total"]
        blanks = row["consecutive_blanks"]
        recent = row["recent_perf_score"]
        horizon = row["horizon_pct"]
        quality = row["quality_score"]

        poor_last_two = last2 is not None and last2 <= 4.0
        repeated_blanks = blanks >= 2
        weak_history = recent <= 0.38 or poor_last_two or repeated_blanks
        strong_history = recent >= 0.60 and not poor_last_two
        strong_horizon = horizon >= 0.62 and quality >= 0.58
        elite_horizon = horizon >= 0.75
        weak_horizon = horizon <= 0.45 or quality <= 0.45
        meaningful_buying = tin > tout and net > 0 and row["in_pct"] >= 0.60
        heavy_buying = tin > tout and net > 0 and row["in_pct"] >= 0.72
        meaningful_selling = tout > tin and row["out_pct"] >= 0.60

        # AVOID = market trap. Managers are buying, but history does not support the
        # enthusiasm and the forward outlook is not strong enough to rescue it.
        if meaningful_buying and weak_history and not elite_horizon and (weak_horizon or recent <= 0.30):
            bucket = "AVOID"

        # SELL = an owned asset whose *football evidence* is weak: poor recent actual
        # returns plus a mediocre/weak outlook. Transfer-outs only corroborate it.
        # Strong/elite horizon assets such as Bruno/Mbeumo are explicitly protected.
        elif (
            own >= 1.0
            and weak_history
            and not elite_horizon
            and (weak_horizon or (horizon < 0.58 and meaningful_selling))
        ):
            bucket = "SELL"

        # BUY = strong forward projection confirmed by actual performance. Market
        # buying is useful supporting evidence, but not mandatory.
        elif strong_horizon and strong_history and (net >= 0 or row["in_pct"] >= 0.45):
            bucket = "BUY"

        # MONITOR = good model case not yet confirmed by actual performance, or good
        # actual form without a strong enough horizon projection to buy immediately.
        else:
            bucket = "MONITOR"

        row["reason"] = _reason(row, bucket)
        buckets[bucket].append(row)

    # Per user preference, display order inside every table is total horizon xP.
    for key in buckets:
        buckets[key].sort(
            key=lambda r: (r["horizon_xp"], r["avg_xp"], r["recent_perf_score"]),
            reverse=True,
        )

    return buckets

def _availability_badge_text(player):
    """Compact availability marker beside the player name, matching Predictions semantics."""
    label = str(player.get("availability_label", "") or "").strip().upper()
    chance = player.get("availability_chance")
    if chance is None:
        chance = player.get("chance_of_playing_next_round")
    if chance is None:
        chance = player.get("chance_of_playing_this_round")
    chance = _safe_num(chance, 100.0)

    status = str(player.get("status", "a") or "a").strip().lower()
    if label == "OUT" or chance <= 0 or status in {"i", "s", "u"}:
        return " 🔴 OUT"
    if chance < 100 or label in {"DOUBT", "25%", "50%", "75%"} or status != "a":
        return f" 🟡 {int(round(chance))}%"
    return ""


def _table_df(rows, gws, limit=None):
    data = []
    first_gw = gws[0]
    display_rows = rows if limit is None else rows[:limit]
    for rank, row in enumerate(display_rows, start=1):
        p = row["player"]
        data.append(
            {
                "Rank": int(row.get("_true_rank", rank)),
                "Player": f"{p.get('web_name', '—')}{_availability_badge_text(p)}",
                "Team": p.get("team_name", "—"),
                "Pos": row["pos"],
                "Price": f"£{row['price']:.1f}M",
                f"GW{first_gw} Opp": _fixture_label(p, first_gw),
                f"GW{first_gw} xP": round(row["next_xp"], 2),
                "Horizon xP": round(row["horizon_xp"], 2),
                "xP/GW": round(row["avg_xp"], 2),
                "Form": round(row["form"], 1),
                "PPM": round(row["ppm"], 1),
                "Total Pts": int(round(row["total_points"])),
                "Recent Avg": round(row["recent_avg"], 1),
                "Last 2 Pts": ("—" if row["last_two_total"] is None else int(round(row["last_two_total"]))),
                "Exp mins": round(row["mins"], 1),
                "Own %": round(row["ownership"], 1),
                "Transfers In": _fmt_count(row["transfers_in_event"]),
                "Transfers Out": _fmt_count(row["transfers_out_event"]),
                "Net Transfers": ("+" if row["net_transfers"] > 0 else "") + _fmt_count(row["net_transfers"]),
                "Avg FDR": round(row["avg_fdr"], 2),
                "Why": row["reason"],
            }
        )
    return pd.DataFrame(data)


def _resolve_planner_squad_and_bank(players):
    """Recover the same durable squad/bank context used by the main Transfer Planner.

    This lives entirely inside the Market Board so the default Transfers page does not
    need to be modified.  We prefer the Transfers-specific persisted squad, then the
    Team->Transfers handoff, then the durable Team squad as fallbacks.
    """
    by_id = {str(p.get("id")): p for p in (players or []) if p.get("id") is not None}

    candidate_id_sets = []
    for key in (
        "persisted_transfer_squad_ids",
        "persisted_user_team_squad_ids",
        "persisted_team_squad_ids",
    ):
        ids = [str(x) for x in (st.session_state.get(key, []) or []) if x is not None]
        if ids:
            candidate_id_sets.append(ids)

    payload = st.session_state.get("team_to_transfers_payload")
    if isinstance(payload, dict):
        ids = [str(x) for x in (payload.get("player_ids", []) or []) if x is not None]
        if ids:
            candidate_id_sets.append(ids)

    # Last fallback: the main Planner position multiselects may still exist even if
    # the durable ID list has not yet been written in this rerun. Resolve their labels
    # back to players by the player name prefix.
    widget_ids = []
    for pos_id in (1, 2, 3, 4):
        chosen = st.session_state.get(f"transfer_team_pos_{pos_id}", []) or []
        for label in chosen:
            name = str(label).split(" (")[0].strip()
            matches = [
                p for p in players
                if str(p.get("web_name", "")).strip() == name and _position_id(p) == pos_id
            ]
            if len(matches) == 1 and matches[0].get("id") is not None:
                widget_ids.append(str(matches[0].get("id")))
    if widget_ids:
        candidate_id_sets.append(widget_ids)

    resolved = []
    for ids in candidate_id_sets:
        seen = set()
        squad = []
        for pid in ids:
            if pid in seen:
                continue
            p = by_id.get(pid)
            if p is not None:
                squad.append(p)
                seen.add(pid)
        if len(squad) == 15:
            resolved = squad
            break
        if len(squad) > len(resolved):
            resolved = squad

    bank = _safe_num(
        st.session_state.get(
            "persisted_transfer_starting_itb",
            st.session_state.get("transfer_starting_itb", 0.0),
        ),
        0.0,
    )
    if isinstance(payload, dict) and bank == 0.0:
        bank = _safe_num(payload.get("bank_m", 0.0), 0.0)

    return resolved, bank


def _planner_aligned_buckets(
    rows,
    players,
    horizon,
    planner_classifier=None,
    planner_candidates=None,
    planner_weighted_xp=None,
    planner_opportunity=None,
    planner_sell_priority=None,
    planner_hold_quality=None,
    planner_recent_profile=None,
    planner_team_target_keys=None,
):
    """Build a *generic* market board from the main Transfer Planner's signals.

    The previous implementation depended on a currently loaded 15-man squad.  That
    made Buy/Sell empty after an app restart or when this sub-view was opened before
    the Planner widgets had recreated their session state.  This board is intended to
    be a general market view, so category membership must not depend on page state.

    We therefore reuse the Planner's own player-level decision signals directly:
    weighted horizon xP, opportunity score, transfer-out priority, hold quality and
    recent-points profile.  If a valid owned squad happens to be available, the exact
    Planner Keep/Hold/Sell result still overrides the generic label for those players.
    """
    aligned = {"BUY": [], "MONITOR": [], "SELL": [], "AVOID": []}
    squad, bank_m = _resolve_planner_squad_and_bank(players)
    row_by_id = {str(r["player"].get("id")): r for r in rows}
    try:
        team_target_keys = set(planner_team_target_keys(horizon) or []) if planner_team_target_keys else set()
    except Exception:
        team_target_keys = set()

    # The market board must be wired to the SAME decision helpers as the main
    # Transfer Planner.  Older copies of pages/2_Transfers.py called this view
    # without all helper functions, which silently made hold_quality/sell_priority
    # fall back to zero and collapsed Buy/Sell into Monitor.  Detect that mismatch
    # explicitly and use the board's established history/xP classifier as a safe
    # fallback rather than returning misleading empty sections.  The current
    # 2_Transfers.py passes every helper, so normal operation stays Planner-led.
    planner_bridge_complete = all(
        fn is not None
        for fn in (
            planner_weighted_xp, planner_opportunity, planner_sell_priority,
            planner_hold_quality, planner_recent_profile,
        )
    )
    if not planner_bridge_complete:
        fallback = _classify(rows)
        return fallback, squad, bank_m

    # Compute the exact Planner metrics for every player.  These are the same
    # functions used by the default Transfer Planner; this sub-page does not invent
    # a second football model.
    for row in rows:
        p = row["player"]
        try:
            row["planner_horizon_xp"] = float(planner_weighted_xp(p, horizon)) if planner_weighted_xp else row["horizon_xp"]
        except Exception:
            row["planner_horizon_xp"] = row["horizon_xp"]
        try:
            row["planner_opportunity"] = float(planner_opportunity(p, horizon)) if planner_opportunity else row["avg_xp"]
        except Exception:
            row["planner_opportunity"] = row["avg_xp"]
        try:
            row["planner_sell_priority"] = float(planner_sell_priority(p, horizon)) if planner_sell_priority else 0.0
        except Exception:
            row["planner_sell_priority"] = 0.0
        try:
            row["planner_hold_quality"] = float(planner_hold_quality(p, horizon)) if planner_hold_quality else 0.0
        except Exception:
            row["planner_hold_quality"] = 0.0
        if planner_recent_profile:
            try:
                ra, br, cb, sn, l2 = planner_recent_profile(p, window=4)
                row["planner_recent_avg"] = float(ra)
                row["planner_blank_rate"] = float(br)
                row["planner_consecutive_blanks"] = int(cb)
                row["planner_recent_n"] = int(sn)
                row["planner_last_two"] = l2
            except Exception:
                pass

    # Position-relative percentiles keep the Planner signals comparable across GKP,
    # DEF, MID and FWD without changing their raw values.
    for pos_id in (1, 2, 3, 4):
        group = [r for r in rows if r["pos_id"] == pos_id]
        if not group:
            continue
        hvals = [r["planner_horizon_xp"] for r in group]
        ovals = [r["planner_opportunity"] for r in group]
        for r in group:
            r["planner_horizon_pct"] = _percentile(hvals, r["planner_horizon_xp"])
            r["planner_opportunity_pct"] = _percentile(ovals, r["planner_opportunity"])

    # Exact owned-player classification when a 15-man squad is available.
    exact_owned = {}
    if planner_classifier is not None and len(squad) == 15:
        for p in squad:
            pid = str(p.get("id"))
            try:
                d = planner_classifier(p, squad, players, bank_m, horizon)
            except Exception:
                d = None
            if isinstance(d, dict):
                exact_owned[pid] = d

    for base in rows:
        row = dict(base)
        p = row["player"]
        pid = str(p.get("id"))

        # If the default Planner has an exact owned-player decision, honour it.
        d = exact_owned.get(pid)
        if d is not None:
            label = str(d.get("decision", "HOLD")).upper()
            row["reason"] = str(d.get("reason") or "")
            if label == "SELL":
                aligned["SELL"].append(row)
                continue
            # KEEP is effectively a player you would be happy to own; HOLD is monitor.
            if label == "KEEP":
                aligned["MONITOR" if d.get("fixture_hold") else "BUY"].append(row)
            else:
                aligned["MONITOR"].append(row)
            continue

        hp = float(row.get("planner_horizon_pct", row.get("horizon_pct", 0.0)))
        op = float(row.get("planner_opportunity_pct", 0.0))
        sell_p = float(row.get("planner_sell_priority", 0.0))
        hold_q = float(row.get("planner_hold_quality", 0.0))
        mins = float(row.get("mins", 0.0))
        last2 = row.get("planner_last_two", row.get("last_two_total"))
        blanks = int(row.get("planner_consecutive_blanks", row.get("consecutive_blanks", 0)) or 0)
        tin = int(row.get("transfers_in_event", 0) or 0)
        tout = int(row.get("transfers_out_event", 0) or 0)

        # Exact same-horizon Team target is authoritative for consistency. A healthy
        # player Team actually selects cannot simultaneously be labelled SELL/AVOID
        # by the generic market board. Keep him BUY when the profile is strong,
        # otherwise MONITOR.
        available = _is_fully_available(p)
        if available and pid in team_target_keys and mins >= 60.0 and sell_p < 1.20:
            if hp >= 0.55 and op >= 0.55:
                row["reason"] = "Selected by Team for this exact horizon; Transfer Planner evidence supports ownership."
                aligned["BUY"].append(row)
            else:
                row["reason"] = "Selected by Team for this exact horizon; monitor rather than sell on generic market signals."
                aligned["MONITOR"].append(row)
            continue

        # AVOID is a market trap, not merely a weak footballer: managers are buying
        # despite the Planner signals warning against the move.
        active_buying = tin > tout and row.get("in_pct", 0.0) >= 0.60
        trap_signal = (
            sell_p >= 0.85
            or (op < 0.35 and hp < 0.45)
            or (last2 is not None and last2 <= 4.0 and hp < 0.50)
        )
        if active_buying and trap_signal:
            row["reason"] = "Transfer-market trap: buying pressure conflicts with Transfer Planner evidence."
            aligned["AVOID"].append(row)
            continue

        # SELL follows the Planner's own transfer-out pressure.  Require either a
        # strong priority signal or clear role deterioration, and do not label an
        # elite forward projection as a generic Sell solely because of recent blanks.
        role_risk = mins < 62.0
        if (
            (sell_p >= 1.20 or (role_risk and sell_p >= 0.75))
            and row["ownership"] >= 1.0
            and hp < 0.78
        ):
            bits = []
            if role_risk:
                bits.append(f"weak role ({mins:.0f} exp mins)")
            if last2 is not None and last2 <= 4.0:
                bits.append(f"{last2:.0f} pts in last 2")
            if blanks >= 2:
                bits.append(f"{blanks} straight blanks")
            row["reason"] = "Sell pressure from Transfer Planner: " + (", ".join(bits[:2]) or f"priority {sell_p:.2f}") + "."
            aligned["SELL"].append(row)
            continue

        # BUY uses the same Planner opportunity/horizon/hold signals.  The player
        # must project strongly, have a stable role and carry low sell pressure.
        if (
            available
            and hp >= 0.68
            and op >= 0.68
            and mins >= 70.0
            and sell_p < 0.55
            and hold_q >= 0.35
        ):
            row["reason"] = "Strong Transfer Planner horizon/opportunity profile with stable role."
            aligned["BUY"].append(row)
            continue

        row["reason"] = "Transfer Planner evidence is mixed; monitor rather than act now."
        aligned["MONITOR"].append(row)

    # User preference: order every visible category by raw total horizon xP.
    for key in aligned:
        aligned[key].sort(key=lambda r: (r["horizon_xp"], r["avg_xp"]), reverse=True)
    return aligned, squad, bank_m




def _ranked_market_rows(rows, searched_id=None, searched_rank=None):
    """[KEYWORD: MARKET_DISPLAY_RANKS] Pin a search hit without changing ranks/data."""
    ranked_rows = [dict(row, _true_rank=rank) for rank, row in enumerate(rows, 1)]
    if searched_id is None:
        return ranked_rows
    selected, remaining = [], []
    for row in ranked_rows:
        p = row['player']
        if str(p.get('id', p.get('element', ''))).strip() == str(searched_id):
            if searched_rank is not None:
                row['_true_rank'] = searched_rank
            selected.append(row)
        else:
            remaining.append(row)
    return selected + remaining


def render_buy_monitor_sell_avoid(*, players, gameweeks, render_table, sidebar_host=None,
                                  planner_classifier=None, planner_candidates=None,
                                  planner_weighted_xp=None, planner_opportunity=None,
                                  planner_sell_priority=None, planner_hold_quality=None,
                                  planner_recent_profile=None, planner_team_target_keys=None):
    """Render the general Transfers market board using canonical model outputs."""
    if not players or not gameweeks:
        st.info("No player prediction data is available for the transfer market board.")
        return

    st.markdown("## 🎯 Buy, Monitor, Sell & Avoid")
    st.caption(
        "This board uses the same player-level decision signals as the main Transfer Planner: "
        "weighted horizon xP, opportunity, hold quality, recent performance and transfer-out priority. "
        "It does not require a loaded squad. Transfer activity is supporting evidence only. Flagged players remain visible and are marked beside their name, while availability continues to affect the upstream Planner/prediction signals."
    )
    sidebar = sidebar_host.container() if sidebar_host is not None else st.sidebar
    with sidebar:
        st.markdown("### 🎯 Market Board")
        start_gw = st.selectbox(
            "Start Gameweek",
            gameweeks,
            index=0,
            key="transfer_market_board_start_gw",
            format_func=lambda x: f"Gameweek {x}",
        )
        valid_ends = [gw for gw in gameweeks if gw >= start_gw]
        default_end_idx = min(4, len(valid_ends) - 1)
        end_gw = st.selectbox(
            "End Gameweek",
            valid_ends,
            index=default_end_idx,
            key="transfer_market_board_end_gw",
            format_func=lambda x: f"Gameweek {x}",
        )
        position = st.selectbox(
            "Position",
            ["All", "GKP", "DEF", "MID", "FWD"],
            key="transfer_market_board_position",
        )

    horizon = [gw for gw in gameweeks if start_gw <= gw <= end_gw]

    # Build the complete eligible universe once, then classify it using the exact
    # Transfer Planner decision engine.  The visible Position filter is applied only
    # after classification so searching/ranks remain globally consistent.
    all_rows = _build_rows(players, horizon)
    all_aligned, planner_squad, planner_bank = _planner_aligned_buckets(
        all_rows, players, horizon,
        planner_classifier=planner_classifier,
        planner_candidates=planner_candidates,
        planner_weighted_xp=planner_weighted_xp,
        planner_opportunity=planner_opportunity,
        planner_sell_priority=planner_sell_priority,
        planner_hold_quality=planner_hold_quality,
        planner_recent_profile=planner_recent_profile,
        planner_team_target_keys=planner_team_target_keys,
    )

    if position == "All":
        buckets = {k: list(v) for k, v in all_aligned.items()}
    else:
        buckets = {
            k: [row for row in v if row["pos"] == position]
            for k, v in all_aligned.items()
        }

    transfer_data_present = any(
        (r["transfers_in_event"] > 0 or r["transfers_out_event"] > 0) for r in all_rows
    )
    if not transfer_data_present:
        st.warning(
            "Official transfer-in/out counts are not present in the current local prediction file yet. "
            "Run the normal data pipeline once with this update; fetch_fpl_data.py now preserves those official fields."
        )

    table_limit = None
    scope_note = "all players that meet each category" if position == "All" else f"all {position} players that meet each category"
    st.caption(
        f"Ranking horizon: **GW{horizon[0]}–GW{horizon[-1]}** · "
        f"{scope_note} · category membership uses the main Transfer Planner's decision signals; transfer activity is supporting evidence only; all tables are ranked by total horizon xP."
    )

    # [KEYWORD: MARKET_CATEGORY_TABLE] One full-width category table. The wrapping
    # selector and player search share state; the classifier stays unchanged.
    @st.fragment
    def _render_market_board_fragment():
        # Search across the full eligible player universe, independent of Position.
        # Stable player IDs plus name/team/price labels disambiguate duplicate names.
        search_rows = sorted(
            all_rows,
            key=lambda r: (
                str(r["player"].get("web_name", "")).casefold(),
                str(r["player"].get("team_name", "")).casefold(),
                float(r.get("price", 0.0)),
            ),
        )
        search_by_id = {}
        search_ids = []
        for r in search_rows:
            p = r["player"]
            pid = str(p.get("id", p.get("element", ""))).strip()
            if not pid or pid in search_by_id:
                continue
            search_by_id[pid] = r
            search_ids.append(pid)

        def _search_label(pid):
            r = search_by_id.get(str(pid), {})
            p = r.get("player", {})
            return f"{p.get('web_name', '—')} — {p.get('team_name', '—')} — £{float(r.get('price', 0.0)):.1f}M"

        searched_id = st.selectbox(
            "Search player",
            search_ids,
            index=None,
            placeholder="Type a player name...",
            format_func=_search_label,
            key="transfer_market_board_player_search_v4",
        )

        searched_bucket = None
        searched_row = None
        searched_rank = None
        searched_name = None
        if searched_id:
            target_id = str(searched_id)
            sr = search_by_id.get(target_id)
            searched_name = str((sr or {}).get("player", {}).get("web_name", ""))
            for bucket_key, bucket_rows in all_aligned.items():
                for rank, row in enumerate(bucket_rows, start=1):
                    p = row["player"]
                    pid = str(p.get("id", p.get("element", ""))).strip()
                    if pid == target_id:
                        searched_bucket = bucket_key
                        searched_row = row
                        searched_rank = rank
                        break
                if searched_row is not None:
                    break

            if searched_row is not None and position != "All" and searched_row["pos"] != position:
                st.caption(
                    f"**{searched_name}** is a **{searched_row['pos']}**. Change Position to **{searched_row['pos']}** or **All** to show the player in the table."
                )

        sections = [
            ("BUY", "🟢 Buy", "Strong horizon projection confirmed by recent actual performance."),
            ("MONITOR", "🟠 Monitor", "Good model or performance case, but the evidence is not yet strong enough for a Buy."),
            ("SELL", "🔴 Sell", "Owned/popular players whose recent actual performance and forward outlook are both weak."),
            ("AVOID", "⚫ Avoid", "Transfer-market traps: managers are buying, but recent performance does not justify the move."),
        ]

        detail_key = 'market_board_detail_category'
        if detail_key not in st.session_state:
            st.session_state[detail_key] = 'BUY'
        # A new search opens its category once; subsequent manual category
        # changes remain possible without the search repeatedly overriding them.
        if st.session_state.get('_market_board_last_search') != searched_id:
            st.session_state['_market_board_last_search'] = searched_id
            if searched_bucket is not None:
                st.session_state[detail_key] = searched_bucket

        ranked_buckets = {
            key: _ranked_market_rows(
                buckets[key], searched_id if searched_bucket == key else None,
                searched_rank if searched_bucket == key else None,
            ) for key, _, _ in sections
        }
        labels = {key: title for key, title, _ in sections}
        selected_category = st.segmented_control(
            'Full category table', list(labels),
            format_func=lambda key: labels[key], required=True,
            key=detail_key, wrap=True,
        )
        selected_category = selected_category or 'BUY'
        st.markdown(f'### {labels[selected_category]} · All players')
        st.caption(f'{len(buckets[selected_category])} players · Ranked by total horizon xP. Scroll for more players and statistics.')
        table_df = _table_df(ranked_buckets[selected_category], horizon, table_limit)
        if searched_id and searched_bucket == selected_category and not table_df.empty:
            # Pin by stable ID through _ranked_market_rows, not a name-prefix
            # match which can accidentally select two similarly named players.
            first = ranked_buckets[selected_category][0]['player']
            if str(first.get('id', first.get('element', ''))).strip() == str(searched_id):
                table_df.loc[0, 'Player'] = '🔎 ' + str(table_df.loc[0, 'Player'])
        # [KEYWORD: MARKET_TABLE_VIEWPORT] Room for ten names; keep all rows.
        visible_rows = min(len(table_df), 10)
        render_table(
            table_df, height=max(120, 80 + visible_rows * 40),
            empty_message=f'No players currently meet the {selected_category.title()} criteria for this horizon.',
        )

    _render_market_board_fragment()
