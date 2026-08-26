# MODEL_HISTORY_PAGE_V1
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
import requests
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack as sparse_vstack


st.set_page_config(
    page_title="FPL Model History",
    page_icon="📚",
    layout="wide",
)


def load_css(file_name="style.css"):
    try:
        with open(file_name, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        pass


load_css("style.css")


def render_neo_table(
    df,
    *,
    show_index=False,
    max_height=520,
    compact=False,
    empty_message="No data available.",
):
    """
    Render a responsive table using the shared app.py `neo-table` design.

    Why not st.dataframe?
    Streamlit's interactive dataframe is largely canvas-rendered, so most of
    the app's CSS cannot style its cells consistently. HTML tables let every
    page use the exact same visual language as the main dashboard.

    Mobile/tablet behavior:
    - horizontal scrolling rather than dropping columns;
    - sticky header;
    - sticky first column;
    - bounded vertical height for long audit/optimizer tables.
    """
    if df is None:
        st.info(empty_message)
        return

    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    if df.empty:
        st.info(empty_message)
        return

    display_df = df.copy()

    # Keep pandas' existing formatted strings/numbers; only normalize missing
    # values so the HTML table never displays "nan".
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

    st.markdown(
        (
            '<div class="neo-table-scroll" '
            f'style="--neo-table-max-height:{int(max_height)}px;">'
            f"{table_html}</div>"
        ),
        unsafe_allow_html=True,
    )



nav1, nav2, nav3 = st.columns(3)
with nav1:
    try:
        st.page_link("app.py", label="Main Dashboard", icon="🏠")
    except Exception:
        pass
with nav2:
    try:
        st.page_link("pages/1_Team.py", label="Team Optimizer", icon="⚽")
    except Exception:
        pass
with nav3:
    try:
        st.page_link("pages/2_Transfers.py", label="Transfer Planner", icon="🔁")
    except Exception:
        pass


POS_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
POS_SQUAD = {1: 2, 2: 5, 3: 5, 4: 3}


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except Exception:
        return default


def actual_rows_for_gw(actual_history, gw):
    bucket = actual_history.get(str(gw), {})
    if isinstance(bucket, dict):
        return list(bucket.values())
    if isinstance(bucket, list):
        return bucket
    return []


def actual_lookup(actual_rows):
    return {str(p.get("id")): p for p in actual_rows}


def snapshot_actual_score(snapshot, actual_rows):
    lookup = actual_lookup(actual_rows)
    xi = snapshot.get("starting_xi", []) or []
    captain_id = str(snapshot.get("captain_id"))

    base = 0.0
    rows = []

    for p in xi:
        pid = str(p.get("id"))
        actual = lookup.get(pid, {})
        pts = float(actual.get("total_points", 0) or 0)
        base += pts
        rows.append({
            "Player": p.get("web_name", ""),
            "Pos": p.get("position", POS_MAP.get(p.get("element_type"), "MID")),
            "Team": p.get("team_name", ""),
            "Predicted xP": round(float(p.get("predicted_xp", 0) or 0), 2),
            "Actual points": int(pts),
            "Captain": "C" if pid == captain_id else "",
        })

    cap_actual = float(lookup.get(captain_id, {}).get("total_points", 0) or 0)
    return base, base + cap_actual, rows


def optimize_best_possible_actual_team(actual_rows, budget=1000):
    """
    Perfect-hindsight legal FPL squad for one GW, with normal captaincy and no chip.

    Objective:
      starting-XI actual points + one extra captain copy.
    Bench points do not score, but a full legal 15-player £100m squad is required.
    """
    players = [
        p for p in actual_rows
        if p.get("element_type") in (1, 2, 3, 4)
        and p.get("id") is not None
    ]
    if len(players) < 15:
        return None

    n = len(players)
    squad_offset = 0
    starter_offset = n
    captain_offset = 2 * n
    total_vars = 3 * n

    points = np.array(
        [float(p.get("total_points", 0) or 0) for p in players],
        dtype=float,
    )
    cost = np.array(
        [float(p.get("value", 50) or 50) for p in players],
        dtype=float,
    )

    c = np.zeros(total_vars)
    # milp minimizes.
    c[starter_offset:starter_offset+n] = -points
    c[captain_offset:captain_offset+n] = -points

    # Tiny preference for cheaper bench/squad when scoring is identical.
    c[squad_offset:squad_offset+n] += cost * 1e-7

    rows, lbs, ubs = [], [], []

    def add(coeff, lb, ub):
        rows.append(csr_matrix(np.asarray(coeff).reshape(1, -1)))
        lbs.append(lb)
        ubs.append(ub)

    # 15-man squad.
    coeff = np.zeros(total_vars)
    coeff[:n] = 1
    add(coeff, 15, 15)

    # Budget.
    coeff = np.zeros(total_vars)
    coeff[:n] = cost
    add(coeff, -np.inf, budget)

    # Exact squad positions.
    for pos_id, required in POS_SQUAD.items():
        mask = np.array(
            [1.0 if int(p.get("element_type")) == pos_id else 0.0 for p in players]
        )
        coeff = np.zeros(total_vars)
        coeff[:n] = mask
        add(coeff, required, required)

    # Max 3 per team.
    team_ids = sorted({str(p.get("team_id", p.get("team_name"))) for p in players})
    for team_id in team_ids:
        mask = np.array([
            1.0
            if str(p.get("team_id", p.get("team_name"))) == team_id
            else 0.0
            for p in players
        ])
        coeff = np.zeros(total_vars)
        coeff[:n] = mask
        add(coeff, 0, 3)

    # XI.
    coeff = np.zeros(total_vars)
    coeff[starter_offset:starter_offset+n] = 1
    add(coeff, 11, 11)

    for pos_id, lb, ub in [(1, 1, 1), (2, 3, 5), (3, 2, 5), (4, 1, 3)]:
        mask = np.array(
            [1.0 if int(p.get("element_type")) == pos_id else 0.0 for p in players]
        )
        coeff = np.zeros(total_vars)
        coeff[starter_offset:starter_offset+n] = mask
        add(coeff, lb, ub)

    # Exactly one captain.
    coeff = np.zeros(total_vars)
    coeff[captain_offset:captain_offset+n] = 1
    add(coeff, 1, 1)

    for i in range(n):
        # starter <= squad
        coeff = np.zeros(total_vars)
        coeff[starter_offset+i] = 1
        coeff[squad_offset+i] = -1
        add(coeff, -np.inf, 0)

        # captain <= starter
        coeff = np.zeros(total_vars)
        coeff[captain_offset+i] = 1
        coeff[starter_offset+i] = -1
        add(coeff, -np.inf, 0)

    constraints = LinearConstraint(
        sparse_vstack(rows, format="csr"),
        np.array(lbs),
        np.array(ubs),
    )

    res = milp(
        c=c,
        integrality=np.ones(total_vars),
        bounds=Bounds(np.zeros(total_vars), np.ones(total_vars)),
        constraints=constraints,
        options={"time_limit": 20},
    )

    if not res.success or res.x is None:
        return None

    squad_idx = np.where(res.x[:n] > 0.5)[0]
    xi_idx = np.where(res.x[starter_offset:starter_offset+n] > 0.5)[0]
    cap_idx = np.where(res.x[captain_offset:captain_offset+n] > 0.5)[0]

    squad = [players[i] for i in squad_idx]
    xi = [players[i] for i in xi_idx]
    bench = [p for p in squad if p not in xi]
    captain = players[int(cap_idx[0])] if len(cap_idx) else None

    base = sum(float(p.get("total_points", 0) or 0) for p in xi)
    cap_pts = float(captain.get("total_points", 0) or 0) if captain else 0.0

    def formation():
        counts = Counter(POS_MAP.get(int(p.get("element_type")), "MID") for p in xi)
        return f"{counts.get('DEF',0)}-{counts.get('MID',0)}-{counts.get('FWD',0)}"

    return {
        "squad": squad,
        "starting_xi": xi,
        "bench": bench,
        "captain": captain,
        "base_points": base,
        "captain_adjusted_points": base + cap_pts,
        "formation": formation(),
        "cost": sum(float(p.get("value", 0) or 0) for p in squad) / 10.0,
    }


def player_table(players, captain_id=None, predicted_lookup=None):
    predicted_lookup = predicted_lookup or {}
    rows = []
    for p in players:
        pid = str(p.get("id"))
        rows.append({
            "Role": "C" if captain_id is not None and pid == str(captain_id) else "",
            "Player": p.get("web_name", ""),
            "Pos": p.get("position", POS_MAP.get(p.get("element_type"), "MID")),
            "Team": p.get("team_name", ""),
            "Price": f"£{float(p.get('value', p.get('now_cost', 0)) or 0)/10.0:.1f}M",
            "Predicted xP": (
                round(float(predicted_lookup[pid]), 2)
                if pid in predicted_lookup else "—"
            ),
            "Actual pts": int(p.get("total_points", 0) or 0),
        })
    return pd.DataFrame(rows)



@st.cache_data(ttl=300)
def load_official_fpl_results():
    """Authoritative completed scorelines from the official FPL API."""
    try:
        boot = requests.get(
            "https://fantasy.premierleague.com/api/bootstrap-static/",
            timeout=(10, 30),
        )
        boot.raise_for_status()
        team_map = {
            int(t["id"]): str(t.get("name", ""))
            for t in boot.json().get("teams", [])
            if t.get("id") is not None
        }

        resp = requests.get(
            "https://fantasy.premierleague.com/api/fixtures/",
            timeout=(10, 30),
        )
        resp.raise_for_status()
        fixtures = resp.json()
    except Exception:
        return {}

    results = {}
    for f in fixtures if isinstance(fixtures, list) else []:
        event = f.get("event")
        hg = f.get("team_h_score")
        ag = f.get("team_a_score")
        if event is None or hg is None or ag is None:
            continue

        finished = bool(f.get("finished", False))
        provisional = bool(f.get("finished_provisional", False))
        started = bool(f.get("started", False))
        try:
            mins = float(f.get("minutes", 0) or 0)
        except Exception:
            mins = 0.0

        if not (finished or provisional or (started and mins >= 90.0)):
            continue

        home = team_map.get(f.get("team_h"), "")
        away = team_map.get(f.get("team_a"), "")
        if not home or not away:
            continue

        results[(int(event), team_key(home), team_key(away))] = {
            "home_team": home,
            "away_team": away,
            "home_goals": int(hg),
            "away_goals": int(ag),
            "score": f"{int(hg)}-{int(ag)}",
            "finished": finished,
            "finished_provisional": provisional,
            "started": started,
            "minutes": mins,
        }

    return results


def team_key(value):
    value = str(value or "").strip().lower()
    aliases = {
        "manchester city": "man city",
        "manchester united": "man utd",
        "tottenham hotspur": "spurs",
        "nottingham forest": "nott'm forest",
        "brighton and hove albion": "brighton",
        "newcastle united": "newcastle",
        "leeds united": "leeds",
    }
    return aliases.get(value, value)


def resolve_fixture_actual(gw, home, away, local_actual=None):
    actual = official_fixture_results.get(
        (int(gw), team_key(home), team_key(away))
    )
    if actual:
        return actual

    local_actual = local_actual or {}
    if (
        isinstance(local_actual, dict)
        and local_actual.get("home_goals") is not None
        and local_actual.get("away_goals") is not None
    ):
        return local_actual

    return {}


def load_current_fixture_predictions():
    """Exact current fixture rows used by app.py."""
    raw = load_json("fpl_fixture_predictions.json", [])
    if isinstance(raw, dict):
        raw = raw.get("predictions", raw.get("fixtures", []))

    mapping = {}
    if isinstance(raw, list):
        for row in raw:
            if not isinstance(row, dict):
                continue
            event = row.get("event")
            home = row.get("home_team")
            away = row.get("away_team")
            if event is None or not home or not away:
                continue
            mapping[(int(event), team_key(home), team_key(away))] = row
    return mapping


def latest_fixture_prediction(record):
    reruns = record.get("prediction_reruns") or []
    if isinstance(reruns, list):
        for item in reversed(reruns):
            if isinstance(item, dict):
                return item
    pred = record.get("prediction") or {}
    return pred if isinstance(pred, dict) else {}


def gameweek_is_complete(gw, fixture_history):
    records = fixture_history.get(str(gw), {}) or {}
    if not isinstance(records, dict) or not records:
        return False

    total = 0
    done = 0
    for record in records.values():
        if not isinstance(record, dict):
            continue
        total += 1
        pred = record.get("prediction") or {}
        home = record.get("home_team", pred.get("home_team"))
        away = record.get("away_team", pred.get("away_team"))
        if resolve_fixture_actual(
            gw, home, away, record.get("actual") or {}
        ):
            done += 1

    return total > 0 and done == total


def choose_history_snapshot(container, completed):
    """
    Completed GW -> canonical pre-deadline audit snapshot.
    Live/upcoming GW -> latest snapshot, so History agrees with the current app.
    """
    if not isinstance(container, dict):
        return None, "missing"

    if completed:
        snap = container.get("canonical") or container.get("latest")
        return snap, "canonical" if container.get("canonical") else "latest"

    snap = container.get("latest") or container.get("canonical")
    return snap, "latest" if container.get("latest") else "canonical"


def player_snapshot_rows(snapshot):
    if not isinstance(snapshot, dict):
        return []
    players = snapshot.get("players", {}) or {}
    if isinstance(players, dict):
        return [p for p in players.values() if isinstance(p, dict)]
    if isinstance(players, list):
        return [p for p in players if isinstance(p, dict)]
    return []


st.markdown("## 📚 Model Prediction History")
st.caption(
    "A permanent audit of what the model recommended before each deadline, "
    "how that exact XI actually scored, and the perfect-hindsight best legal team."
)

pred_history = load_json("fpl_prediction_history.json", {})
player_pred_history = load_json("player_prediction_history.json", {})
actual_history = load_json("fpl_actual_history_26_27.json", {})
fixture_history = load_json("fixture_prediction_history.json", {})
official_fixture_results = load_official_fpl_results()
current_fixture_predictions = load_current_fixture_predictions()

pred_gws = {int(k) for k in pred_history.keys() if str(k).isdigit()}
player_pred_gws = {int(k) for k in player_pred_history.keys() if str(k).isdigit()}
actual_gws = {int(k) for k in actual_history.keys() if str(k).isdigit()}
all_gws = sorted(pred_gws | player_pred_gws | actual_gws)

if not all_gws:
    st.info(
        "No archived Gameweeks yet. Generate an unlocked single-GW team on the "
        "Team page to save the model prediction. After matches, run "
        "`python fetch_fpl_data.py` to archive actual FPL points."
    )
    st.stop()

selected_gw = st.selectbox(
    "Gameweek",
    all_gws,
    index=len(all_gws)-1,
    format_func=lambda x: f"Gameweek {x}",
)

gw_complete = gameweek_is_complete(selected_gw, fixture_history)

snapshot_container = pred_history.get(str(selected_gw), {})
snapshot, team_snapshot_kind = choose_history_snapshot(
    snapshot_container,
    gw_complete,
)

player_snapshot_container = player_pred_history.get(str(selected_gw), {})
player_snapshot, player_snapshot_kind = choose_history_snapshot(
    player_snapshot_container,
    gw_complete,
)

actual_rows = actual_rows_for_gw(actual_history, selected_gw)

st.divider()

if snapshot:
    st.markdown(f"### 🤖 Model prediction — GW{selected_gw}")
    st.caption(
        f"Snapshot: **{team_snapshot_kind}** — "
        + ("Gameweek complete; showing frozen pre-deadline audit." if gw_complete else "Gameweek not complete; showing latest current model run.")
    )

    predicted_lookup = {
        str(p.get("id")): float(p.get("predicted_xp", 0) or 0)
        for p in snapshot.get("squad", [])
    }

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Formation", snapshot.get("formation", "N/A"))
    c2.metric("Predicted base XI", f"{float(snapshot.get('base_xi_xp', 0)):.2f} xP")
    c3.metric(
        "Predicted incl. captain",
        f"{float(snapshot.get('captain_adjusted_xp', 0)):.2f} xP",
    )
    c4.metric("Captain", snapshot.get("captain_name") or "N/A")

    if actual_rows:
        actual_base, actual_captain, comparison_rows = snapshot_actual_score(
            snapshot,
            actual_rows,
        )

        st.markdown("### ✅ What that exact predicted team actually scored")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Actual base XI", f"{actual_base:.0f} pts")
        a2.metric("Actual incl. captain", f"{actual_captain:.0f} pts")
        a3.metric(
            "Prediction error",
            f"{actual_captain - float(snapshot.get('captain_adjusted_xp', 0)):+.2f}",
            help="Actual captain-adjusted points minus predicted captain-adjusted xP.",
        )
        a4.metric(
            "Captain actual",
            f"{next((r['Actual points'] for r in comparison_rows if r['Captain']=='C'), 0)} pts",
        )

        render_neo_table(
            pd.DataFrame(comparison_rows),
            max_height=520,
        )
    else:
        st.info(
            "Actual GW points are not archived yet. After this Gameweek has data "
            "in the FPL API, run `python fetch_fpl_data.py`."
        )
else:
    st.warning(
        f"No Team-model snapshot was archived for GW{selected_gw}. "
        "The History page can still show the perfect-hindsight team if actual data exists."
    )

# ==============================================================================
# ALL-PLAYER PREDICTION SNAPSHOT
# ==============================================================================
if player_snapshot:
    st.divider()
    st.markdown(f"### 📊 All-player prediction audit — GW{selected_gw}")
    st.caption(
        f"Player snapshot: **{player_snapshot_kind}**. "
        + (
            "This is frozen pre-deadline data because the Gameweek is complete."
            if gw_complete
            else "This is the latest prediction snapshot and should match the current App page."
        )
    )

    actual_by_id = actual_lookup(actual_rows)
    player_rows = []

    for p in player_snapshot_rows(player_snapshot):
        pid = str(p.get("id"))
        actual = actual_by_id.get(pid)
        pred_xp = float(p.get("predicted_xp", 0) or 0)

        # QoL ordering: prediction and actual sit side-by-side for each metric
        # so model accuracy can be visually audited without scanning across the
        # whole table.
        row = {
            "Player": p.get("web_name", ""),
            "Pos": p.get("position", POS_MAP.get(p.get("element_type"), "")),
            "Team": p.get("team_name", ""),

            "Pred xP": round(pred_xp, 2),
            "Actual pts": "—",
            "xP error": "—",

            "Pred xG": p.get("predicted_xg"),
            "Actual xG": "—",

            "Pred xA": p.get("predicted_xa"),
            "Actual xA": "—",

            "Pred xDC": p.get("predicted_xdc"),

            "Expected mins": p.get("expected_minutes"),
            "Actual mins": "—",

            "Availability": p.get("availability_label", ""),
        }

        if actual is not None:
            actual_pts = float(actual.get("total_points", 0) or 0)
            row.update({
                "Actual pts": int(actual_pts),
                "xP error": round(pred_xp - actual_pts, 2),
                "Actual xG": actual.get("expected_goals"),
                "Actual xA": actual.get("expected_assists"),
                "Actual mins": int(actual.get("minutes", 0) or 0),
            })

        player_rows.append(row)

    audit_df = pd.DataFrame(player_rows)
    if not audit_df.empty:
        if actual_rows:
            matched = audit_df[audit_df["Actual pts"] != "—"].copy()
            if not matched.empty:
                numeric_err = pd.to_numeric(matched["xP error"], errors="coerce").dropna()
                if not numeric_err.empty:
                    a1, a2, a3 = st.columns(3)
                    a1.metric("Players matched", f"{len(matched)}/{len(audit_df)}")
                    a2.metric("Player xP MAE", f"{numeric_err.abs().mean():.2f}")
                    a3.metric("Player xP bias", f"{numeric_err.mean():+.2f}")

        render_neo_table(
            audit_df.sort_values("Pred xP", ascending=False),
            max_height=600,
        )


if actual_rows:
    st.divider()
    st.markdown(f"### 🥇 Best possible legal team — GW{selected_gw}")
    st.caption(
        "Perfect hindsight using the actual FPL points from that Gameweek: £100m "
        "budget, 2 GKP / 5 DEF / 5 MID / 3 FWD, max 3 per club, legal XI, normal captaincy, no chip."
    )

    best = optimize_best_possible_actual_team(actual_rows)

    if best:
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Formation", best["formation"])
        b2.metric("Base XI points", f"{best['base_points']:.0f}")
        b3.metric("With captain", f"{best['captain_adjusted_points']:.0f}")
        b4.metric("Squad cost", f"£{best['cost']:.1f}M")

        captain = best.get("captain")
        if captain:
            st.success(
                f"Best captain: **{captain.get('web_name')}** — "
                f"{int(captain.get('total_points', 0) or 0)} actual points "
                f"({int(captain.get('total_points', 0) or 0) * 2} with captaincy)."
            )

        model_actual = None
        if snapshot:
            _, model_actual, _ = snapshot_actual_score(snapshot, actual_rows)

        if model_actual is not None and best["captain_adjusted_points"] > 0:
            efficiency = 100.0 * model_actual / best["captain_adjusted_points"]
            gap = best["captain_adjusted_points"] - model_actual

            c1, c2 = st.columns(2)
            c1.metric(
                "Model vs perfect score",
                f"{efficiency:.1f}%",
            )
            c2.metric(
                "Points left vs hindsight optimum",
                f"{gap:.0f} pts",
            )

        st.markdown("#### Perfect-hindsight starting XI")
        best_cap_id = best["captain"].get("id") if best.get("captain") else None
        render_neo_table(
            player_table(best["starting_xi"], captain_id=best_cap_id),
            max_height=440,
            compact=True,
        )

        with st.expander("Perfect-hindsight bench", expanded=False):
            render_neo_table(
                player_table(best["bench"]),
                max_height=320,
                compact=True,
            )
    else:
        st.warning("Could not solve a legal best-possible squad from the archived actual data.")


# ==============================================================================
# FIXTURE / SCORELINE MODEL HISTORY
# ==============================================================================
if fixture_history:
    st.divider()
    st.markdown("## ⚽ Fixture Prediction History")
    st.caption(
        "Actual scores come directly from the official FPL API. For an unfinished "
        "Gameweek, predictions come from the same live `fpl_fixture_predictions.json` "
        "used by the main App; once the Gameweek is fully complete, History freezes "
        "to the canonical pre-deadline prediction."
    )

    fixture_gws = sorted(
        int(k) for k in fixture_history.keys() if str(k).isdigit()
    )

    fixture_gw = st.selectbox(
        "Fixture history Gameweek",
        fixture_gws,
        index=len(fixture_gws) - 1,
        format_func=lambda x: f"Gameweek {x}",
        key="fixture_history_gw",
    )

    fixture_records = fixture_history.get(str(fixture_gw), {}) or {}
    gw_complete = gameweek_is_complete(fixture_gw, fixture_history)

    st.caption(
        "Snapshot mode: **CANONICAL PRE-DEADLINE**"
        if gw_complete
        else "Snapshot mode: **LIVE/LATEST — synced with App where available**"
    )

    rows = []
    exact_hits = 0
    outcome_hits = 0
    completed = 0
    total_goal_abs_error = []
    goal_diff_abs_error = []

    for _, record in fixture_records.items():
        if not isinstance(record, dict):
            continue

        canonical = record.get("prediction") or {}
        home = record.get("home_team", canonical.get("home_team", "Home"))
        away = record.get("away_team", canonical.get("away_team", "Away"))

        if gw_complete:
            pred = canonical
            pred_source = "Canonical"
        else:
            pred = current_fixture_predictions.get(
                (int(fixture_gw), team_key(home), team_key(away))
            )
            if isinstance(pred, dict):
                pred_source = "Current App"
            else:
                pred = latest_fixture_prediction(record)
                pred_source = "Latest archive"

        actual = resolve_fixture_actual(
            fixture_gw,
            home,
            away,
            record.get("actual") or {},
        )

        pred_score = str(pred.get("final_predicted_score", "—"))
        actual_score = str(actual.get("score", "Pending")) if actual else "Pending"

        exact = None
        outcome_correct = None
        total_err = None
        diff_err = None

        if actual and pred_score not in {"", "—", "None"}:
            try:
                ph, pa = [int(x.strip()) for x in pred_score.split("-", 1)]
                ah = int(actual["home_goals"])
                aa = int(actual["away_goals"])

                exact = (ph == ah and pa == aa)

                def _outcome(h, a):
                    return "H" if h > a else ("A" if h < a else "D")

                outcome_correct = _outcome(ph, pa) == _outcome(ah, aa)
                total_err = abs((ph + pa) - (ah + aa))
                diff_err = abs((ph - pa) - (ah - aa))

                completed += 1
                exact_hits += int(exact)
                outcome_hits += int(outcome_correct)
                total_goal_abs_error.append(total_err)
                goal_diff_abs_error.append(diff_err)
            except Exception:
                pass

        phxg = pred.get("predicted_home_xg")
        paxg = pred.get("predicted_away_xg")
        pred_xg_display = (
            "—"
            if phxg is None or paxg is None
            else f"{float(phxg):.2f} - {float(paxg):.2f}"
        )

        def optional(value):
            return "—" if value is None else value

        rows.append({
            "Fixture": f"{home} vs {away}",
            "Prediction source": pred_source,
            "Predicted score": pred_score,
            "Actual score": actual_score,
            "Pred xG": pred_xg_display,
            "Exact score %": optional(pred.get("final_confidence")),
            "Displayed confidence %": optional(
                pred.get("display_outcome_confidence")
            ),
            "H win %": optional(pred.get("home_win_prob")),
            "Draw %": optional(pred.get("draw_prob")),
            "A win %": optional(pred.get("away_win_prob")),
            "Exact": "✅" if exact is True else ("❌" if exact is False else "—"),
            "Outcome": (
                "✅" if outcome_correct is True
                else ("❌" if outcome_correct is False else "—")
            ),
            "Total-goal error": total_err if total_err is not None else "—",
            "Goal-diff error": diff_err if diff_err is not None else "—",
        })

    if completed:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Exact score accuracy",
            f"{100.0 * exact_hits / completed:.1f}%",
            delta=f"{exact_hits}/{completed}",
            delta_color="off",
        )
        c2.metric(
            "Outcome accuracy",
            f"{100.0 * outcome_hits / completed:.1f}%",
            delta=f"{outcome_hits}/{completed}",
            delta_color="off",
        )
        c3.metric(
            "Avg total-goal error",
            f"{sum(total_goal_abs_error) / len(total_goal_abs_error):.2f}",
        )
        c4.metric(
            "Avg goal-diff error",
            f"{sum(goal_diff_abs_error) / len(goal_diff_abs_error):.2f}",
        )

    if rows:
        render_neo_table(
            pd.DataFrame(rows),
            max_height=560,
        )

    # Season-to-date probability audit: canonical predictions only.
    season_pred = []
    for gw_key, gw_records in fixture_history.items():
        if not str(gw_key).isdigit():
            continue

        for _, record in (gw_records or {}).items():
            if not isinstance(record, dict):
                continue

            pred = record.get("prediction") or {}
            home = record.get("home_team", pred.get("home_team"))
            away = record.get("away_team", pred.get("away_team"))

            actual = resolve_fixture_actual(
                int(gw_key),
                home,
                away,
                record.get("actual") or {},
            )

            if not pred or not actual:
                continue

            raw_probs = [
                pred.get("home_win_prob"),
                pred.get("draw_prob"),
                pred.get("away_win_prob"),
            ]
            if any(v is None for v in raw_probs):
                continue

            ah = int(actual["home_goals"])
            aa = int(actual["away_goals"])
            actual_outcome = "H" if ah > aa else ("A" if ah < aa else "D")

            probs = {
                "H": float(raw_probs[0]) / 100.0,
                "D": float(raw_probs[1]) / 100.0,
                "A": float(raw_probs[2]) / 100.0,
            }
            predicted_outcome = max(probs, key=probs.get)

            season_pred.append({
                "actual_outcome": actual_outcome,
                "predicted_outcome": predicted_outcome,
                **probs,
            })

    if season_pred:
        correct = sum(
            r["actual_outcome"] == r["predicted_outcome"]
            for r in season_pred
        )
        n = len(season_pred)
        brier_values = []

        for r in season_pred:
            targets = {
                "H": 1.0 if r["actual_outcome"] == "H" else 0.0,
                "D": 1.0 if r["actual_outcome"] == "D" else 0.0,
                "A": 1.0 if r["actual_outcome"] == "A" else 0.0,
            }
            brier_values.append(
                sum((r[k] - targets[k]) ** 2 for k in ("H", "D", "A")) / 3.0
            )

        st.markdown("#### Season-to-date fixture model audit")
        s1, s2 = st.columns(2)
        s1.metric(
            "Most-likely outcome accuracy",
            f"{100.0 * correct / n:.1f}%",
            delta=f"{correct}/{n} completed fixtures",
            delta_color="off",
        )
        s2.metric(
            "1X2 Brier score",
            f"{sum(brier_values) / len(brier_values):.3f}",
            help="Lower is better. Uses canonical pre-deadline probabilities only.",
        )

st.divider()
st.caption(
    "History files: `fpl_prediction_history.json` stores Team snapshots; "
    "`player_prediction_history.json` stores all-player prediction snapshots; "
    "`fpl_actual_history_26_27.json` stores official per-GW player outcomes; "
    "`fixture_prediction_history.json` stores fixture predictions and official scorelines."
)
