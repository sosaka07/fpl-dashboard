"""Public FPL prices in integer tenths of a million."""
import requests


def selling_price(bought, market):
    return market - (max(0, market - bought) + 1) // 2


def load_prices(api, entry, ids, gw, started, history):
    def fetch(path):
        try:
            response = requests.get(f"{api}/{path}/", timeout=6)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError):
            return None

    data = fetch("bootstrap-static") or {}
    market = {str(p["id"]): p["now_cost"] for p in data.get("elements", [])}
    moves = fetch(f"entry/{entry}/transfers")
    purchases = {}
    estimates = set()
    if history and isinstance(moves, list):
        temporary = {c["event"] for c in history.get("chips", []) if c["name"] == "freehit"}
        owned = set(map(str, ids))
        for move in sorted(moves, key=lambda m: (m["event"], m["time"])):
            if move["event"] <= gw and move["event"] not in temporary:
                pid = str(move["element_in"])
                if pid in owned and move.get("element_in_cost"):
                    purchases[pid] = move["element_in_cost"]
        # Initial selections have no transfer record. Late entrants may have
        # bought before their first deadline, so flag deadline prices for review.
        for p in data.get("elements", []):
            pid = str(p["id"])
            if pid not in owned or pid in purchases:
                continue
            if gw in temporary:
                continue
            if started == 1 and p.get("cost_change_start") is not None:
                purchases[pid] = market[pid] - p["cost_change_start"]
            elif started:
                summary = fetch(f"element-summary/{pid}") or {}
                price = next((r.get("value") for r in summary.get("history", [])
                              if r["round"] == started), None)
                if price:
                    purchases[pid] = price
                    estimates.add(pid)
    return dict(market=market, purchases=purchases, estimates=sorted(estimates))
