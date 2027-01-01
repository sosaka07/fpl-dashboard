"""Post-selection improvements that leave the planned starters intact."""
from collections import Counter


def refine_bench(route, starting, pool, lineup, xp, cost, minutes, ft_cap):
    route = [dict(s, transfers=[dict(t) for t in s["transfers"]]) for s in route]
    used = {p["id"] for p in starting}
    used.update(p["id"] for s in route for p in s["squad"])

    def signature(squad, gw):
        result = lineup(squad, gw, [gw])
        return frozenset(p["id"] for p in result["xi"]), result["captain"]["id"]

    original = [signature(s["squad"], s["gw"]) for s in route]

    def price(p):
        return round(cost(p) * 10)

    def replace(squad, old, new):
        return [new if p["id"] == old["id"] else p for p in squad]

    def alternative(i, old, funding=False):
        tail = route[i:]
        if any(old["id"] in xi or not any(p["id"] == old["id"] for p in s["squad"])
               for s, (xi, _) in zip(tail, original[i:])):
            return None
        limit = price(old) + (-1 if funding else min(round(s["bank_after"] * 10) for s in tail))

        def total(p):
            return sum(xp(p, s["gw"]) for s in tail)

        baseline = total(old)
        options = []
        for p in pool:
            if (p["element_type"] != old["element_type"] or p["id"] in used
                    or p.get("status") != "a" or minutes(p) < 60 or not 0 < price(p) <= limit):
                continue
            gain = total(p) - baseline
            if gain > 1e-8 and (not funding or all(xp(p, s["gw"]) > 0 for s in tail)):
                options.append((gain, p))
        for gain, p in sorted(options, key=lambda pair: (-pair[0], price(pair[1]), pair[1]["id"])):
            for j, s in enumerate(tail, i):
                squad = replace(s["squad"], old, p)
                clubs = Counter(q.get("team_id") or q["team_name"] for q in squad)
                if max(clubs.values()) > 3 or signature(squad, s["gw"]) != original[j]:
                    break
            else:
                return p, price(old) - price(p), gain
        return None

    for i, step in enumerate(route):
        for move in step["transfers"]:
            if move.get("paid"):
                continue
            old = move["in"]
            choice = alternative(i, old)
            if not choice:
                continue
            new, savings, _ = choice
            used.add(new["id"])
            move["in"] = new
            step["description"] = " | ".join(
                f"{t['out']['web_name']} \u2192 {t['in']['web_name']}" + (" (-4)" if t.get("paid") else "")
                for t in step["transfers"])
            for j, s in enumerate(route[i:], i):
                s["squad"] = replace(s["squad"], old, new)
                s["bank_after"] = round(s["bank_after"] + savings / 10, 1)
                if j > i:
                    s["bank_before"] = round(s["bank_before"] + savings / 10, 1)

    # An owned keeper requires a separate transfer. Quote it without consuming
    # the FT or counting the potential savings in the selected route.
    sellers = {t["out"]["id"] for s in route for t in s["transfers"]}
    keepers = [p for p in starting if p["element_type"] == 1 and p["id"] not in sellers]
    for i, step in enumerate(route[:-1]):
        for keeper in keepers:
            choice = alternative(i, keeper, funding=True)
            if not choice:
                continue
            new, savings, gain = choice
            warning = "Uses one spare free transfer."
            for s in route[i:]:
                if s["ft_remaining_after_moves"] < 1:
                    warning = f"Requires changing the plan or taking an extra hit by GW{s['gw']}."
                    break
                if s["ft_remaining_after_moves"] >= ft_cap:
                    break
            route[0]["keeper_funding"] = (
                f"Optional keeper move outside this route from GW{step['gw']} "
                f"**{keeper['web_name']} \u2192 {new['web_name']}** frees \u00a3{savings/10:.1f}m "
                f"(\u00a3{step['bank_after'] + savings/10:.1f}m available after planned moves that week). "
                f"Bench cover improves by {gain:.2f} xP through GW{route[-1]['gw']}. "
                f"Starting XI and captain stay the same. {warning}"
            )
            return route
    return route
