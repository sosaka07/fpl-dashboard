"""Infer a pre-match score grid from same-book total and handicap pairs."""

from datetime import timedelta
import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import poisson

from models.fixture_strength import hda, score_grid
from odds_calibration import asian_bet_profit
from utils.prediction_archive import utc_time


def _timely(stamp, cutoff, kickoff):
    return stamp is not None and cutoff - timedelta(days=7) <= stamp <= cutoff and stamp < kickoff


def fair_probabilities(prices, method="proportional"):
    """Normalize one complete market of decimal odds, with no cross-book mixing."""
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 1 or len(prices) < 2 or not np.isfinite(prices).all() or min(prices) <= 1:
        raise ValueError("Expected complete decimal odds greater than one")
    implied = 1 / prices
    total = implied.sum()
    if method == "proportional":
        return implied / total
    if method == "power":
        upper = math.log(2 * len(prices)) / math.log(float(min(prices)))
        exponent = brentq(lambda k: sum(implied ** k) - 1, 0, upper)
        return implied ** exponent
    if method == "shin":
        if total < 1 - 1e-12:
            raise ValueError("Shin requires a nonnegative overround")
        if total <= 1 + 1e-12:
            return implied / total
        scaled = implied ** 2 / total

        def probabilities(z):
            return 2 * scaled / (np.sqrt(z * z + 4 * (1 - z) * scaled) + z)

        return probabilities(brentq(lambda z: probabilities(z).sum() - 1, 0, 1))
    raise ValueError(f"Unknown normalization: {method}")


def _pairs(lines, first_name, second_name, *, handicap=False):
    grouped = {}
    for row in lines or ():
        try:
            name = str(row["name"]).strip().casefold()
            point, price = float(row["point"]), float(row["price"])
        except (KeyError, TypeError, ValueError):
            continue
        if name not in (first_name, second_name) or not math.isfinite(point) or not math.isfinite(price):
            continue
        if price <= 1 or abs(point) > 12 or not (point * 4).is_integer():
            continue
        key = -point if handicap and name == second_name else point
        grouped.setdefault(key, {})[name] = price
    pairs = [(point, odds[first_name], odds[second_name])
             for point, odds in grouped.items() if first_name in odds and second_name in odds]
    return sorted(pairs, key=lambda p: (abs(math.log(p[1] / p[2])), p[0]))


def fit_goal_lines(total, spread):
    """Fit total intensity, then the home share, from fair settlement equations.

    Quarter lines split the stake in half. Integer pushes carry zero return.
    Thus the fair equation is zero expected return, also for pushable lines.
    """
    total_line, over, under = total
    home_line, home, away = spread
    over_fair = fair_probabilities([over, under])[0]
    home_fair = fair_probabilities([home, away])[0]
    total_payoff = [asian_bet_profit(g, total_line, 1 / over_fair, "over") for g in range(41)]
    total_rate = brentq(lambda rate: poisson.pmf(np.arange(41), rate) @ total_payoff, 0.2, 8)

    goals = np.arange(21)
    margins = goals[:, None] - goals
    margin_payoff = np.array([asian_bet_profit(int(m), home_line, 1 / home_fair, "team")
                             for m in range(-20, 21)])
    payoff = margin_payoff[margins + 20]
    home_rate = brentq(
        lambda rate: np.sum(score_grid(rate, total_rate - rate, max_goals=20) * payoff),
        0.03, total_rate - 0.03,
    )
    return float(home_rate), float(total_rate - home_rate)


def market_reference(record, cutoff):
    """Use timely same-source pairs and independently check the withheld winner market."""
    cutoff = utc_time(cutoff)
    kickoff = utc_time(record.get("kickoff_time"))
    if cutoff is None or kickoff is None or cutoff >= kickoff:
        return {"status": "outside_pre_match_window"}

    home = str(record.get("fixture_market_home_name") or record.get("home_team", "")).strip().casefold()
    away = str(record.get("fixture_market_away_name") or record.get("away_team", "")).strip().casefold()
    books = record.get("fixture_market_bookmaker_inputs") or record.get("bookmaker_breakdown") or ()
    books_by_key = {}
    for book in books:
        if not isinstance(book, dict):
            continue
        key = str(book.get("key") or book.get("title") or "")
        updated = utc_time(book.get("last_update")) or utc_time(book.get("h2h_last_update"))
        if not key or key.startswith("betfair_ex") or updated is None:
            continue
        if not _timely(updated, cutoff, kickoff):
            continue
        previous = books_by_key.get(key)
        if previous is None or updated > previous[0]:
            books_by_key[key] = updated, book

    fits = []
    winner_quotes = []
    for key, (updated, book) in books_by_key.items():
        raw = book.get("raw_h2h_odds") or {}
        prices = {str(name).strip().casefold(): value for name, value in raw.items()}
        winner_prices = [prices.get(name) for name in (home, "draw", away)]
        if _timely(utc_time(book.get("h2h_last_update")) or updated, cutoff, kickoff):
            try:
                winner_quotes.append(fair_probabilities(winner_prices))
            except (TypeError, ValueError):
                pass
        total_stamp = utc_time(book.get("totals_last_update")) or updated
        spread_stamp = utc_time(book.get("spreads_last_update")) or updated
        if not _timely(total_stamp, cutoff, kickoff) or not _timely(spread_stamp, cutoff, kickoff):
            continue
        totals = _pairs(book.get("totals_lines"), "over", "under")
        spreads = _pairs(book.get("spreads_lines"), home, away, handicap=True)
        if not totals or not spreads:
            continue
        total, spread = totals[0], spreads[0]
        try:
            rates = fit_goal_lines(total, spread)
        except ValueError:
            continue
        fits.append({
            "book": key, "updated_at_utc": min(total_stamp, spread_stamp).isoformat(), "rates": list(rates),
            "total": list(total), "home_handicap": list(spread),
            "total_overround": 1 / total[1] + 1 / total[2] - 1,
            "handicap_overround": 1 / spread[1] + 1 / spread[2] - 1,
        })
    if not fits:
        return {"status": "no_paired_goal_lines"}
    rates = np.median([fit["rates"] for fit in fits], axis=0)
    implied = hda(score_grid(*rates))
    winner = np.median(winner_quotes, axis=0) if winner_quotes else None
    if winner is not None:
        winner /= winner.sum()
    winner_gap = float(np.max(abs(implied - winner))) if winner is not None else None
    rate_spread = float(np.max(np.ptp([fit["rates"] for fit in fits], axis=0)))
    return {
        "status": "fitted", "rates": rates.tolist(), "sources": fits,
        "goal_lines_1x2": implied.tolist(), "held_out_1x2": winner.tolist() if winner is not None else None,
        "max_1x2_gap": winner_gap, "max_book_rate_spread": rate_spread,
    }


def blend_reference(football_grid, reference, *, rate_weight, freshness):
    """Use one bounded market weight for the entire grid."""
    gap = reference["max_1x2_gap"]
    cross_check = 0.5 if gap is None else float(np.clip((0.20 - gap) / 0.10, 0, 1))
    dispersion = reference["max_book_rate_spread"]
    agreement = float(np.clip(1.5 - dispersion, 0, 1))
    coverage = 1.0 if len(reference["sources"]) > 1 else 0.5
    weight = min(0.35, rate_weight) * freshness * cross_check * agreement * coverage
    grid = score_grid(*reference["rates"], max_goals=football_grid.shape[0] - 1)
    return (1 - weight) * football_grid + weight * grid, weight
