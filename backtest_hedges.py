import argparse
import csv
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from functools import partial
from itertools import groupby
from math import exp, isfinite, sqrt
from statistics import mean, pvariance, stdev

from contract_terms_and_assumptions import (
    ANNUAL_RATE,
    CONTRACTS,
    RISK_AVERSION,
    SESSIONS,
    START_LEVEL,
    TRADING_FEE,
)
from hedge_and_exercise_rules import (
    State,
    adaptive_delta_band,
    delta_band,
    fixed_short,
    hold_to_expiry,
    minimum_variance_band,
    unhedged,
)
from pricing import PutModel, SESSIONS_PER_YEAR


@dataclass(frozen=True)
class Bar:
    date: date
    close: float
    distribution: float = 0.0
    rate: float = ANNUAL_RATE  # Annual cash rate from this close to the next.


@dataclass(frozen=True)
class Result:
    pnl: float  # W, in trade-date dollars
    fees: float  # C, total dollars paid on trade dates
    end_date: date
    reason: str


def backtest(bars, contract, strategy, *, exercise=hold_to_expiry, fee=TRADING_FEE):
    """Replay one contract. The first close is inception and the last is maturity."""
    if len(bars) < 2:
        raise ValueError("A contract needs an opening close and at least one later close")

    cash = contract.premium
    position = fees = log_growth = 0.0
    levels = []
    for day, bar in enumerate(bars):
        level = START_LEVEL * bar.close / bars[0].close
        levels.append(level)
        remaining = len(bars) - day - 1
        state = State(bar.date, tuple(levels), remaining, contract)
        if day:
            previous = bars[day - 1]
            interest = previous.rate * (bar.date - previous.date).days / 365
            log_growth += interest
            cash *= exp(interest)
            cash += position * START_LEVEL * bar.distribution / bars[0].close

        reason = None
        if day and level >= contract.barrier:
            reason = "knock-out"
        elif remaining == 0:
            reason = "expiry"
        elif day and exercise(state):
            reason = "exercise"

        target = 0.0 if reason else strategy(state, position)
        trade_value = (target - position) * level
        cost = fee * abs(trade_value)
        cash -= trade_value + cost
        fees += cost
        position = target

        if reason:
            if reason != "knock-out":
                cash -= max(contract.strike - level, 0.0)
            # After settlement the account holds only cash, so discount at settlement.
            return Result(cash * exp(-log_growth), fees, bar.date, reason)


def summarize(results, contract, risk_aversion=RISK_AVERSION):
    profits = [r.pnl for r in results]
    variance = pvariance(profits)
    avg = mean(profits)
    score = avg - risk_aversion * variance / 2
    return {
        "mean fees": mean(r.fees for r in results),
        "mean P&L": avg,
        "SD P&L": sqrt(variance),
        "score": score,
        "required premium": contract.premium - score,
    }


def print_summary(name, results, contract):
    metrics = summarize(results, contract)
    print(name, " | ".join(f"{k} {v:.4f}" for k, v in metrics.items()))


def years_before(day, years):
    year = day.year - years
    return day.replace(year=year, day=min(day.day, monthrange(year, day.month)[1]))


def calibration(history):
    """Estimate the model using only bars through the preceding year's final close."""
    last = history[-1]
    vol_start = years_before(last.date, 5)
    yield_start = years_before(last.date, 1)
    if history[0].date > vol_start:
        return None
    returns = [
        (bar.close + bar.distribution) / prev.close - 1
        for prev, bar in zip(history, history[1:]) if bar.date > vol_start
    ]
    if len(returns) < 2:
        return None
    volatility = stdev(returns) * sqrt(SESSIONS_PER_YEAR)
    distributions = sum(bar.distribution for bar in history if bar.date > yield_start)
    return volatility, distributions / last.close, last.rate


def compare_hedges(fund, bars, sessions, width):
    contract = CONTRACTS[fund]
    policies = (unhedged, delta_band, minimum_variance_band, adaptive_delta_band)
    results = {policy: [] for policy in policies}
    print(f"{fund} | historical replay | {sessions} sessions | "
          f"premium ${contract.premium:.2f} | band width {width:g}")
    starts = range(len(bars) - sessions)
    for year, indices in groupby(starts, key=lambda i: bars[i].date.year):
        indices = list(indices)
        first = indices[0]
        if first == 0 or bars[first - 1].date.year != year - 1:
            continue
        inputs = calibration(bars[:first])
        if inputs is None:
            continue
        as_of = bars[first - 1].date
        volatility, distribution_yield, rate = inputs
        print(f"{year} | {len(indices)} windows | as of {as_of} | "
              f"vol since {years_before(as_of, 5)}: {volatility:.2%} | "
              f"yield since {years_before(as_of, 1)}: {distribution_yield:.2%} | rate {rate:.2%}")
        model = PutModel(contract, sessions, volatility, distribution_yield, rate)
        for policy in policies:
            strategy = policy if policy is unhedged else partial(policy, model=model, width=width)
            results[policy].extend(
                backtest(bars[i:i + sessions + 1], contract, strategy, exercise=model.exercise)
                for i in indices
            )
    if not results[unhedged]:
        raise ValueError("no complete windows with five years of history at the preceding year-end")
    print(f"Historical replay | {len(results[unhedged])} windows per strategy")
    for policy in policies:
        print_summary(policy.__name__, results[policy], contract)


def main():
    parser = argparse.ArgumentParser(description="Compare hedges on rolling historical contracts.")
    parser.add_argument("fund", choices=CONTRACTS)
    parser.add_argument("csv", help="daily rows for one fund, oldest first")
    parser.add_argument("--sessions", type=int, default=SESSIONS)
    parser.add_argument("--compare-hedges", action="store_true", help="replay the four hedging strategies")
    parser.add_argument("--band-width", type=float, default=0.05, help="comparison half-width in reference units")
    args = parser.parse_args()
    with open(args.csv, newline="") as source:
        bars = [
            Bar(
                date.fromisoformat(row["date"]),
                float(row["close"]),
                float(row.get("distribution") or 0),
                float(row.get("rate") or ANNUAL_RATE),
            )
            for row in csv.DictReader(source)
        ]
    if not 1 <= args.sessions < len(bars):
        parser.error("need at least one session and one more close than sessions")

    if args.compare_hedges:
        if not isfinite(args.band_width) or args.band_width < 0:
            parser.error("band width must be finite and nonnegative")
        if any(prev.date >= bar.date for prev, bar in zip(bars, bars[1:])):
            parser.error("daily rows must have unique dates, oldest first")
        try:
            compare_hedges(args.fund, bars, args.sessions, args.band_width)
        except ValueError as error:
            parser.error(str(error))
        return

    contract = CONTRACTS[args.fund]
    starts = range(len(bars) - args.sessions)
    print(f"{args.fund} | windows {len(starts)} | premium ${contract.premium:.2f}")
    for strategy in (unhedged, fixed_short):
        results = [
            backtest(bars[i:i + args.sessions + 1], contract, strategy)
            for i in starts
        ]
        print_summary(strategy.__name__, results, contract)


if __name__ == "__main__":
    main()
