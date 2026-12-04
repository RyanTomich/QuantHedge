import argparse
import csv
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from functools import partial
from itertools import groupby
from math import exp, isfinite, sqrt
from statistics import stdev

from src.constants import (
    ANNUAL_RATE,
    CONTRACTS,
    SESSIONS,
    START_LEVEL,
    TRADING_FEE,
)
from src.hedg_strategies import (
    DPHedge,
    State,
    adaptive_delta_band,
    delta_band,
    fixed_eighth_short,
    fixed_short,
    hold_to_expiry,
    minimum_variance_band,
    unhedged,
    weekly_minimum_variance_band,
)
from src.pricing import PutModel, SESSIONS_PER_YEAR


DEFAULT_BAND_WIDTH = 0.05
# Bind each hedge to the calibration for its start year.
STRATEGIES = {
    "unhedged": lambda model, width: unhedged,
    "fixed_short": lambda model, width: fixed_short,
    "delta_band": lambda model, width: partial(delta_band, model=model, width=width),
    "minimum_variance_band": lambda model, width: partial(minimum_variance_band, model=model, width=width),
    "adaptive_delta_band": lambda model, width: partial(adaptive_delta_band, model=model, width=width),
    "fixed_eighth_short": lambda model, width: fixed_eighth_short,
    "weekly_minimum_variance_band": lambda model, width: partial(weekly_minimum_variance_band, model=model, width=width),
    "dp_hedge": lambda model, width: DPHedge(model),
}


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
    start_date: date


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
            return Result(cash * exp(-log_growth), fees, bar.date, reason, bars[0].date)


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


def compare_hedges(fund, bars, sessions, width, strategies=tuple(STRATEGIES)):
    contract = CONTRACTS[fund]
    results = {name: [] for name in strategies}
    calibrations = {}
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
        calibrations[year] = {
            "windows_per_strategy": len(indices),
            "as_of": as_of.isoformat(), "volatility_since": years_before(as_of, 5).isoformat(),
            "yield_since": years_before(as_of, 1).isoformat(), "volatility": volatility,
            "distribution_yield": distribution_yield, "rate": rate,
        }
        model = PutModel(contract, sessions, volatility, distribution_yield, rate)
        for name, outcomes in results.items():
            strategy = STRATEGIES[name](model, width)
            outcomes.extend(
                backtest(bars[i:i + sessions + 1], contract, strategy, exercise=model.exercise)
                for i in indices
            )
    if not calibrations:
        raise ValueError("no complete windows with five years of history at the preceding year-end")
    return results, calibrations


def load_bars(csv_path, sessions):
    with open(csv_path, newline="") as source:
        rows = csv.DictReader(source)
        if not {"date", "close"}.issubset(rows.fieldnames or ()):
            raise ValueError("daily CSV needs date and close columns")
        bars = [
            Bar(
                date.fromisoformat(row["date"]),
                float(row["close"]),
                float(row.get("distribution") or 0),
                float(row.get("rate") or ANNUAL_RATE),
            )
            for row in rows
        ]
    if not 1 <= sessions < len(bars):
        raise ValueError("need at least one session and one more close than sessions")
    if any(prev.date >= bar.date for prev, bar in zip(bars, bars[1:])):
        raise ValueError("daily rows must have unique dates, oldest first")
    return bars


def replay(args, csv_path):
    bars = load_bars(csv_path, args.sessions)
    if not isfinite(args.band_width) or args.band_width < 0:
        raise ValueError("band width must be finite and nonnegative")
    return compare_hedges(args.fund, bars, args.sessions, args.band_width, args.strategies)


def main():
    parser = argparse.ArgumentParser(description="Compare hedges on rolling historical contracts.")
    parser.add_argument("fund", choices=CONTRACTS)
    parser.add_argument("csv", help="daily rows for one fund, oldest first")
    parser.add_argument("--sessions", type=int, default=SESSIONS)
    parser.add_argument(
        "--strategies", metavar="NAME", nargs="+", action="extend", choices=STRATEGIES,
        help=f"compare in the given order (defaults to {', '.join(STRATEGIES)})",
    )
    parser.add_argument("--band-width", type=float, default=DEFAULT_BAND_WIDTH, help="comparison half-width in reference units")
    parser.add_argument("--title", help="name this run (defaults to FUND historical replay)")
    args = parser.parse_args()
    if args.strategies is None:
        args.strategies = list(STRATEGIES)
    elif len(args.strategies) != len(set(args.strategies)):
        parser.error("--strategies contains duplicate names")
    try:
        from benchmark.runs import save_run

        path = save_run(args, replay)
        print(f"Saved comparison to {path / 'strategy_comparison.csv'}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
