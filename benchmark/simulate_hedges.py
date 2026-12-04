"""Compare hedges on simulated paths for the November 2026 single-fund contract."""

import argparse
from datetime import date, datetime, timedelta, timezone
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.constants import ANNUAL_RATE, CONTRACTS, START_LEVEL
from src.pricing import PutModel
from .backtest_hedges import DEFAULT_BAND_WIDTH, STRATEGIES, Bar, backtest, calibration, load_bars, years_before
from .runs import SNAPSHOT_FILES, publish_run, run_destination, snapshot_sources, stage_input, summarize, write_csv


TRADE_DATE = date(2026, 11, 19)
MATURITY = date(2027, 11, 19)
# Full NYSE closures during this contract. Early closes are trading sessions.
CLOSURES = {
    date(2026, 11, 26), date(2026, 12, 25), date(2027, 1, 1), date(2027, 1, 18),
    date(2027, 2, 15), date(2027, 3, 26), date(2027, 5, 31), date(2027, 6, 18),
    date(2027, 7, 5), date(2027, 9, 6),
}


def contract_dates():
    days = (TRADE_DATE + timedelta(days=i) for i in range((MATURITY - TRADE_DATE).days + 1))
    return [day for day in days if day.weekday() < 5 and day not in CLOSURES]


def simulation_inputs(csv_path):
    history = [bar for bar in load_bars(csv_path, 1) if bar.date <= TRADE_DATE]
    if not history or history[-1].date != TRADE_DATE:
        raise ValueError(f"daily CSV needs the trade-date close on {TRADE_DATE}")
    if any(not isfinite(bar.close) or bar.close <= 0 or not isfinite(bar.distribution) for bar in history):
        raise ValueError("calibration requires positive finite closes and finite distributions")
    inputs = calibration(history)
    if inputs is None:
        raise ValueError("need five years of history through the trade-date close")
    volatility, distribution_yield, _ = inputs
    return volatility, distribution_yield


def simulate_paths(dates, volatility, distribution_yield, paths, rng):
    """Yield ex-distribution closes and cash distributions in reference units."""
    dt = np.array([(end - start).days / 365 for start, end in zip(dates, dates[1:])])
    drift = (ANNUAL_RATE - distribution_yield - volatility**2 / 2) * dt
    scale = volatility * np.sqrt(dt)
    payout_fraction = np.expm1(distribution_yield * dt)
    for _ in range(paths):
        log_returns = drift + scale * rng.standard_normal(len(dt))
        closes = START_LEVEL * np.exp(np.cumsum(log_returns))
        bars = [Bar(dates[0], START_LEVEL)]
        bars.extend(Bar(day, float(close), float(payout))
                    for day, close, payout in zip(dates[1:], closes, closes * payout_fraction))
        yield bars


def save_simulation(fund, csv_path, paths, seed):
    if paths < 1 or seed < 0:
        raise ValueError("paths must be positive and seed must be nonnegative")
    started = datetime.now(timezone.utc)
    destination = run_destination(f"{fund} Monte Carlo", started, subdirectory="simulation")
    sources = snapshot_sources((*SNAPSHOT_FILES, "benchmark/simulate_hedges.py"))
    with TemporaryDirectory() as temporary:
        staged = Path(temporary) / "input.csv"
        fingerprint = stage_input(csv_path, staged)
        volatility, distribution_yield = simulation_inputs(staged)

    dates = contract_dates()
    sessions = len(dates) - 1
    contract = CONTRACTS[fund]
    model = PutModel(contract, sessions, volatility, distribution_yield, ANNUAL_RATE)
    strategies = {name: build(model, DEFAULT_BAND_WIDTH) for name, build in STRATEGIES.items()}
    outcomes = {name: [] for name in strategies}
    rng = np.random.default_rng(seed)
    for bars in simulate_paths(dates, volatility, distribution_yield, paths, rng):
        for name, strategy in strategies.items():
            outcomes[name].append(backtest(bars, contract, strategy, exercise=model.exercise))

    settings = {
        **fingerprint, "study": "Monte Carlo GBM", "fund": fund, "paths": paths, "seed": seed,
        "trade_date": TRADE_DATE.isoformat(), "maturity": MATURITY.isoformat(), "sessions": sessions,
        "volatility_since": years_before(TRADE_DATE, 5).isoformat(), "volatility": volatility,
        "yield_since": years_before(TRADE_DATE, 1).isoformat(), "distribution_yield": distribution_yield,
        "annual_rate": ANNUAL_RATE, "strategies": list(strategies), "band_width": DEFAULT_BAND_WIDTH,
        "exercise_rule": "positive payoff >= modeled continuation", "started_at": started.isoformat(),
    }
    summary = [
        {"fund": fund, "strategy": name, **summarize(results, contract.premium,
                                                     required_premium_column="required_premium_usd")}
        for name, results in outcomes.items()
    ]
    with publish_run(destination, sources, settings) as run:
        write_csv(run / "strategy_comparison.csv", sorted(summary, key=lambda row: row["objective_L_usd"]))
        write_csv(run / "path_outcomes.csv", (
            {"fund": fund, "path_id": path_id, "strategy": name, "settlement_date": result.end_date,
             "exit_reason": result.reason, "fees_usd": result.fees, "discounted_pnl_usd": result.pnl}
            for name, results in outcomes.items() for path_id, result in enumerate(results, start=1)
        ))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fund", choices=CONTRACTS)
    parser.add_argument("csv", help="daily fund history for calibration")
    parser.add_argument("--paths", type=int, default=10_000, help="number of independent paths (default 10000)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    args = parser.parse_args()
    try:
        run = save_simulation(args.fund, args.csv, args.paths, args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved comparison to {run / 'strategy_comparison.csv'}")


if __name__ == "__main__":
    main()
