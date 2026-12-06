"""Compare hedges on simulated paths for the November 2026 single-fund contract."""

import argparse
from datetime import date, datetime, timedelta, timezone
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.constants import ANNUAL_RATE, CONTRACTS, RISK_AVERSION, START_LEVEL
from src.pricing import PutModel
from src.scenarios import forward_paths, simulated_levels
from .backtest_hedges import (
    DEFAULT_BAND_WIDTH, STRATEGIES, Bar, Result, add_strategy_argument, calibration,
    load_bars, needs_hedge_moments, selected_strategies, years_before,
)
from .runs import SNAPSHOT_FILES, publish_run, run_destination, snapshot_sources, stage_input, summarize, write_csv


TRADE_DATE = date(2026, 11, 19)
MATURITY = date(2027, 11, 19)
PATH_BATCH_SIZE = 96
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
    return forward_calibration(load_bars(csv_path, 1))


def forward_calibration(bars):
    history = [bar for bar in bars if bar.date <= TRADE_DATE]
    if not history or history[-1].date != TRADE_DATE:
        raise ValueError(f"daily CSV needs the trade-date close on {TRADE_DATE}")
    if any(not isfinite(bar.close) or bar.close <= 0 or not isfinite(bar.distribution) for bar in history):
        raise ValueError("calibration requires positive finite closes and finite distributions")
    inputs = calibration(history)
    if inputs is None:
        raise ValueError("need five years of history through the trade-date close")
    return inputs


class FundPath:
    """Map independent or copula-supplied uniforms to the calibrated discrete marginal."""

    def __init__(self, dates, market):
        self.dates = dates
        self.market = market
        self.intervals = np.array([(end-start).days / 365 for start, end in zip(dates, dates[1:])])
        self.payout = np.expm1(market.distribution_yield * self.intervals)

    def bars(self, uniforms):
        market = self.market
        indices = np.searchsorted(market.cumulative_weights, uniforms, side="left")
        nodes, _ = market.quadrature
        variance = market.initial_variance
        level = START_LEVEL
        bars = [Bar(self.dates[0], level, variance=variance)]
        for day, dt, payout, index in zip(self.dates[1:], self.intervals, self.payout, indices, strict=True):
            level *= market.price_factors(variance, dt, ANNUAL_RATE)[index]
            variance = market.next_variance(variance, np.sqrt(variance) * nodes[index])
            bars.append(Bar(day, level, level*payout, variance=variance))
        return bars

    def batch_bars(self, uniforms):
        """Advance a batch together by date, then emit the paths in draw order."""
        closes, variances = simulated_levels(self.market, self.intervals, ANNUAL_RATE, uniforms)
        distributions = np.empty_like(closes)
        distributions[0] = 0.0
        np.multiply(closes[1:], self.payout[:, None], out=distributions[1:])
        for prices, payments, forecasts in zip(closes.T, distributions.T, variances.T):
            yield [Bar(day, price, payment, variance=forecast)
                   for day, price, payment, forecast in zip(self.dates, prices, payments, forecasts)]


def simulate_paths(dates, market, paths, rng):
    generator = FundPath(dates, market)
    for start in range(0, paths, PATH_BATCH_SIZE):
        count = min(PATH_BATCH_SIZE, paths - start)
        yield from generator.batch_bars(rng.random((count, len(dates) - 1)))


def save_simulation(fund, csv_path, paths, seed, *, strategies=None):
    if paths < 1 or seed < 0:
        raise ValueError("paths must be positive and seed must be nonnegative")
    names = selected_strategies(strategies)
    started = datetime.now(timezone.utc)
    destination = run_destination(f"{fund} Monte Carlo", started, subdirectory="simulation")
    sources = snapshot_sources((*SNAPSHOT_FILES, "benchmark/simulate_hedges.py"))
    with TemporaryDirectory() as temporary:
        staged = Path(temporary) / "input.csv"
        fingerprint = stage_input(csv_path, staged)
        market = simulation_inputs(staged)

    dates = contract_dates()
    sessions = len(dates) - 1
    contract = CONTRACTS[fund]
    model = PutModel(
        contract, FundPath(dates, market).intervals, market, ANNUAL_RATE, hedge_moments=needs_hedge_moments(names)
    )
    policies = {name: STRATEGIES[name](model, DEFAULT_BAND_WIDTH) for name in names}
    outcomes = {name: [] for name in names}
    rng = np.random.default_rng(seed)
    for offset in range(0, paths, 512):
        uniforms = rng.random((min(512, paths - offset), sessions))
        batch = forward_paths(model, list(policies.values()), uniforms, dates)
        for j, name in enumerate(names):
            outcomes[name].extend(Result(w, fee, dates[end], reason, dates[0]) for w, fee, end, reason in
                                  zip(batch.wealth[:, j], batch.fees[:, j], batch.end, batch.reason))

    settings = {
        **fingerprint, "study": "Geometric GARCH Monte Carlo", "fund": fund, "paths": paths, "seed": seed,
        "trade_date": TRADE_DATE.isoformat(), "maturity": MATURITY.isoformat(), "sessions": sessions,
        "volatility_since": years_before(TRADE_DATE, 5).isoformat(), **market.summary(),
        "yield_since": years_before(TRADE_DATE, 1).isoformat(),
        "annual_rate": ANNUAL_RATE, "strategies": names, "band_width": DEFAULT_BAND_WIDTH,
        "exercise_rule": "positive payoff >= modeled continuation", "started_at": started.isoformat(),
    }
    if "settlement_horizon" in policies:
        settings["settlement_horizon"] = policies["settlement_horizon"].selection
    summary = [
        {"fund": fund, "strategy": name, **summarize(results, contract.premium,
                                                     required_premium_column="required_premium_usd")}
        for name, results in outcomes.items()
    ]
    with publish_run(destination, sources, settings) as run:
        write_csv(run / "strategy_comparison.csv", sorted(summary, key=lambda row: row["objective_L_usd"]))
        if "dp_hedge" in outcomes:
            write_csv(run / "paired_vs_dp.csv", paired_vs_dp(outcomes))
        write_csv(run / "path_outcomes.csv", (
            {"fund": fund, "path_id": path_id, "strategy": name, "settlement_date": result.end_date,
             "exit_reason": result.reason, "fees_usd": result.fees, "discounted_pnl_usd": result.pnl}
            for name, results in outcomes.items() for path_id, result in enumerate(results, start=1)
        ))
    return destination


def paired_vs_dp(outcomes):
    """Monte Carlo uncertainty in the difference of two terminal mean–variance scores."""
    def contributions(results):
        wealth = np.array([r.pnl for r in results])
        return -wealth + RISK_AVERSION / 2 * (wealth - wealth.mean())**2

    reference = contributions(outcomes["dp_hedge"])
    for name, results in outcomes.items():
        difference = contributions(results) - reference
        delta = difference.mean()
        margin = 1.96 * difference.std(ddof=1) / np.sqrt(len(difference)) if len(difference) > 1 else np.nan
        yield {"strategy": name, "delta_required_usd": delta, "paired_95_low_usd": delta - margin,
               "paired_95_high_usd": delta + margin}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fund", choices=CONTRACTS)
    parser.add_argument("csv", help="daily fund history for calibration")
    parser.add_argument("--paths", type=int, default=10_000, help="number of independent paths (default 10000)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    add_strategy_argument(parser)
    args = parser.parse_args()
    try:
        run = save_simulation(args.fund, args.csv, args.paths, args.seed, strategies=args.strategies)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved comparison to {run / 'strategy_comparison.csv'}")


if __name__ == "__main__":
    main()
