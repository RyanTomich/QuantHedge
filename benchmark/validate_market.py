"""Walk-forward forecast checks, grid convergence, and common-random-number tail sensitivity."""

import argparse
from dataclasses import replace
from itertools import groupby
from math import ceil, log, sqrt
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.special import stdtrit

from src.constants import ANNUAL_RATE, CONTRACTS, SESSIONS, START_LEVEL
from src.pricing import PutModel, VARIANCE_NODES
from .backtest_hedges import (
    DEFAULT_BAND_WIDTH,
    STRATEGIES,
    backtest,
    calibration,
    compare_hedges,
    load_bars,
    total_log_return,
)
from .simulate_hedges import TRADE_DATE, FundPath, contract_dates, forward_calibration, simulate_paths


STRATEGY = "weekly_minimum_variance_band"


def held_out(fund, bars):
    first_year = TRADE_DATE.year - 4
    scores, misses = [], []
    for year, indices in groupby(range(len(bars)), key=lambda i: bars[i].date.year):
        if year < first_year:
            continue
        indices = list(indices)
        market = calibration(bars[: indices[0]])
        variance = market.initial_variance
        quantile = stdtrit(market.nu, 0.01) * sqrt((market.nu - 2) / market.nu)
        for i in indices:
            surprise = total_log_return(bars[i - 1], bars[i]) - market.mean(variance)
            scores.append(log(variance) + surprise**2 / variance)
            misses.append(surprise < sqrt(variance) * quantile)
            variance = market.next_variance(variance, surprise)

    # Supply just enough prehistory for every complete contract starting in the held-out years.
    first = next(i for i, bar in enumerate(bars) if bar.date.year == first_year - 5)
    results, _ = compare_hedges(fund, bars[first - 1 :], SESSIONS, DEFAULT_BAND_WIDTH, [STRATEGY])
    pnl = [r.pnl for r in results[STRATEGY] if r.start_date.year >= first_year]
    return len(scores), mean(scores), sum(misses) / len(misses), len(pnl), worst_tail(pnl)


def worst_tail(values):
    return float(mean(sorted(values)[: ceil(len(values) * 0.05)]))


def numerical_checks(fund, market, paths, seed):
    dates = contract_dates()
    intervals = FundPath(dates, market).intervals
    tails = {}
    for cutoff in (market.cutoff - 2, market.cutoff, market.cutoff + 2):
        marginal = replace(market, cutoff=cutoff)
        model = PutModel(CONTRACTS[fund], intervals, marginal, ANNUAL_RATE)
        policy = STRATEGIES[STRATEGY](model, DEFAULT_BAND_WIDTH)
        results = [
            backtest(bars, model.contract, policy, exercise=model.exercise).pnl
            for bars in simulate_paths(dates, marginal, paths, np.random.default_rng(seed))
        ]
        tails[cutoff] = worst_tail(results)
        if cutoff == market.cutoff:
            price = model.value(0, START_LEVEL, market.initial_variance)
        del policy, model
    refined = replace(market, shock_order=2 * market.shock_order)
    model = PutModel(
        CONTRACTS[fund], intervals, refined, ANNUAL_RATE, variance_nodes=2 * VARIANCE_NODES, hedge_moments=False
    )
    return price, model.value(0, START_LEVEL, market.initial_variance), tails


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--paths", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.paths < 1 or args.seed < 0:
        parser.error("paths must be positive and seed must be nonnegative")
    for fund in CONTRACTS:
        bars = [b for b in load_bars(args.data_dir / (fund.lower() + ".csv"), 1) if b.date <= TRADE_DATE]
        days, qlike, misses, windows, tail = held_out(fund, bars)
        print(
            f"{fund} held-out days={days} QLIKE={qlike:.5f} breaches={misses:.2%} "
            f"contracts={windows} worst-5% P&L={tail:.4f}",
            flush=True,
        )
        price, refined, tails = numerical_checks(fund, forward_calibration(bars), args.paths, args.seed)
        print(
            f"{fund} put={price:.5f} refined={refined:.5f} worst-5% simulated P&L by cutoff={tails}",
            flush=True,
        )
        if abs(price - refined) > 0.01:
            raise ValueError(f"{fund} inception value changed by more than one cent under grid refinement")


if __name__ == "__main__":
    main()
