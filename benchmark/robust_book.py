"""Forward book pricing under Gaussian and fixed four-degree Student-t copulas."""

import argparse
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import ndtr, stdtr
from scipy.stats import kendalltau

from src.constants import ANNUAL_RATE, CONTRACTS, RISK_AVERSION, TRADING_FEE
from src.pricing import PutModel
from .backtest_hedges import DEFAULT_BAND_WIDTH, STRATEGIES, backtest, load_bars, needs_hedge_moments, years_before
from .combined_book import BookWindow, premium_components, read_hedges
from .runs import SNAPSHOT_FILES, publish_run, run_destination, snapshot_sources, stage_input, summarize, write_csv
from .simulate_hedges import TRADE_DATE, FundPath, contract_dates, forward_calibration


T_DF = 4
FUNDS = tuple(CONTRACTS)


def fit_dependence(histories, *, as_of=TRADE_DATE):
    """Fit elliptical correlations using total returns over identical close-to-close intervals."""
    start = years_before(as_of, 5)
    returns = []
    for fund in FUNDS:
        bars = histories[fund]
        returns.append({(prev.date, bar.date): (bar.close + bar.distribution) / prev.close - 1
                        for prev, bar in zip(bars, bars[1:]) if start < bar.date <= as_of})
    intervals = sorted(set.intersection(*(set(r) for r in returns)))
    if len(intervals) < 2:
        raise ValueError("need at least two aligned total returns for dependence calibration")
    aligned = np.array([[series[i] for i in intervals] for series in returns])
    tau = np.eye(len(FUNDS))
    for i, j in combinations(range(len(FUNDS)), 2):
        estimate = kendalltau(aligned[i], aligned[j])[0]
        if not np.isfinite(estimate):
            raise ValueError(f"undefined Kendall correlation for {FUNDS[i]} and {FUNDS[j]}")
        tau[i, j] = tau[j, i] = estimate
    correlation = np.sin(np.pi * tau / 2)
    return tau, correlation, len(intervals)


def copula_factor(correlation):
    eigenvalues, vectors = np.linalg.eigh(correlation)
    if eigenvalues.min() < -1e-10:
        raise ValueError("estimated copula correlation matrix is not positive semidefinite")
    return vectors * np.sqrt(np.maximum(eigenvalues, 0))


def simulate_books(dates, calibrations, hedges, correlation, paths, seed, *, horizon_log=None):
    if paths < 1 or seed < 0:
        raise ValueError("paths must be positive and seed must be nonnegative")
    factor = copula_factor(correlation)
    sessions = len(dates) - 1
    models, policies, generators = {}, {}, {}
    for fund in FUNDS:
        generator = FundPath(dates, calibrations[fund])
        leg = hedges[fund]
        model = PutModel(
            CONTRACTS[fund], generator.intervals, calibrations[fund], ANNUAL_RATE,
            hedge_moments=needs_hedge_moments([leg["strategy"]]),
        )
        policies[fund] = STRATEGIES[leg["strategy"]](model, leg.get("band_width", DEFAULT_BAND_WIDTH))
        if horizon_log is not None and hasattr(policies[fund], "selection"):
            horizon_log[fund] = policies[fund].selection
        models[fund] = model
        generators[fund] = generator

    rng = np.random.default_rng(seed)
    books = {"gaussian": [], "student_t": []}
    for _ in range(paths):
        gaussian = rng.standard_normal((sessions, len(FUNDS))) @ factor.T
        # One common chi-square draw per date creates joint extremes across funds.
        student = gaussian / np.sqrt(rng.chisquare(T_DF, size=(sessions, 1)) / T_DF)
        # The two copulas share the same calibrated GARCH-t marginal for each ETF.
        for name, uniforms in (("gaussian", ndtr(gaussian)), ("student_t", stdtr(T_DF, student))):
            legs = {}
            for i, fund in enumerate(FUNDS):
                bars = generators[fund].bars(uniforms[:, i])
                legs[fund] = backtest(bars, CONTRACTS[fund], policies[fund], exercise=models[fund].exercise)
            books[name].append(BookWindow(dates[0], legs))
    return books


def book_summary(books):
    paid = sum(c.premium for c in CONTRACTS.values())
    rows = []
    for model, windows in books.items():
        standalone, adjustments = premium_components(windows)
        metrics = summarize(windows, paid, required_premium_column="required")
        required = metrics["required"]
        rows.append({
            "scenario": model, "binding_model": model, "paid_premium_usd": paid,
            "required_premium_usd": required, "cushion_usd": paid - required,
            **{key: metrics[key] for key in ("objective_L_usd", "mean_fees_usd",
                                              "mean_discounted_pnl_usd", "sd_discounted_pnl_usd")},
            **{f"{fund.lower()}_standalone_usd": value for fund, value in standalone.items()},
            **{pair.lower().replace(" + ", "_") + "_adjustment_usd": value
               for pair, value in adjustments.items()},
        })
    binding = max(rows, key=lambda row: row["required_premium_usd"])
    return [*rows, {**binding, "scenario": "robust"}]


def save_robust_book(config, data_dir, paths, seed, *, select_hedges=False):
    started = datetime.now(timezone.utc)
    config_bytes = config.read_bytes()
    hedges = read_hedges(config_bytes)
    sources = snapshot_sources((*SNAPSHOT_FILES, "benchmark/combined_book.py",
                                "benchmark/simulate_hedges.py", "benchmark/uncertainty.py",
                                "benchmark/robust_book.py", "benchmark/book_selection.py"))
    histories, inputs, calibrations = {}, {}, {}
    with TemporaryDirectory() as temporary:
        for fund in FUNDS:
            filename = fund.lower() + ".csv"
            staged = Path(temporary) / filename
            inputs[fund] = stage_input(data_dir / filename, staged)
            histories[fund] = load_bars(staged, 1)
            calibrations[fund] = forward_calibration(histories[fund])

    dates = contract_dates()
    tau, correlation, count = fit_dependence(histories)
    selection = None
    horizons = {}
    if select_hedges:
        from .book_selection import forward_selection
        rows, selection = forward_selection(hedges, calibrations, dates, correlation, paths, seed)
    else:
        books = simulate_books(dates, calibrations, hedges, correlation, paths, seed, horizon_log=horizons)
        rows = book_summary(books)
    settings = {
        "study": "Robust forward book", "started_at": started.isoformat(),
        "trade_date": dates[0].isoformat(), "maturity": dates[-1].isoformat(), "sessions": len(dates) - 1,
        "paths_per_model": paths, "seed": seed, "fund_order": FUNDS, "hedges": hedges,
        "inputs": inputs, "calibrations": {
            fund: market.summary() for fund, market in calibrations.items()},
        "volatility_and_dependence_since": years_before(TRADE_DATE, 5).isoformat(),
        "distribution_yield_since": years_before(TRADE_DATE, 1).isoformat(),
        "aligned_returns": count, "kendall_tau": tau.tolist(), "copula_correlation": correlation.tolist(),
        "student_t_df": T_DF, "annual_rate": ANNUAL_RATE, "risk_aversion": RISK_AVERSION,
        "trading_fee": TRADING_FEE, "exercise_rule": "positive payoff >= modeled continuation",
    }
    if selection:
        settings["selection"] = selection
    if horizons:
        settings["settlement_selection"] = horizons
    destination = run_destination("Robust book", started, subdirectory="simulation")
    with publish_run(destination, sources, settings) as run:
        (run / "book.json").write_bytes(config_bytes)
        if selection:
            (run / "selected_book.json").write_text(json.dumps(selection["chosen"]["joint"], indent=2) + "\n")
        write_csv(run / "book_summary.csv", rows)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="JSON specifying one hedge per fund")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--paths", type=int, default=10_000, help="paths per dependence model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--select-hedges", action="store_true", help="compare configured, independent and joint choices")
    args = parser.parse_args()
    try:
        run = save_robust_book(args.config, args.data_dir, args.paths, args.seed, select_hedges=args.select_hedges)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved book pricing to {run / 'book_summary.csv'}")


if __name__ == "__main__":
    main()
