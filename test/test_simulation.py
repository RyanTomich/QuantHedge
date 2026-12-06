import csv
import hashlib
import json
import subprocess
import sys
import unittest
from datetime import date
from math import exp, sqrt
from pathlib import Path
from shutil import copytree, ignore_patterns
from statistics import mean, pvariance
from tempfile import TemporaryDirectory

import numpy as np

from benchmark.backtest_hedges import DEFAULT_STRATEGIES, STRATEGIES, backtest
from benchmark.simulate_hedges import FundPath, contract_dates, simulate_paths
from src.constants import ANNUAL_RATE, Contract
from src.pricing import PutModel


from test.fixtures import market, daily_prices


class SimulationTests(unittest.TestCase):
    def test_batched_paths_match_scalar_draws_and_hedges(self):
        dates = contract_dates()[:8]
        m = market()
        fund = FundPath(dates, m)
        contract = Contract(102, 3, strike=100)
        model = PutModel(contract, fund.intervals, m, ANNUAL_RATE, variance_nodes=5)
        hedge = STRATEGIES["dp_hedge"](model, 0.05)

        def replay(bars):
            holdings = []

            def record(state, position):
                target = hedge(state, position)
                holdings.append(target)
                return target

            return backtest(bars, contract, record, exercise=model.exercise), holdings

        for count in (1, 96, 97):
            with self.subTest(paths=count):
                rng = np.random.default_rng(42)
                reference_rng = np.random.default_rng(42)
                reference = (fund.bars(reference_rng.random(len(dates) - 1)) for _ in range(count))
                for bars, expected in zip(simulate_paths(dates, m, count, rng), reference, strict=True):
                    self.assertEqual([bar.date for bar in bars], dates)
                    for field in ("close", "distribution", "variance"):
                        np.testing.assert_allclose(
                            [getattr(bar, field) for bar in bars], [getattr(bar, field) for bar in expected],
                            atol=1e-14, rtol=1e-13,
                        )
                    result, trades = replay(bars)
                    original, original_trades = replay(expected)
                    self.assertEqual(trades, original_trades)
                    self.assertEqual((result.end_date, result.reason), (original.end_date, original.reason))
                    self.assertAlmostEqual(result.pnl, original.pnl, places=11)
                    self.assertAlmostEqual(result.fees, original.fees, places=11)
                self.assertEqual(rng.random(), reference_rng.random())

    def test_contract_calendar(self):
        dates = contract_dates()
        self.assertEqual((dates[0], dates[-1]), (date(2026, 11, 19), date(2027, 11, 19)))
        self.assertEqual(len(dates) - 1, 251)
        self.assertNotIn(date(2026, 11, 26), dates)
        self.assertIn(date(2026, 11, 27), dates)  # Early close after Thanksgiving.

    def test_one_weekend_prices_distributions_and_cash(self):
        dates = [date(2026, 11, 20), date(2026, 11, 23)]
        dt = 3 / 365
        m = market()
        factors = m.price_factors(m.initial_variance, dt, ANNUAL_RATE)
        nodes, weights = m.quadrature
        index = m.cumulative_weights.searchsorted(np.random.default_rng(7).random())
        bars, = simulate_paths(dates, m, 1, np.random.default_rng(7))
        self.assertAlmostEqual(bars[1].close, 100*factors[index])
        self.assertAlmostEqual(bars[1].distribution, bars[1].close*np.expm1(m.distribution_yield*dt))
        self.assertAlmostEqual(bars[1].variance, m.next_variance(m.initial_variance,
                                                                 sqrt(m.initial_variance)*nodes[index]))
        self.assertAlmostEqual(weights @ (factors * exp(m.distribution_yield*dt)), exp(ANNUAL_RATE*dt))

    def test_cli_reproducibility_calibration_and_scores(self):
        project = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for package in ("benchmark", "src"):
                copytree(project / package, root / package, ignore=ignore_patterns("__pycache__"))
            history = root / "prices.csv"
            history.write_text("date,close,distribution,rate\n" + "".join(
                f"{day},{price},0,0.50\n" for day, price in daily_prices(date(2021,11,18), date(2026,11,19))))
            command = [sys.executable, "-c",
                       "import benchmark.simulate_hedges as s; d=s.contract_dates()[:4]; "
                       "s.contract_dates=lambda:d; s.main()", "VTI", str(history),
                       "--paths", "8", "--seed", "13"]

            def run_cli(*extra):
                done = subprocess.run([*command, *extra], cwd=root, check=True, capture_output=True, text=True)
                return Path(done.stdout.strip().removeprefix("Saved comparison to ")).parent

            first = run_cli()
            with history.open("a") as source:
                source.write("2026-11-20,200,5,0.90\n")
            second = run_cli()
            self.assertEqual(second.parent, root.resolve() / "runs" / "simulation")
            self.assertNotEqual(first, second)
            for filename in ("strategy_comparison.csv", "path_outcomes.csv"):
                self.assertEqual((first / filename).read_bytes(), (second / filename).read_bytes())
            settings = json.loads((second / "snapshot/run.json").read_text())
            self.assertEqual(settings["csv_sha256"], hashlib.sha256(history.read_bytes()).hexdigest())
            self.assertEqual(settings["annual_rate"], ANNUAL_RATE)
            self.assertAlmostEqual(settings["distribution_yield"], 0.0)
            self.assertEqual((settings["seed"], settings["paths"]), (13, 8))
            self.assertEqual((second / "snapshot/benchmark/simulate_hedges.py").read_bytes(),
                             (project / "benchmark/simulate_hedges.py").read_bytes())
            with (second / "path_outcomes.csv").open() as source:
                outcomes = list(csv.DictReader(source))
            with (second / "strategy_comparison.csv").open() as source:
                summary = list(csv.DictReader(source))
            self.assertEqual(len(outcomes), 8 * len(DEFAULT_STRATEGIES))
            for path_id in range(1, 9):
                path = [r for r in outcomes if int(r["path_id"]) == path_id]
                self.assertCountEqual([r["strategy"] for r in path], DEFAULT_STRATEGIES)
                self.assertEqual(len({(r["settlement_date"], r["exit_reason"]) for r in path}), 1)
            scores = [float(row["objective_L_usd"]) for row in summary]
            self.assertEqual(scores, sorted(scores))
            self.assertCountEqual([row["strategy"] for row in summary], DEFAULT_STRATEGIES)
            for row in summary:
                pnl = [float(r["discounted_pnl_usd"]) for r in outcomes if r["strategy"] == row["strategy"]]
                objective = -mean(pnl) + 0.1 * pvariance(pnl)
                self.assertAlmostEqual(float(row["objective_L_usd"]), objective)
                self.assertAlmostEqual(float(row["required_premium_usd"]), 3.20 + objective)

            names = ["terminal_rollout", "adaptive_delta_band", "fixed_short",
                     "delta_band", "fixed_eighth_short", "unhedged"]
            subset = run_cli("--strategies", *names)
            self.assertEqual(json.loads((subset / "snapshot/run.json").read_text())["strategies"], names)
            with (subset / "path_outcomes.csv").open() as source:
                self.assertEqual(list(csv.DictReader(source)),
                                 [row for name in names for row in outcomes if row["strategy"] == name])
            with (subset / "strategy_comparison.csv").open() as source:
                selected = list(csv.DictReader(source))
            by_name = {row["strategy"]: row for row in summary}
            self.assertEqual(selected, sorted((by_name[name] for name in names), key=lambda r: float(r["objective_L_usd"])))

            legacy = run_cli("--strategies", "terminal_mean_variance")
            with (legacy / "strategy_comparison.csv").open() as source:
                self.assertEqual([row["strategy"] for row in csv.DictReader(source)], ["terminal_mean_variance"])
