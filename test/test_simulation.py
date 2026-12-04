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

from benchmark.backtest_hedges import STRATEGIES, backtest
from benchmark.simulate_hedges import contract_dates, simulate_paths
from src.constants import ANNUAL_RATE, SHORT_UNITS, TRADING_FEE, Contract
from src.hedg_strategies import fixed_short


class SimulationTests(unittest.TestCase):
    def test_contract_calendar(self):
        dates = contract_dates()
        self.assertEqual((dates[0], dates[-1]), (date(2026, 11, 19), date(2027, 11, 19)))
        self.assertEqual(len(dates) - 1, 251)
        self.assertNotIn(date(2026, 11, 26), dates)
        self.assertIn(date(2026, 11, 27), dates)  # Early close after Thanksgiving.

    def test_one_weekend_prices_distributions_and_cash(self):
        dates = [date(2026, 11, 20), date(2026, 11, 23)]
        dt = 3 / 365
        q = 0.02
        growth = exp(ANNUAL_RATE * dt)
        for vol in (0, 0.25):
            bars, = simulate_paths(dates, vol, q, 1, np.random.default_rng(7))
            shock = np.random.default_rng(7).standard_normal()
            gross = 100 * growth * exp(-vol**2 * dt / 2 + vol * sqrt(dt) * shock)
            self.assertAlmostEqual(bars[1].close, gross * exp(-q * dt))
            self.assertAlmostEqual(bars[1].close + bars[1].distribution, gross)
            if vol == 0:
                contract = Contract(112, 3.20, strike=110)
                result = backtest(bars, contract, fixed_short)
                opening_fee = TRADING_FEE * SHORT_UNITS * 100
                closing_fee = TRADING_FEE * SHORT_UNITS * bars[1].close
                payoff = 110 - bars[1].close
                # With no volatility the short's total return exactly offsets cash interest.
                expected = contract.premium - opening_fee - (payoff + closing_fee) / growth
                self.assertAlmostEqual(result.pnl, expected)
                self.assertAlmostEqual(result.fees, opening_fee + closing_fee)

    def test_cli_reproducibility_calibration_and_scores(self):
        project = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for package in ("benchmark", "src"):
                copytree(project / package, root / package, ignore=ignore_patterns("__pycache__"))
            history = root / "prices.csv"
            history.write_text("date,close,distribution,rate\n2021-11-19,100,,\n2025-11-19,101,,\n"
                               "2026-11-18,99,1,\n2026-11-19,102,,0.50\n")
            command = [sys.executable, "-m", "benchmark.simulate_hedges", "VTI", str(history),
                       "--paths", "8", "--seed", "13"]

            def run_cli():
                done = subprocess.run(command, cwd=root, check=True, capture_output=True, text=True)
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
            self.assertAlmostEqual(settings["distribution_yield"], 1 / 102)
            self.assertEqual((settings["seed"], settings["paths"]), (13, 8))
            self.assertEqual((second / "snapshot/benchmark/simulate_hedges.py").read_bytes(),
                             (project / "benchmark/simulate_hedges.py").read_bytes())
            with (second / "path_outcomes.csv").open() as source:
                outcomes = list(csv.DictReader(source))
            with (second / "strategy_comparison.csv").open() as source:
                summary = list(csv.DictReader(source))
            self.assertEqual(len(outcomes), 8 * len(STRATEGIES))
            for path_id in range(1, 9):
                path = [r for r in outcomes if int(r["path_id"]) == path_id]
                self.assertCountEqual([r["strategy"] for r in path], STRATEGIES.keys())
                self.assertEqual(len({(r["settlement_date"], r["exit_reason"]) for r in path}), 1)
            scores = [float(row["objective_L_usd"]) for row in summary]
            self.assertEqual(scores, sorted(scores))
            self.assertCountEqual([row["strategy"] for row in summary], STRATEGIES.keys())
            for row in summary:
                pnl = [float(r["discounted_pnl_usd"]) for r in outcomes if r["strategy"] == row["strategy"]]
                objective = -mean(pnl) + 0.1 * pvariance(pnl)
                self.assertAlmostEqual(float(row["objective_L_usd"]), objective)
                self.assertAlmostEqual(float(row["required_premium_usd"]), 3.20 + objective)
