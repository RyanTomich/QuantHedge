import csv
import json
import unittest
from contextlib import redirect_stdout
from datetime import date, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from benchmark.backtest_hedges import Bar
from benchmark.robust_book import FUNDS, book_summary, fit_dependence, main, simulate_books
from benchmark.simulate_hedges import contract_dates
from src.constants import CONTRACTS


from test.fixtures import daily_prices, market


class RobustBookTests(unittest.TestCase):
    def test_matched_intervals_and_trade_date_cutoff(self):
        dates = [date(2026, 11, day) for day in (9, 10, 11, 12, 13, 16, 17, 18, 19, 20)]
        histories = {}
        for fund, sign in zip(FUNDS, (1, -1, 1)):
            close = 100.0
            bars = []
            for i, day in enumerate(dates):
                close *= 1 + 0.001 * sign * i
                bars.append(Bar(day, close))
            histories[fund] = bars
        histories["GLD"].pop(3)  # The two adjacent daily returns must both drop out.
        tau, correlation, count = fit_dependence(histories)
        self.assertEqual(count, 6)
        np.testing.assert_allclose(tau, np.outer([1, -1, 1], [1, -1, 1]))
        np.testing.assert_allclose(correlation, tau)

    def test_seeded_paths_and_premium_reconciliation(self):
        dates = [date(2026, 11, 19) + timedelta(days=i) for i in (0, 90, 180)]
        calibrations = {fund: market() for fund in FUNDS}
        hedges = {fund: {"strategy": hedge} for fund, hedge in zip(
            FUNDS, ("terminal_mean_variance", "fixed_short", "settlement_cost_hedge"))}
        correlation = np.array([[1, 0.1, 0.8], [0.1, 1, 0.2], [0.8, 0.2, 1]])
        books = simulate_books(dates, calibrations, hedges, correlation, 8, 42)
        self.assertEqual(books, simulate_books(dates, calibrations, hedges, correlation, 8, 42))
        rows = book_summary(books)
        self.assertEqual([r["scenario"] for r in rows], ["gaussian", "student_t", "robust"])
        paid = np.array([CONTRACTS[f].premium for f in FUNDS])
        for row in rows[:2]:
            x = np.array([[w.legs[f].pnl for f in FUNDS] for w in books[row["scenario"]]]) - paid
            total = x.sum(axis=1)
            required = -total.mean() + 0.1 * total.var()
            self.assertAlmostEqual(row["required_premium_usd"], required)
            standalones = sum(row[f.lower() + "_standalone_usd"] for f in FUNDS)
            adjustments = sum(v for k, v in row.items() if k.endswith("_adjustment_usd"))
            self.assertAlmostEqual(standalones + adjustments, required)
            pair = 0.2 * np.mean((x[:, 0] - x[:, 0].mean()) * (x[:, 2] - x[:, 2].mean()))
            self.assertAlmostEqual(row["vti_xlk_adjustment_usd"], pair)
        robust = max(r["required_premium_usd"] for r in rows[:2])
        self.assertAlmostEqual(rows[2]["required_premium_usd"], robust)
        self.assertAlmostEqual(rows[2]["cushion_usd"], 12.67 - robust)

    def test_cli_snapshot(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fund in FUNDS:
                with (root / (fund.lower() + ".csv")).open("w", newline="") as out:
                    writer = csv.writer(out)
                    writer.writerow(["date", "close"])
                    writer.writerows(daily_prices(date(2021, 11, 18), date(2026, 11, 19)))
            config = root / "book.json"
            config.write_text(json.dumps({fund: {"strategy": "fixed_short"} for fund in FUNDS}))
            destination = root / "result"
            argv = ["robust_book", "--config", str(config), "--data-dir", str(root), "--paths", "3"]
            with (
                patch("sys.argv", argv),
                patch("benchmark.robust_book.run_destination", return_value=destination),
                patch("benchmark.robust_book.contract_dates", return_value=contract_dates()[:2]),
                redirect_stdout(StringIO()),
            ):
                main()
            with (destination / "book_summary.csv").open() as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(rows[-1]["scenario"], "robust")
            settings = json.loads((destination / "snapshot/run.json").read_text())
            self.assertEqual(settings["sessions"], 1)
            self.assertEqual((settings["student_t_df"], settings["paths_per_model"], settings["seed"]), (4, 3, 42))
            self.assertEqual(set(settings["inputs"]), set(FUNDS))
            self.assertEqual(config.read_bytes(), (destination / "book.json").read_bytes())
            self.assertTrue((destination / "snapshot/benchmark/robust_book.py").is_file())
