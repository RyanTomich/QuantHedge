import unittest
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd

from benchmark.book_selection import FUNDS, PAID, SCENARIOS
from benchmark.report_books import direct_price, evaluate_report_books, summarize_books
from benchmark.report_data import settlement_rows
from benchmark.report_spec import BOOKS
from benchmark.runs import PROJECT
from benchmark.uncertainty import paired_difference
from test.fixtures import market


class ReportResultsTest(unittest.TestCase):
    def test_direct_book_scores_and_training_menu(self):
        dates = [date(2026, 1, 5) + timedelta(days=n) for n in range(5)]
        config = (PROJECT / "benchmark/example_book.json").read_bytes()
        with (patch("benchmark.report_books.load_bars", return_value=[]),
              patch("benchmark.report_books.fit_dependence", return_value=(np.eye(3), np.eye(3), 50)),
              patch("benchmark.report_books.forward_calibration", return_value=market()),
              patch("benchmark.report_books.contract_dates", return_value=dates),
              patch("benchmark.report_books.TRAIN_PATHS", 20),
              patch("src.settlement_horizon.TRAIN_PATHS", 20),
              patch("benchmark.report_books.BOOK_PATHS", 27)):
            samples, meta = evaluate_report_books(dict.fromkeys(FUNDS), config)
            hist = {name: np.arange(4.) for name in BOOKS}
            prices, diffs = summarize_books(samples, meta["books"], hist)
        self.assertEqual(set(prices.book), set(BOOKS))
        self.assertEqual(len(samples), len(BOOKS)*2*27)
        self.assertEqual(meta["books"]["delta_band"]["VTI"]["band_width"], .05)
        self.assertEqual(meta["books"]["configured"]["VTI"]["band_width"], .04)
        self.assertNotIn({"strategy": "delta_band", "band_width": .05}, meta["menus"]["VTI"])
        for scenario in SCENARIOS:
            for name in BOOKS:
                legs = samples.query("scenario == @scenario and book == @name")[list(FUNDS)].to_numpy()
                w = legs.sum(axis=1)
                expected = PAID - w.mean() + .1*w.var()
                self.assertAlmostEqual(expected, direct_price(legs))
                self.assertAlmostEqual(prices.set_index("book").loc[name, scenario], expected)
            delta = prices.set_index("book")[scenario]
            self.assertAlmostEqual(diffs.set_index("study").loc[scenario, "delta_required_usd"],
                                   delta.joint - delta.independent)

    def test_paired_contrasts_and_empty_settlements(self):
        w = np.array([0., -2., 4.])
        shifted = w + 1
        for x in paired_difference(shifted, w).values():
            self.assertAlmostEqual(x, -1)
        outcomes = pd.DataFrame({"unhedged": w, "dp_weekly_blend": shifted})
        rows = pd.DataFrame(settlement_rows("XLK", "historical", outcomes, pd.Series(["expiry"]*3),
                                            "dp_weekly_blend"))
        self.assertTrue(rows.loc[rows.reason == "exercise", "mean_X"].isna().all())
        self.assertTrue(rows.loc[rows.reason == "exercise", "count"].eq(0).all())
        self.assertTrue(rows.groupby("strategy").share.sum().eq(1).all())
