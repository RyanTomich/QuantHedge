from datetime import date
import csv
import hashlib
import json
import subprocess
import sys
import unittest
from itertools import combinations
from pathlib import Path
from shutil import copytree, ignore_patterns
from statistics import mean, pvariance
from tempfile import TemporaryDirectory

from benchmark.backtest_hedges import compare_hedges, load_bars
from benchmark.combined_book import read_hedges


from test.fixtures import daily_prices


FUNDS = ("VTI", "GLD", "XLK")
PREMIUM = 12.67


def load_csv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


class CombinedBookTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        project = Path(__file__).resolve().parents[1]
        for package in ("src", "benchmark", "report"):
            copytree(project / package, self.root / package, ignore=ignore_patterns("__pycache__", "*.png"))
        self.data = self.root / "data"
        self.data.mkdir()
        dates = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-12-31",
                 "2021-01-04", "2021-01-05", "2021-01-06"]
        for fund, first, prices in [
            ("VTI", 2012, [100, 115, 97, 104, 98, 75, 80]),
            ("GLD", 2014, [100, 102, 101, 90, 95, 97, 90]),
            ("XLK", 2013, [100, 79, 112, 96, 105, 79, 77]),
        ]:
            with (self.data / f"{fund.lower()}.csv").open("w", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["date", "close"])
                writer.writerows(daily_prices(date(first, 12, 31), date(2019, 12, 31)))
                writer.writerows(zip(dates, prices))
        self.config = self.root / "choices.json"
        self.config.write_bytes(b'{\r\n  "VTI":{"strategy":"fixed_short"},'
                                b' "GLD":{"strategy":"unhedged"}, "XLK":{"strategy":"delta_band"}\r\n}\r\n')

    def cli(self, *extra, check=True):
        return subprocess.run(
            [sys.executable, "-m", "benchmark.combined_book", "--config", self.config,
             "--sessions", "2", *extra], cwd=self.root, capture_output=True, text=True, check=check,
        )

    def test_matched_report_and_reconciliation(self):
        result = self.cli("--title", "Joint / test", "--data-dir", str(self.data))
        run, = (self.root / "runs").iterdir()
        self.assertTrue(run.name.endswith("_joint-test"))
        self.assertEqual(result.stdout, f"Saved comparison to {run / 'book_summary.csv'}\n")
        plots = {"pnl_distribution.png", "premium_waterfall.png", "book_by_start_date.png"}
        self.assertEqual({p.name for p in run.iterdir()},
                         {"snapshot", "book.json", "book_outcomes.csv", "book_summary.csv"})
        subprocess.run([sys.executable, "-m", "report.figures", run], cwd=self.root, check=True,
                       capture_output=True)
        for name in plots:
            figure = self.root / "report/figures" / f"{run.name}__{name}"
            self.assertTrue(figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual((run / "book.json").read_bytes(), self.config.read_bytes())
        metadata = json.loads((run / "snapshot/run.json").read_text())
        self.assertEqual(metadata["hedges"]["XLK"]["band_width"], 0.05)
        self.assertIn("2019", metadata["calibrations_by_fund_and_year"]["VTI"])
        for fund in FUNDS:
            path = self.data / f"{fund.lower()}.csv"
            self.assertEqual(metadata["inputs"][fund]["csv_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

        rows = load_csv(run / "book_outcomes.csv")
        chosen = [r for r in rows if r["book"] == "chosen_hedges"]
        unhedged = [r for r in rows if r["book"] == "all_unhedged"]
        self.assertEqual(len(rows), 10)
        self.assertEqual([r["start_date"] for r in chosen], [r["start_date"] for r in unhedged])
        self.assertEqual(chosen[0]["start_date"], "2020-01-02")
        self.assertEqual(chosen[0]["vti_settlement_date"], "2020-01-03")
        self.assertEqual(chosen[0]["vti_exit_reason"], "knock-out")
        self.assertEqual(chosen[0]["gld_settlement_date"], "2020-01-06")
        for fund, name in zip(FUNDS, ["fixed_short", "unhedged", "delta_band"]):
            prefix = fund.lower()
            bars = load_bars(self.data / f"{prefix}.csv", sessions=2)
            leg_results, _ = compare_hedges(fund, bars, 2, 0.05, [name])
            by_date = {r.start_date.isoformat(): r for r in leg_results[name]}
            for row in chosen:
                leg = by_date[row["start_date"]]
                self.assertEqual(row[f"{prefix}_strategy"], name)
                self.assertEqual(float(row[f"{prefix}_discounted_pnl_usd"]), leg.pnl)
                self.assertEqual(float(row[f"{prefix}_fees_usd"]), leg.fees)
        for row in rows:
            for field in ("fees_usd", "discounted_pnl_usd"):
                self.assertAlmostEqual(float(row[field]), sum(float(row[f"{f.lower()}_{field}"]) for f in FUNDS))
            self.assertAlmostEqual(float(row["premium_excluded_pnl_usd"]), float(row["discounted_pnl_usd"]) - PREMIUM)

        summary = load_csv(run / "book_summary.csv")
        self.assertEqual([r["book"] for r in summary], ["chosen_hedges", "all_unhedged"])
        for row, windows in zip(summary, [chosen, unhedged]):
            w = [float(r["discounted_pnl_usd"]) for r in windows]
            loss = -mean(w) + 0.1 * pvariance(w)
            self.assertEqual(int(row["matched_windows"]), len(w))
            self.assertAlmostEqual(float(row["objective_L_usd"]), loss)
            self.assertAlmostEqual(float(row["historical_required_premium_usd"]), PREMIUM + loss)
            self.assertAlmostEqual(float(row["historical_premium_cushion_usd"]), -loss)

        adjustments = metadata["pairwise_adjustments_usd"]
        for a, b in combinations(FUNDS, 2):
            x = [float(r[f"{a.lower()}_discounted_pnl_usd"]) for r in chosen]
            y = [float(r[f"{b.lower()}_discounted_pnl_usd"]) for r in chosen]
            covariance = mean((i - mean(x)) * (j - mean(y)) for i, j in zip(x, y))
            self.assertAlmostEqual(adjustments[f"{a} + {b}"], 0.2 * covariance)
        start = sum(metadata["matched_standalone_required_premiums_usd"].values())
        self.assertAlmostEqual(start + sum(adjustments.values()), float(summary[0]["historical_required_premium_usd"]))

    def test_unhedged_book_and_one_common_window(self):
        self.config.write_text(json.dumps(dict.fromkeys(FUNDS, {"strategy": "unhedged"})))
        path = self.data / "gld.csv"
        path.write_text("\n".join(path.read_text().splitlines()[:-4]) + "\n")
        self.cli()
        run, = (self.root / "runs").iterdir()
        self.assertTrue(run.name.endswith("_combined-book-historical-replay"))
        for filename in ("book_summary.csv", "book_outcomes.csv"):
            chosen, baseline = load_csv(run / filename)
            self.assertEqual(chosen.pop("book"), "chosen_hedges")
            self.assertEqual(baseline.pop("book"), "all_unhedged")
            self.assertEqual(chosen, baseline)
        self.assertEqual(float(chosen["fees_usd"]), 0)

    def test_invalid_inputs_publish_nothing(self):
        self.config.write_text('{"VTI":{}}')
        failed = self.cli(check=False)
        self.assertIn("specify exactly", failed.stderr)
        self.config.write_text(json.dumps(dict.fromkeys(FUNDS, {"strategy": "fixed_short"})))
        vti = self.data / "vti.csv"
        original = vti.read_text()
        vti.write_text(original.replace("2020-01-03,115\n", ""))
        failed = self.cli(check=False)
        self.assertIn("trading dates disagree", failed.stderr)
        vti.write_text("\n".join(original.splitlines()[:-5]) + "\n")
        failed = self.cli(check=False)
        self.assertIn("no common eligible contract windows", failed.stderr)
        self.assertEqual(failed.returncode, 2)
        self.assertFalse((self.root / "runs").exists())

    def test_invalid_strategy_configs(self):
        for leg in [{"strategy": "typo"}, {"strategy": "unhedged", "band_width": 0.1},
                    {"strategy": "delta_band", "band_width": -1}, {"strategy": "delta_band", "band_width": True},
                    {"strategy": "delta_band", "band_width": float("nan")}, {"strategy": "unhedged", "width": 1}]:
            with self.subTest(leg=leg), self.assertRaises(ValueError):
                read_hedges(json.dumps(dict.fromkeys(FUNDS, leg)))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read_hedges('{"VTI":{}, "VTI":{}}')
