import csv
import hashlib
import json
import subprocess
import sys
import unittest
from math import ceil
from pathlib import Path
from shutil import copytree, ignore_patterns
from statistics import mean, pstdev, quantiles
from tempfile import TemporaryDirectory


from test.fixtures import calibration_rows


class BenchmarkRunTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        project = Path(__file__).resolve().parents[1]
        for package in ("src", "benchmark", "report"):
            copytree(project / package, self.root / package, ignore=ignore_patterns("__pycache__", "*.png"))
        self.runs = self.root / "runs"
        self.history = self.root / "prices.csv"
        with self.history.open("w", newline="") as source:
            prices = csv.writer(source)
            prices.writerow(["date", "close"])
            prices.writerows(calibration_rows())
            prices.writerows([
                ("2020-01-02", 100), ("2020-01-03", 78), ("2020-01-06", 95),
                ("2020-12-31", 101), ("2021-01-04", 100), ("2021-01-05", 114),
                ("2021-01-06", 108),
            ])

    def run_cli(self, *options, check=True):
        command = [sys.executable, "-m", "benchmark.backtest_hedges", "VTI",
                   str(self.history), "--sessions", "2", *options]
        return subprocess.run(command, cwd=self.root, check=check, capture_output=True, text=True)

    def test_cli_saves_independent_snapshots_and_results(self):
        all_names = ["unhedged", "fixed_short", "delta_band", "minimum_variance_band",
                     "adaptive_delta_band", "fixed_eighth_short", "weekly_minimum_variance_band", "dp_hedge",
                     "settlement_cost_hedge", "terminal_rollout", "settlement_horizon", "dp_weekly_blend"]
        title = ["--title", "Same / title"]
        plain = self.run_cli()
        untitled, = self.runs.iterdir()
        self.assertTrue(untitled.name.endswith("_vti-historical-replay"))
        saved = self.run_cli(*title)
        first = max(self.runs.iterdir())
        self.assertRegex(first.name, r"^\d{4}-\d{2}-\d{2}T\d{6}\.\d{6}Z_same-title$")
        plots = {"objective_by_strategy.png", "risk_vs_pnl.png", "pnl_distribution.png",
                 "pnl_by_start_date.png", "outcomes_by_exit.png"}
        artifacts = {"snapshot", "strategy_comparison.csv", "window_outcomes.csv"}
        for run, command in ((first, saved), (untitled, plain)):
            self.assertEqual(command.stdout, f"Saved comparison to {run / 'strategy_comparison.csv'}\n")
            self.assertEqual({p.name for p in run.iterdir()}, artifacts)
        subprocess.run([sys.executable, "-m", "report.figures", first, untitled], cwd=self.root, check=True,
                       capture_output=True)
        for run in (first, untitled):
            for name in plots:
                figure = self.root / "report/figures" / f"{run.name}__{name}"
                self.assertTrue(figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

        snapshot = first / "snapshot"
        expected_sources = {"benchmark/backtest_hedges.py", "benchmark/runs.py",
                            "benchmark/requirements.txt", "src/pricing.py",
                            "src/hedg_strategies.py", "src/constants.py", "src/terminal_mean_variance.py",
                            "src/settlement_cost_hedge.py", "src/market.py", "src/scenarios.py",
                            "src/dp_weekly_blend.py", "src/terminal_rollout.py", "src/settlement_horizon.py"}
        files = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()}
        self.assertEqual(files, expected_sources | {"run.json"})
        for name in expected_sources:
            self.assertEqual((snapshot / name).read_bytes(), (self.root / name).read_bytes())
        settings = json.loads((snapshot / "run.json").read_text())
        self.assertEqual(settings["title"], "Same / title")
        self.assertEqual(settings["sessions"], 2)
        self.assertEqual(settings["strategies"], all_names)
        self.assertEqual(settings["csv"], str(self.history))
        self.assertEqual(settings["csv_sha256"], hashlib.sha256(self.history.read_bytes()).hexdigest())
        self.assertEqual(settings["calibrations_by_start_year"]["2020"]["as_of"], "2019-12-31")
        self.assertEqual(settings["calibrations_by_start_year"]["2020"]["windows_per_strategy"], 4)
        with (first / "strategy_comparison.csv").open() as results:
            rows = list(csv.DictReader(results))
        self.assertEqual([row["strategy"] for row in rows], all_names)
        self.assertTrue(all(int(row["windows_per_strategy"]) == 5 for row in rows))
        self.assertEqual(float(rows[0]["mean_fees_usd"]), 0)
        by_name = {row["strategy"]: row for row in rows}
        with (first / "window_outcomes.csv").open() as results:
            windows = list(csv.DictReader(results))
        self.assertEqual(len(windows), 5 * len(rows))
        matched = [(r["start_date"], r["settlement_date"], r["exit_reason"]) for r in windows
                   if r["strategy"] == "unhedged"]
        for name, row in by_name.items():
            sample = [r for r in windows if r["strategy"] == name]
            self.assertEqual([(r["start_date"], r["settlement_date"], r["exit_reason"]) for r in sample], matched)
            pnl = sorted(float(r["discounted_pnl_usd"]) for r in sample)
            loss = -mean(pnl) + 0.1 * pstdev(pnl) ** 2
            self.assertAlmostEqual(float(row["mean_discounted_pnl_usd"]), mean(pnl))
            self.assertAlmostEqual(float(row["sd_discounted_pnl_usd"]), pstdev(pnl))
            self.assertAlmostEqual(float(row["objective_L_usd"]), loss)
            self.assertAlmostEqual(float(row["historical_required_premium_usd"]), 3.2 + loss)
            self.assertAlmostEqual(float(row["mean_fees_usd"]), mean(float(r["fees_usd"]) for r in sample))
            self.assertAlmostEqual(float(row["p05_pnl_usd"]), quantiles(pnl, n=20, method="inclusive")[0])
            self.assertAlmostEqual(float(row["worst_5pct_mean_pnl_usd"]), mean(pnl[:ceil(len(pnl) / 20)]))
            self.assertAlmostEqual(float(row["loss_frequency_pct"]), 100 * sum(w < 0 for w in pnl) / len(pnl))
            for r in sample:
                self.assertAlmostEqual(float(r["premium_excluded_pnl_usd"]), float(r["discounted_pnl_usd"]) - 3.2)

        previous = first
        for selection in (["fixed_short"], ["dp_hedge"], ["minimum_variance_band", "delta_band"]):
            with self.subTest(selection=selection):
                saved = self.run_cli(*title, "--strategies", *selection)
                latest = max(self.runs.iterdir())
                self.assertGreater(latest, previous)
                previous = latest
                self.assertEqual(saved.stdout, f"Saved comparison to {latest / 'strategy_comparison.csv'}\n")
                self.assertEqual({p.name for p in latest.iterdir()}, artifacts)
                settings = json.loads((latest / "snapshot" / "run.json").read_text())
                self.assertEqual(settings["strategies"], selection)
                with (latest / "strategy_comparison.csv").open() as results:
                    self.assertEqual(list(csv.DictReader(results)), [by_name[name] for name in selection])

        completed = set(self.runs.iterdir())
        self.assertEqual(len(completed), 5)
        self.history.write_text("date,close\n")
        self.assertNotEqual(self.run_cli(*title, check=False).returncode, 0)
        self.assertEqual(set(self.runs.iterdir()), completed)

    def test_one_window_one_strategy_and_two_empty_exits(self):
        self.history.write_text("date,close\n" + "".join(f"{d},{p}\n" for d,p in calibration_rows())
                                + "2020-01-02,100\n2020-01-03,100\n2020-01-06,100\n")
        self.run_cli("--strategies", "unhedged")
        run, = self.runs.iterdir()
        subprocess.run([sys.executable, "-m", "report.figures", run], cwd=self.root, check=True,
                       capture_output=True)
        self.assertEqual(len(list((self.root / "report/figures").glob("*.png"))), 5)
        with (run / "strategy_comparison.csv").open() as source:
            row, = csv.DictReader(source)
        self.assertEqual(row["windows_per_strategy"], "1")
        self.assertEqual(float(row["sd_discounted_pnl_usd"]), 0)
        self.assertEqual(row["p05_pnl_usd"], row["worst_5pct_mean_pnl_usd"])

    def test_invalid_selections_do_not_publish_a_run(self):
        for options, message in [
            (["--strategies", "unknown"], "invalid choice"),
            (["--strategies", "fixed_short", "fixed_short"], "duplicate"),
            (["--strategies"], "expected at least one argument"),
            (["--compare-hedges"], "unrecognized arguments"),
        ]:
            with self.subTest(options=options):
                failed = self.run_cli("--title", "Invalid", *options, check=False)
                self.assertEqual(failed.returncode, 2)
                self.assertIn(message, failed.stderr)
                self.assertFalse(self.runs.exists())

    def test_short_history_fails_for_all_and_individual_strategies(self):
        self.history.write_text("date,close\n2020-01-02,100\n2020-01-03,78\n2020-01-06,95\n")
        for options in ([], ["--strategies", "unhedged"], ["--strategies", "fixed_short"]):
            with self.subTest(options=options):
                failed = self.run_cli("--title", "Short history", *options, check=False)
                self.assertEqual(failed.returncode, 2)
                self.assertIn("five years of history", failed.stderr)
                self.assertFalse(self.runs.exists())
