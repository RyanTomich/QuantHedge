import csv
import hashlib
import json
import platform
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from math import ceil
from pathlib import Path
from statistics import mean, pvariance
from tempfile import TemporaryDirectory

import numpy as np

from src.constants import CONTRACTS, EIGHTH_SHORT_UNITS, RISK_AVERSION, SHORT_UNITS, WEEKLY_REVIEW_SESSIONS
from .plots import save_plots


PROJECT = Path(__file__).resolve().parents[1]
SNAPSHOT_FILES = (
    "benchmark/backtest_hedges.py",
    "benchmark/runs.py",
    "benchmark/plots.py",
    "benchmark/requirements.txt",
    "src/pricing.py",
    "src/hedg_strategies.py",
    "src/constants.py",
)


def summarize(results, premium):
    pnl = sorted(r.pnl for r in results)
    variance = pvariance(pnl)
    average = mean(pnl)
    loss = -average + RISK_AVERSION * variance / 2
    return {
        "mean_fees_usd": mean(r.fees for r in results),
        "mean_discounted_pnl_usd": average,
        "sd_discounted_pnl_usd": variance ** 0.5,
        "objective_L_usd": loss,
        "premium_usd": premium,
        "historical_required_premium_usd": premium + loss,
        "loss_frequency_pct": 100 * sum(w < 0 for w in pnl) / len(pnl),
        "p05_pnl_usd": float(np.percentile(pnl, 5)),
        "worst_5pct_mean_pnl_usd": mean(pnl[:ceil(len(pnl) / 20)]),
    }


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=first.keys())
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def run_destination(title, started):
    slug = re.sub(r"[^\w]+", "-", title.lower()).strip("-")[:48].rstrip("-")
    if not slug:
        raise ValueError("run title must contain a letter, digit, or underscore")
    return PROJECT / "runs" / f"{started:%Y-%m-%dT%H%M%S.%fZ}_{slug}"


def snapshot_sources(files=SNAPSHOT_FILES):
    return {relative: (PROJECT / relative).read_bytes() for relative in files}


def stage_input(source_csv, data):
    """Fingerprint the exact bytes used by the replay."""
    source_csv = Path(source_csv).resolve()
    digest = hashlib.sha256()
    with source_csv.open("rb") as source, data.open("wb") as staged:
        while chunk := source.read(64 * 1024):
            digest.update(chunk)
            staged.write(chunk)
    return {"csv": str(source_csv), "csv_sha256": digest.hexdigest()}


@contextmanager
def publish_run(destination, sources, settings):
    """Publish the snapshot and all caller-provided outputs together."""
    destination.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".pending-") as temporary:
        run = Path(temporary) / "run"
        snapshot = run / "snapshot"
        for relative, content in sources.items():
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        metadata = {
            **settings,
            "python_version": platform.python_version(),
            "matplotlib_version": version("matplotlib"),
            "numpy_version": np.__version__,
        }
        (snapshot / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        yield run
        run.rename(destination)


def save_run(args, replay):
    """Save the calculation code, input fingerprint, settings, and results."""
    title = f"{args.fund} historical replay" if args.title is None else args.title
    started = datetime.now(timezone.utc)
    destination = run_destination(title, started)
    sources = snapshot_sources()
    with TemporaryDirectory() as temporary:
        data = Path(temporary) / "input.csv"
        fingerprint = stage_input(args.csv, data)
        outcomes, calibrations = replay(args, data)

    windows = next(iter(outcomes.values()))
    premium = CONTRACTS[args.fund].premium
    context = {
        "study": "Historical replay", "fund": args.fund, "horizon_sessions": args.sessions,
        "first_start_date": windows[0].start_date, "last_start_date": windows[-1].start_date,
        "windows_per_strategy": len(windows), "exercise_rule": "positive payoff >= modeled continuation",
        "base_band_half_width_units": args.band_width, "fixed_short_units": SHORT_UNITS,
        "fixed_eighth_short_units": EIGHTH_SHORT_UNITS, "weekly_review_sessions": WEEKLY_REVIEW_SESSIONS,
    }
    subtitle = (f"Historical replay  ·  {args.sessions} sessions  ·  {len(windows):,} windows per strategy"
                f"  ·  Starts {windows[0].start_date} to {windows[-1].start_date}\n"
                f"Exercise: {context['exercise_rule']}")
    if any(name.endswith("_band") for name in outcomes):
        subtitle += f"  ·  Base half-width {args.band_width:g} units"
    if "fixed_short" in outcomes:
        subtitle += f"  ·  Fixed short {SHORT_UNITS:g} units"

    summary = {name: summarize(results, premium) for name, results in outcomes.items()}

    settings = {
        **vars(args), **fingerprint, "title": title, "source_csv": args.csv,
        "calibrations_by_start_year": calibrations, "exercise_rule": context["exercise_rule"],
        "started_at": started.isoformat(),
    }
    with publish_run(destination, sources, settings) as run:
        write_csv(run / "strategy_comparison.csv", (
            {"strategy": name, **metrics, **context} for name, metrics in summary.items()
        ))
        write_csv(run / "window_outcomes.csv", (
            {**context, "strategy": name, "premium_usd": premium, "start_date": r.start_date,
             "calibration_as_of": calibrations[r.start_date.year]["as_of"], "settlement_date": r.end_date,
             "exit_reason": r.reason, "fees_usd": r.fees, "discounted_pnl_usd": r.pnl,
             "premium_excluded_pnl_usd": r.pnl - premium}
            for name, results in outcomes.items() for r in results
        ))
        save_plots(run, args.fund, subtitle, outcomes, summary, premium)
    return destination
