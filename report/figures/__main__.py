"""Generate report figures from completed backtest directories."""

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .book_plots import save_book_plots
from .plots import save_plots


@dataclass
class FundOutcome:
    start_date: date
    pnl: float
    fees: float
    reason: str


@dataclass
class BookOutcome:
    start_date: date
    pnl: float
    legs: dict


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        yield from csv.DictReader(source)


def render_fund(run):
    rows = list(read_rows(run / "strategy_comparison.csv"))
    context = rows[0]
    metrics = ("objective_L_usd", "sd_discounted_pnl_usd", "mean_discounted_pnl_usd", "mean_fees_usd")
    summary = {r["strategy"]: {key: float(r[key]) for key in metrics} for r in rows}
    outcomes = {name: [] for name in summary}
    for r in read_rows(run / "window_outcomes.csv"):
        outcomes[r["strategy"]].append(FundOutcome(
            date.fromisoformat(r["start_date"]), float(r["discounted_pnl_usd"]),
            float(r["fees_usd"]), r["exit_reason"],
        ))
    save_plots(run.name, outcomes, summary, float(context["premium_usd"]))


def render_book(run):
    settings = json.loads((run / "snapshot/run.json").read_text(encoding="utf-8"))
    summary = {r["book"]: r for r in read_rows(run / "book_summary.csv")}
    leg_premiums = settings["leg_premiums_usd"]
    books = {name: [] for name in summary}
    for r in read_rows(run / "book_outcomes.csv"):
        books[r["book"]].append(BookOutcome(
            date.fromisoformat(r["start_date"]), float(r["discounted_pnl_usd"]),
            {fund: float(r[f"{fund.lower()}_discounted_pnl_usd"]) for fund in leg_premiums},
        ))
    chosen = summary["joint" if "joint" in summary else "chosen_hedges"]
    save_book_plots(run.name, books,
                    settings["matched_standalone_required_premiums_usd"], settings["pairwise_adjustments_usd"],
                    float(chosen["historical_required_premium_usd"]), float(chosen["premium_usd"]), leg_premiums)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="one or more saved run directories")
    args = parser.parse_args()
    for run in args.runs:
        run = run.resolve()
        try:
            if (run / "strategy_comparison.csv").is_file():
                render_fund(run)
            elif (run / "book_summary.csv").is_file():
                render_book(run)
            else:
                parser.error(f"{run} has no fund or book summary CSV")
        except (OSError, KeyError, ValueError, IndexError) as error:
            parser.error(f"cannot render {run}: {error}")


if __name__ == "__main__":
    main()
