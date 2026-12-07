"""Build the five Results exhibits' numerical inputs from a fresh production run."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

from .backtest_hedges import DEFAULT_BAND_WIDTH, replay
from .combined_book import save_book
from .report_data import assemble
from .report_spec import FUND_PATHS, SEEDS, STRATEGIES
from .runs import PROJECT, run_destination, save_run
from .simulate_hedges import save_simulation
from src.constants import SESSIONS

DATA = PROJECT / "data"
CONFIG = PROJECT / "benchmark/example_book.json"


def run_fund(fund):
    source = str(DATA / f"{fund.lower()}.csv")
    forward = save_simulation(fund, source, FUND_PATHS, SEEDS[fund], strategies=STRATEGIES)
    print(f"{fund} forward complete: {forward.name}", flush=True)
    args = argparse.Namespace(fund=fund, csv=source, sessions=SESSIONS, strategies=STRATEGIES,
                              title=f"{fund} report replay", first_year=2022, band_width=DEFAULT_BAND_WIDTH)
    history = save_run(args, replay)
    print(f"{fund} replay complete: {history.name}", flush=True)
    return forward, history


def book_replay():
    args = argparse.Namespace(config=CONFIG, data_dir=DATA, sessions=SESSIONS, first_year=2022,
                              select_hedges=True, title="Report book selection replay")
    path = save_book(args)
    print(f"Book replay complete: {path.name}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    destination = run_destination("Report results", datetime.now(timezone.utc))
    with ProcessPoolExecutor(max_workers=3) as pool:
        historical_book = pool.submit(book_replay)
        jobs = {fund: pool.submit(run_fund, fund) for fund in SEEDS}
        funds = {fund: job.result() for fund, job in jobs.items()}
        history = historical_book.result()
    assemble(destination, funds, history)
    print(destination, flush=True)


if __name__ == "__main__":
    main()
