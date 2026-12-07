"""Historical replay of one VTI, GLD and XLK contract held together."""

import argparse
import json
from dataclasses import dataclass
from datetime import date, datetime, timezone
from itertools import combinations
from math import isclose, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.constants import CONTRACTS, EIGHTH_SHORT_UNITS, RISK_AVERSION, SESSIONS, SHORT_UNITS, WEEKLY_REVIEW_SESSIONS
from .backtest_hedges import DEFAULT_BAND_WIDTH, STRATEGIES, Result, compare_hedges, load_bars
from .runs import (
    SNAPSHOT_FILES, publish_run, run_destination, snapshot_sources, stage_input, summarize, write_csv,
)


@dataclass(frozen=True)
class BookWindow:
    start_date: date
    legs: dict[str, Result]

    @property
    def pnl(self):
        return sum(leg.pnl for leg in self.legs.values())

    @property
    def fees(self):
        return sum(leg.fees for leg in self.legs.values())


def unique_keys(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"duplicate config key {key!r}")
        values[key] = value
    return values


def read_hedges(config_bytes):
    config = json.loads(config_bytes, object_pairs_hook=unique_keys)
    if not isinstance(config, dict) or config.keys() != CONTRACTS.keys():
        raise ValueError(f"config must specify exactly {', '.join(CONTRACTS)}")
    for fund, leg in config.items():
        if not isinstance(leg, dict) or leg.keys() - {"strategy", "band_width"}:
            raise ValueError(f"{fund} needs a strategy and optionally a band_width")
        name = leg.get("strategy")
        if not isinstance(name, str) or name not in STRATEGIES:
            raise ValueError(f"{fund} strategy must be one of {', '.join(STRATEGIES)}")
        if name.endswith("_band"):
            width = leg.setdefault("band_width", DEFAULT_BAND_WIDTH)
            if type(width) not in (int, float) or not isfinite(width) or width < 0:
                raise ValueError(f"{fund} band_width must be finite and nonnegative")
        elif "band_width" in leg:
            raise ValueError(f"{fund} strategy {name} does not use a band_width")
    return config


def check_calendars(histories):
    first = max(bars[0].date for bars in histories.values())
    last = min(bars[-1].date for bars in histories.values())
    if first > last:
        raise ValueError("no common trading dates across the three funds")
    dates = {fund: [b.date for b in bars if first <= b.date <= last]
             for fund, bars in histories.items()}
    for fund, calendar in dates.items():
        if calendar != dates["VTI"]:
            raise ValueError(f"{fund} and VTI trading dates disagree during the shared history")


def replay_book(histories, hedges, sessions, *, first_year=None):
    check_calendars(histories)
    calibrations = {}
    indexed = {}
    for fund, bars in histories.items():
        leg = hedges[fund]
        strategies = list(dict.fromkeys((leg["strategy"], "unhedged")))
        try:
            results, calibrations[fund] = compare_hedges(
                fund, bars, sessions, leg.get("band_width", DEFAULT_BAND_WIDTH), strategies, first_year=first_year,
            )
        except ValueError as error:
            raise ValueError(f"{fund}: {error}") from error
        indexed[fund] = {name: {r.start_date: r for r in windows} for name, windows in results.items()}

    starts = sorted(set.intersection(*(set(results["unhedged"]) for results in indexed.values())))
    if not starts:
        raise ValueError("no common eligible contract windows across the three funds")
    chosen = {fund: hedges[fund]["strategy"] for fund in CONTRACTS}
    strategies = {"chosen_hedges": chosen, "all_unhedged": dict.fromkeys(CONTRACTS, "unhedged")}
    books = {}
    for book, names in strategies.items():
        books[book] = [BookWindow(start, {fund: indexed[fund][name][start] for fund, name in names.items()})
                       for start in starts]
    return books, strategies, calibrations


def premium_components(windows):
    """Decompose historical book P* using the matched sample and population covariance."""
    standalone = {}
    centered = {}
    for fund, contract in CONTRACTS.items():
        legs = [window.legs[fund] for window in windows]
        standalone[fund] = summarize(legs, contract.premium)["historical_required_premium_usd"]
        x = np.array([leg.pnl - contract.premium for leg in legs])
        centered[fund] = x - x.mean()
    adjustments = {
        f"{a} + {b}": RISK_AVERSION * float(np.mean(centered[a] * centered[b]))
        for a, b in combinations(CONTRACTS, 2)
    }
    return standalone, adjustments


def outcome_rows(books, strategies, premium, selections=None):
    for book, windows in books.items():
        for window in windows:
            row = {
                "book": book, "start_date": window.start_date, "fees_usd": window.fees,
                "discounted_pnl_usd": window.pnl, "premium_excluded_pnl_usd": window.pnl - premium,
            }
            chosen = selections[window.start_date.year]["chosen"][book] if selections else None
            for fund, leg in window.legs.items():
                prefix = fund.lower()
                row[f"{prefix}_strategy"] = chosen[fund]["strategy"] if chosen else strategies[book][fund]
                row[f"{prefix}_discounted_pnl_usd"] = leg.pnl
                row[f"{prefix}_fees_usd"] = leg.fees
                row[f"{prefix}_settlement_date"] = leg.end_date
                row[f"{prefix}_exit_reason"] = leg.reason
            yield row


def save_book(args):
    started = datetime.now(timezone.utc)
    destination = run_destination(args.title, started)
    config_bytes = args.config.read_bytes()
    hedges = read_hedges(config_bytes)
    select = getattr(args, "select_hedges", False)
    first_year = getattr(args, "first_year", None)
    sources = [*SNAPSHOT_FILES, "benchmark/combined_book.py"]
    if select:
        sources.extend(["benchmark/book_selection.py", "benchmark/simulate_hedges.py",
                        "benchmark/uncertainty.py", "benchmark/robust_book.py"])
    sources = snapshot_sources(sources)
    histories, inputs = {}, {}
    with TemporaryDirectory() as temporary:
        for fund in CONTRACTS:
            filename = f"{fund.lower()}.csv"
            staged = Path(temporary) / filename
            inputs[fund] = stage_input(args.data_dir / filename, staged)
            histories[fund] = load_bars(staged, args.sessions)

    selections = None
    if select:
        from .book_selection import historical_selection
        books, selections = historical_selection(histories, hedges, args.sessions, first_year)
        strategies = {}
        for book in books:
            strategies[book] = {}
            for fund in CONTRACTS:
                names = {cohort["chosen"][book][fund]["strategy"] for cohort in selections.values()}
                strategies[book][fund] = names.pop() if len(names) == 1 else "varies by opening year"
        calibrations = {f: {y: dict(**c["markets"][f], as_of=c["as_of"]) for y, c in selections.items()}
                        for f in CONTRACTS}
    else:
        books, strategies, calibrations = replay_book(histories, hedges, args.sessions, first_year=first_year)
    primary = "joint" if select else "chosen_hedges"
    chosen = books[primary]
    premium = sum(contract.premium for contract in CONTRACTS.values())
    context = {
        "study": "Historical replay", "horizon_sessions": args.sessions, "matched_windows": len(chosen),
        "first_start_date": chosen[0].start_date.isoformat(), "last_start_date": chosen[-1].start_date.isoformat(),
    }
    summary = {}
    for book, windows in books.items():
        metrics = summarize(windows, premium)
        metrics["historical_premium_cushion_usd"] = premium - metrics["historical_required_premium_usd"]
        summary[book] = {"book": book, **metrics, **context,
                         **{f"{fund.lower()}_strategy": name for fund, name in strategies[book].items()}}

    standalone, adjustments = premium_components(chosen)
    required = summary[primary]["historical_required_premium_usd"]
    if not isclose(sum(standalone.values()) + sum(adjustments.values()), required, abs_tol=1e-10):
        raise ValueError("historical required premium does not reconcile with the leg covariances")

    settings = {
        **context, "title": args.title, "started_at": started.isoformat(), "hedges": hedges,
        "inputs": inputs, "calibrations_by_fund_and_year": calibrations, "paid_premium_usd": premium,
        "leg_premiums_usd": {fund: contract.premium for fund, contract in CONTRACTS.items()},
        "risk_aversion": RISK_AVERSION, "fixed_short_units": SHORT_UNITS,
        "fixed_eighth_short_units": EIGHTH_SHORT_UNITS, "weekly_review_sessions": WEEKLY_REVIEW_SESSIONS,
        "exercise_rule": "positive payoff >= modeled continuation",
        "matched_standalone_required_premiums_usd": standalone, "pairwise_adjustments_usd": adjustments,
    }
    if selections:
        settings["selections_by_opening_year"] = selections
    with publish_run(destination, sources, settings) as run:
        (run / "book.json").write_bytes(config_bytes)
        write_csv(run / "book_summary.csv", summary.values())
        write_csv(run / "book_outcomes.csv", outcome_rows(books, strategies, premium, selections))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="JSON specifying one hedge per fund")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="directory containing the three fund CSVs")
    parser.add_argument("--sessions", type=int, default=SESSIONS)
    parser.add_argument("--title", default="Combined book historical replay")
    parser.add_argument("--select-hedges", action="store_true", help="select independent and joint hedges each opening year")
    parser.add_argument("--first-year", type=int, help="first opening year to replay")
    args = parser.parse_args()
    try:
        path = save_book(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved comparison to {path / 'book_summary.csv'}")


if __name__ == "__main__":
    main()
