"""Assemble full-precision exhibit data and publish a reproducible report run."""

import json
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.constants import CONTRACTS, RISK_AVERSION, TRADING_FEE
from src.scenarios import required_premiums
from .book_selection import FUNDS
from .report_books import evaluate_report_books, leg_fields, summarize_books
from .report_spec import FAMILIES, FUND_PATHS, PAIRS, REASONS, SEEDS, STRATEGIES
from .runs import PROJECT, SNAPSHOT_FILES, publish_run, snapshot_sources, stage_input
from .simulate_hedges import TRADE_DATE
from .uncertainty import paired_difference


def metadata(path):
    return json.loads((path / "snapshot/run.json").read_text())


def aligned_outcomes(folder, historical):
    filename, key = ("window_outcomes.csv", "start_date") if historical else ("path_outcomes.csv", "path_id")
    raw = pd.read_csv(folder / filename, float_precision="round_trip")
    wealth = raw.pivot(index=key, columns="strategy", values="discounted_pnl_usd")[list(STRATEGIES)]
    if not np.isfinite(wealth).all().all() or len(raw) != wealth.size:
        raise ValueError(f"Incomplete policy outcomes in {folder}")
    for column in ("exit_reason", "settlement_date"):
        values = raw.pivot(index=key, columns="strategy", values=column)
        if not values.eq(values.unhedged, axis=0).all().all():
            raise ValueError(f"Unmatched {column} in {folder}")
    cash = raw.loc[raw.strategy == "unhedged"].set_index(key).loc[wealth.index]
    if not cash.exit_reason.isin(REASONS).all() or not cash.fees_usd.eq(0).all():
        raise ValueError(f"Unexpected settlement or cash-only fee in {folder}")
    if historical:
        if raw.settlement_date.max() > TRADE_DATE.isoformat():
            raise ValueError("Historical replay extends beyond the pricing cutoff")
        np.testing.assert_allclose(raw.discounted_pnl_usd - raw.premium_usd, raw.premium_excluded_pnl_usd)
        if not (raw.calibration_as_of < raw.start_date).all():
            raise ValueError("Historical calibration must precede each opening")
    return wealth, raw.groupby("strategy").fees_usd.mean(), cash.exit_reason


def settlement_rows(fund, study, outcomes, reasons, representative):
    rows = []
    for reason in REASONS:
        subset = outcomes.loc[reasons == reason]
        for name in ("unhedged", representative):
            x = subset[name]
            rows.append(dict(fund=fund, study=study, strategy=name, reason=reason, count=len(x),
                             share=len(x)/len(outcomes), mean_X=x.mean(), p10=x.quantile(.1), p90=x.quantile(.9)))
    return rows


def standalone(funds):
    forward, history, comparisons, settlements = [], [], [], []
    histories = {}
    for fund, (sim, replay) in funds.items():
        paid = CONTRACTS[fund].premium
        wealth, fees, reasons = aligned_outcomes(sim, False)
        if list(wealth.index) != list(range(1, FUND_PATHS + 1)):
            raise ValueError(f"Incomplete forward paths for {fund}")
        prices = pd.Series(required_premiums(wealth.to_numpy(), paid), index=wealth.columns)
        best = min(FAMILIES, key=prices.__getitem__)
        for name in STRATEGIES:
            w = wealth[name]
            forward.append(dict(fund=fund, strategy=name, paths=len(w), paid=paid, fees=fees[name],
                                sd_W=w.std(ddof=0), mean_W=w.mean(), L=prices[name]-paid,
                                required=prices[name], cushion=paid-prices[name]))
        saved = pd.read_csv(sim / "paired_vs_dp.csv").set_index("strategy")
        for name, reference in PAIRS:
            result = paired_difference(wealth[name].to_numpy(), wealth[reference].to_numpy())
            np.testing.assert_allclose(result["delta_required_usd"], prices[name]-prices[reference], atol=1e-12)
            if reference == "dp_hedge":
                np.testing.assert_allclose(list(result.values()), saved.loc[name, list(result)].to_numpy(), atol=1e-12)
            comparisons.append(dict(fund=fund, strategy=name, comparator=reference, **result))
        settlements.extend(settlement_rows(fund, "forward", wealth-paid, reasons, best))

        wealth, fees, reasons = aligned_outcomes(replay, True)
        histories[fund] = wealth
        x = wealth-paid
        prices = pd.Series(required_premiums(wealth.to_numpy(), paid), index=wealth.columns)
        tail_count = ceil(len(x)/20)
        for name in STRATEGIES:
            history.append(dict(fund=fund, strategy=name, first=wealth.index[0], last=wealth.index[-1],
                                openings=len(x), tail_count=tail_count, mean_X=x[name].mean(), fees=fees[name],
                                sd_X=x[name].std(ddof=0), tail_X=x[name].nsmallest(tail_count).mean(),
                                required=prices[name], delta_DP=prices[name]-prices["dp_hedge"]))
        settlements.extend(settlement_rows(fund, "historical", x, reasons, best))
    datasets = dict(standalone_forward=forward, standalone_historical=history, paired_premiums=comparisons,
                    settlement_outcomes=settlements)
    return {name: pd.DataFrame(rows) for name, rows in datasets.items()}, histories


def historical_books(histories, book_run, cohorts):
    raw = pd.read_csv(book_run / "book_outcomes.csv", float_precision="round_trip")
    selected = raw.pivot(index="start_date", columns="book", values="discounted_pnl_usd")
    dates = selected.index
    for frame in histories.values():
        pd.testing.assert_index_equal(frame.index, dates)
    series = {name: sum(frame[name] for frame in histories.values()) for name in ("unhedged", *FAMILIES)}
    np.testing.assert_allclose(series["unhedged"], selected.all_unhedged, atol=1e-10)
    for name in ("configured", "independent", "joint"):
        series[name] = selected[name]
    rows = []
    for year, cohort in sorted(cohorts.items()):
        openings = dates[dates.str.startswith(year)]
        if not len(openings) or cohort["as_of"] >= openings[0]:
            raise ValueError(f"Invalid book calibration cutoff or empty cohort for {year}")
        for rule in ("configured", "independent", "joint"):
            legs = cohort["chosen"][rule]
            matching = raw.loc[(raw.book == rule) & raw.start_date.isin(openings)].set_index("start_date").loc[openings]
            for fund, leg in legs.items():
                prefix = fund.lower()
                if not matching[f"{prefix}_strategy"].eq(leg["strategy"]).all():
                    raise ValueError(f"Historical {fund} holdings disagree with {year} {rule} selection")
            rows.append(dict(year=year, rule=rule, cutoff=cohort["as_of"], **leg_fields(legs),
                             openings=len(openings)))
    return {name: values.to_numpy() for name, values in series.items()}, pd.DataFrame(rows)


def assemble(destination, funds, book_run):
    book_meta = metadata(book_run)
    tables, histories = standalone(funds)
    hist_books, tables["annual_book_choices"] = historical_books(
        histories, book_run, book_meta["selections_by_opening_year"])
    print("Evaluating the nine frozen books on common joint paths", flush=True)
    with TemporaryDirectory() as tmp:
        paths = {fund: Path(tmp) / f"{fund.lower()}.csv" for fund in FUNDS}
        inputs = {fund: stage_input(PROJECT / "data" / p.name, p) for fund, p in paths.items()}
        for fund, folders in funds.items():
            hashes = {metadata(p)["csv_sha256"] for p in folders}
            hashes.add(book_meta["inputs"][fund]["csv_sha256"])
            if hashes != {inputs[fund]["csv_sha256"]}:
                raise ValueError(f"Input changed during the {fund} benchmark")
        config_bytes = (book_run / "book.json").read_bytes()
        samples, forward_meta = evaluate_report_books(paths, config_bytes)
    tables["book_prices"], tables["book_selection_differences"] = summarize_books(
        samples, forward_meta["books"], hist_books)
    settings = dict(study="Report results", inputs=inputs, configuration=json.loads(config_bytes),
                    standalone_paths=FUND_PATHS, standalone_seeds=SEEDS, trading_fee=TRADING_FEE,
                    risk_aversion=RISK_AVERSION, pandas_version=pd.__version__, forward_book=forward_meta,
                    historical_cutoffs={y: c["as_of"] for y, c in book_meta["selections_by_opening_year"].items()},
                    child_runs={f: {s: str(p.relative_to(PROJECT)) for s, p in zip(("forward", "historical"), folders)}
                                for f, folders in funds.items()},
                    historical_book_run=str(book_run.relative_to(PROJECT)))
    sources = snapshot_sources((*SNAPSHOT_FILES, "benchmark/simulate_hedges.py", "benchmark/combined_book.py",
                                "benchmark/book_selection.py", "benchmark/robust_book.py", "benchmark/report_books.py",
                                "benchmark/report_data.py", "benchmark/report_spec.py", "benchmark/report_results.py",
                                "benchmark/uncertainty.py", "report/generate_results.py", "report/terminology.py",
                                "report/figures/style.py",
                                "report/figures/requirements.txt"))
    with publish_run(destination, sources, settings) as run:
        samples.to_csv(run / "book_path_wealth.csv", index=False)
        for name, table in tables.items():
            table.to_csv(run / f"{name}.csv", index=False)
