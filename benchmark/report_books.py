"""Evaluate frozen hedge choices on common joint paths, pricing each copula directly."""

import numpy as np
import pandas as pd

from src.constants import ANNUAL_RATE, CONTRACTS, RISK_AVERSION
from src.pricing import PutModel
from src.scenarios import required_premiums
from .backtest_hedges import DEFAULT_BAND_WIDTH, STRATEGIES, load_bars
from .book_selection import (
    FUNDS, PAID, SCENARIOS, TRAIN_PATHS, TRAIN_SEED, candidate_legs, choose_books,
    evaluate_leg, evaluate_policies, selected_configs, selection_metadata,
)
from .combined_book import read_hedges
from .report_spec import BOOK_PATHS, BOOK_SEED, FAMILIES
from .robust_book import T_DF, fit_dependence
from .simulate_hedges import FundPath, TRADE_DATE, contract_dates, forward_calibration
from .uncertainty import paired_difference


def leg_fields(config):
    fields = {}
    for fund, leg in config.items():
        fields[f"{fund}_strategy"] = leg["strategy"]
        fields[f"{fund}_band_width"] = leg.get("band_width")
    return fields


def evaluate_report_books(data_files, config_bytes):
    config = read_hedges(config_bytes)
    histories = {f: load_bars(path, 1) for f, path in data_files.items()}
    tau, correlation, observations = fit_dependence(histories)
    dates = contract_dates()
    train, evaluation, horizons, markets = {}, {}, {}, {}
    menus = {f: candidate_legs(config[f]) for f in FUNDS}
    evaluation_menus = {}
    uniform_books = {}
    for name in ("unhedged", *FAMILIES):
        leg = {"strategy": name}
        if name.endswith("_band"):
            leg["band_width"] = DEFAULT_BAND_WIDTH
        uniform_books[name] = dict.fromkeys(FUNDS, leg)

    for fund in FUNDS:
        market = forward_calibration(histories[fund])
        markets[fund] = market.summary()
        model = PutModel(CONTRACTS[fund], FundPath(dates, market).intervals, market, ANNUAL_RATE)
        menu = menus[fund]
        train[fund], _, policies, horizons[fund] = evaluate_leg(
            model, menu, correlation, fund, TRAIN_PATHS, TRAIN_SEED, (2,))
        # Extra family rows may use a different width from the configured leg.
        # They share the evaluation stream but never enter the selection menu.
        full_menu = list(menu)
        for legs in uniform_books.values():
            leg = legs[fund]
            if leg not in full_menu:
                full_menu.append(leg)
                policies.append(STRATEGIES[leg["strategy"]](model, leg.get("band_width", DEFAULT_BAND_WIDTH)))
        evaluation_menus[fund] = full_menu
        evaluation[fund], _ = evaluate_policies(model, policies, correlation, fund, BOOK_PATHS, BOOK_SEED, (3,))
        del policies, model

    choices, candidates = choose_books(train)
    books = {**uniform_books, **selected_configs(choices, menus)}
    metadata = selection_metadata(menus, choices, candidates, horizons, [2])
    metadata.update(evaluation_spawn_key=[3], evaluation_seed=BOOK_SEED, paths_per_scenario=BOOK_PATHS,
                    evaluation_estimator="direct terminal score of summed leg wealth within scenario",
                    books=books, calibrations=markets, trade_date=TRADE_DATE.isoformat(),
                    kendall_tau=tau.tolist(), correlation=correlation.tolist(), aligned_returns=observations,
                    student_t_df=T_DF)
    samples = []
    for name, legs in books.items():
        for scenario in SCENARIOS:
            frame = pd.DataFrame({
                f: evaluation[f][scenario][:, evaluation_menus[f].index(legs[f])] for f in FUNDS
            })
            frame.insert(0, "path_id", np.arange(1, len(frame) + 1))
            frame.insert(0, "scenario", scenario)
            frame.insert(0, "book", name)
            samples.append(frame)
    return pd.concat(samples, ignore_index=True), metadata


def direct_price(legs):
    total = legs.sum(axis=1)
    price = required_premiums(total, PAID)
    covariance = np.cov(legs, rowvar=False, ddof=0)
    standalone = required_premiums(legs, np.array([CONTRACTS[f].premium for f in FUNDS]))
    np.testing.assert_allclose(price, standalone.sum() + RISK_AVERSION * np.triu(covariance, 1).sum(),
                               rtol=0, atol=1e-10)
    return price


def summarize_books(samples, configs, historical):
    rows, differences = [], []
    path_wealth = {}
    for name, legs in configs.items():
        prices = {}
        for scenario in SCENARIOS:
            selected = samples.loc[(samples.book == name) & (samples.scenario == scenario)].set_index("path_id")
            selected = selected.loc[range(1, BOOK_PATHS + 1), list(FUNDS)]
            values = selected.to_numpy()
            prices[scenario] = direct_price(values)
            path_wealth[name, scenario] = values.sum(axis=1)
        rows.append(dict(book=name, **leg_fields(legs), gaussian=prices["gaussian"], student_t=prices["student_t"],
                         cushion=PAID - max(prices.values()), historical=required_premiums(historical[name], PAID)))
    for scenario in SCENARIOS:
        differences.append(dict(study=scenario, **paired_difference(path_wealth["joint", scenario],
                                                                     path_wealth["independent", scenario])))
    joint, independent = historical["joint"], historical["independent"]
    differences.append(dict(study="historical", delta_required_usd=required_premiums(joint, PAID)
                            - required_premiums(independent, PAID), delta_mean_W=joint.mean()-independent.mean(),
                            delta_sd_W=joint.std()-independent.std()))
    return pd.DataFrame(rows), pd.DataFrame(differences)
