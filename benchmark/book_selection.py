"""Choose named hedges independently or jointly, using common, out-of-sample scenarios."""
from itertools import combinations, product

import numpy as np
from scipy.special import ndtr, stdtr

from src.constants import ANNUAL_RATE, CONTRACTS, RISK_AVERSION
from src.pricing import PutModel
from src.scenarios import forward_paths, required_premiums
from .backtest_hedges import DEFAULT_BAND_WIDTH, STRATEGIES, backtest, calibration, filtered_bars
from .combined_book import BookWindow, check_calendars
from .simulate_hedges import FundPath

FUNDS = tuple(CONTRACTS)
SCENARIOS = ("gaussian", "student_t")
TRAIN_PATHS = 4096
TRAIN_SEED = 193251
MENU = ("unhedged", "dp_hedge", "weekly_minimum_variance_band", "terminal_rollout",
        "settlement_horizon", "dp_weekly_blend")
PAID = sum(c.premium for c in CONTRACTS.values())


def candidate_legs(configured):
    legs = [configured]
    for name in MENU:
        leg = {"strategy": name}
        if name.endswith("_band"):
            leg["band_width"] = DEFAULT_BAND_WIDTH
        if leg not in legs:
            legs.append(leg)
    return legs


def evaluate_leg(model, legs, correlation, fund, paths, seed, spawn_key):
    """Restart the same joint stream for each ETF. Only one fund's tables occupy memory."""
    policies = [STRATEGIES[leg["strategy"]](model, leg.get("band_width", DEFAULT_BAND_WIDTH)) for leg in legs]
    horizon = next(p.selection for p in policies if hasattr(p, "selection"))
    wealth, fees = evaluate_policies(model, policies, correlation, fund, paths, seed, spawn_key)
    return wealth, fees, policies, horizon


def evaluate_policies(model, policies, correlation, fund, paths, seed, spawn_key):
    from .robust_book import T_DF, copula_factor

    factor = copula_factor(correlation)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=spawn_key))
    outcomes = {s: [] for s in SCENARIOS}
    fees = {s: [] for s in SCENARIOS}
    for offset in range(0, paths, 512):
        count = min(512, paths - offset)
        normal = (rng.standard_normal((count, model.sessions, len(FUNDS))) @ factor.T)[..., FUNDS.index(fund)]
        student = normal / np.sqrt(rng.chisquare(T_DF, normal.shape) / T_DF)
        for s, uniforms in zip(SCENARIOS, (ndtr(normal), stdtr(T_DF, student))):
            batch = forward_paths(model, policies, uniforms)
            outcomes[s].append(batch.wealth)
            fees[s].append(batch.fees.mean(axis=0) * count)
    return ({s: np.concatenate(x) for s, x in outcomes.items()},
            {s: np.sum(x, axis=0) / paths for s, x in fees.items()})


def score_books(samples):
    """Both copulas share the ETF marginal laws; only their covariance adjustments differ."""
    standalone = [np.mean([required_premiums(samples[f][s], CONTRACTS[f].premium) for s in SCENARIOS], axis=0)
                  for f in FUNDS]
    adjustments = {}
    for scenario in SCENARIOS:
        centered = [samples[f][scenario] - samples[f][scenario].mean(axis=0) for f in FUNDS]
        adjustments[scenario] = {(i, j): RISK_AVERSION * centered[i].T @ centered[j] / len(centered[i])
                                 for i, j in combinations(range(len(FUNDS)), 2)}
    return standalone, adjustments


def book_parts(scores, indices, scenario):
    standalone, adjustments = scores
    parts = {f"{fund.lower()}_standalone_usd": float(standalone[i][indices[i]]) for i, fund in enumerate(FUNDS)}
    for (i, j), covariance in adjustments[scenario].items():
        parts[f"{FUNDS[i].lower()}_{FUNDS[j].lower()}_adjustment_usd"] = float(covariance[indices[i], indices[j]])
    return parts


def choose_books(samples):
    scores = score_books(samples)
    standalone = scores[0]
    candidates = []
    for indices in product(*(range(len(values)) for values in standalone)):
        prices = {s: sum(book_parts(scores, indices, s).values()) for s in SCENARIOS}
        candidates.append({"indices": indices, **prices})
    best = min(candidates, key=lambda row: max(row[s] for s in SCENARIOS))
    choices = {"configured": (0,) * len(FUNDS),
               "independent": tuple(int(np.argmin(x)) for x in standalone), "joint": best["indices"]}
    return choices, candidates


def selected_configs(choices, menus):
    return {name: {f: menus[f][j] for f, j in zip(FUNDS, ix)} for name, ix in choices.items()}


def selection_metadata(menus, choices, candidates, horizons, stream):
    return {"menus": menus, "standalone_estimator": "average of common-marginal scenario estimates",
            "training_paths_per_scenario": TRAIN_PATHS, "training_seed": TRAIN_SEED,
            "training_spawn_key": stream, "training_book_premiums": candidates,
            "settlement_selection": horizons, "chosen": selected_configs(choices, menus)}


def paired_book_estimates(samples, indices):
    """Per-path contributions to pooled standalone premiums and each scenario's covariance."""
    standalone = 0
    covariances = {}
    means = []
    for scenario in SCENARIOS:
        legs = np.column_stack([samples[f][scenario][:, i] for f, i in zip(FUNDS, indices)])
        means.append(legs.mean(axis=0).sum())
        centered = legs - legs.mean(axis=0)
        standalone += (PAID - legs.sum(axis=1) + RISK_AVERSION / 2 * (centered**2).sum(axis=1)) / len(SCENARIOS)
        covariances[scenario] = RISK_AVERSION * sum(centered[:, i] * centered[:, j]
                                                     for i, j in combinations(range(len(FUNDS)), 2))
    return np.mean(means), {s: standalone + covariance for s, covariance in covariances.items()}


def forward_selection(config, markets, dates, correlation, paths, seed):
    if paths < 1 or seed < 0:
        raise ValueError("paths must be positive and seed must be nonnegative")
    train, test, fees, horizons = {}, {}, {}, {}
    menus = {f: candidate_legs(config[f]) for f in FUNDS}
    for f in FUNDS:
        model = PutModel(CONTRACTS[f], FundPath(dates, markets[f]).intervals, markets[f], ANNUAL_RATE)
        train[f], _, policies, horizons[f] = evaluate_leg(model, menus[f], correlation, f, TRAIN_PATHS, TRAIN_SEED, (2,))
        test[f], fees[f] = evaluate_policies(model, policies, correlation, f, paths, seed, (3,))
        del model, policies
    choices, candidates = choose_books(train)
    scores = score_books(test)
    configs = selected_configs(choices, menus)
    rows = []
    reference = paired_book_estimates(test, choices["independent"])[1]
    for name, indices in choices.items():
        mean, contributions = paired_book_estimates(test, indices)
        mean_fees = np.mean([sum(fees[f][s][j] for f, j in zip(FUNDS, indices)) for s in SCENARIOS])
        scenario_rows = []
        for scenario in SCENARIOS:
            parts = book_parts(scores, indices, scenario)
            price = sum(parts.values())
            difference = contributions[scenario] - reference[scenario]
            margin = 1.96 * difference.std(ddof=1) / np.sqrt(paths) if paths > 1 else np.nan
            # Invert L = -mean + gamma*variance/2 using the common marginal mean.
            variance = 2 * (price - PAID + mean) / RISK_AVERSION
            row = {"book": name, "scenario": scenario, "binding_model": scenario, "paid_premium_usd": PAID,
                   "required_premium_usd": price, "objective_L_usd": price - PAID, "cushion_usd": PAID - price,
                   "mean_fees_usd": mean_fees, "mean_discounted_pnl_usd": mean,
                   "sd_discounted_pnl_usd": np.sqrt(max(0, variance)) if variance >= -1e-12 else None,
                   "delta_vs_independent_usd": difference.mean(), "paired_95_low_usd": difference.mean() - margin,
                   "paired_95_high_usd": difference.mean() + margin,
                   **{f.lower()+"_strategy": configs[name][f]["strategy"] for f in FUNDS}, **parts}
            scenario_rows.append(row)
        binding = max(scenario_rows, key=lambda r: r["required_premium_usd"])
        rows.extend([*scenario_rows, {**binding, "scenario": "robust"}])
    metadata = selection_metadata(menus, choices, candidates, horizons, [2])
    metadata["evaluation_spawn_key"] = [3]
    return rows, metadata


def historical_selection(histories, config, sessions, first_year):
    from .robust_book import fit_dependence

    check_calendars(histories)
    starts = {f: {bar.date: i for i, bar in enumerate(histories[f][:-sessions])} for f in FUNDS}
    shared = sorted(set.intersection(*(set(x) for x in starts.values())))
    menus = {f: candidate_legs(config[f]) for f in FUNDS}
    books = {name: [] for name in ("configured", "independent", "joint", "all_unhedged")}
    metadata = {}
    for year in sorted({d.year for d in shared if first_year is None or d.year >= first_year}):
        dates = [d for d in shared if d.year == year]
        first = {f: starts[f][dates[0]] for f in FUNDS}
        if any(i == 0 or histories[f][i - 1].date.year != year - 1 for f, i in first.items()):
            continue
        markets = {f: calibration(histories[f][:first[f]]) for f in FUNDS}
        if any(m is None for m in markets.values()):
            continue
        cutoff = histories[FUNDS[0]][first[FUNDS[0]] - 1].date
        _, correlation, count = fit_dependence(histories, as_of=cutoff)
        train, history, horizons = {}, {}, {}
        for f in FUNDS:
            bars = histories[f]
            previous = first[f] - 1
            model = PutModel(CONTRACTS[f], [1/252] * sessions, markets[f], bars[previous].rate)
            train[f], _, policies, horizons[f] = evaluate_leg(
                model, menus[f], correlation, f, TRAIN_PATHS, TRAIN_SEED, (2, year))
            filtered = filtered_bars(markets[f], bars[previous:starts[f][dates[-1]] + sessions + 1])
            history[f] = []
            for day in dates:
                i = starts[f][day] - first[f]
                window = filtered[i:i + sessions + 1]
                history[f].append([backtest(window, CONTRACTS[f], p, exercise=model.exercise) for p in policies])
            del model, policies
        choices, candidates = choose_books(train)
        choices["all_unhedged"] = tuple(menus[f].index({"strategy": "unhedged"}) for f in FUNDS)
        for name, ix in choices.items():
            books[name].extend(BookWindow(d, {f: history[f][i][j] for f, j in zip(FUNDS, ix)})
                               for i, d in enumerate(dates))
        metadata[year] = {**selection_metadata(menus, choices, candidates, horizons, [2, year]),
                          "as_of": cutoff.isoformat(), "aligned_returns": count, "correlation": correlation.tolist(),
                          "markets": {f: {**markets[f].summary(), "rate": histories[f][first[f]-1].rate} for f in FUNDS}}
    if not metadata:
        raise ValueError("no matched windows with five years of prior calibration history")
    return books, metadata
