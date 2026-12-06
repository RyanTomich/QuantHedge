"""Replay common forward paths under the model's own calendar, rate and holder rule."""
from dataclasses import dataclass, replace

import numpy as np

from .constants import RISK_AVERSION, START_LEVEL, TRADING_FEE
from .hedg_strategies import State


def simulated_levels(market, intervals, rate, uniforms):
    indices = market.cumulative_weights.searchsorted(uniforms)
    paths = np.arange(len(indices))
    spots = np.empty((len(intervals) + 1, len(paths)))
    variances = np.empty_like(spots)
    spots[0] = START_LEVEL
    variances[0] = market.initial_variance
    shocks = market.quadrature[0]
    for day, dt in enumerate(intervals):
        index = indices[:, day]
        variance = variances[day]
        spots[day + 1] = spots[day] * market.price_factors(variance, dt, rate)[paths, index]
        variances[day + 1] = market.next_variance(variance, np.sqrt(variance) * shocks[index])
    return spots, variances


@dataclass
class PathScores:
    wealth: np.ndarray
    fees: np.ndarray
    end: np.ndarray
    reason: np.ndarray


def forward_paths(model, policies, uniforms, dates=None):
    """One self-financing account per path and policy; stop at the same close for all."""
    spots, variances = simulated_levels(model.market, model.intervals, model.rate, uniforms)
    count = len(uniforms)
    active = np.ones(count, dtype=bool)
    end = np.full(count, model.sessions)
    reason = np.full(count, "expiry", dtype="U10")
    policies = [p.for_path() if hasattr(p, "for_path") else p for p in policies]
    holdings = np.zeros((len(policies), count))
    wealth = np.full_like(holdings, model.contract.premium)
    fees = np.zeros_like(holdings)
    levels = []
    for day, (spot, variance, discount) in enumerate(zip(spots, variances, model.discounts)):
        if day:
            growth = np.exp(model.market.distribution_yield * model.intervals[day - 1])
            wealth += holdings * (discount * growth * spot - model.discounts[day - 1] * spots[day - 1])
        intrinsic = model.contract.strike - spot
        knocked = (day > 0) & (spot >= model.contract.barrier)
        exercise = (day > 0) & (day < model.sessions) & (intrinsic > 0) & (
            intrinsic >= model.grid.at(model.continuation[day], spot, variance)
        )
        stopping = active & (knocked | exercise | (day == model.sessions))
        end[stopping] = day
        reason[stopping & exercise] = "exercise"
        reason[stopping & knocked] = "knock-out"
        active &= ~stopping
        # Completed accounts have zero holdings. Give policies a live quote for their unused columns.
        levels.append(np.where(active, spot, START_LEVEL))
        state = State(dates[day] if dates is not None else None, levels, model.sessions - day,
                      model.contract, variance, discount=discount, opening_variance=model.market.initial_variance)
        for j, policy in enumerate(policies):
            new = 0.0
            if active.any():
                cash = wealth[j] / discount - holdings[j] * spot
                new = np.where(active, policy(replace(state, cash=cash), holdings[j]), 0)
            cost = TRADING_FEE * spot * abs(new - holdings[j])
            fees[j] += cost
            wealth[j] -= discount * cost
            holdings[j] = new
        wealth[:, stopping] -= discount * np.where(knocked[stopping], 0, np.maximum(intrinsic[stopping], 0))
        if not active.any():
            break
    return PathScores(wealth.T, fees.T, end, reason)


def required_premiums(wealth, paid):
    return paid - wealth.mean(axis=0) + RISK_AVERSION / 2 * wealth.var(axis=0)
