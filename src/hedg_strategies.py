from dataclasses import dataclass
from datetime import date
from typing import Optional

import numpy as np

from .constants import (
    EIGHTH_SHORT_UNITS, RISK_AVERSION, SHORT_UNITS, START_LEVEL, TRADING_FEE,
    WEEKLY_REVIEW_SESSIONS, Contract,
)


@dataclass(frozen=True)
class State:
    date: date
    levels: tuple[float, ...]  # From inception through this close, inclusive.
    sessions_left: int
    contract: Contract
    variance: float | None
    cash: Optional[float] = None  # After interest and distributions, before today's trade.
    discount: float = 1.0  # Discount from this close to inception.
    opening_variance: float | None = None


def unhedged(state: State, position: float) -> float:
    return 0.0


def fixed_short(state: State, position: float) -> float:
    return -SHORT_UNITS


def fixed_eighth_short(state: State, position: float) -> float:
    return -EIGHTH_SHORT_UNITS


def hold_to_expiry(state: State) -> bool:
    """The holder declines early exercise. The engine handles expiry."""
    return False


def band_position(position, target, width):
    """Stay inside the band, or trade just far enough to reach its nearest edge."""
    return np.minimum(np.maximum(position, target - width), target + width)


def delta_band(state, position, *, model, width):
    target = model.delta(model.sessions - state.sessions_left, state.levels[-1], state.variance)
    return band_position(position, target, width)


def minimum_variance_band(state, position, *, model, width):
    target = model.minimum_variance(model.sessions - state.sessions_left, state.levels[-1], state.variance)
    return band_position(position, target, width)


def weekly_minimum_variance_band(state, position, *, model, width):
    elapsed = len(state.levels) - 1
    if elapsed % WEEKLY_REVIEW_SESSIONS == 0:
        return minimum_variance_band(state, position, model=model, width=width)
    return position


def adaptive_delta_band(state, position, *, model, width):
    elapsed = len(state.levels) - 1
    elapsed_fraction = elapsed / (elapsed + state.sessions_left)
    proximity = (state.levels[-1] - START_LEVEL) / (state.contract.barrier - START_LEVEL)
    width *= 1 + elapsed_fraction + np.clip(proximity, 0.0, 1.0)
    return delta_band(state, position, model=model, width=width)


class DPHedge:
    """Minimize expected discounted fees plus the sum of one-session risk penalties."""

    holdings = np.linspace(0, -1, 9)

    def __init__(self, model):
        self.model = model
        self.action_costs = model.dp_action_costs

    @classmethod
    def action_cost_table(cls, model):
        grid = model.grid
        holdings = cls.holdings
        turnover = np.abs(holdings[:, None] - holdings)
        action_costs = np.empty((model.sessions, len(grid.spot), len(holdings)))
        future = np.zeros_like(action_costs[0])
        for day in reversed(range(model.sessions)):
            step = model.step(day)
            discount = model.discounts[day+1]
            covariance = model.betas[day] * step.gain_variance
            error_var = (step.gain_variance[:, None] * holdings**2 - 2*covariance[:, None]*holdings
                         + model.liability_variances[day, :, None])
            costs = RISK_AVERSION / 2 * discount**2 * error_var
            costs += (TRADING_FEE * model.discounts[day] * model.exit_notionals[day, :, None]
                      * np.abs(holdings))
            if day+1 < model.sessions:
                _, live = model.destinations(day, step)
                costs += step.live_operator(live) @ future
            action_costs[day] = costs
            fees = TRADING_FEE * model.discounts[day] * grid.spot
            future = (costs[:, None, :] + fees[:, None, None] * turnover).min(axis=2)
        return action_costs

    def __call__(self, state, position):
        day = self.model.sessions - state.sessions_left
        level = state.levels[-1]
        costs = self.model.grid.at(self.action_costs[day], level, state.variance)
        fee = TRADING_FEE * self.model.discounts[day] * level
        return self.holdings[self.best_action(costs, position, fee)]

    def best_action(self, costs, position, fee):
        trade_sizes = np.abs(self.holdings - np.asarray(position)[..., None])
        scores = costs + np.asarray(fee)[..., None] * trade_sizes
        sizes = np.broadcast_to(trade_sizes, scores.shape)
        magnitudes = np.broadcast_to(abs(self.holdings), scores.shape)
        return np.lexsort((magnitudes, sizes, scores), axis=-1)[..., 0]
