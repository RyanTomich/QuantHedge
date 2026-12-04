from dataclasses import dataclass
from datetime import date

import numpy as np

from .constants import (
    EIGHTH_SHORT_UNITS, RISK_AVERSION, SHORT_UNITS, START_LEVEL, TRADING_FEE,
    WEEKLY_REVIEW_SESSIONS, Contract,
)
from .pricing import PROBABILITIES


@dataclass(frozen=True)
class State:
    date: date
    levels: tuple[float, ...]  # From inception through this close, inclusive.
    sessions_left: int
    contract: Contract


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
    return min(max(position, target - width), target + width)


def delta_band(state, position, *, model, width):
    target = model.delta(state.sessions_left, state.levels[-1])
    return band_position(position, target, width)


def minimum_variance_band(state, position, *, model, width):
    target = model.minimum_variance(state.sessions_left, state.levels[-1])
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
    width *= 1 + elapsed_fraction + min(max(proximity, 0.0), 1.0)
    return delta_band(state, position, model=model, width=width)


class DPHedge:
    """Minimize expected discounted fees plus the sum of one-session risk penalties."""

    holdings = np.linspace(0, -1, 9)

    def __init__(self, model):
        self.grid = np.asarray(model.grid)
        sessions = len(model.continuation) - 1
        self.discounts = model.discount ** np.arange(sessions + 1)
        # Each entry excludes the fee to change from the incoming position.
        self.action_costs = np.empty((sessions, len(self.grid), len(self.holdings)))
        next_levels = np.outer(model.price_factors, self.grid)
        gains = next_levels * model.with_distribution - self.grid / model.discount
        turnover = np.abs(self.holdings[:, None] - self.holdings)

        for day in reversed(range(sessions)):
            remaining = sessions - day - 1
            discount = self.discounts[day + 1]
            liabilities = np.array([[model.value(remaining, s) for s in branch]
                                    for branch in next_levels])
            # Center across the three possible closes at each price and holding.
            errors = discount * (gains[:, :, None] * self.holdings - liabilities[:, :, None])
            errors -= np.average(errors, axis=0, weights=PROBABILITIES)
            costs = RISK_AVERSION / 2 * np.average(errors**2, axis=0, weights=PROBABILITIES)

            for probability, levels in zip(PROBABILITIES, next_levels):
                unit_fees = TRADING_FEE * discount * levels
                future = unit_fees[:, None] * np.abs(self.holdings)
                if remaining:
                    live = np.array([s < model.contract.barrier and not model.exercise_at(remaining, s)
                                     for s in levels])
                    # At each live close choose a new holding, paying for the change.
                    next_costs = self._interpolate(day + 1, levels[live])
                    trades = unit_fees[live, None, None] * turnover
                    future[live] = (trades + next_costs[:, None, :]).min(axis=2)
                costs += probability * future
            self.action_costs[day] = costs

    def _interpolate(self, day, level):
        """Interpolate all candidate costs together at one or more live prices."""
        upper = np.clip(self.grid.searchsorted(level, side="right"), 1, len(self.grid) - 1)
        lower = upper - 1
        weight = (level - self.grid[lower]) / (self.grid[upper] - self.grid[lower])
        costs = self.action_costs[day]
        return costs[lower] + weight[..., None] * (costs[upper] - costs[lower])

    def __call__(self, state, position):
        day = len(state.levels) - 1
        level = state.levels[-1]
        trade_sizes = np.abs(self.holdings - position)
        scores = self._interpolate(day, level) + TRADING_FEE * self.discounts[day] * level * trade_sizes
        # Primary key is score, then turnover, then absolute position.
        best = np.lexsort((np.abs(self.holdings), trade_sizes, scores))[0]
        return float(self.holdings[best])
