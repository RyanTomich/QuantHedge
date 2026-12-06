"""Precommitted terminal mean–variance hedge on a price, wealth and holding grid."""

from math import isfinite

import numpy as np

from .constants import RISK_AVERSION, START_LEVEL, TRADING_FEE
from .hedg_strategies import DPHedge
from .pricing import SurfaceGrid, Transition


def shifted_residual(values, wealth, shift):
    """Interpolate J(z + shift) - z², given rows of J(z) - z² on a uniform grid."""
    destinations = wealth + shift[:, None]
    left = np.clip(wealth.searchsorted(destinations) - 1, 0, len(wealth) - 2)
    weight = (destinations - wealth[left]) / (wealth[left + 1] - wealth[left])
    rows = np.arange(len(shift))[:, None]
    low = values[rows, left]
    # Linear extrapolation of the residual preserves the quadratic terminal loss.
    interpolated = low + weight * (values[rows, left + 1] - low)
    return interpolated + shift[:, None] * (2 * wealth + shift[:, None])


def best_initial_gap(wealth, residual, premium):
    """Minimize over z = premium - target in every interpolation interval."""
    slopes = np.diff(residual) / np.diff(wealth)
    z = np.clip(-1 / RISK_AVERSION - slopes / 2, wealth[:-1], wealth[1:])
    mse = z**2 + residual[:-1] + slopes * (z - wealth[:-1])
    loss = RISK_AVERSION * mse / 2 + z - premium + 1 / (2 * RISK_AVERSION)
    best = loss.argmin()
    return float(loss[best]), float(z[best])


class TerminalMeanVariance:
    """One backward solve serves every inception target and every replay path."""

    holdings = DPHedge.holdings

    def __init__(self, model, *, wealth_step=0.5):
        if not isfinite(wealth_step) or wealth_step <= 0:
            raise ValueError("wealth_step must be finite and positive")
        self.sessions = model.sessions
        barrier = model.contract.barrier
        prices = np.unique(
            np.r_[
                model.grid.prices[::4],
                model.grid.prices[-1],
                START_LEVEL,
                np.clip(model.contract.strike, 0, model.grid.prices[-1]),
            ]
        )
        variances = np.unique(
            np.r_[
                np.geomspace(model.grid.variances[0], model.grid.variances[-1], 7),
                model.market.initial_variance,
            ]
        )
        self.grid = SurfaceGrid(prices, variances)
        # Dense around typical target gaps, with wings covering a full contract loss.
        positive = np.r_[np.arange(0, 5, wealth_step), np.geomspace(5, max(10, barrier), 12)]
        self.wealth = np.unique(np.r_[-positive, positive])
        count = len(self.grid.spot)
        shape = (len(self.holdings), count, len(self.wealth))
        self.policy = np.empty((model.sessions, *shape), dtype=np.uint8)
        self.opening = {}
        opening_points = np.flatnonzero(self.grid.spot == START_LEVEL)
        values = np.zeros(shape)
        steps = {}
        for dt in model.steps:
            step = Transition(model.market, self.grid, dt, model.rate)
            fine_stencil = model.grid.stencil(step.spots, step.variances)
            steps[dt] = step, fine_stencil

        for day in reversed(range(model.sessions)):
            step, fine_stencil = steps[model.intervals[day]]
            following = sum(w * model.continuation[day + 1, i] for i, w in fine_stencil)
            intrinsic = model.contract.strike - step.spots
            alive = step.spots < barrier
            live = alive & (day + 1 < model.sessions) & ((intrinsic <= 0) | (intrinsic < following))
            payoff = np.where(alive, np.maximum(intrinsic, 0), 0)
            discounted_gain = model.discounts[day + 1] * step.gains
            after_trade = np.zeros(shape)
            for branch, probability in enumerate(step.weights):
                survives = live[:, branch]
                # Interpolate spot and variance only for surviving destinations.
                spatial = [(i[survives, branch], w[survives, branch, None]) for i, w in step.stencil]
                for action, holding in enumerate(self.holdings):
                    change = holding * discounted_gain[:, branch]
                    change[~survives] -= model.discounts[day + 1] * (
                        payoff[~survives, branch] + TRADING_FEE * step.spots[~survives, branch] * abs(holding)
                    )
                    residual = change[:, None] * (2 * self.wealth + change[:, None])
                    if survives.any():
                        future = sum(w * values[action, i] for i, w in spatial)
                        residual[survives] = shifted_residual(future, self.wealth, change[survives])
                    after_trade[action] += probability * residual

            for incoming, old in enumerate(self.holdings):
                best = values[incoming]
                best.fill(np.inf)
                for action in np.lexsort((abs(self.holdings), abs(self.holdings - old))):
                    fee = (
                        model.discounts[day] * TRADING_FEE * self.grid.spot * abs(self.holdings[action] - old)
                    )
                    trial = shifted_residual(after_trade[action], self.wealth, -fee)
                    improved = trial < best
                    self.policy[day, incoming][improved] = action
                    np.minimum(best, trial, out=best)
                    if day == 0 and incoming == 0:
                        for point in opening_points:
                            loss, gap = best_initial_gap(self.wealth, trial[point], model.contract.premium)
                            variance = self.grid.variance[point]
                            if variance not in self.opening or loss < self.opening[variance][0]:
                                self.opening[variance] = loss, gap, action

    def __call__(self, state, position):
        day = self.sessions - state.sessions_left
        initial = state.opening_variance if state.opening_variance is not None else state.variance
        opening = min(self.opening, key=lambda h: abs(h - initial))
        _, opening_gap, action = self.opening[opening]
        if day == 0:
            return float(self.holdings[action])
        if state.cash is None:
            raise ValueError("terminal_mean_variance needs pre-trade cash after inception")
        spot = state.levels[-1]
        gap = state.discount * (state.cash + position * spot) - state.contract.premium + opening_gap
        def nearest(axis, value):
            return abs(axis - np.asarray(value)[..., None]).argmin(axis=-1)

        point = nearest(self.grid.variances, state.variance) * len(self.grid.prices) + nearest(self.grid.prices, spot)
        incoming = nearest(self.holdings, position)
        return self.holdings[self.policy[day, incoming, point, nearest(self.wealth, gap)]]
