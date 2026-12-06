"""Close-monitored put, exercise boundary, and hedge moments on a spot/variance grid."""

from bisect import bisect_right
from functools import cached_property
from math import exp, nextafter

import numpy as np
from scipy.sparse import csr_matrix

GRID_STEP = 0.25
VARIANCE_NODES = 81


def bracket(axis, x):
    hi = np.clip(np.searchsorted(axis, x, side="right"), 1, len(axis) - 1)
    return hi - 1, np.clip((x - axis[hi - 1]) / (axis[hi] - axis[hi - 1]), 0, 1)


class SurfaceGrid:
    def __init__(self, prices, variances):
        self.prices = np.asarray(prices)
        self.variances = np.asarray(variances)
        self.spot = np.tile(self.prices, len(self.variances))
        self.variance = np.repeat(self.variances, len(self.prices))

    def stencil(self, spot, variance):
        i, x = bracket(self.prices, spot)
        j, y = bracket(self.variances, variance)
        n = len(self.prices)
        lower = j * n + i
        return (
            (lower, (1 - x) * (1 - y)),
            (lower + 1, x * (1 - y)),
            (lower + n, (1 - x) * y),
            (lower + n + 1, x * y),
        )

    def at(self, surface, spot, variance):
        if np.ndim(spot) or np.ndim(variance):
            i, x = bracket(self.prices, spot)
            j, y = bracket(self.variances, variance)
            n = len(self.prices)
            k = j * n + i
            extra = (None,) * (surface.ndim - 1)
            x = np.asarray(x)[(Ellipsis,) + extra]
            y = np.asarray(y)[(Ellipsis,) + extra]
            lower = surface[k] + x * (surface[k + 1] - surface[k])
            upper = surface[k + n] + x * (surface[k + n + 1] - surface[k + n])
            return lower + y * (upper - lower)

        # Scalar path queries are frequent; binary search avoids allocating NumPy arrays.
        def location(axis, value):
            i = max(0, min(bisect_right(axis, value) - 1, len(axis) - 2))
            return i, min(1.0, max(0.0, (value - axis[i]) / (axis[i + 1] - axis[i])))

        i, x = location(self.prices, spot)
        j, y = location(self.variances, variance)
        n = len(self.prices)
        k = j * n + i
        lower = surface[k] + x * (surface[k + 1] - surface[k])
        upper = surface[k + n] + x * (surface[k + n + 1] - surface[k + n])
        return lower + y * (upper - lower)


class Transition:
    """All destinations from a grid's nodes for one calendar interval."""

    def __init__(self, market, grid, dt, rate):
        self.discount = exp(-rate * dt)
        self.with_distribution = exp(market.distribution_yield * dt)
        shocks, self.weights = market.quadrature
        self.spots = grid.spot[:, None] * market.price_factors(grid.variance, dt, rate)
        surprises = np.sqrt(grid.variance[:, None]) * shocks
        self.variances = market.next_variance(grid.variance[:, None], surprises)
        self.stencil = grid.stencil(self.spots, self.variances)
        self.gains = self.spots * self.with_distribution - grid.spot[:, None] / self.discount
        self.gain_variance = self.gains**2 @ self.weights

    def interpolate(self, values):
        return sum(w * values[i] for i, w in self.stencil)

    def live_operator(self, live):
        """Sparse weighted interpolation to propagate several holding costs at once."""
        count = len(self.spots)
        corners = len(self.stencil)
        index_dtype = np.int32 if corners * live.size <= np.iinfo(np.int32).max else np.int64
        offsets = np.empty(count + 1, dtype=index_dtype)
        offsets[0] = 0
        np.cumsum(corners * np.count_nonzero(live, axis=1), out=offsets[1:])
        probabilities = np.broadcast_to(self.weights, live.shape)[live]
        indices = np.empty((len(probabilities), corners), dtype=index_dtype)
        data = np.empty(indices.shape)
        for corner, (destination, weight) in enumerate(self.stencil):
            indices[:, corner] = destination[live]
            data[:, corner] = weight[live] * probabilities
        # CSR multiplication sums repeated destinations in each row directly.
        return csr_matrix((data.ravel(), indices.ravel(), offsets), shape=(count, count))


class PutModel:
    """Price the holder's put and optionally tabulate moments for hedge decisions."""

    def __init__(self, contract, intervals, market, rate, *, variance_nodes=VARIANCE_NODES, hedge_moments=True):
        self.contract = contract
        self.market = market
        self.rate = rate
        self.intervals = np.asarray(intervals)
        self.sessions = len(intervals)
        self.discounts = np.exp(-rate * np.r_[0.0, self.intervals.cumsum()])
        prices = np.r_[np.arange(0, contract.barrier, GRID_STEP), nextafter(contract.barrier, 0)]
        floor = min(market.initial_variance, market.omega / max(1e-12, 1 - market.beta))
        ceiling = max(4 * market.peak_variance, floor * 2)
        variances = np.unique(np.r_[np.geomspace(floor, ceiling, variance_nodes), market.initial_variance])
        self.grid = SurfaceGrid(prices, variances)
        self.steps = {dt: Transition(market, self.grid, dt, rate) for dt in set(intervals)}
        shape = (self.sessions + 1, len(self.grid.spot))
        self.continuation = np.zeros(shape)
        self.betas = np.zeros(shape) if hedge_moments else None
        self.exit_notionals = np.zeros(shape) if hedge_moments else None
        self.liability_variances = np.zeros(shape) if hedge_moments else None
        for day in reversed(range(self.sessions)):
            step = self.step(day)
            liability, live = self.destinations(day, step)
            expected = liability @ step.weights
            self.continuation[day] = step.discount * expected
            if not hedge_moments:
                continue
            centered = liability - expected[:, None]
            covariance = (step.gains * centered) @ step.weights
            self.betas[day] = np.divide(
                covariance, step.gain_variance, out=np.zeros_like(covariance), where=step.gain_variance > 0
            )
            self.liability_variances[day] = centered**2 @ step.weights
            self.exit_notionals[day] = step.discount * ((~live * step.spots) @ step.weights)

    @cached_property
    def dp_action_costs(self):
        from .hedg_strategies import DPHedge

        return DPHedge.action_cost_table(self)

    @property
    def dp_hedge(self):
        from .hedg_strategies import DPHedge

        return DPHedge(self)

    def step(self, day):
        return self.steps[self.intervals[day]]

    def destinations(self, day, step):
        continuation = step.interpolate(self.continuation[day + 1])
        return self.claim_and_survival(day, step.spots, continuation)

    def claim_and_survival(self, day, spots, continuation):
        intrinsic = self.contract.strike - spots
        alive = spots < self.contract.barrier
        live = alive & (day + 1 < self.sessions) & ((intrinsic <= 0) | (intrinsic < continuation))
        return np.where(alive, np.maximum(intrinsic, continuation), 0.0), live

    def value(self, day, level, variance):
        value = np.maximum(self.contract.strike - level, self.grid.at(self.continuation[day], level, variance))
        if np.ndim(level):
            return np.where(level >= self.contract.barrier, 0.0, value)
        return 0.0 if level >= self.contract.barrier else value

    def exercise(self, state):
        day = self.sessions - state.sessions_left
        spot = state.levels[-1]
        payoff = self.contract.strike - spot
        return payoff > 0 and payoff >= self.grid.at(self.continuation[day], spot, state.variance)

    def delta(self, day, level, variance):
        lo = np.maximum(0.0, level - GRID_STEP)
        hi = np.minimum(self.grid.prices[-1], level + GRID_STEP)
        return (self.value(day, hi, variance) - self.value(day, lo, variance)) / (hi - lo)

    def minimum_variance(self, day, level, variance):
        return self.grid.at(self.betas[day], level, variance)
