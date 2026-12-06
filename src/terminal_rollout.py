"""One terminal mean–variance policy improvement over the fee-aware DP hedge."""
import numpy as np

from .constants import START_LEVEL, RISK_AVERSION, TRADING_FEE
from .pricing import SurfaceGrid, Transition


class TerminalRollout:
    def __init__(self, model):
        self.model = model
        baseline = model.dp_hedge
        self.holdings = baseline.holdings
        full = model.grid
        prices = np.unique(np.r_[full.prices[::2], full.prices[-1], START_LEVEL,
                                 np.clip(model.contract.strike, 0, full.prices[-1])])
        variances = np.unique(np.r_[full.variances[::2], full.variances[-1], model.market.initial_variance])
        self.grid = grid = SurfaceGrid(prices, variances)
        steps = {}
        for dt in model.steps:
            step = Transition(model.market, grid, dt, model.rate)
            steps[dt] = step, full.stencil(step.spots, step.variances)

        mean = np.zeros((len(grid.spot), len(self.holdings)))
        second = np.zeros_like(mean)
        self.moments = np.empty((model.sessions, *mean.shape, 2), dtype=np.float32)
        rows = np.arange(len(grid.spot))
        for day in reversed(range(model.sessions)):
            step, holder_stencil = steps[model.intervals[day]]
            following = sum(w * model.continuation[day + 1, i] for i, w in holder_stencil)
            claim, live = model.claim_and_survival(day, step.spots, following)
            discount, next_discount = model.discounts[day:day + 2]
            current_mark = discount * full.at(model.continuation[day], grid.spot, grid.variance)
            action_mean = np.zeros_like(mean)
            action_second = np.zeros_like(second)
            # Discounted increments of account wealth less the marked option liability.
            for branch, probability in enumerate(step.weights):
                survives = live[:, branch, None]
                future_mean = survives * sum(w[:, branch, None] * mean[i[:, branch]] for i, w in step.stencil)
                future_second = survives * sum(w[:, branch, None] * second[i[:, branch]] for i, w in step.stencil)
                change = (current_mark - next_discount * claim[:, branch])[:, None]
                increment = change + next_discount * step.gains[:, branch, None] * self.holdings
                increment -= (~survives) * next_discount * TRADING_FEE * step.spots[:, branch, None] * abs(self.holdings)
                action_mean += probability * (increment + future_mean)
                action_second += probability * (increment**2 + 2 * increment * future_mean + future_second)
            self.moments[day, ..., 0] = action_mean
            self.moments[day, ..., 1] = action_second
            # Follow the feasible baseline on subsequent dates, including its immediate fee.
            fee = discount * TRADING_FEE * grid.spot
            costs = full.at(baseline.action_costs[day], grid.spot, grid.variance)
            for incoming, holding in enumerate(self.holdings):
                action = baseline.best_action(costs, holding, fee)
                paid = fee * abs(self.holdings[action] - holding)
                after = action_mean[rows, action]
                mean[:, incoming] = after - paid
                second[:, incoming] = action_second[rows, action] - 2 * paid * after + paid**2
        self.opening_mean = mean[:, 0]

    def target(self, variance):
        mark = self.model.grid.at(self.model.continuation[0], START_LEVEL, variance)
        return (self.model.contract.premium - mark
                + self.grid.at(self.opening_mean, START_LEVEL, variance) + 1 / RISK_AVERSION)

    def __call__(self, state, position):
        model = self.model
        day = model.sessions - state.sessions_left
        spot = state.levels[-1]
        opening = state.opening_variance if state.opening_variance is not None else state.variance
        cash = model.contract.premium if day == 0 else state.cash
        if cash is None:
            raise ValueError("terminal_rollout needs pre-trade cash")
        mark = model.grid.at(model.continuation[day], spot, state.variance)
        surplus = state.discount * (cash + position * spot - mark)
        mean, second = np.moveaxis(self.grid.at(self.moments[day], spot, state.variance), -1, 0)
        variance = second - mean**2
        # The tables use float32. Allow roundoff relative to the size of the raw moments.
        if np.any(variance < -1e-6 * np.maximum(1, second)):
            raise ArithmeticError("negative conditional variance in terminal rollout")
        trade = abs(self.holdings - np.asarray(position)[..., None])
        fee = np.asarray(state.discount * TRADING_FEE * spot)[..., None] * trade
        gap = np.asarray(surplus - self.target(opening))[..., None]
        scores = (gap + mean - fee)**2 + np.maximum(variance, 0)
        return self.holdings[np.argmin(scores, axis=-1)]
