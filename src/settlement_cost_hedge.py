"""One-close minimum-variance hedge with the expected cost of forced liquidation."""

import numpy as np

from .constants import RISK_AVERSION, TRADING_FEE


def optimal_holding(position, target, curvature, entry_fee, exit_fee):
    """Minimize curvature*(h-target)²/2 + entry_fee*|h-position| + exit_fee*|h|."""
    def shrink(x):
        return np.sign(x) * np.maximum(abs(x) - exit_fee, 0.0) / np.where(curvature > 0, curvature, 1)

    low = shrink(curvature * target - entry_fee)
    high = shrink(curvature * target + entry_fee)
    result = np.where(curvature > 0, np.clip(position, low, high), np.where(exit_fee <= entry_fee, position, 0.0))
    return result if result.ndim else float(result)


class SettlementCostHedge:
    def __init__(self, model, *, include_settlement=True):
        self.model = model
        self.include_settlement = include_settlement

    def __call__(self, state, position):
        model = self.model
        day = model.sessions - state.sessions_left
        spot = state.levels[-1]
        target = model.minimum_variance(day, spot, state.variance)
        exit_fee = 0.0
        if self.include_settlement:
            exit_fee = TRADING_FEE * model.grid.at(model.exit_notionals[day], spot, state.variance)
        step = model.step(day)
        curvature = (
            RISK_AVERSION
            * state.discount
            * step.discount**2
            * model.grid.at(step.gain_variance, spot, state.variance)
        )
        return optimal_holding(position, target, curvature, TRADING_FEE * spot, exit_fee)
