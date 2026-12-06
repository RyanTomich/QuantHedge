"""Choose an inventory to hold until the next scheduled review or earlier settlement."""
import numpy as np

from .constants import RISK_AVERSION, TRADING_FEE
from .scenarios import forward_paths, required_premiums
from .settlement_cost_hedge import SettlementCostHedge, optimal_holding

HORIZONS = (5, 10, 21)
TRAIN_PATHS = 4096
HORIZON_SEED = 192307


class SettlementHorizon:
    def __init__(self, model, horizon, moments):
        self.model = model
        self.horizon = horizon
        self.moments = moments
        self.one_close = SettlementCostHedge(model) if horizon == 1 else None

    @classmethod
    def candidates(cls, model, horizons=HORIZONS):
        # Each column triple is accumulated to the next review, only while the claim survives.
        count = len(model.grid.spot)
        future = np.zeros((count, len(horizons), 3))
        policies = [cls(model, h, {}) for h in horizons]
        for day in reversed(range(model.sessions)):
            step = model.step(day)
            for j, h in enumerate(horizons):
                if (day + 1) % h == 0:
                    future[:, j] = 0
            if day + 1 < model.sessions:
                _, live = model.destinations(day, step)
                future = (step.live_operator(live) @ future.reshape(count, -1)).reshape(future.shape)
            variance = model.discounts[day + 1]**2 * step.gain_variance
            increment = np.column_stack((variance, variance * model.betas[day],
                                         model.discounts[day] * model.exit_notionals[day]))
            future += increment[:, None, :]
            for j, policy in enumerate(policies):
                if day % policy.horizon == 0:
                    policy.moments[day] = future[:, j].copy()
        return policies

    @classmethod
    def fit(cls, model):
        candidates = cls.candidates(model)
        rng = np.random.default_rng(np.random.SeedSequence(HORIZON_SEED, spawn_key=(1,)))
        outcomes = []
        for offset in range(0, TRAIN_PATHS, 512):
            uniforms = rng.random((min(512, TRAIN_PATHS - offset), model.sessions))
            outcomes.append(forward_paths(model, candidates, uniforms).wealth)
        scores = required_premiums(np.concatenate(outcomes), model.contract.premium)
        winner = candidates[np.argmin(scores)]
        winner.selection = dict(horizon=winner.horizon, paths=TRAIN_PATHS, seed=HORIZON_SEED, spawn_key=[1],
                                candidate_premiums=dict(zip(HORIZONS, scores.tolist())))
        return winner

    def __call__(self, state, position):
        day = self.model.sessions - state.sessions_left
        if self.one_close is not None:
            return self.one_close(state, position)
        if day % self.horizon:
            return position
        spot = state.levels[-1]
        variance, covariance, exit_notional = np.moveaxis(
            self.model.grid.at(self.moments[day], spot, state.variance), -1, 0
        )
        target = np.divide(covariance, variance, out=np.zeros_like(variance), where=variance > 0)
        # Translate model-date moments to the current account's discount clock.
        discount = self.model.discounts[day]
        return optimal_holding(position, target, RISK_AVERSION * state.discount * variance / discount**2,
                               TRADING_FEE * spot, TRADING_FEE * exit_notional / discount)
