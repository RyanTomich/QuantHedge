"""Geometric ETF prices with a GARCH-in-Mean return and GJR-GARCH-t variance."""

from dataclasses import asdict, dataclass
from functools import cached_property
from math import isfinite

import numpy as np
from arch.univariate import ARCHInMean, GARCH, StudentsT
from scipy.special import roots_legendre

SHOCK_ORDER = 32
SHOCK_CUTOFF = 8.0
MAX_IN_MEAN = 5.0  # In decimal units: at 10% daily SD, the variance term is at most 5%.


class _VarianceInMean(ARCHInMean):
    def bounds(self):
        # arch fits percentage returns, so its variance coefficient is 1/100 of ours.
        bounds = super().bounds()
        bounds[-1] = (-MAX_IN_MEAN / 100, MAX_IN_MEAN / 100)
        return bounds


@dataclass(frozen=True)
class Market:
    """All coefficients use decimal log returns and variance per trading session."""

    intercept: float
    in_mean: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float
    initial_variance: float
    peak_variance: float
    distribution_yield: float
    shock_order: int = SHOCK_ORDER
    cutoff: float = SHOCK_CUTOFF

    @cached_property
    def quadrature(self):
        # Integrate each half separately to resolve the density near zero and both tails.
        roots, weights = roots_legendre(self.shock_order // 2)
        positive = self.cutoff * (roots + 1) / 2
        nodes = np.r_[-positive[::-1], positive]
        weights = np.r_[weights[::-1], weights] * (1 + nodes**2 / (self.nu - 2)) ** (-(self.nu + 1) / 2)
        weights /= weights.sum()
        nodes /= np.sqrt(weights @ nodes**2)
        return nodes, weights

    @cached_property
    def cumulative_weights(self):
        cumulative = self.quadrature[1].cumsum()
        cumulative[-1] = 1
        return cumulative

    def mean(self, variance):
        return self.intercept + self.in_mean * variance

    def next_variance(self, variance, surprise):
        return self.omega + self.beta * variance + (self.alpha + self.gamma * (surprise < 0)) * surprise**2

    def price_factors(self, variance, dt, rate):
        """Last axis is the shock. Discounted total growth has unit conditional mean."""
        nodes, weights = self.quadrature
        moves = np.sqrt(variance)[..., None] * nodes
        relative = np.exp(moves - moves[..., -1:])
        return np.exp((rate - self.distribution_yield) * dt) * relative / (relative @ weights)[..., None]

    def summary(self):
        return {
            **asdict(self),
            "in_mean_absolute_bound": MAX_IN_MEAN,
            "next_session_mean_log_return": self.mean(self.initial_variance),
        }


def fit_market(log_returns, distribution_yield):
    returns = np.asarray(log_returns, dtype=float) * 100
    if len(returns) < 252 or not np.isfinite(returns).all() or np.ptp(returns) == 0:
        raise ValueError("GARCH calibration requires at least 252 varying finite daily returns")
    model = _VarianceInMean(
        returns, form="var", volatility=GARCH(p=1, o=1, q=1), distribution=StudentsT(), rescale=False
    )
    fit = model.fit(disp="off", options={"maxiter": 1000})
    if fit.convergence_flag:
        raise ValueError(f"GARCH calibration failed: {fit.optimization_result.message}")
    p = fit.params
    omega, alpha, gamma, beta = p["omega"] / 10000, p["alpha[1]"], p["gamma[1]"], p["beta[1]"]
    variances = (fit.conditional_volatility / 100) ** 2
    surprise = fit.resid[-1] / 100
    initial = omega + beta * variances[-1] + (alpha + gamma * (surprise < 0)) * surprise**2
    market = Market(
        p["Const"] / 100,
        p["kappa"] * 100,
        omega,
        alpha,
        gamma,
        beta,
        p["nu"],
        initial,
        max(initial, variances.max()),
        distribution_yield,
    )
    if (
        not all(isfinite(v) for v in asdict(market).values())
        or omega <= 0
        or initial <= 0
        or min(alpha, beta, alpha + gamma) < -1e-8
        or market.nu <= 2
    ):
        raise ValueError("GARCH fit returned invalid variance or tail parameters")
    return market
