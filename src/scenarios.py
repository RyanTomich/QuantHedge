"""Replay common forward paths under the model's own calendar, rate and holder rule."""

import numpy as np

from .constants import START_LEVEL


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
