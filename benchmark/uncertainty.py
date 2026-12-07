"""Paired Monte Carlo uncertainty for terminal mean–variance scores."""

import numpy as np

from src.constants import RISK_AVERSION


def paired_difference(wealth, reference):
    """Approximate paired 95% Monte Carlo interval for two terminal scores."""
    def contributions(w):
        return -w + RISK_AVERSION / 2 * (w - w.mean())**2

    difference = contributions(wealth) - contributions(reference)
    delta = difference.mean()
    margin = 1.96 * difference.std(ddof=1) / np.sqrt(len(difference)) if len(difference) > 1 else np.nan
    return {"delta_required_usd": delta, "paired_95_low_usd": delta - margin,
            "paired_95_high_usd": delta + margin}
