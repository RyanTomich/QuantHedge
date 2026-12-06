from datetime import date, timedelta

import numpy as np

from src.market import Market


def market():
    return Market(0.0001, 1.5, 0.00001, 0.04, 0.1, 0.86, 7.0, 0.0004, 0.001, 0.02)


def daily_prices(start, end, seed=31):
    """A varying, seeded daily history ending at 100 on the last weekday."""
    rng = np.random.default_rng(seed)
    rows = []
    price = 100.0
    while start <= end:
        if start.weekday() < 5:
            price *= np.exp(0.009 * rng.standard_t(8))
            rows.append((start.isoformat(), price))
        start += timedelta(days=1)
    return [(day, 100 * p / price) for day, p in rows]


def calibration_rows():
    return daily_prices(date(2014, 12, 31), date(2019, 12, 31))
