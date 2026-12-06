import unittest
from datetime import date, timedelta
from math import exp, sqrt
from unittest.mock import Mock

from benchmark.backtest_hedges import STRATEGIES, Bar, backtest, calibration
from src.constants import CONTRACTS, RISK_AVERSION, TRADING_FEE, Contract
from src.hedg_strategies import (
    State,
    adaptive_delta_band,
    band_position,
)
import numpy as np
from src.pricing import PutModel
from test.fixtures import market, daily_prices


class HedgeTests(unittest.TestCase):
    def test_band_and_adaptive_width(self):
        for position, expected in [(-0.8, -0.6), (-0.55, -0.55), (0.0, -0.4)]:
            self.assertAlmostEqual(band_position(position, -0.5, 0.1), expected)
        self.assertEqual(band_position(0, -0.5, 0), -0.5)

        contract = Contract(112, 3.2)
        model = Mock(sessions=12)
        model.delta.return_value = -0.5
        opening = State(date(2020, 1, 1), (100,), 4, contract, 0.0004)
        late = State(date(2020, 1, 4), (100, 101, 105, 109), 1, contract, 0.0004)
        self.assertAlmostEqual(adaptive_delta_band(opening, 0, model=model, width=0.1), -0.4)
        # Three quarters of the horizon and three quarters of the way to the barrier.
        self.assertAlmostEqual(adaptive_delta_band(late, 0, model=model, width=0.1), -0.25)
        self.assertEqual(adaptive_delta_band(late, 0, model=model, width=0), -0.5)

    def test_weekly_band_reviews_at_inception_and_every_fifth_session(self):
        model = Mock(sessions=12)
        model.minimum_variance.side_effect = [-0.50, -0.85, -0.77]
        policy = STRATEGIES["weekly_minimum_variance_band"](model, 0.05)
        position = 0.0
        for day, expected in enumerate([-0.45] * 5 + [-0.80] * 6):
            state = State(
                date(2020, 1, 1) + timedelta(days=day), (100,) * (day + 1), 12 - day, CONTRACTS["VTI"], 0.0004
            )
            position = policy(state, position)
            self.assertAlmostEqual(position, expected)
        self.assertEqual(
            [call.args for call in model.minimum_variance.call_args_list],
            [(0, 100, 0.0004), (5, 100, 0.0004), (10, 100, 0.0004)],
        )

    def test_one_and_two_session_enumeration(self):
        m = market()
        dt = 1 / 365
        rate = 0.05
        contract = Contract(110, 3, strike=100)
        h = m.initial_variance
        nodes, weights = m.quadrature
        spots = 100 * m.price_factors(h, dt, rate)
        payoff = lambda s: np.where(s < contract.barrier, np.maximum(contract.strike - s, 0), 0)
        discount = exp(-rate * dt)
        one = PutModel(contract, [dt], m, rate)
        liability = payoff(spots)
        gains = spots * exp(m.distribution_yield * dt) - 100 / discount
        self.assertAlmostEqual(one.value(0, 100, h), discount * (weights @ liability))
        expected = (weights @ (gains * (liability - weights @ liability))) / (weights @ gains**2)
        self.assertAlmostEqual(one.minimum_variance(0, 100, h), expected)
        self.assertEqual(one.value(0, contract.barrier, h), 0)

        dp = STRATEGIES["dp_hedge"](one, 0.05)
        scores = []
        for holding in dp.holdings:
            errors = discount * (holding * gains - liability)
            risk = RISK_AVERSION / 2 * (weights @ (errors - weights @ errors) ** 2)
            scores.append(risk + TRADING_FEE * abs(holding) * discount * (weights @ spots))
        np.testing.assert_allclose(one.grid.at(dp.action_costs[0], 100, h), scores)
        second_h = m.next_variance(h, sqrt(h) * nodes)
        future = spots[:, None] * m.price_factors(second_h, dt, rate)
        held = discount * (payoff(future) @ weights)
        value = discount * (weights @ np.where(spots < contract.barrier, np.maximum(payoff(spots), held), 0))
        two = PutModel(contract, [dt, dt], m, rate)
        self.assertAlmostEqual(two.value(0, 100, h), value, delta=0.01)

    def test_all_policies_stop_and_liquidate_once(self):
        contract = Contract(112, 3.2, strike=100)
        model = PutModel(contract, [1 / 252] * 3, market(), 0.05)
        cases = [
            ([100, 60, 80, 90], 1, "exercise"),
            ([100, 112, 90, 90], 1, "knock-out"),
            ([100, 103, 104, 99], 3, "expiry"),
        ]
        for prices, end, reason in cases:
            bars = [
                Bar(date(2020, 1, 1) + timedelta(days=i), p, variance=0.0004) for i, p in enumerate(prices)
            ]
            for name, build in STRATEGIES.items():
                with self.subTest(policy=name, reason=reason):
                    policy = build(model, 0.05)
                    holdings = [0.0]

                    def record(state, position):
                        target = policy(state, position)
                        holdings.append(target)
                        return target

                    result = backtest(bars, contract, record, exercise=model.exercise)
                    self.assertEqual((result.end_date, result.reason), (bars[end].date, reason))
                    self.assertEqual(len(holdings), end + 1)
                    if name == "fixed_eighth_short":
                        self.assertEqual(holdings[1:], [-0.125] * end)
                    holdings.append(0.0)
                    trades = [abs(after - before) for before, after in zip(holdings, holdings[1:])]
                    expected = TRADING_FEE * sum(size * price for size, price in zip(trades, prices))
                    self.assertAlmostEqual(result.fees, expected)

    def test_calibration_uses_trailing_total_returns_and_distributions(self):
        history = [
            Bar(date.fromisoformat(day), price)
            for day, price in daily_prices(date(2015, 12, 31), date(2020, 12, 31))
        ]
        history[-1] = Bar(history[-1].date, history[-1].close, distribution=2)
        self.assertIsNone(calibration(history[1:]))
        fitted = calibration(history)
        self.assertAlmostEqual(fitted.distribution_yield, 2 / history[-1].close)
        self.assertGreater(fitted.initial_variance, 0)
        self.assertGreater(fitted.nu, 2)
        with self.assertRaisesRegex(ValueError, "252"):
            calibration([history[0], history[-1]])

    def test_historical_state_uses_only_observed_returns(self):
        from benchmark.backtest_hedges import filtered_bars, total_log_return

        m = market()
        bars = [Bar(date(2020, 1, day), price) for day, price in [(2, 100), (3, 99), (6, 110)]]
        filtered = filtered_bars(m, bars)
        self.assertEqual(filtered[:1], filtered_bars(m, bars[:2]))
        surprise = total_log_return(*bars[:2]) - m.mean(m.initial_variance)
        self.assertAlmostEqual(filtered[0].variance, m.next_variance(m.initial_variance, surprise))
