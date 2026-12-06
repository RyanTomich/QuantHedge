import unittest
from dataclasses import replace
from datetime import date
from math import exp, sqrt
from unittest.mock import patch

import numpy as np

from benchmark.backtest_hedges import Bar, backtest, calibration, filtered_bars, STRATEGIES
from benchmark.simulate_hedges import forward_calibration
from src.constants import ANNUAL_RATE, Contract, RISK_AVERSION, TRADING_FEE
from src.market import fit_market
from src.pricing import PutModel, SurfaceGrid, Transition
from test.fixtures import daily_prices, market


class MarketTests(unittest.TestCase):
    def test_live_operator_matches_weighted_interpolation(self):
        grid = SurfaceGrid([0.0, 100.0, 110.0], [0.0001, 0.001])
        step = Transition(market(), grid, 3 / 365, ANNUAL_RATE)
        values = np.random.default_rng(7).normal(size=(len(grid.spot), 9))
        mixed = step.spots < 110
        mixed[0] = False
        for live in (np.zeros_like(mixed), mixed, np.ones_like(mixed)):
            expected = np.column_stack([
                (live * step.interpolate(column)) @ step.weights for column in values.T
            ])
            np.testing.assert_allclose(step.live_operator(live) @ values, expected, atol=1e-14, rtol=1e-14)

    def test_pricing_without_hedge_moments(self):
        args = Contract(112, 3), [1 / 365, 3 / 365], market(), ANNUAL_RATE
        full = PutModel(*args, variance_nodes=5)
        pricing = PutModel(*args, variance_nodes=5, hedge_moments=False)
        np.testing.assert_array_equal(pricing.continuation, full.continuation)
        self.assertIsNone(pricing.betas)
        self.assertIsNone(pricing.exit_notionals)
        self.assertIsNone(pricing.liability_variances)

    def test_centered_unit_shocks_and_conditional_total_growth(self):
        for df in (2.5, 7, 100):
            m = replace(market(), nu=df)
            shocks, weights = m.quadrature
            np.testing.assert_allclose(shocks, -shocks[::-1])
            self.assertTrue((weights > 0).all())
            np.testing.assert_allclose(
                [weights.sum(), weights @ shocks, weights @ shocks**2], [1.0, 0.0, 1.0], atol=1e-14
            )
            for dt in (1 / 365, 4 / 365):
                h = np.array([0.00001, 0.002, 0.02])
                factors = m.price_factors(h, dt, ANNUAL_RATE)
                self.assertTrue((factors > 0).all())
                np.testing.assert_allclose(
                    factors @ weights * exp(m.distribution_yield * dt),
                    exp(ANNUAL_RATE * dt),
                    atol=1e-14,
                    rtol=0,
                )
            self.assertAlmostEqual(
                m.next_variance(0.003, -0.03) - m.next_variance(0.003, 0.03), m.gamma * 0.03**2
            )
            self.assertAlmostEqual(m.mean(0.003) - m.mean(0.001), 0.002 * m.in_mean)

    def test_fit_failure_and_trade_date_cutoff(self):
        bars = [
            Bar(date.fromisoformat(d), p) for d, p in daily_prices(date(2021, 11, 18), date(2026, 11, 19))
        ]
        fit = forward_calibration(bars)
        self.assertEqual(forward_calibration([*bars, Bar(date(2026, 11, 20), 1e6)]), fit)
        self.assertLessEqual(abs(fit.in_mean), 5.000001)
        with patch("src.market._VarianceInMean.fit") as opt:
            opt.return_value.convergence_flag = 1
            with self.assertRaisesRegex(ValueError, "calibration failed"):
                calibration(bars)
        with self.assertRaises(ValueError):
            fit_market(np.zeros(1200), 0)

    def test_two_session_dp_including_early_settlement(self):
        m = market()
        h = m.initial_variance
        contract = Contract(102, 3, strike=100)
        dt = 3 / 365
        discount = exp(-ANNUAL_RATE * dt)
        model = PutModel(contract, [dt, dt], m, ANNUAL_RATE)
        dp = STRATEGIES["dp_hedge"](model, 0.05)
        nodes, weights = m.quadrature
        spots = 100 * m.price_factors(h, dt, ANNUAL_RATE)
        next_h = m.next_variance(h, sqrt(h) * nodes)
        future = spots[:, None] * m.price_factors(next_h, dt, ANNUAL_RATE)
        payoff = np.where(future < contract.barrier, np.maximum(contract.strike - future, 0), 0)
        continuation = discount * (payoff @ weights)
        exercise = (contract.strike > spots) & (contract.strike - spots >= continuation)
        live = (spots < contract.barrier) & ~exercise
        obligation = np.where(spots < contract.barrier, np.maximum(contract.strike - spots, continuation), 0)
        with_cash = exp(m.distribution_yield * dt)
        expected = []
        for old in dp.holdings:
            choices = []
            for new in dp.holdings:
                errors = discount**2 * (new * (future * with_cash - spots[:, None] / discount) - payoff)
                var = (errors - (errors @ weights)[:, None]) ** 2 @ weights
                choices.append(
                    RISK_AVERSION / 2 * var
                    + TRADING_FEE
                    * discount
                    * (spots * abs(new - old) + discount * (future @ weights) * abs(new))
                )
            future_cost = np.where(live, np.min(choices, axis=0), TRADING_FEE * discount * spots * abs(old))
            errors = discount * (old * (spots * with_cash - 100 / discount) - obligation)
            expected.append(
                RISK_AVERSION / 2 * (weights @ (errors - weights @ errors) ** 2) + weights @ future_cost
            )
        scores = model.grid.at(dp.action_costs[0], 100, h)
        np.testing.assert_allclose(scores, expected, atol=0.01)

    def test_future_observations_leave_live_hedge_decision_unchanged(self):
        m = market()
        bars = [Bar(date(2026, 1, day), close) for day, close in [(2, 100), (5, 101), (6, 99), (7, 110)]]
        altered = [*bars[:-1], replace(bars[-1], close=60.0)]
        model = PutModel(Contract(112, 3, strike=100), [1 / 252] * 2, m, ANNUAL_RATE)

        def decisions(history):
            records = []
            hedge = STRATEGIES["minimum_variance_band"](model, 0)

            def observe(state, position):
                target = hedge(state, position)
                records.append((state.date, state.variance, target))
                return target

            backtest(filtered_bars(m, history), model.contract, observe, exercise=model.exercise)
            return records

        self.assertEqual(decisions(bars), decisions(altered))
