import unittest
from datetime import date, timedelta
from dataclasses import replace
from itertools import product
from math import exp, log1p, sqrt

import numpy as np

from benchmark.backtest_hedges import Bar, backtest
from src.constants import Contract, RISK_AVERSION, TRADING_FEE
from src.hedg_strategies import State
from src.pricing import PutModel
from test.fixtures import market
from src.settlement_cost_hedge import SettlementCostHedge, optimal_holding
from src.terminal_mean_variance import TerminalMeanVariance


class TerminalHedgeTests(unittest.TestCase):
    def test_strategy_sees_current_cash_before_trading(self):
        first = date(2026, 1, 5)
        bars = [
            Bar(first, 100, rate=0.05),
            Bar(first + timedelta(days=3), 99, distribution=2),
            Bar(first + timedelta(days=4), 100),
        ]
        states = []

        def record(state, position):
            states.append(state)
            return -0.5

        backtest(bars, Contract(112, 3), record)
        self.assertEqual((states[0].cash, states[0].discount), (3, 1))
        growth = exp(0.05 * 3 / 365)
        self.assertAlmostEqual(states[1].cash, (3 + 50 - 0.25) * growth - 1)
        self.assertAlmostEqual(states[1].discount, 1 / growth)

    def test_terminal_objective_and_premium_shift(self):
        m = market()
        h = m.initial_variance
        contract = Contract(110, 3, strike=100)
        dt = 3 / 365
        rate = 0.0371
        discount = exp(-rate * dt)
        spots = 100 * m.price_factors(h, dt, rate)
        weights = m.quadrature[1]
        payoff = np.where(spots >= contract.barrier, 0, np.maximum(contract.strike - spots, 0))
        for premium in (3, 5):
            terms = replace(contract, premium=premium)
            policy = TerminalMeanVariance(PutModel(terms, [dt], m, rate))
            scores = []
            for holding in policy.holdings:
                pnl = (
                    premium
                    - TRADING_FEE * abs(holding) * (100 + discount * spots)
                    + holding * (discount * exp(m.distribution_yield * dt) * spots - 100)
                    - discount * payoff
                )
                mean = weights @ pnl
                scores.append(-mean + 0.1 * (weights @ (pnl - mean) ** 2))
            loss, _, action = policy.opening[h]
            self.assertAlmostEqual(loss, min(scores), places=8)
            self.assertEqual(action, np.argmin(scores))

    def test_terminal_policy_matches_two_close_enumeration(self):
        dt = 1 / 365
        rate = log1p(0.01) / dt
        fitted = replace(
            market(), shock_order=4, initial_variance=0.008, peak_variance=0.01, distribution_yield=rate
        )
        contract = Contract(113, 3, strike=100)
        model = PutModel(contract, [dt, dt], fitted, rate)
        hedge = TerminalMeanVariance(model)
        nodes, weights = fitted.quadrature
        dates = [date(2026, 1, 12) + timedelta(days=i) for i in range(3)]
        paths = []
        h = fitted.initial_variance
        for i, first in enumerate(fitted.price_factors(h, dt, rate)):
            h2 = fitted.next_variance(h, sqrt(h) * nodes[i])
            for j, second in enumerate(fitted.price_factors(h2, dt, rate)):
                prices = [100, 100 * first, 100 * first * second]
                variances = [h, h2, fitted.next_variance(h2, sqrt(h2) * nodes[j])]
                bars = [
                    Bar(d, s, s * np.expm1(rate * dt), rate, v) for d, s, v in zip(dates, prices, variances)
                ]
                paths.append((weights[i] * weights[j], bars))

        def score(policy):
            probs = np.array([p for p, _ in paths])
            pnl = np.array(
                [backtest(bars, contract, policy, exercise=model.exercise).pnl for _, bars in paths]
            )
            expected = probs @ pnl
            return -expected + RISK_AVERSION / 2 * (probs @ (pnl - expected) ** 2)

        # Exactly one first-close node survives to trade again; all 81 policies can be enumerated.
        point = (model.grid.spot == 100) & (model.grid.variance == h)
        self.assertEqual(model.destinations(0, model.step(0))[1][point].sum(), 1)
        optimum = min(
            score(lambda state, pos: a if state.sessions_left == 2 else b)
            for a, b in product(hedge.holdings, repeat=2)
        )
        self.assertAlmostEqual(score(hedge), optimum)


class SettlementHedgeTests(unittest.TestCase):
    def test_trade_threshold_and_inherited_position(self):
        # At equality it is optimal to stay flat; above it, trade to the edge.
        self.assertEqual(optimal_holding(0, -0.3, 10, 1, 2), 0)
        self.assertAlmostEqual(optimal_holding(0, -0.4, 10, 1, 2), -0.1)
        self.assertAlmostEqual(optimal_holding(-0.25, -0.4, 10, 1, 2), -0.25)
        self.assertAlmostEqual(optimal_holding(-0.8, -0.4, 10, 1, 2), -0.3)
        self.assertAlmostEqual(optimal_holding(0, -0.4, 10, 1, 0), -0.3)
        self.assertEqual(optimal_holding(-0.5, 0, 0, 1, 2), 0)
        self.assertEqual(optimal_holding(-0.5, 0, 0, 1, 1), -0.5)

    def test_barrier_probability_and_expiry_projection(self):
        m = market()
        h = m.initial_variance
        dt = 1 / 252
        rate = 0.04
        spot = 111
        model = PutModel(Contract(112, 1, strike=0), [dt] * 2, m, rate)
        next_prices = spot * m.price_factors(h, dt, rate)
        weights = m.quadrature[1]
        for day, exits in [(0, next_prices >= 112), (1, np.ones_like(next_prices))]:
            expected = exp(-rate * dt) * (weights @ (next_prices * exits))
            self.assertAlmostEqual(model.grid.at(model.exit_notionals[day], spot, h), expected)
        state = State(date(2026, 1, 5), (spot,), 2, model.contract, h)
        self.assertEqual(SettlementCostHedge(model)(state, 0), 0)
