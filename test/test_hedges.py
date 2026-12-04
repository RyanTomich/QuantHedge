import unittest
from datetime import date, timedelta
from math import exp, log, sqrt
from statistics import stdev
from unittest.mock import Mock, patch

from benchmark.backtest_hedges import STRATEGIES, Bar, backtest, calibration, compare_hedges
from src.constants import CONTRACTS, RISK_AVERSION, TRADING_FEE, Contract
from src.hedg_strategies import (
    State,
    adaptive_delta_band,
    band_position,
    fixed_short,
)
from src.pricing import PROBABILITIES, PutModel


class HedgeTests(unittest.TestCase):
    def test_band_and_adaptive_width(self):
        for position, expected in [(-0.8, -0.6), (-0.55, -0.55), (0.0, -0.4)]:
            self.assertAlmostEqual(band_position(position, -0.5, 0.1), expected)
        self.assertEqual(band_position(0, -0.5, 0), -0.5)

        contract = Contract(112, 3.2)
        model = Mock()
        model.delta.return_value = -0.5
        opening = State(date(2020, 1, 1), (100,), 4, contract)
        late = State(date(2020, 1, 4), (100, 101, 105, 109), 1, contract)
        self.assertAlmostEqual(adaptive_delta_band(opening, 0, model=model, width=0.1), -0.4)
        # Three quarters of the horizon and three quarters of the way to the barrier.
        self.assertAlmostEqual(adaptive_delta_band(late, 0, model=model, width=0.1), -0.25)
        self.assertEqual(adaptive_delta_band(late, 0, model=model, width=0), -0.5)

    def test_weekly_band_reviews_at_inception_and_every_fifth_session(self):
        model = Mock()
        model.minimum_variance.side_effect = [-0.50, -0.85, -0.77]
        policy = STRATEGIES["weekly_minimum_variance_band"](model, 0.05)
        position = 0.0
        for day, expected in enumerate([-0.45] * 5 + [-0.80] * 6):
            state = State(date(2020, 1, 1) + timedelta(days=day), (100,) * (day + 1),
                          12 - day, CONTRACTS["VTI"])
            position = policy(state, position)
            self.assertAlmostEqual(position, expected)
        self.assertEqual([call.args for call in model.minimum_variance.call_args_list],
                         [(12, 100), (7, 100), (2, 100)])

    def test_one_day_minimum_variance_slope(self):
        # Total next values are 90, 100 and 110; 1% of each ex-distribution close is cash.
        vol = 0.1 * sqrt(252 / 3)
        model = PutModel(Contract(108, 3, strike=100), 1, vol, 252 * log(1.01), 0)
        expected = -(100 - 90 / 1.01) / 20
        self.assertAlmostEqual(model.minimum_variance(1, 100), expected)
        growth_model = PutModel(Contract(112, 3), 1, vol, 0.02, 0.04)
        gross = [f * growth_model.with_distribution for f in growth_model.price_factors]
        avg = sum(p * g for p, g in zip(PROBABILITIES, gross))
        self.assertAlmostEqual(avg, exp(0.04 / 252))
        self.assertAlmostEqual(sum(p * (g - avg)**2 for p, g in zip(PROBABILITIES, gross)), vol**2 / 252)
        flat = PutModel(Contract(112, 3), 1, 0, 0, 0)
        self.assertEqual(flat.minimum_variance(1, 100), 0)

    def test_delta_stays_on_live_side_of_barrier(self):
        model = PutModel(Contract(112, 3.2), 1, 3, 0, 0.04)
        self.assertGreater(model.value(1, 111.99), 0)
        self.assertEqual(model.value(1, 112), 0)
        # Only the down branch finishes in the money.
        expected = -exp(-0.04 / 252) * PROBABILITIES[0] * model.price_factors[0]
        self.assertAlmostEqual(model.delta(1, 111.99), expected)

    def test_dp_matches_two_session_tree(self):
        # The first close is 87.5 (exercise), 100 (continue), or 112.5 (knock-out).
        contract = Contract(110, 3, strike=100)
        growth = 1.001
        rate = 252 * log(growth)
        model = PutModel(contract, 2, 0.125 * growth * sqrt(252 / 3), rate, rate)
        policy = STRATEGIES["dp_hedge"](model, 0.05)
        holdings = [-i / 8 for i in range(9)]
        branches = (0.875, 1, 1.125)

        def risk(day, level, holding, liabilities):
            errors = [(holding * growth * (level * factor - level) - owed) / growth**day
                      for factor, owed in zip(branches, liabilities)]
            avg = sum(p * e for p, e in zip(PROBABILITIES, errors))
            return RISK_AVERSION / 2 * sum(p * (e - avg)**2 for p, e in zip(PROBABILITIES, errors))

        payoff = (12.5, 0, 0)
        live_put = sum(p * y for p, y in zip(PROBABILITIES, payoff)) / growth
        scores = []
        for opening in holdings:
            first_fee = TRADING_FEE * 100 * abs(opening)
            first_risk = risk(1, 100, opening, (12.5, live_put, 0))
            # Two branches must liquidate at their actual close. Enumerate every
            # second trade on the surviving branch, including its eventual exit.
            forced = (87.5 + 112.5) / 6 * TRADING_FEE * abs(opening) / growth
            live_costs = []
            for second in holdings:
                trade = TRADING_FEE * 100 * abs(second - opening) / growth
                exit_fee = TRADING_FEE * 100 * abs(second) / growth**2
                live_costs.append(trade + risk(2, 100, second, payoff) + exit_fee)
            scores.append(first_fee + first_risk + forced + 2 / 3 * min(live_costs))

        state = State(date(2026, 1, 2), (100,), 2, contract)
        self.assertEqual(policy(state, 0), holdings[scores.index(min(scores))])
        for holding, expected, cost in zip(holdings, scores, policy.action_costs[0, model.grid.index(100)]):
            self.assertAlmostEqual(TRADING_FEE * 100 * abs(holding) + cost, expected)

    def test_dp_closeout_can_make_holding_cash_optimal(self):
        contract = Contract(112, 3, strike=100)
        state = State(date(2026, 1, 2), (100,), 1, contract)
        model = PutModel(contract, 1, 0.05 * sqrt(252 / 3), 0, 0)
        policy = STRATEGIES["dp_hedge"](model, 0.05)
        # At 95, 100, 105 the expected closing fee equals the opening fee.
        # From cash, omitting closeout would therefore leave just action_costs.
        self.assertEqual(policy.holdings[policy.action_costs[0, model.grid.index(100)].argmin()], -0.25)
        self.assertEqual(policy(state, 0), 0)

        flat = PutModel(contract, 3, 0, 0, 0)
        bars = [Bar(state.date + timedelta(days=i), 100) for i in range(4)]
        result = backtest(bars, contract, STRATEGIES["dp_hedge"](flat, 0.05), exercise=flat.exercise)
        self.assertEqual(result.fees, 0)

    def test_all_policies_stop_and_liquidate_once(self):
        contract = Contract(112, 3.2, strike=100)
        model = PutModel(contract, 3, 0.55, 0.02, 0.05)
        cases = [
            ([100, 60, 80, 90], 1, "exercise"),
            ([100, 112, 90, 90], 1, "knock-out"),
            ([100, 103, 104, 99], 3, "expiry"),
        ]
        for prices, end, reason in cases:
            bars = [Bar(date(2020, 1, 1) + timedelta(days=i), p) for i, p in enumerate(prices)]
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
                    if name != "unhedged":
                        self.assertGreater(result.fees, 0)

    def test_calibration_uses_trailing_total_returns_and_distributions(self):
        history = [
            Bar(date(2015, 12, 31), 100),
            Bar(date(2019, 12, 31), 100, distribution=5),
            Bar(date(2020, 6, 30), 110, distribution=1),
            Bar(date(2020, 12, 31), 121, distribution=2, rate=0.04),
        ]
        self.assertIsNone(calibration(history[1:]))
        vol, distribution_yield, rate = calibration(history)
        self.assertAlmostEqual(vol, stdev([0.05, 0.11, 123 / 110 - 1]) * sqrt(252))
        self.assertAlmostEqual(distribution_yield, 3 / 121)
        self.assertEqual(rate, 0.04)

    def test_historical_comparison_freezes_inputs_by_start_year(self):
        bars = [Bar(date(year, 12, 31), 100) for year in range(2015, 2021)]
        for year in (2021, 2022):
            for month, close in [(1, 98), (6, 104), (12, 108)]:
                bars.append(Bar(date(year, month, 15), close))
        with patch("benchmark.backtest_hedges.PutModel", wraps=PutModel) as build:
            with patch("benchmark.backtest_hedges.backtest", wraps=backtest) as replay:
                outcomes, calibrations = compare_hedges(
                    "VTI", bars, sessions=2, width=0.05, strategies=["fixed_short"])
        self.assertEqual(replay.call_count, 4)
        for call in replay.call_args_list:
            self.assertIs(call.args[2], fixed_short)
            self.assertIs(call.kwargs["exercise"].__func__, PutModel.exercise)
        self.assertEqual(build.call_count, 2)
        for call, cutoff in zip(build.call_args_list, (6, 9)):
            self.assertEqual(call.args, (CONTRACTS["VTI"], 2, *calibration(bars[:cutoff])))
        self.assertEqual(len(outcomes["fixed_short"]), 4)
        self.assertEqual({year: entry["windows_per_strategy"] for year, entry in calibrations.items()},
                         {2021: 3, 2022: 1})


if __name__ == "__main__":
    unittest.main()
