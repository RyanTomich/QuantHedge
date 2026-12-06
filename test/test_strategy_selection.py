from dataclasses import replace
from datetime import date, timedelta
from unittest.mock import patch
import unittest

import numpy as np

from benchmark.backtest_hedges import DEFAULT_STRATEGIES, STRATEGIES, Bar, backtest
from benchmark.book_selection import FUNDS, SCENARIOS, book_parts, choose_books, forward_selection, historical_selection, paired_book_estimates, score_books
from benchmark.simulate_hedges import FundPath
from src.constants import ANNUAL_RATE, CONTRACTS, Contract, TRADING_FEE
from src.dp_weekly_blend import DPWeeklyBlend
from src.hedg_strategies import State
from src.pricing import PutModel
from src.scenarios import forward_paths
from src.settlement_cost_hedge import SettlementCostHedge
from src.settlement_horizon import SettlementHorizon
from src.terminal_rollout import TerminalRollout
from test.fixtures import daily_prices, market


class StrategySelectionTests(unittest.TestCase):
    def test_target_moments_and_action_match_quadrature(self):
        m = market()
        terms = Contract(110, 3.2, strike=100)
        model = PutModel(terms, [3/365], m, ANNUAL_RATE)
        hedge = TerminalRollout(model)
        h = m.initial_variance
        prices = 100 * m.price_factors(h, 3/365, ANNUAL_RATE)
        weights = m.quadrature[1]
        discount = model.discounts[1]
        claim = np.where(prices >= terms.barrier, 0, np.maximum(terms.strike-prices, 0))
        mark = model.grid.at(model.continuation[0], 100, h)
        holding = hedge.holdings
        gains = (discount * prices * np.exp(m.distribution_yield*3/365) - 100)[:, None]
        residual = mark - discount*claim[:, None] + gains*holding - discount*TRADING_FEE*prices[:, None]*abs(holding)
        expected = weights @ residual
        moments = hedge.grid.at(hedge.moments[0], 100, h)
        np.testing.assert_allclose(moments[:, 0], expected, atol=1e-6)
        np.testing.assert_allclose(moments[:, 1], weights @ residual**2, rtol=1e-6)
        wealth = terms.premium - mark + residual - TRADING_FEE*100*abs(holding)
        state = State(date(2026,1,5), (100,), 1, terms, h, terms.premium)
        incumbent = model.dp_hedge(state, 0)
        target = weights @ wealth[:, holding == incumbent] + 5
        self.assertAlmostEqual(hedge.target(h), target.item())
        self.assertEqual(hedge(state, 0), holding[np.argmin(weights @ (wealth-target)**2)])

    def test_two_dates_follow_the_baseline_after_the_first_trade(self):
        # First-branch spots of 95 and 105 are exact nodes of both grids.
        h = np.arctanh(.05)**2
        m = replace(market(), initial_variance=h, omega=.15*h, beta=.85, alpha=0, gamma=0,
                    distribution_yield=0, peak_variance=.01, shock_order=2)
        terms = Contract(109, 3.2, strike=102)
        dt = 1/365
        model = PutModel(terms, [dt, dt], m, 0)
        policy = TerminalRollout(model)
        factors = m.price_factors(h, dt, 0)
        dates = [date(2026,1,5) + timedelta(days=i) for i in range(3)]
        paths = [[Bar(d, p, rate=0, variance=h) for d,p in zip(dates,(100,100*a,100*a*b))]
                 for a in factors for b in factors]
        mark = model.grid.at(model.continuation[0], 100, h)
        moments = policy.grid.at(policy.moments[0], 100, h)
        for j, holding in enumerate(policy.holdings):
            def force_open(state, position):
                return holding if state.sessions_left == 2 else model.dp_hedge(state, position)
            w = np.array([backtest(path, terms, force_open, exercise=model.exercise).pnl for path in paths])
            residual = w - terms.premium + mark + TRADING_FEE*100*abs(holding)
            np.testing.assert_allclose(moments[j], [residual.mean(), (residual**2).mean()], atol=2e-6)

    def test_one_close_horizon_and_short_last_block(self):
        m = market()
        model = PutModel(Contract(110, 3.2, strike=100), [1/252]*3, m, ANNUAL_RATE)
        one, two = SettlementHorizon.candidates(model, (1, 2))
        state = State(date(2026,1,5), (99.8,), 3, model.contract, m.initial_variance)
        self.assertAlmostEqual(one(state, -.25), SettlementCostHedge(model)(state, -.25))
        self.assertEqual(two(replace(state, sessions_left=2), -.25), -.25)
        step = model.step(2)
        np.testing.assert_allclose(two.moments[2][:,0], model.discounts[3]**2 * step.gain_variance)
        self.assertEqual(set(two.moments), {0,2})

    def test_forward_ledger_matches_scalar_and_blend_resets(self):
        dates = [date(2026,1,5) + timedelta(days=i) for i in range(11)]
        m = replace(market(), initial_variance=.007)
        generator = FundPath(dates, m)
        model = PutModel(Contract(107,3.2,strike=100), generator.intervals, m, ANNUAL_RATE)
        uniforms = np.random.default_rng(9).random((12,10))
        policies = [STRATEGIES[name](model,.05) for name in (*DEFAULT_STRATEGIES, "terminal_mean_variance")]
        batch = forward_paths(model, policies, uniforms, dates)
        for i in reversed(range(len(uniforms))):
            bars = generator.bars(uniforms[i])
            for j, p in enumerate(policies):
                r = backtest(bars, model.contract, p, exercise=model.exercise)
                self.assertEqual((dates[batch.end[i]], batch.reason[i]), (r.end_date,r.reason))
                self.assertAlmostEqual(batch.wealth[i,j],r.pnl,places=9)
                self.assertAlmostEqual(batch.fees[i,j],r.fees,places=9)
            trades = [[], []]
            for log, name in zip(trades, ("dp_hedge","weekly_minimum_variance_band")):
                policy = STRATEGIES[name](model,.05)
                def record(state, prev):
                    log.append(policy(state,prev))
                    return log[-1]
                r = backtest(bars, model.contract, record, exercise=model.exercise)
            midpoint = np.clip(np.mean(trades,axis=0),-1,0)
            sizes = abs(np.diff(np.r_[0,midpoint,0]))
            cost = sum(q*b.close*TRADING_FEE for q,b in zip(sizes,bars))
            self.assertAlmostEqual(cost, backtest(bars,model.contract,DPWeeklyBlend(model,.05),
                                                   exercise=model.exercise).fees)

    def test_covariance_changes_the_selected_book(self):
        values = np.array([-2., 2., -2., 2.])
        matrices = [np.column_stack((values,-values-.1)),values[:,None],np.zeros((4,1))]
        sample = {f:{s:w for s in SCENARIOS} for f,w in zip(FUNDS,matrices)}
        choices, _ = choose_books(sample)
        self.assertEqual(choices["independent"], (0,0,0))
        self.assertEqual(choices["joint"], (1,0,0))
        scores = score_books(sample)
        price = sum(book_parts(scores, choices["joint"], "student_t").values())
        self.assertAlmostEqual(price, sum(c.premium for c in CONTRACTS.values())+.1)
        _, contributions = paired_book_estimates(sample, choices["joint"])
        self.assertAlmostEqual(price, contributions["student_t"].mean())

    def test_training_is_independent_of_evaluation_paths(self):
        dates = [date(2026,1,5) + timedelta(days=i) for i in range(4)]
        config = {f: {"strategy": "unhedged"} for f in FUNDS}
        markets = {f: market() for f in FUNDS}
        with patch("benchmark.book_selection.TRAIN_PATHS", 24), patch("src.settlement_horizon.TRAIN_PATHS", 24):
            rows, selection = forward_selection(config, markets, dates, np.eye(3), 21, 9)
            _, other = forward_selection(config, markets, dates, np.eye(3), 13, 10)
        self.assertEqual(selection, other)
        for row in rows:
            self.assertAlmostEqual(row["objective_L_usd"],
                                   -row["mean_discounted_pnl_usd"] + .1*row["sd_discounted_pnl_usd"]**2)
            if row["book"] == "independent":
                self.assertEqual(row["delta_vs_independent_usd"], 0)

    def test_historical_selection_freezes_before_observing_windows(self):
        histories = {f: [Bar(date.fromisoformat(d), price) for d, price in
                         daily_prices(date(2014,12,31), date(2020,1,15), seed=i+8)]
                     for i, f in enumerate(FUNDS)}
        config = {f: {"strategy":"unhedged"} for f in FUNDS}
        def fit(prior):
            self.assertEqual(prior[-1].date, date(2019,12,31))
            return market()
        def replay():
            with patch("benchmark.book_selection.calibration", side_effect=fit), \
                    patch("benchmark.book_selection.TRAIN_PATHS", 24), patch("src.settlement_horizon.TRAIN_PATHS", 24):
                return historical_selection(histories, config, sessions=3, first_year=2020)
        original, before = replay()
        histories["VTI"][-1] = replace(histories["VTI"][-1], close=40)
        changed, after = replay()
        self.assertEqual(before, after)
        self.assertNotEqual(original["all_unhedged"][-1].pnl, changed["all_unhedged"][-1].pnl)
