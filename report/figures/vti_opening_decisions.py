"""Draw the three opening trades with the saved VTI simulation calibration.

Run from the repository root with python -m report.figures.vti_opening_decisions.
"""

import json
from dataclasses import fields
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

from benchmark.simulate_hedges import FundPath, contract_dates
from src.constants import CONTRACTS, START_LEVEL, TRADING_FEE, RISK_AVERSION
from report.terminology import DISPLAY_NAMES
from src.hedg_strategies import State, weekly_minimum_variance_band
from src.market import Market
from src.pricing import PutModel
from src.settlement_horizon import SettlementHorizon
from src.terminal_rollout import TerminalRollout
from .style import DPI, FULL_WIDTH, PALETTE, STYLE

SNAPSHOT = Path("runs/simulation/2026-12-06T212438.850711Z_vti-monte-carlo/snapshot/run.json")
OUT = Path(__file__).with_name("vti_opening_decisions")


def opening_decisions():
    settings = json.loads(SNAPSHOT.read_text())
    market = Market(**{field.name: settings[field.name] for field in fields(Market)})
    dates = contract_dates()
    contract = CONTRACTS["VTI"]
    model = PutModel(contract, FundPath(dates, market).intervals, market, settings["annual_rate"])
    variance = market.initial_variance
    opening = State(dates[0], (START_LEVEL,), model.sessions, contract, variance,
                    cash=contract.premium, opening_variance=variance)
    state = (0, START_LEVEL, variance)
    width = settings["band_width"]
    weekly = weekly_minimum_variance_band(opening, 0, model=model, width=width)

    horizon = settings["settlement_horizon"]["horizon"]
    settlement, = SettlementHorizon.candidates(model, (horizon,))
    gain_variance, covariance, exit_notional = model.grid.at(settlement.moments[0], START_LEVEL, variance)

    rollout = TerminalRollout(model)
    mean, second = rollout.grid.at(rollout.moments[0], START_LEVEL, variance).T
    surplus = contract.premium - model.grid.at(model.continuation[0], START_LEVEL, variance)
    fee = TRADING_FEE * START_LEVEL * abs(rollout.holdings)
    target = rollout.target(variance)
    scores = (surplus + mean - fee - target)**2 + np.maximum(0, second - mean**2)
    chosen = rollout(opening, 0)
    np.testing.assert_equal(chosen, rollout.holdings[np.argmin(scores)])

    step = model.step(0)
    node, = np.flatnonzero((model.grid.spot == START_LEVEL) & (model.grid.variance == variance))
    liability = model.destinations(0, step)[0][node]
    gain = step.gains[node]
    weights = step.weights
    fitted_slope = np.average(gain * (liability - weights @ liability), weights=weights) / (weights @ gain**2)
    np.testing.assert_allclose(fitted_slope, model.minimum_variance(*state))

    return dict(gain=gain, liability=liability, weights=weights, holdings=rollout.holdings,
                terminal_mean=surplus + mean - fee, terminal_variance=np.maximum(0, second - mean**2),
                curvature=RISK_AVERSION * gain_variance, entry_fee=TRADING_FEE * START_LEVEL,
                exit_fee=TRADING_FEE * exit_notional,
                training=settings["settlement_horizon"]["candidate_premiums"],
                week=weekly, beta=model.minimum_variance(*state), width=width, horizon=horizon,
                settle=settlement(opening, 0), target=covariance/gain_variance, roll=chosen,
                scores=scores, T=target)


def draw(d):
    ink, blue = "#222222", PALETTE[2]
    fig = Figure(figsize=(FULL_WIDTH, 2.9))
    ax = fig.add_axes([.36, .16, .61, .81])
    ax.set(xlim=(-.008, .261), ylim=(-.53, 2.6), yticks=[], xlabel="ETF units sold at contract opening")
    ax.set_xticks([0, .05, .10, .15, .20, .25], ["0", "0.05", "0.10", "0.15", "0.20", "0.25"])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0, .25)
    ax.xaxis.set_tick_params(length=3, pad=3)

    def row(y, title):
        ax.text(-.02, y, title, transform=ax.get_yaxis_transform(), ha="right",
                va="center", size=9.5, weight="bold", color=ink)
        ax.plot([0, .25], [y, y], lw=.7, color="#999", zorder=1)

    def sale(y, units):
        ax.annotate("", xy=(units,y), xytext=(0,y), arrowprops=dict(
            arrowstyle="-|>", mutation_scale=12, linewidth=2.1, color=blue, shrinkA=0, shrinkB=0))
        ax.text(units, y-.13, f"Sell {units:.3f}", ha="center", va="top", color=blue, weight="bold")

    def guide(x, y, label):
        ax.vlines(x, y-.08, y+.095, color=ink, lw=1.0)
        ax.text(x, y+.125, label, ha="center", va="bottom", color=ink, size=8)

    row(2, DISPLAY_NAMES["weekly_minimum_variance_band"])
    middle = -d["beta"]
    width = d["width"]
    ax.fill_between([middle-width, middle+width], 1.94, 2.06,
                    color="#c5dce8", edgecolor="#888", linewidth=.6)
    guide(middle, 2, f"Target ETF position {middle:.3f}")
    sale(2, -d["week"])

    row(1, DISPLAY_NAMES["settlement_horizon"])
    guide(-d["target"], 1, f"Hedge-error variance penalty alone {abs(d['target']):.3f}")
    sale(1, -d["settle"])

    row(0, DISPLAY_NAMES["terminal_rollout"])
    for i in range(3):
        units = i/8
        ax.plot(units, 0, marker="o", mec=ink, mfc="white", ms=4.4, mew=.85)
        ax.text(units, .135, f"{d['scores'][i]:.2f}", ha="center", size=8)
    sale(0, -d["roll"])

    for ext in ("pdf", "png"):
        fig.savefig(OUT.with_suffix("."+ext), dpi=DPI)


if __name__ == "__main__":
    with mpl.rc_context({**STYLE, "pdf.fonttype": 42}):
        draw(opening_decisions())
