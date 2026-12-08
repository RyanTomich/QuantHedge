"""Reproduce the three VTI method figures with python -m report.figures.vti_hedge_methods."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

from .style import DPI, STYLE
from .vti_opening_decisions import opening_decisions


PAPER = {
    **STYLE,
    "font.family": "STIXGeneral",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "axes.labelpad": 2,
    "axes.linewidth": 0.6,
    "axes.titlepad": 5,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.fontsize": 8,
    "legend.borderaxespad": 0.25,
    "text.parse_math": False,
    "pdf.fonttype": 42,
}
INK = "#252525"
GRAY = "#777777"


def panels():
    fig = Figure(figsize=(5.5, 2.5))
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=.115, right=.985, bottom=.25, top=.89, wspace=.56)
    for ax, letter in zip((left, right), ("(a)", "(b)")):
        ax.set_title(letter, loc="left")
    return fig, left, right


def weekly(d):
    fig, fit, band = panels()
    x, y, weights = (np.asarray(d[key]) for key in ("gain", "liability", "weights"))
    slope = d["beta"]
    domain = np.array([min(x), max(x)])
    fitted = weights @ y + slope * (domain - weights @ x)
    fit.scatter(x, y, s=4+240*weights, facecolor="#8c8c8c", edgecolor="white", linewidth=.35, zorder=3)
    fit.plot(domain, fitted, color=INK, ls="--", lw=1, label=f"Fitted slope {slope:.3f}".replace("-", "−"))
    fit.set(xlabel="Gain per financed ETF unit ($)", ylabel="Next-close put value ($)",
            ylim=(-.25, max(y)*1.06), xticks=[-10, 0, 10], yticks=[0, 3, 6, 9])
    fit.legend(loc="upper right", handlelength=1.5)

    target = -slope
    lo, hi = target-d["width"], target+d["width"]
    inherited = np.array([0, lo, hi, .30])
    chosen = -d["week"]
    np.testing.assert_allclose(chosen, np.clip(0, lo, hi))
    band.axvspan(lo, hi, color=".91", lw=0)
    band.plot(inherited, np.clip(inherited, lo, hi), color=INK)
    band.plot(0, chosen, "D", color=INK, ms=4)
    band.annotate(f"Sell {chosen:.3f}", (0, chosen), xytext=(7, 8), textcoords="offset points")
    band.text(target, .251, "No trade", ha="center")
    band.set(xlabel="Short position before review\n(ETF units)", ylabel="Short position after review\n(ETF units)",
             xlim=(-.012, .30), ylim=(.10, .27), xticks=[0, .10, .20, .30], yticks=[lo, target, hi],
             yticklabels=[f"{v:.3f}" for v in (lo, target, hi)])
    return fig


def settlement(d):
    fig, train, cost = panels()
    periods = np.array(sorted(map(int, d["training"])))
    premiums = np.array([d["training"][str(p)] for p in periods])
    best = np.argmin(premiums)
    np.testing.assert_equal(periods[best], d["horizon"])
    train.plot(periods, premiums, "o", mfc="white", mec=INK, ms=4)
    train.plot(periods[best], premiums[best], "D", color=INK, ms=4)
    train.annotate(f"${premiums[best]:.3f}", (periods[best], premiums[best]), xytext=(6, 4),
                   textcoords="offset points")
    train.set(xlabel="Review interval (sessions)", ylabel="Required premium ($)", xticks=periods,
              xlim=(3, 23), ylim=(2.15, 2.34), yticks=[2.15, 2.20, 2.25, 2.30])

    target = -d["target"]
    chosen = -d["settle"]
    per_unit = d["entry_fee"] + d["exit_fee"]
    np.testing.assert_allclose(chosen, target-per_unit/d["curvature"])
    sales = np.linspace(0, .28, 400)
    risk = 100*d["curvature"]*(sales-target)**2/2
    total = risk + 100*per_unit*sales
    minimum = 100*(d["curvature"]*(chosen-target)**2/2 + per_unit*chosen)
    cost.plot(sales, total, color=INK, label="Hedge-error variance penalty\nplus trading fees")
    cost.plot(sales, risk, color=GRAY, ls="--", label="Hedge-error variance penalty")
    cost.plot(chosen, minimum, "D", color=INK, ms=4)
    cost.annotate(f"Sell {chosen:.3f}", (chosen, minimum), xytext=(3, 8), textcoords="offset points")
    cost.set(xlabel="Opening sale (ETF units)", ylabel="Relative cost (¢ per contract)", xlim=(0, .28),
             ylim=(-.6, 18), xticks=[0,.10,.20], yticks=[0,5,10,15])
    cost.legend(loc="upper center", bbox_to_anchor=(.5, -.32), handlelength=1.3, fontsize=7.5, ncols=1)
    fig.subplots_adjust(bottom=.40)
    return fig


def rollout(d):
    fig, wealth, objective = panels()
    sales = -np.asarray(d["holdings"])
    means = np.asarray(d["terminal_mean"])
    variance = np.asarray(d["terminal_variance"])
    scores = np.asarray(d["scores"])
    target = d["T"]
    np.testing.assert_allclose(scores, (means-target)**2 + variance)
    best = np.argmin(scores)
    np.testing.assert_equal(sales[best], -d["roll"])
    wealth.errorbar(sales, means, yerr=np.sqrt(variance), fmt="o", ms=3, mfc="white",
                    mec=INK, ecolor=GRAY, elinewidth=.75, capsize=2, capthick=.75)
    wealth.axhline(target, ls="--", color=INK, lw=.9)
    wealth.text(.98, target-.33, f"Target discounted final wealth ${target:.2f}", ha="right", va="top")
    wealth.set(ylabel="Discounted final wealth ($)", ylim=(-2.5, 7.4), yticks=[-2,0,2,4,6])
    objective.plot(sales, scores, "o", mfc="white", mec=INK, ms=4)
    objective.plot(sales[best], scores[best], "D", color=INK, ms=4)
    objective.annotate(f"Sell {sales[best]:.3f}", (sales[best], scores[best]), xytext=(4, -13),
                       textcoords="offset points")
    objective.set(ylabel="Expected squared deviation\nfrom target (USD²)", ylim=(24.8, 40.5), yticks=[26,30,34,38])
    for ax in (wealth, objective):
        ax.set(xlabel="Opening sale (ETF units)", xlim=(-.06,1.06), xticks=[0,.25,.50,.75,1])
    return fig


def save(d):
    with mpl.rc_context(PAPER):
        for name, draw in (("weekly_minimum_variance", weekly), ("settlement_horizon", settlement),
                           ("terminal_rollout", rollout)):
            fig = draw(d)
            for ext in ("pdf", "png"):
                fig.savefig(Path(__file__).with_name(f"vti_method_{name}.{ext}"), dpi=DPI)


if __name__ == "__main__":
    save(opening_decisions())
