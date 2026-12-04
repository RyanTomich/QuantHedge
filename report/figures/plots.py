"""Standalone historical replay figures, rendered without a display server."""

from datetime import timedelta
from statistics import mean
from textwrap import fill

import numpy as np
from matplotlib import dates
from matplotlib.ticker import PercentFormatter

from .style import COLUMN, FULL_WIDTH, line_style, save_figures, strategy_colors


def objective_by_strategy(fig, summary, colors):
    ax = fig.subplots()
    bars = ax.barh([fill(name.replace("_", " "), width=17) for name in summary],
                  [metrics["objective_L_usd"] for metrics in summary.values()],
                  color=[colors[name] for name in summary], height=0.65)
    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.invert_yaxis()
    ax.axvline(0, color="0.35", linewidth=0.7)
    ax.set_xlabel("Objective $L$ (USD per contract)")
    ax.margins(x=0.35)


def risk_vs_pnl(fig, summary, colors):
    ax = fig.subplots()
    for i, (name, metrics) in enumerate(summary.items()):
        # Smaller concentric rings stay visible when strategies have identical results.
        ax.scatter(metrics["sd_discounted_pnl_usd"], metrics["mean_discounted_pnl_usd"],
                   s=(5 + 2.2 * (len(summary) - i)) ** 2, facecolors="none", linewidths=1,
                   edgecolors=colors[name], label=f"{name.replace('_', ' ')}   ${metrics['mean_fees_usd']:.2f}")
    ax.set(xlabel="Standard deviation of discounted P&L ($ per contract)",
           ylabel="Mean discounted P&L ($ per contract)")
    ax.margins(x=0.09, y=0.09)
    ax.legend(title="Strategy and mean fees per contract", loc="upper left", bbox_to_anchor=(1, 1))


def pnl_distribution(fig, outcomes, colors, unit="contract"):
    full, tail = fig.subplots(1, 2)
    values = {name: np.sort([r.pnl for r in results]) for name, results in outcomes.items()}
    low = min(xs[0] for xs in values.values())
    high = max(xs[-1] for xs in values.values())
    # Extend the step function on both sides, including for a single constant observation.
    pad = max(high - low, 1) * 0.04
    left, right = min(0, low) - pad, max(0, high) + pad
    for name, xs in values.items():
        x = np.r_[left, xs, right]
        y = np.r_[0, np.arange(1, len(xs) + 1) / len(xs), 1]
        for ax in (full, tail):
            ax.step(x, y, where="post", color=colors[name], label=name.replace("_", " "),
                    linestyle=line_style(colors[name]))
    cutoff = max(np.percentile(xs, 5) for xs in values.values())
    tail_pad = max(cutoff - low, 0.1) * 0.05
    full.set(title="All windows", xlim=(left, right), ylim=(-0.01, 1.01))
    tail.set(title="Lower 5% of windows", xlim=(low - tail_pad, cutoff + tail_pad), ylim=(-0.001, 0.05))
    for ax in (full, tail):
        ax.axvline(0, color="0.4", linewidth=0.8, linestyle="--")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel(f"Discounted P&L ($ per {unit})")
    full.set_ylabel("Windows at or below this P&L")
    handles, labels = full.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)


def pnl_by_start_date(fig, outcomes, colors, premium):
    paired = "unhedged" in outcomes and len(outcomes) > 1
    starts = [r.start_date for r in next(iter(outcomes.values()))]
    if paired:
        baseline = np.array([r.pnl - premium for r in outcomes["unhedged"]])
    axes = fig.subplots(len(outcomes) + int(paired), 1, sharex=True, squeeze=False)[:, 0]
    for i, (name, results) in enumerate(outcomes.items()):
        ax = axes[i]
        if i:
            ax.sharey(axes[0])
        x = np.array([r.pnl - premium for r in results])
        style = dict(color=colors[name], linestyle=line_style(colors[name]), marker="." if len(x) < 30 else None)
        ax.plot(starts, x, **style)
        ax.set_title(name.replace("_", " "), loc="left")
        ax.set_ylabel("X ($)")
        if paired and name != "unhedged":
            axes[-1].plot(starts, x - baseline, label=name.replace("_", " "), **style)
    if paired:
        axes[-1].set_title("Difference from unhedged on the same start date", loc="left")
        axes[-1].set_ylabel("ΔX ($)")
        handles, labels = axes[-1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=3)
    if len(starts) == 1:
        axes[-1].set_xlim(starts[0] - timedelta(days=1), starts[0] + timedelta(days=1))
    locator = dates.AutoDateLocator(minticks=3, maxticks=9, interval_multiples=False)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(dates.ConciseDateFormatter(locator))
    axes[-1].set_xlabel("Contract start date   ·   X = discounted P&L less premium, in dollars per contract")


def outcomes_by_exit(fig, outcomes, colors):
    pnl, fees = fig.subplots(2, 1, sharex=True)
    exits = ("knock-out", "exercise", "expiry")
    first = next(iter(outcomes.values()))
    counts = [sum(r.reason == reason for r in first) for reason in exits]
    width = 0.8 / len(outcomes)
    for i, (name, results) in enumerate(outcomes.items()):
        groups = [[r for r in results if r.reason == reason] for reason in exits]
        positions = [j + (i - (len(outcomes) - 1) / 2) * width for j, group in enumerate(groups) if group]
        style = dict(width=width, color=colors[name], label=name.replace("_", " "))
        pnl.bar(positions, [mean(r.pnl for r in group) for group in groups if group], **style)
        fees.bar(positions, [mean(r.fees for r in group) for group in groups if group], **style)
    labels = [f"{label}\n{n:,} windows ({n / len(first):.1%})"
              for label, n in zip(("Knock-out", "Early exercise", "Expiry"), counts)]
    fees.set_xticks(range(len(exits)), labels)
    fees.set_xlim(-0.5, len(exits) - 0.5)
    pnl.set_ylabel("Mean discounted P&L\n($ per contract)")
    fees.set_ylabel("Mean trading fees\n($ per contract)")
    for ax in (pnl, fees):
        ax.axhline(0, color="0.4", linewidth=0.8)
    handles, labels = pnl.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)


def save_plots(run_name, outcomes, summary, premium):
    colors = strategy_colors(summary)
    panels = len(outcomes) + int("unhedged" in outcomes and len(outcomes) > 1)
    figures = (
        (objective_by_strategy, COLUMN, 1.0 + 0.34 * len(summary), (summary, colors)),
        (risk_vs_pnl, FULL_WIDTH, 2.7, (summary, colors)),
        (pnl_distribution, FULL_WIDTH, 3.0, (outcomes, colors)),
        (pnl_by_start_date, FULL_WIDTH, 0.95 + 0.92 * panels, (outcomes, colors, premium)),
        (outcomes_by_exit, FULL_WIDTH, 3.8, (outcomes, colors)),
    )
    save_figures(run_name, figures)
