"""Historical combined-book figures in trade-date dollars."""

from datetime import timedelta

from matplotlib import dates

from src.constants import CONTRACTS
from .plots import pnl_distribution, save_figures


COLORS = {"chosen_hedges": "#216582", "all_unhedged": "#aa6734"}


def premium_waterfall(fig, standalone, adjustments, required, premium):
    ax = fig.subplots()
    subtotal = sum(standalone.values())
    labels = ["Standalone\nsum", *(pair.replace(" + ", "\n+ ") for pair in adjustments), "Combined\nbook"]
    heights = [subtotal, *adjustments.values(), required]
    bottom = 0.0
    for i, value in enumerate(heights):
        total = i == 0 or i == len(heights) - 1
        if total:
            bottom = 0.0
        top = bottom + value
        color = COLORS["chosen_hedges"] if total else ("#b46e50" if value > 0 else "#538070")
        ax.bar(i, value, bottom=bottom, width=0.6, color=color, edgecolor=color)
        label = f"{value:.2f}" if total else f"{value:+.2f}"
        ax.annotate(label, (i, max(bottom, top)), xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", weight="bold")
        if i < len(heights) - 1:
            ax.plot([i + 0.3, i + 0.7], [top, top], color="0.45", lw=1, linestyle=":")
        bottom = top
    ax.axhline(0, color="0.35", linewidth=0.8)
    ax.axhline(premium, color=COLORS["all_unhedged"], linestyle="--", label=f"Premium received   ${premium:.2f}")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("Historical required premium ($ per book)")
    ax.margins(y=0.18)


def book_by_start_date(fig, books, premium):
    series, attribution = fig.subplots(1, 2, gridspec_kw={"width_ratios": [2, 1]})
    for name, windows in books.items():
        series.plot([w.start_date for w in windows], [w.pnl - premium for w in windows],
                    label=name.replace("_", " "), color=COLORS[name], lw=1.3,
                    linestyle="--" if name == "all_unhedged" else "-",
                    marker="." if len(windows) < 30 else None)
    worst = min(books["chosen_hedges"], key=lambda w: w.pnl)
    series.scatter(worst.start_date, worst.pnl - premium, color=COLORS["chosen_hedges"], marker="D",
                   edgecolor="white", zorder=3, label="Worst chosen window")
    series.axhline(0, color="0.45", linewidth=0.8)
    series.set(xlabel="Contract start date", ylabel="Premium-excluded P&L ($ per book)")
    locator = dates.AutoDateLocator(minticks=3, maxticks=7)
    series.xaxis.set_major_locator(locator)
    series.xaxis.set_major_formatter(dates.ConciseDateFormatter(locator))
    if len(books["chosen_hedges"]) == 1:
        series.set_xlim(worst.start_date - timedelta(days=1), worst.start_date + timedelta(days=1))
    series.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=3, fontsize=9)

    parts = [worst.legs[fund].pnl - contract.premium for fund, contract in CONTRACTS.items()]
    bars = attribution.barh(list(CONTRACTS), parts, color=COLORS["chosen_hedges"])
    attribution.bar_label(bars, labels=[f"{x:+.2f}" for x in parts], padding=4)
    attribution.axvline(0, color="0.45", lw=0.8)
    attribution.margins(x=0.25)
    attribution.set(title=f"Worst chosen start · {worst.start_date}\nBook X = ${worst.pnl - premium:.2f}",
                    xlabel="Leg contribution to X ($)")


def save_book_plots(directory, books, hedges, sessions, standalone, adjustments, required, premium):
    windows = books["chosen_hedges"]
    selections = []
    for fund in CONTRACTS:
        leg = hedges[fund]
        width = f" ({leg['band_width']:g})" if "band_width" in leg else ""
        selections.append(f"{fund} {leg['strategy']}{width}")
    subtitle = (f"Historical replay  ·  {sessions} sessions  ·  {len(windows):,} common starts"
                f"  ·  {windows[0].start_date} to {windows[-1].start_date}\n"
                + "   ·   ".join(selections))
    figures = (
        (pnl_distribution, "Discounted P&L and lower tail", 5.8, (books, COLORS, "book", "all_unhedged")),
        (premium_waterfall, "How joint hedge outcomes change the required premium", 5.8,
         (standalone, adjustments, required, premium)),
        (book_by_start_date, "Historical outcomes and the worst chosen window", 6.2, (books, premium)),
    )
    save_figures(directory, "Combined book", subtitle, figures)
