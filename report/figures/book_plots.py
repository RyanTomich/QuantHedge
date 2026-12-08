"""Historical combined-book figures in trade-date dollars."""

from datetime import timedelta

from matplotlib import dates

from report.terminology import display_name
from .plots import pnl_distribution
from .style import BOOK_COLORS, FULL_WIDTH, PALETTE, save_figures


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
        color = BOOK_COLORS["chosen_hedges"] if total else (PALETTE[1] if value > 0 else PALETTE[3])
        ax.bar(i, value, bottom=bottom, width=0.6, color=color, edgecolor=color)
        label = f"{value:.2f}" if total else f"{value:+.2f}"
        ax.annotate(label, (i, max(bottom, top)), xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", weight="bold")
        if i < len(heights) - 1:
            ax.plot([i + 0.3, i + 0.7], [top, top], color="0.45", lw=1, linestyle=":")
        bottom = top
    ax.axhline(0, color="0.35", linewidth=0.8)
    ax.axhline(premium, color=BOOK_COLORS["all_unhedged"], linestyle="--", label=f"Offered book premium   ${premium:.2f}")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylabel("Historical required book premium ($ per book)")
    ax.margins(y=0.18)


def book_by_start_date(fig, books, premium, leg_premiums):
    series, attribution = fig.subplots(1, 2, gridspec_kw={"width_ratios": [2, 1]})
    for name, windows in books.items():
        series.plot([w.start_date for w in windows], [w.pnl - premium for w in windows],
                    label=display_name(name), color=BOOK_COLORS[name], lw=1.3,
                    linestyle="--" if name == "all_unhedged" else "-",
                    marker="." if len(windows) < 30 else None)
    primary = "joint" if "joint" in books else "chosen_hedges"
    worst = min(books[primary], key=lambda w: w.pnl)
    series.scatter(worst.start_date, worst.pnl - premium, color=BOOK_COLORS["chosen_hedges"], marker="D",
                   edgecolor="white", zorder=3, label="Worst opening date")
    series.axhline(0, color="0.45", linewidth=0.8)
    series.set(xlabel="Opening date", ylabel="Premium-excluded P&L ($ per book)")
    locator = dates.AutoDateLocator(minticks=3, maxticks=7)
    series.xaxis.set_major_locator(locator)
    series.xaxis.set_major_formatter(dates.ConciseDateFormatter(locator))
    if len(books[primary]) == 1:
        series.set_xlim(worst.start_date - timedelta(days=1), worst.start_date + timedelta(days=1))
    handles, labels = series.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)

    parts = [worst.legs[fund] - paid for fund, paid in leg_premiums.items()]
    bars = attribution.barh(list(leg_premiums), parts, color=BOOK_COLORS["chosen_hedges"])
    attribution.bar_label(bars, labels=[f"{x:+.2f}" for x in parts], padding=4)
    attribution.axvline(0, color="0.45", lw=0.8)
    attribution.margins(x=0.25)
    attribution.set(title=f"{display_name(primary)}\nWorst opening {worst.start_date}\nBook X = ${worst.pnl - premium:.2f}",
                    xlabel="Premium-excluded P&L\n($ per book leg)")


def save_book_plots(run_name, books, standalone, adjustments, required, premium, leg_premiums):
    figures = (
        (pnl_distribution, FULL_WIDTH, 2.8, (books, BOOK_COLORS, "book")),
        (premium_waterfall, FULL_WIDTH, 2.7, (standalone, adjustments, required, premium)),
        (book_by_start_date, FULL_WIDTH, 3.7, (books, premium, leg_premiums)),
    )
    save_figures(run_name, figures)
