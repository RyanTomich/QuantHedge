"""Render the Results tables and vector figures from one completed report benchmark."""

import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd

from benchmark.report_spec import BOOKS, FAMILIES, PAIRS, REASONS, STRATEGIES
from src.constants import CONTRACTS

# The NeurIPS author kit uses a 5.5-inch text block and 10-point Times.
PRINT_WIDTH = 5.5
PRINT_STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
    "figure.labelsize": 10, "legend.fontsize": 10, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
    "legend.frameon": False, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.grid": False, "figure.facecolor": "white", "axes.facecolor": "white",
}
REPORT = Path(__file__).resolve().parent
FUNDS = tuple(CONTRACTS)
NAMES = dict(unhedged="Cash Only", fixed_short="Static Short", delta_band="Fixed Delta Band",
             weekly_minimum_variance_band="Weekly Minimum-Variance Band", terminal_rollout="Terminal Rollout",
             settlement_horizon="Settlement Horizon", dp_weekly_blend="DP–Weekly Blend",
             dp_hedge="Dynamic Programming Hedge", minimum_variance_band="Daily Minimum-Variance Band",
             configured="Configured", independent="Independent", joint="Joint")
SHORT = dict(unhedged="Cash", delta_band="Delta", minimum_variance_band="Daily MV",
             weekly_minimum_variance_band="Weekly MV", dp_hedge="DP", terminal_rollout="Rollout",
             settlement_horizon="Horizon", dp_weekly_blend="Blend")
STUDIES = ("forward", "historical")
TABLES = ("standalone_forward", "paired_premiums", "standalone_historical", "settlement_outcomes",
          "book_prices", "book_selection_differences", "annual_book_choices")


def check_keys(frame, columns, expected):
    keys = list(frame[columns].itertuples(index=False, name=None))
    if len(keys) != len(set(keys)) or set(keys) != set(expected):
        raise ValueError(f"Incomplete or duplicate report rows for {', '.join(columns)}")


def load_run(run):
    meta = json.loads((run / "snapshot/run.json").read_text())
    if meta["study"] != "Report results":
        raise ValueError("Select the completed report run printed by benchmark.report_results")
    data = {name: pd.read_csv(run / f"{name}.csv", converters={"required": float}) for name in TABLES}
    for dataset in ("standalone_forward", "standalone_historical"):
        check_keys(data[dataset], ["fund", "strategy"], product(FUNDS, STRATEGIES))
    check_keys(data["paired_premiums"], ["fund", "strategy", "comparator"],
               ((f, *pair) for f in FUNDS for pair in PAIRS))
    check_keys(data["book_prices"], ["book"], ((b,) for b in BOOKS))
    check_keys(data["book_selection_differences"], ["study"], [(s,) for s in ("gaussian", "student_t", "historical")])
    selected = {}
    forward = data["standalone_forward"].set_index(["fund", "strategy"])
    for f in FUNDS:
        selected[f] = min(FAMILIES, key=lambda s: forward.loc[(f, s), "required"])
    check_keys(data["settlement_outcomes"], ["fund", "study", "reason", "strategy"],
               ((f, study, reason, s) for f, study, reason in product(FUNDS, STUDIES, REASONS)
                for s in ("unhedged", selected[f])))
    hist = data["standalone_historical"].iloc[0]
    years = range(int(hist["first"][:4]), int(hist["last"][:4]) + 1)
    check_keys(data["annual_book_choices"], ["year", "rule"], product(years, ("configured", "independent", "joint")))
    for name, fields in (
        ("standalone_forward", ["paths", "fees", "sd_W", "mean_W", "L", "required", "paid", "cushion"]),
        ("standalone_historical", ["openings", "tail_count", "fees", "sd_X", "mean_X", "tail_X", "required", "delta_DP"]),
        ("book_prices", ["gaussian", "student_t", "historical", "cushion"]),
        ("paired_premiums", ["delta_required_usd", "paired_95_low_usd", "paired_95_high_usd"]),
    ):
        if not np.isfinite(data[name][fields].to_numpy()).all():
            raise ValueError(f"Missing numerical results in {name}")
    settlement = data["settlement_outcomes"]
    observed = settlement["count"] > 0
    stats = ["mean_X", "p10", "p90"]
    if not np.isfinite(settlement.loc[observed, stats]).all().all() or not settlement.loc[~observed, stats].isna().all().all():
        raise ValueError("Settlement outcomes must be present precisely for the observed categories")
    shares = settlement.groupby(["fund", "study", "strategy"]).share.sum()
    np.testing.assert_allclose(shares, 1.0, atol=1e-12)
    return data, meta


def money(value):
    value = float(value)
    return f"{0.0 if abs(value) < .0005 else value:.3f}"


def tex_row(values):
    return " & ".join(values) + r" \\"


def panel(title, columns):
    return rf"\multicolumn{{{columns}}}{{@{{}}l}}{{\textbf{{{title}}}}} \\"


def table_file(path, caption, label, columns, lines):
    content = [
        r"\begin{table}[htbp]", r"\centering", r"\begin{minipage}{5.5in}",
        r"\centering\normalfont\fontfamily{ptm}\selectfont",
        r"\setlength{\abovecaptionskip}{0pt}\setlength{\belowcaptionskip}{7pt}",
        rf"\caption{{{caption}}}\label{{tab:{label}}}",
        r"\setlength{\tabcolsep}{2.5pt}",
        rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{columns}@{{}}}}",
        r"\toprule", *lines, r"\bottomrule", r"\end{tabular*}",
        r"\end{minipage}", r"\end{table}",
    ]
    path.write_text("\n".join(content) + "\n")


def fund_table(frame, folder, historical):
    if historical:
        label = "historical-hedges"
        fields = ["mean_X", "sd_X", "tail_X", "fees", "required", "delta_DP"]
        headers = ["Mean", "SD", r"Worst 5\%", "Mean fees", r"$P^*$", r"$\Delta P^*_{\rm DP}$"]
        first = frame.iloc[0]
        overall_minimum = frame.groupby("fund")["required"].transform("min")
        cash_minima = ((frame.strategy == "unhedged") & (frame.required == overall_minimum)).sum()
        caption = (rf"Hedge outcomes in dollars per contract for matched openings from {first['first']} "
                   rf"through {first['last']}, with overlapping windows. Worst 5\% averages each hedge's "
                   rf"lowest {first.tail_count} outcomes. A negative $\Delta P^*_{{\rm DP}}$ means the hedge "
                   r"required less premium than the Dynamic Programming Hedge on the same openings. "
                   f"Cash Only has the lowest premium across all strategies on {cash_minima} of {len(FUNDS)} ETFs.")
        lines = [r" & \multicolumn{3}{c}{P\&L before premium} & & & \\", r"\cmidrule(lr){2-4}"]
    else:
        label = "standalone-prices"
        fields = ["fees", "sd_W", "mean_W", "required", "cushion"]
        headers = ["Mean fees", r"$\mathrm{SD}(W)$", r"$E[W]$", r"$P^*$", r"$P-P^*$"]
        cash = frame.loc[frame.strategy == "unhedged", "cushion"]
        static = frame.loc[frame.strategy == "fixed_short", "cushion"]
        caption = (r"Forward hedge outcomes in dollars per contract. Fees include liquidation, "
                   r"and discounted terminal wealth $W$ includes the offered premium $P$. "
                   rf"The offer falls short ($P-P^*<0$) on {(cash < 0).sum()} of {len(FUNDS)} ETFs "
                   rf"with Cash Only and {(static < 0).sum()} with Static Short.")
        lines = []
    caption += r" Bold marks the lowest required premium $P^*$ among the five hedge families for each ETF."
    lines.append(tex_row(["Strategy", *headers]))
    for fund in FUNDS:
        group = frame[frame.fund == fund].set_index("strategy")
        row = group.iloc[0]
        info = (f"{int(row.openings):,} openings" if historical else
                rf"offered \${row.paid:.2f}, {int(row.paths):,} paths")
        lines.extend([r"\midrule", panel(f"{fund} ({info})", len(fields) + 1)])
        best = min(FAMILIES, key=lambda s: group.loc[s, "required"])
        for s in STRATEGIES:
            if s in (FAMILIES[0], "dp_hedge"):
                lines.append(r"\addlinespace[2pt]")
            values = [money(group.loc[s, k]) for k in fields]
            if s == best:
                i = fields.index("required")
                values[i] = rf"\textbf{{{values[i]}}}"
            lines.append(tex_row([NAMES[s], *values]))
    table_file(folder / f"{label}.tex", caption, label, "l" + "r" * len(fields), lines)


def leg_name(row, fund):
    name = SHORT[row[f"{fund}_strategy"]]
    width = row[f"{fund}_band_width"]
    return f"{name} ({width:.2f})" if pd.notna(width) else name


def book_tables(data, folder, meta):
    prices = data["book_prices"].set_index("book")
    diffs = data["book_selection_differences"].set_index("study")
    headers = ["Book", "Gaussian", "Student-$t$", "Cushion", "Historical"]
    lines = [tex_row(headers), r"\midrule", panel("A. Same policy on all three legs", 5)]
    for name in BOOKS:
        r = prices.loc[name]
        if name == "configured":
            lines += [r"\midrule", panel("B. Fund-specific policies", 5)]
        lines.append(tex_row([NAMES[name], *(money(r[k]) for k in ("gaussian", "student_t", "cushion", "historical"))]))
        if name in ("configured", "independent", "joint"):
            legs = ", ".join(f"{fund} {leg_name(r, fund)}" for fund in FUNDS)
            lines.append(rf"\multicolumn{{5}}{{l}}{{\quad {legs}}} \\")
    hist = diffs.loc["historical"]
    comparisons = []
    for study, name in (("gaussian", "Gaussian"), ("student_t", "Student-$t$")):
        d = diffs.loc[study]
        comparisons.append(rf"${money(d.delta_required_usd)}\;[{money(d.paired_95_low_usd)}, "
                           rf"{money(d.paired_95_high_usd)}]$ under {name} dependence")
    caption = (
        rf"Required premiums in dollars for one put on each ETF, with "
        rf"{meta['forward_book']['paths_per_scenario']:,} forward paths per scenario. "
        r"The cushion is the \$12.67 offer less the higher forward premium. "
        r"Joint minus independent premium (paired 95\% Monte Carlo interval) is "
        + " and ".join(comparisons) + ". "
        + rf"In replay, joint selection changed mean wealth by ${hist.delta_mean_W:+.3f}$ and its SD by "
        rf"${hist.delta_sd_W:+.3f}$ dollars relative to independent selection. "
        r"MV denotes minimum variance and parentheses give band half-widths in ETF units."
    )
    table_file(folder / "book-prices.tex", caption, "book-prices", "lrrrr", lines)

    annual = data["annual_book_choices"].set_index(["year", "rule"])
    lines = [tex_row(["Year", "Fit through", "Rule", *FUNDS, "Openings"])]
    for year in sorted(annual.index.get_level_values("year").unique()):
        lines.append(r"\midrule")
        for rule in ("configured", "independent", "joint"):
            row = annual.loc[(year, rule)]
            lines.append(tex_row([str(year), row.cutoff, NAMES[rule], *(leg_name(row, f) for f in FUNDS), str(row.openings)]))
    table_file(folder / "annual-book-choices.tex",
               "Hedges for three-contract books by historical opening year. Independent and joint selection "
               "use data through the preceding year-end, so their choices can change with each cohort. "
               "Delta denotes Fixed Delta Band, Daily MV denotes Daily Minimum-Variance Band, and DP denotes "
               "Dynamic Programming Hedge. Parentheses give band half-widths in ETF units.",
               "annual-book-choices", "llllllr", lines)


def paired_figure(frame):
    fig = Figure(figsize=(PRINT_WIDTH, 2.55), layout="constrained")
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    positions = [6, 5, 4, 3, 2, .45]
    labels = ["Fixed delta band", "Weekly MV band", "Terminal rollout", "Settlement horizon", "DP–Weekly blend", "Blend vs. Weekly"]
    for ax, fund in zip(axes, FUNDS):
        group = frame[frame.fund == fund].set_index(["strategy", "comparator"])
        ax.axvline(0, color="0.4", linewidth=.75, linestyle="--")
        ax.axhline(1.22, color="#bbbbbb", linewidth=.55)
        for y, key in zip(positions, PAIRS):
            row = group.loc[key]
            lo, mid, hi = 100 * row[["paired_95_low_usd", "delta_required_usd", "paired_95_high_usd"]]
            marker = "o" if key[1] == "dp_hedge" else "D"
            ax.plot([lo, hi], [y, y], color="0.15", lw=1.3, solid_capstyle="round")
            ax.plot(mid, y, marker, color="0.1", markersize=3.5)
        ax.set_title(fund)
        ax.set_yticks(positions, labels)
        ax.set_ylim(-.2, 6.65)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MultipleLocator(5))
    return fig


def settlement_figure(frame):
    fig = Figure(figsize=(PRINT_WIDTH, 5.85), layout="constrained")
    axes = fig.subplots(3, 2, sharey="row")
    categories = ["Knock-out", "Exercise", "Expiry"]
    for i, fund in enumerate(FUNDS):
        rows = frame[frame.fund == fund]
        strategy, = set(rows.strategy) - {"unhedged"}
        for j, study in enumerate(STUDIES):
            ax = axes[i, j]
            group = rows[rows.study == study].set_index(["strategy", "reason"])
            ax.axhline(0, color="0.45", linewidth=.7, linestyle="--")
            for name, shift, marker, fill in (("unhedged", -.1, "o", "white"), (strategy, .1, "D", "0.1")):
                for x, reason in enumerate(REASONS):
                    r = group.loc[(name, reason)]
                    if r["count"]:
                        ax.vlines(x + shift, r.p10, r.p90, color="0.15", linewidth=1.3)
                        ax.plot(x + shift, r.mean_X, marker, markeredgecolor="0.1",
                                markerfacecolor=fill, markersize=4)
            ticks = []
            for label, reason in zip(categories, REASONS):
                row = group.loc[("unhedged", reason)]
                count = int(row["count"])
                freq = f"{count:,}\n({row.share:.0%})" if count else "0 observed"
                ticks.append(f"{label}\n{freq}")
            ax.set_xticks(range(3), ticks)
            ax.tick_params(axis="x", length=0, pad=3)
            ax.set_xlim(-.50, 2.50)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            if i == 0:
                ax.set_title(("Forward simulation", "Historical replay")[j])
            if j == 0:
                ax.set_ylabel(fund, fontweight="bold")
            else:
                ax.plot([], [], "o", markeredgecolor="0.1", markerfacecolor="white", markersize=4, label="Cash Only")
                ax.plot([], [], "D", color="0.1", markersize=4, label=NAMES[strategy])
                ax.legend(loc="lower left", handlelength=1, handletextpad=.3, borderaxespad=.25, labelspacing=.15)
    fig.supylabel("Premium-excluded P&L (dollars per contract)")
    return fig


def generate(run, report=REPORT):
    data, meta = load_run(run)
    with TemporaryDirectory(dir=report) as tmp:
        stage = Path(tmp)
        fund_table(data["standalone_forward"], stage, False)
        fund_table(data["standalone_historical"], stage, True)
        book_tables(data, stage, meta)
        with mpl.rc_context(PRINT_STYLE):
            for draw, key, name in ((paired_figure, "paired_premiums", "paired-premium-differences"),
                                    (settlement_figure, "settlement_outcomes", "settlement-outcomes")):
                draw(data[key]).savefig(stage / f"{name}.pdf", metadata={
                    "Title": name.replace("-", " ").capitalize(),
                    "Subject": f"Benchmark dataset: {run.name}", "CreationDate": None, "ModDate": None,
                })
        for path in sorted(stage.glob("*.tex")):
            path.write_text(f"% Generated by report.generate_results from {run.name}\n" + path.read_text())
        for path in sorted(stage.iterdir()):
            dest = report / ("figures" if path.suffix == ".pdf" else "tables") / path.name
            path.replace(dest)
            print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="completed report benchmark directory")
    generate(parser.parse_args().run)
