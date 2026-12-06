"""Matplotlib defaults at final print size for the report's PNG figures."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure

COLUMN = 3.5
FULL_WIDTH = 7.16
DPI = 600

# Dark neutral baseline followed by hues from the Okabe–Ito palette.
PALETTE = ("#333333", "#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
DASHES = ("--", "-.", "-", ":", (0, (5, 2)), (0, (3, 1, 1, 1)), (0, (6, 2, 1, 2)))
SERIES = ("unhedged", "fixed_short", "delta_band", "minimum_variance_band",
          "adaptive_delta_band", "fixed_eighth_short", "weekly_minimum_variance_band")
BOOK_COLORS = {"chosen_hedges": PALETTE[2], "all_unhedged": PALETTE[0],
               "configured": PALETTE[1], "independent": PALETTE[3], "joint": PALETTE[2]}

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "axes.titlelocation": "left",
    "axes.titlepad": 3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.grid": False,
    "axes.prop_cycle": mpl.cycler(color=PALETTE),
    "lines.linewidth": 1.15,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def strategy_colors(names):
    return {name: PALETTE[(SERIES.index(name) if name in SERIES else i) % len(PALETTE)]
            for i, name in enumerate(names)}


def line_style(color):
    return DASHES[PALETTE.index(color)]


def save_figures(run_name, figures):
    """Render (drawing function, width, height, arguments) tuples in inches."""
    with mpl.rc_context(STYLE):
        for draw, width, height, args in figures:
            fig = Figure(figsize=(width, height), layout="constrained")
            draw(fig, *args)
            path = Path(__file__).with_name(f"{run_name}__{draw.__name__}.png")
            fig.savefig(path, format="png", dpi=DPI)
            print(path)
