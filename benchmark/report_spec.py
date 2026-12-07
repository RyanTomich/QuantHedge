"""Policy order and comparisons shared by the report benchmark and renderer."""

FAMILIES = ("delta_band", "weekly_minimum_variance_band", "terminal_rollout",
            "settlement_horizon", "dp_weekly_blend")
STRATEGIES = ("unhedged", "fixed_short", *FAMILIES, "dp_hedge")
REASONS = ("knock-out", "exercise", "expiry")
PAIRS = tuple((name, "dp_hedge") for name in FAMILIES) + (("dp_weekly_blend", "weekly_minimum_variance_band"),)
BOOKS = ("unhedged", *FAMILIES, "configured", "independent", "joint")

SEEDS = {"VTI": 731021, "GLD": 731022, "XLK": 731023}
FUND_PATHS = 32768
BOOK_PATHS = 16384
BOOK_SEED = 527618
