"""Reader-facing names shared by the report exhibit generators."""

DISPLAY_NAMES = {
    "unhedged": "Cash Only",
    "fixed_short": "Static Short",
    "delta_band": "Fixed Delta Band",
    "weekly_minimum_variance_band": "Weekly Minimum-Variance Band",
    "terminal_rollout": "Terminal Rollout",
    "settlement_horizon": "Settlement Horizon",
    "dp_weekly_blend": "DP–Weekly Blend",
    "dp_hedge": "Dynamic Programming Hedge",
    "minimum_variance_band": "Daily Minimum-Variance Band",
    "configured": "Configured book",
    "independent": "Independently selected book",
    "joint": "Jointly selected book",
    "all_unhedged": "Cash Only book",
    "chosen_hedges": "Configured book",
}


def display_name(key):
    """Older runs may include additional strategies with descriptive identifiers."""
    return DISPLAY_NAMES.get(key, key.replace("_", " ").capitalize())
