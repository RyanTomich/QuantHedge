"""A single account trading the midpoint of two independently tracked positions."""
import numpy as np

from .hedg_strategies import weekly_minimum_variance_band


class DPWeeklyBlend:
    def __init__(self, model, width):
        self.model = model
        self.width = width
        self.dp = model.dp_hedge
        self.dp_position = self.weekly_position = 0.0

    def for_path(self):
        return DPWeeklyBlend(self.model, self.width)

    def __call__(self, state, position):
        if state.sessions_left == self.model.sessions:
            self.dp_position = self.weekly_position = 0.0
        self.dp_position = self.dp(state, self.dp_position)
        self.weekly_position = weekly_minimum_variance_band(
            state, self.weekly_position, model=self.model, width=self.width
        )
        return np.clip((self.dp_position + self.weekly_position) / 2, -1, 0)
