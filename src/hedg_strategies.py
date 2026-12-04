from dataclasses import dataclass
from datetime import date

from .constants import EIGHTH_SHORT_UNITS, SHORT_UNITS, START_LEVEL, WEEKLY_REVIEW_SESSIONS, Contract


@dataclass(frozen=True)
class State:
    date: date
    levels: tuple[float, ...]  # From inception through this close, inclusive.
    sessions_left: int
    contract: Contract


def unhedged(state: State, position: float) -> float:
    return 0.0


def fixed_short(state: State, position: float) -> float:
    return -SHORT_UNITS


def fixed_eighth_short(state: State, position: float) -> float:
    return -EIGHTH_SHORT_UNITS


def hold_to_expiry(state: State) -> bool:
    """The holder declines early exercise. The engine handles expiry."""
    return False


def band_position(position, target, width):
    """Stay inside the band, or trade just far enough to reach its nearest edge."""
    return min(max(position, target - width), target + width)


def delta_band(state, position, *, model, width):
    target = model.delta(state.sessions_left, state.levels[-1])
    return band_position(position, target, width)


def minimum_variance_band(state, position, *, model, width):
    target = model.minimum_variance(state.sessions_left, state.levels[-1])
    return band_position(position, target, width)


def weekly_minimum_variance_band(state, position, *, model, width):
    elapsed = len(state.levels) - 1
    if elapsed % WEEKLY_REVIEW_SESSIONS == 0:
        return minimum_variance_band(state, position, model=model, width=width)
    return position


def adaptive_delta_band(state, position, *, model, width):
    elapsed = len(state.levels) - 1
    elapsed_fraction = elapsed / (elapsed + state.sessions_left)
    proximity = (state.levels[-1] - START_LEVEL) / (state.contract.barrier - START_LEVEL)
    width *= 1 + elapsed_fraction + min(max(proximity, 0.0), 1.0)
    return delta_band(state, position, model=model, width=width)
